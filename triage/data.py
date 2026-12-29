"""Banking77 loading and splits. The test file has its own loader, used only by scripts/final_test.py."""

import json

import numpy as np
import pandas as pd

from .paths import RAW, SPLITS

SEED = 77
TUNE = CUTOFF = 0.10


def label_names():
    """Category names from the dataset card, in label-id order."""
    import yaml

    card = (RAW / "README.md").read_text(encoding="utf-8").split("---")[1]
    info = yaml.safe_load(card)["dataset_info"]
    info = info[0] if isinstance(info, list) else info
    feature = next(f for f in info["features"] if f["name"] == "label")
    names = feature["dtype"]["class_label"]["names"]
    return [names[str(i)] if str(i) in names else names[i] for i in range(len(names))]


def make_splits():
    """Split the published training file 80/10/10, keeping category proportions."""
    from sklearn.model_selection import train_test_split

    full = pd.read_parquet(RAW / "train.parquet")
    text = full["text"].str.strip()
    # A repeated message in two splits would leak answers, so keep the first copy.
    full = full.assign(text=text, key=text.str.lower()).drop_duplicates("key").drop(columns="key")
    rest, held = train_test_split(
        full, test_size=TUNE + CUTOFF, stratify=full["label"], random_state=SEED
    )
    tune, cutoff = train_test_split(
        held, test_size=0.5, stratify=held["label"], random_state=SEED
    )
    SPLITS.mkdir(parents=True, exist_ok=True)
    parts = {"train": rest, "tune": tune, "cutoff": cutoff}
    for name, frame in parts.items():
        frame.reset_index(drop=True).to_parquet(SPLITS / f"{name}.parquet")
    (SPLITS / "labels.json").write_text(json.dumps(label_names(), indent=1))
    return {name: len(frame) for name, frame in parts.items()}


def load_split(name):
    if name not in {"train", "tune", "cutoff"}:
        raise ValueError("the test set is only available through load_test()")
    frame = pd.read_parquet(SPLITS / f"{name}.parquet")
    return frame["text"].tolist(), frame["label"].to_numpy(np.int64)


def load_test():
    frame = pd.read_parquet(RAW / "test.parquet")
    return frame["text"].str.strip().tolist(), frame["label"].to_numpy(np.int64)


if __name__ == "__main__":
    print(make_splits())
