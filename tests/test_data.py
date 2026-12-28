import pandas as pd
import pytest

from triage import data


@pytest.fixture
def small_dataset(tmp_path, monkeypatch):
    raw, splits = tmp_path / "raw", tmp_path / "splits"
    raw.mkdir()
    rows = [(f" message {i} about topic {label} ", label) for label in range(3) for i in range(40)]
    rows += [("MESSAGE 0 about topic 0", 0)]  # same as the first once trimmed and lower-cased
    pd.DataFrame(rows, columns=["text", "label"]).to_parquet(raw / "train.parquet")
    monkeypatch.setattr(data, "RAW", raw)
    monkeypatch.setattr(data, "SPLITS", splits)
    monkeypatch.setattr(data, "label_names", lambda: ["a", "b", "c"])


def test_splits_are_separate_complete_and_repeatable(small_dataset):
    assert data.make_splits() == {"train": 96, "tune": 12, "cutoff": 12}
    first = {name: data.load_split(name) for name in ("train", "tune", "cutoff")}
    texts = [t.lower() for x, _ in first.values() for t in x]
    assert len(texts) == len(set(texts)) == 120
    assert all(set(y) == {0, 1, 2} for _, y in first.values())
    data.make_splits()
    assert all(data.load_split(n)[0] == first[n][0] for n in first)


def test_the_test_set_cannot_be_loaded_as_a_split():
    with pytest.raises(ValueError):
        data.load_split("test")
