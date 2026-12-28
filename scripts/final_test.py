"""The one and only run on the Banking77 test set.

    python scripts/final_test.py --rehearse   # same code on the cut-off split, saves nothing
    python scripts/final_test.py              # the real run; refuses to run twice

Models, temperatures and cut-offs are all fixed beforehand in results/cutoff.json.
"""

import argparse
import json
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.package_model import browser_logits  # noqa: E402
from triage.data import label_names, load_split, load_test  # noqa: E402
from triage.metrics import accuracy, calibration_error, macro_f1, softmax, triage  # noqa: E402
from triage.paths import ARTIFACTS, RESULTS  # noqa: E402
from triage.tokenizer import MAX_TOKENS, encode, load_tokenizer  # noqa: E402

OUT = RESULTS / "final_test.json"


def report(y, probs, cutoff):
    pred = probs.argmax(1)
    return {"accuracy": accuracy(y, pred), "macro_f1": macro_f1(y, pred, 77), **triage(y, probs, cutoff),
            "calibration_error": calibration_error(y, probs)}


def spread(values):
    return np.percentile(values, [2.5, 97.5]).round(4).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rehearse", action="store_true")
    args = ap.parse_args()
    if OUT.exists() and not args.rehearse:
        raise SystemExit(f"{OUT.name} already exists. The test set is used once.")

    rule = json.loads((RESULTS / "cutoff.json").read_text())
    folder = ARTIFACTS / "runs" / rule["run"]
    texts, y = load_split("cutoff") if args.rehearse else load_test()
    tokenizer = load_tokenizer()
    sequences = encode(tokenizer, texts)

    def baseline():
        p = pickle.loads((ARTIFACTS / "baseline.pkl").read_bytes()).predict_proba(texts)
        return softmax(np.log(np.clip(p, 1e-12, None)), rule["baseline"]["temperature"])

    jobs = {
        "baseline": baseline,
        "full": lambda: softmax(browser_logits(folder / "full.onnx", sequences), rule["temperature"]),
        "browser": lambda: softmax(browser_logits(folder / f"{rule['bits']}bit.onnx", sequences), rule["temperature"]),
    }
    with ThreadPoolExecutor(3) as pool:
        probs = dict(zip(jobs, pool.map(lambda job: job(), jobs.values())))

    cutoffs = {"baseline": rule["baseline"]["cutoff"], "full": rule["cutoff"], "browser": rule["cutoff"]}
    result = {"split": "cutoff (rehearsal)" if args.rehearse else "test", "messages": len(y), "run": rule["run"],
              "bits": rule["bits"], **{name: report(y, p, cutoffs[name]) for name, p in probs.items()}}

    right = {name: p.argmax(1) == y for name, p in probs.items()}
    a, b = right["browser"], right["baseline"]
    picks = np.random.default_rng(0).integers(0, len(y), (5000, len(y)))
    result["browser_minus_baseline"] = {
        "accuracy": float(a.mean() - b.mean()),
        "accuracy_95_range": spread([a[i].mean() - b[i].mean() for i in picks]),
        "only_gpt_right": int(np.sum(a & ~b)), "only_baseline_right": int(np.sum(b & ~a)),
    }
    auto = probs["browser"].max(1) >= rule["cutoff"]
    result["browser_auto_accuracy_95_range"] = spread([a[i][auto[i]].mean() for i in picks])

    seen = {t.strip().lower() for name in ("train", "tune", "cutoff") for t in load_split(name)[0]}
    copies = np.array([t.strip().lower() in seen for t in texts])
    result["also_in_training_file"] = int(copies.sum())
    if copies.any() and not copies.all():
        result["accuracy_without_copies"] = {n: float(r[~copies].mean()) for n, r in right.items()}
    result["cut_short_messages"] = sum(len(e.ids) > MAX_TOKENS for e in tokenizer.encode_batch(texts))

    names, pred = label_names(), probs["browser"].argmax(1)
    recall = sorted((float((pred[y == c] == c).mean()), names[c]) for c in set(y.tolist()))
    result["hardest_categories"] = [{"label": n, "found": r} for r, n in recall[:5]]

    print(json.dumps(result, indent=2))
    if not args.rehearse:
        OUT.write_text(json.dumps(result, indent=2))
        # Kept so later questions can be answered without touching the test set again.
        np.savez_compressed(ARTIFACTS / "final_predictions.npz", y=y, **probs)


if __name__ == "__main__":
    main()
