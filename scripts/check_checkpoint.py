"""Reload a saved classifier and score it on the tuning split, separately from training.

Training scored the live model on the GPU in mixed precision. The site will run the
saved half-precision weights on a CPU, so the score has to survive both changes.
"""

import argparse
import collections
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from triage.data import label_names, load_split  # noqa: E402
from triage.metrics import accuracy, calibration_error, macro_f1, softmax  # noqa: E402
from triage.paths import ARTIFACTS  # noqa: E402
from triage.tokenizer import encode, load_tokenizer  # noqa: E402
from triage.train import load_classifier, predict_logits  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="first")
args = ap.parse_args()

texts, y = load_split("tune")
names = label_names()
logits = predict_logits(load_classifier(args.name), encode(load_tokenizer(), texts), "cpu")
pred = logits.argmax(1)
print(f"saved weights on CPU: accuracy {accuracy(y, pred):.4f}, macro F1 {macro_f1(y, pred, 77):.4f}, "
      f"calibration error {calibration_error(y, softmax(logits)):.4f}")

base = pickle.loads((ARTIFACTS / "baseline.pkl").read_bytes()).predict_proba(texts).argmax(1)
a, b = pred == y, base == y
print(f"baseline accuracy {b.mean():.4f}; only GPT right {np.sum(a & ~b)}, only baseline right {np.sum(b & ~a)}, "
      f"both wrong {np.sum(~a & ~b)}")
rng = np.random.default_rng(0)
gaps = [(a[i].mean() - b[i].mean()) for i in rng.integers(0, len(y), (5000, len(y)))]
print("GPT minus baseline, 95% range: {:+.1%} to {:+.1%}".format(*np.percentile(gaps, [2.5, 97.5])))
for (t, p), n in collections.Counter((names[i], names[j]) for i, j in zip(y, pred) if i != j).most_common(5):
    print(n, t, "-> guessed", p)
