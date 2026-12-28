"""TF-IDF + logistic regression, tuned on the same held-out data as the GPT model."""

import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

from .data import load_split
from .metrics import accuracy, macro_f1
from .paths import ARTIFACTS, RESULTS

WORDS = dict(ngram_range=(1, 2), sublinear_tf=True)
CHARS = dict(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)


def features(kind):
    if kind == "words":
        return TfidfVectorizer(**WORDS)
    return FeatureUnion([("words", TfidfVectorizer(**WORDS)), ("chars", TfidfVectorizer(**CHARS))])


def main():
    x, y = load_split("train")
    x_tune, y_tune = load_split("tune")

    def run(setting):
        kind, alpha = setting
        model = make_pipeline(features(kind), LogisticRegression(alpha=alpha, max_iter=2000))
        pred = model.fit(x, y).predict(x_tune)
        row = {"features": kind, "alpha": alpha, "accuracy": accuracy(y_tune, pred),
               "macro_f1": macro_f1(y_tune, pred, 77)}
        print(row, flush=True)
        return row, model

    # Three at a time: the machine is short of memory, not cores.
    with ThreadPoolExecutor(3) as pool:
        runs = list(pool.map(run, product(["words", "words+chars"], [0.1, 0.03, 0.01, 0.003, 0.001])))
    best, model = max(runs, key=lambda r: r[0]["accuracy"])
    ARTIFACTS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    (ARTIFACTS / "baseline.pkl").write_bytes(pickle.dumps(model))
    report = {"chosen": best, "tried": [r for r, _ in runs]}
    (RESULTS / "baseline_tuning.json").write_text(json.dumps(report, indent=2))
    print("chosen", best)


if __name__ == "__main__":
    main()
