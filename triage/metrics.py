"""Metrics shared by every model so the comparison uses one definition."""

import numpy as np


def softmax(logits, temperature=1.0):
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def accuracy(y, pred):
    return float(np.mean(np.asarray(y) == np.asarray(pred)))


def macro_f1(y, pred, classes):
    y, pred = np.asarray(y), np.asarray(pred)
    scores = []
    for c in range(classes):
        tp = np.sum((y == c) & (pred == c))
        wrong = np.sum((y == c) != (pred == c))
        scores.append(2 * tp / (2 * tp + wrong) if tp or wrong else 0.0)
    return float(np.mean(scores))


def triage(y, probs, cutoff):
    """Split messages at the cut-off: confident ones are automatic, the rest go to a human."""
    y = np.asarray(y)
    auto = probs.max(axis=1) >= cutoff
    hits = probs.argmax(axis=1) == y
    return {
        "cutoff": float(cutoff),
        "human_share": float(1 - auto.mean()),
        "auto_count": int(auto.sum()),
        "auto_accuracy": float(hits[auto].mean()) if auto.any() else None,
    }


def choose_cutoff(y, probs, target):
    """Lowest cut-off whose automatic accuracy meets the target on held-out data."""
    conf = probs.max(axis=1)
    hits = probs.argmax(axis=1) == np.asarray(y)
    order = np.argsort(-conf, kind="stable")
    conf, hits = conf[order], hits[order]
    running = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    # A cut-off can only fall where confidence changes, so ties stay together.
    boundary = np.append(conf[1:] < conf[:-1], True)
    ok = np.flatnonzero(boundary & (running >= target))
    if not len(ok):
        raise ValueError(f"no cut-off reaches {target:.0%} accuracy")
    return float(conf[ok[-1]])


def fit_temperature(logits, y):
    """One number that rescales confidence without changing any prediction."""
    y = np.asarray(y)

    def loss(t):
        p = softmax(logits, t)[np.arange(len(y)), y]
        return -np.log(np.clip(p, 1e-12, None)).mean()

    grid = np.geomspace(0.25, 5, 400)
    return float(grid[np.argmin([loss(t) for t in grid])])


def calibration_error(y, probs, bins=15):
    conf = probs.max(axis=1)
    hits = probs.argmax(axis=1) == np.asarray(y)
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return float(
        sum(
            (which == b).mean() * abs(hits[which == b].mean() - conf[which == b].mean())
            for b in range(bins)
            if (which == b).any()
        )
    )
