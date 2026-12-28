"""Choose each model's confidence cut-off on the cut-off split, which nothing else has used.

Rule: the lowest cut-off at which the messages handled without a human are at least 95% right.
"""

import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.package_model import TARGET, browser_logits  # noqa: E402
from triage.data import load_split  # noqa: E402
from triage.metrics import (  # noqa: E402
    accuracy, calibration_error, choose_cutoff, fit_temperature, softmax, triage,
)
from triage.paths import ARTIFACTS, RESULTS  # noqa: E402
from triage.tokenizer import encode, load_tokenizer  # noqa: E402


def rule_for(logits, y):
    # Rounded here, so Python and the site use exactly the same numbers. The cut-off
    # rounds down, or the message that set it would fall on the wrong side.
    temperature = round(fit_temperature(logits, y), 4)
    probs = softmax(logits, temperature)
    cutoff = math.floor(choose_cutoff(y, probs, TARGET) * 1e4) / 1e4
    rng = np.random.default_rng(0)
    repeats = [triage(y[i], probs[i], cutoff)["auto_accuracy"] for i in rng.integers(0, len(y), (2000, len(y)))]
    trade = {f"{t:.2f}": triage(y, probs, choose_cutoff(y, probs, t)) for t in (0.95, 0.96, 0.97, 0.98, 0.99)}
    return {"temperature": temperature, **triage(y, probs, cutoff), "accuracy": accuracy(y, probs.argmax(1)),
            "auto_accuracy_95_range": np.percentile(repeats, [2.5, 97.5]).round(4).tolist(),
            "calibration_error": calibration_error(y, probs), "if_the_target_were": trade}


def main():
    shrinking = json.loads((RESULTS / "shrinking.json").read_text())
    path = ARTIFACTS / "runs" / shrinking["run"] / f"{shrinking['chosen_bits']}bit.onnx"
    texts, y = load_split("cutoff")
    gpt = rule_for(browser_logits(path, encode(load_tokenizer(), texts)), y)
    baseline = pickle.loads((ARTIFACTS / "baseline.pkl").read_bytes())
    base = rule_for(np.log(np.clip(baseline.predict_proba(texts), 1e-12, None)), y)
    (RESULTS / "cutoff.json").write_text(json.dumps(
        {"split": "cutoff", "messages": len(y), "target": TARGET, "run": shrinking["run"],
         "bits": shrinking["chosen_bits"], "temperature": gpt["temperature"], "cutoff": gpt["cutoff"],
         "gpt": gpt, "baseline": base}, indent=2))
    for name, r in (("GPT-2", gpt), ("baseline", base)):
        print(f"{name}: accuracy {r['accuracy']:.3f}, temperature {r['temperature']}, cut-off {r['cutoff']}, "
              f"human {r['human_share']:.1%}, alone {r['auto_accuracy']:.1%} (95% range {r['auto_accuracy_95_range']}), "
              f"calibration error {r['calibration_error']:.3f}")
        for t, v in r["if_the_target_were"].items():
            print(f"   target {t}: cut-off {v['cutoff']:.3f}, human {v['human_share']:.1%}, alone {v['auto_accuracy']:.1%}")


if __name__ == "__main__":
    main()
