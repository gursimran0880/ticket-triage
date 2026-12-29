"""Score each shrinking method on the tuning split, one message at a time as in the browser.

Rule, fixed before looking: use 4-bit if it is within 0.5 points of full precision,
otherwise 8-bit.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.package_model import browser_logits  # noqa: E402
from triage.data import load_split  # noqa: E402
from triage.export import export_onnx, shrink, shrink_standard  # noqa: E402
from triage.metrics import accuracy, macro_f1  # noqa: E402
from triage.paths import ARTIFACTS, RESULTS  # noqa: E402
from triage.tokenizer import encode, load_tokenizer  # noqa: E402
from triage.train import load_classifier  # noqa: E402

ALLOWED_LOSS = 0.005
RUN = sys.argv[1] if len(sys.argv) > 1 else "regularised_fast"


def main():
    folder = ARTIFACTS / "runs" / RUN
    full = folder / "full.onnx"
    if not full.exists():
        export_onnx(load_classifier(RUN), full)
    texts, y = load_split("tune")
    sequences = encode(load_tokenizer(), texts)
    makers = {
        "full": None,
        "standard8": lambda out: shrink_standard(full, out),
        "8bit": lambda out: shrink(full, out, 8),
        "4bit": lambda out: shrink(full, out, 4),
    }

    def measure(name):
        path = folder / f"{name}.onnx"
        if makers[name] and not path.exists():
            makers[name](path)
        pred = browser_logits(path, sequences).argmax(1)
        row = {"mb": round(path.stat().st_size / 1e6, 1), "accuracy": accuracy(y, pred),
               "macro_f1": macro_f1(y, pred, 77)}
        print(name, row, flush=True)
        return row, pred

    with ThreadPoolExecutor(2) as pool:
        done = dict(zip(makers, pool.map(measure, makers)))
    reference = done["full"][1]
    rows = {n: {**r, "same_answer_as_full": accuracy(reference, p)} for n, (r, p) in done.items()}
    loss = rows["full"]["accuracy"] - rows["4bit"]["accuracy"]
    chosen = 4 if loss <= ALLOWED_LOSS else 8
    (RESULTS / "shrinking.json").write_text(json.dumps(
        {"run": RUN, "messages": len(y), "split": "tune", "allowed_loss": ALLOWED_LOSS,
         "chosen_bits": chosen, "methods": rows}, indent=2))
    print("agreement with full:", {n: r["same_answer_as_full"] for n, r in rows.items()}, "-> chosen bits", chosen)


if __name__ == "__main__":
    main()
