"""Turn a training run into the files the site needs.

    python scripts/package_model.py --run first --bits 8

Writes the shrunk model to web/public/model (not in Git) and its description to
web/src/model.json (in Git). Until results/cutoff.json exists, the cut-off comes
from the tuning split and is marked provisional.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from triage.data import label_names, load_split  # noqa: E402
from triage.export import export_onnx, run, session, shrink  # noqa: E402
from triage.metrics import accuracy, choose_cutoff, fit_temperature, softmax, triage  # noqa: E402
from triage.paths import ARTIFACTS, RESULTS, ROOT  # noqa: E402
from triage.tokenizer import MAX_TOKENS, encode, load_tokenizer  # noqa: E402
from triage.train import load_classifier  # noqa: E402

TARGET = 0.95


def browser_logits(path, sequences):
    """Score one message at a time, as the browser does."""
    sess = session(path)
    return np.concatenate([run(sess, [s], [len(s) - 1]) for s in sequences])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--bits", type=int, choices=[4, 8], default=8)
    ap.add_argument("--url", default="/model/classifier.onnx", help="where the site downloads the model")
    args = ap.parse_args()

    folder = ARTIFACTS / "runs" / args.run
    full, small = folder / "full.onnx", folder / f"{args.bits}bit.onnx"
    if not full.exists():
        export_onnx(load_classifier(args.run), full)
    shrink(full, small, args.bits)

    chosen = RESULTS / "cutoff.json"
    if chosen.exists():
        rule = json.loads(chosen.read_text())
        temperature, cutoff, provisional = rule["temperature"], rule["cutoff"], False
    else:
        texts, y = load_split("tune")
        logits = browser_logits(small, encode(load_tokenizer(), texts))
        temperature = fit_temperature(logits, y)
        probs = softmax(logits, temperature)
        cutoff, provisional = choose_cutoff(y, probs, TARGET), True
        print(f"tuning accuracy after shrinking {accuracy(y, logits.argmax(1)):.4f}", triage(y, probs, cutoff))

    data = small.read_bytes()
    public = ROOT / "web" / "public" / "model"
    public.mkdir(parents=True, exist_ok=True)
    (public / "classifier.onnx").write_bytes(data)
    (ROOT / "web" / "src" / "model.json").write_text(json.dumps({
        "url": args.url, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        "run": args.run, "bits": args.bits, "maxTokens": MAX_TOKENS,
        "temperature": round(temperature, 4), "cutoff": round(cutoff, 4),
        "cutoffIsProvisional": provisional, "labels": label_names(),
    }, indent=2) + "\n")
    print(f"packaged {args.run} at {args.bits} bits: {len(data) / 1e6:.1f} MB, "
          f"temperature {temperature:.2f}, cut-off {cutoff:.3f}")


if __name__ == "__main__":
    main()
