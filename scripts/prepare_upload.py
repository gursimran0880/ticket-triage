"""Collect the files for the Hugging Face repository in artifacts/huggingface.

    python scripts/prepare_upload.py --hf-user NAME --github-user NAME

Refuses if the packaged model is not the one that web/src/model.json describes.
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from triage.paths import ARTIFACTS, ROOT  # noqa: E402

KEYS = ("run", "bits", "maxTokens", "temperature", "cutoff", "bytes", "sha256", "labels")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-user", required=True)
    ap.add_argument("--github-user", required=True)
    args = ap.parse_args()

    source = ROOT / "web" / "public" / "model" / "classifier.onnx"
    site = json.loads((ROOT / "web" / "src" / "model.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != site["sha256"]:
        raise SystemExit("classifier.onnx is not the model described in web/src/model.json. Run package_model.py.")

    out = ARTIFACTS / "huggingface"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, out / "classifier.onnx")
    (out / "triage.json").write_text(json.dumps({k: site[k] for k in KEYS}, indent=2) + "\n")
    card = (ROOT / "huggingface" / "README.md").read_text(encoding="utf-8")
    card = card.replace("HF_USER", args.hf_user).replace("GITHUB_USER", args.github_user)
    (out / "README.md").write_text(card, encoding="utf-8", newline="\n")
    print("ready:", *(f"{p.name} {p.stat().st_size:,}" for p in sorted(out.iterdir())), sep="\n  ")


if __name__ == "__main__":
    main()
