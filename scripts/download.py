"""Download the dataset and the published GPT-2 weights (about 550 MB) and check every byte.

Versions are pinned, so everyone starts from the files behind the published results.
Files that are already here and intact are kept.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from triage.paths import GPT2_DIR, RAW  # noqa: E402

DATA = "https://huggingface.co/datasets/PolyAI/banking77/resolve/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/"
GPT2 = "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/"
FILES = [
    (DATA + "README.md", RAW / "README.md",
     "f3786a5327fd6533c7c0ff3ff654e20ee3d1261d2fa41667381f59a2e42364e1"),
    (DATA + "data/train-00000-of-00001.parquet", RAW / "train.parquet",
     "8dc89b87a188509c42cce5a086e8f7c1ff4a225bdd9ae3f23e6cdfa5806e363a"),
    (DATA + "data/test-00000-of-00001.parquet", RAW / "test.parquet",
     "1f40f777c33f0edfa6c530ff84fe2878db6490838c12d22d036f626948905341"),
    (GPT2 + "tokenizer.json", GPT2_DIR / "tokenizer.json",
     "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"),
    (GPT2 + "config.json", GPT2_DIR / "config.json",
     "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4"),
    (GPT2 + "model.safetensors", GPT2_DIR / "model.safetensors",
     "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"),
]


def checksum(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(url, path, expected):
    """Return True if the file was downloaded, False if a good copy was already here."""
    if path.exists() and checksum(path) == expected:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as source, open(part, "wb") as target:
            while block := source.read(1 << 20):
                target.write(block)
        if checksum(part) != expected:
            raise SystemExit(f"{path.name} does not match its checksum, so it was not kept. Try again.")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    return True


if __name__ == "__main__":
    for url, path, expected in FILES:
        print(path.name, "downloaded" if fetch(url, path, expected) else "already here", flush=True)
