from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"
ARTIFACTS = ROOT / "artifacts"
GPT2_DIR = ARTIFACTS / "gpt2"
RESULTS = ROOT / "results"
