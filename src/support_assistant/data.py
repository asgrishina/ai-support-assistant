"""Load the WixQA data set (Cohen et al., 2025, arXiv:2505.08643, MIT licence)."""

import json
import random
from pathlib import Path

RAW = Path(__file__).parents[2] / "data" / "raw"
FILES = {
    "kb": "wix_kb_corpus_wix_kb_corpus.jsonl",
    "simulated": "wixqa_simulated_test.jsonl",
    "expert": "wixqa_expertwritten_test.jsonl",
    "synthetic": "wixqa_synthetic_test.jsonl",
}


def load(name: str) -> list[dict]:
    with open(RAW / FILES[name], encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def split(name: str) -> tuple[list[dict], list[dict]]:
    """Return (dev, test), 100 questions each. Tune on dev. Keep test for the final check."""
    rows = load(name)
    random.Random(42).shuffle(rows)
    return rows[:100], rows[100:]
