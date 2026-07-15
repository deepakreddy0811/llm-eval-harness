"""
dataset.py — Loading the evaluation dataset.

An eval dataset is just a list of test cases. Each case has:
  - question:  what we ask the model
  - context:   the source text the answer must be grounded in (RAG-style)
  - expected:  the reference/ground-truth answer

Keeping this in a JSONL file (one JSON object per line) is the standard format
for eval sets — it streams well and appends cleanly.
"""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class TestCase:
    id: str
    question: str
    context: str
    expected: str


def load_dataset(path: str) -> list[TestCase]:
    """Read a .jsonl file into a list of TestCase objects."""
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        cases.append(
            TestCase(
                id=obj["id"],
                question=obj["question"],
                context=obj["context"],
                expected=obj["expected"],
            )
        )
    return cases
