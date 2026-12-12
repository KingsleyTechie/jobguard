"""Classify the sample postings: python examples/quickstart.py"""

import csv
from pathlib import Path

from jobguard import JobGuard

guard = JobGuard.from_pretrained()
rows = list(csv.DictReader((Path(__file__).parent / "sample_postings.csv").open(encoding="utf-8")))

for row, pred in zip(rows, guard.predict_batch([r["text"] for r in rows])):
    print(f"[{pred.label:7s} {pred.confidence:.3f}] {row['text'][:70]}...")
    for category, phrases in pred.red_flags.items():
        print(f"      red flag {category}: {', '.join(phrases)}")
