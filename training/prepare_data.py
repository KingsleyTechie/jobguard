"""Build train / validation / test splits from the raw CSV files.

    python training/prepare_data.py --data-dir data/raw --out data/processed

By default the split is made BEFORE augmentation, so augmented copies of a
posting can never appear in both training and test data. Use
``--augment-before-split`` to reproduce the notebook exactly (which augments
first and therefore reports optimistic test scores).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from augment import balance  # noqa: E402
from data import load_directory  # noqa: E402

LABELS = ["Fake", "Invalid", "Real"]  # LabelEncoder (alphabetical) order used by the model


def split(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    temp, test = train_test_split(df, test_size=0.15, random_state=seed, stratify=df["label"])
    train, val = train_test_split(temp, test_size=0.1765, random_state=seed, stratify=temp["label"])
    return train, val, test


def cap_per_class(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Keep at most ``n`` original rows per class (no augmentation in evaluation splits)."""
    parts = [g.sample(min(len(g), n), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts).sample(frac=1, random_state=seed)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="folder with EMSCAD.csv, Difraud.csv, invalid_synthetic.csv")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--target-per-class", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--augment-before-split", action="store_true", help="reproduce the notebook protocol")
    args = ap.parse_args(argv)

    df = load_directory(args.data_dir)
    print("\nunified:", df["label"].value_counts().to_dict())
    target = max(int(df["label"].value_counts().median()), args.target_per_class)

    if args.augment_before_split:
        train, val, test = split(balance(df, target, args.seed), args.seed)
    else:
        train, val, test = split(df, args.seed)
        n_train = round(target * 0.70)
        val = cap_per_class(val, round(target * 0.15), args.seed)
        test = cap_per_class(test, round(target * 0.15), args.seed)
        train = balance(train, n_train, args.seed)

    os.makedirs(args.out, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part = part[["text", "label"]].assign(label_id=part["label"].map(LABELS.index))
        part.to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
        print(f"{name:5s} {len(part):6d}  {part['label'].value_counts().to_dict()}")
    with open(os.path.join(args.out, "labels.json"), "w", encoding="utf-8") as fh:
        json.dump(LABELS, fh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
