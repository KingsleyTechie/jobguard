"""Dataset unification: EMSCAD, DIFRAUD and the synthetic Invalid set -> text, label, source.

Mirrors sections 2 and 4 of the notebook.
"""

from __future__ import annotations

import os
from io import StringIO

import pandas as pd

from jobguard.text import clean_text

TEXT_COL_CANDIDATES = ["title", "company_profile", "company", "description", "requirements", "benefits"]
LABELS = ("Real", "Fake", "Invalid")


def find_csv_files(root: str) -> list[str]:
    found = []
    for dirpath, _, filenames in os.walk(root):
        found += [os.path.join(dirpath, f) for f in filenames if f.lower().endswith(".csv")]
    return sorted(found)


def load_csv_safely(path: str) -> tuple[pd.DataFrame, str]:
    """Try several encodings; fall back to a lossy latin1 decode."""
    for enc in ["utf-8", "latin1", "ISO-8859-1", "cp1252", "utf-8-sig"]:
        try:
            return pd.read_csv(path, encoding=enc, on_bad_lines="skip", engine="python"), enc
        except Exception:  # noqa: BLE001 - any parse failure means "try the next encoding"
            continue
    with open(path, "rb") as fh:
        content = fh.read().decode("latin1", errors="ignore")
    return pd.read_csv(StringIO(content), on_bad_lines="skip", engine="python"), "latin1(fallback)"


def build_text_column(df: pd.DataFrame) -> pd.Series:
    cols = [c for c in TEXT_COL_CANDIDATES if c in df.columns] or df.select_dtypes("object").columns.tolist()
    text = df[cols[0]].fillna("").astype(str)
    for c in cols[1:]:
        text = text + " " + df[c].fillna("").astype(str)
    return text


def classify_dataset(df: pd.DataFrame, filename: str) -> str:
    """Identify EMSCAD style (f/t), DIFRAUD style (0/1) or pre-labelled files."""
    cols = [c.lower() for c in df.columns]
    fname = filename.lower()
    if "label" in cols:
        vals = set(df[df.columns[cols.index("label")]].dropna().astype(str).str.lower().unique())
        if "invalid" in vals or "invalid" in fname:
            return "invalid_prelabeled"
        if {"real", "fake", "invalid"} & vals:
            return "three_class_prelabeled"
    if "fraudulent" in cols:
        vals = set(df[df.columns[cols.index("fraudulent")]].dropna().astype(str).str.lower().unique())
        return "emscad_style" if vals <= {"f", "t"} else "difraud_style"
    if "invalid" in fname:
        return "invalid_raw"
    return "unknown"


def unify(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return one de-duplicated frame with columns text, label, source."""
    parts = []
    for path, df in frames.items():
        fname = os.path.basename(path)
        kind = classify_dataset(df, fname)
        out = pd.DataFrame({"text": build_text_column(df).apply(clean_text)})
        if kind == "emscad_style":
            col = next(c for c in df.columns if c.lower() == "fraudulent")
            out["label"], out["source"] = df[col].astype(str).str.lower().map({"f": "Real", "t": "Fake"}), "EMSCAD"
        elif kind == "difraud_style":
            col = next(c for c in df.columns if c.lower() == "fraudulent")
            out["label"] = pd.to_numeric(df[col], errors="coerce").map({0: "Real", 1: "Fake"})
            out["source"] = "DIFRAUD"
        elif kind in ("invalid_prelabeled", "three_class_prelabeled", "invalid_raw"):
            col = next((c for c in df.columns if c.lower() == "label"), None)
            out["label"] = df[col].astype(str).str.capitalize() if col else "Invalid"
            out["source"] = fname
        else:
            print(f"skipping {fname}: unknown label scheme")
            continue
        out = out.dropna(subset=["label"])
        out = out[out["text"].str.len() > 20]
        out = out[out["label"].isin(LABELS)]
        print(f"{fname:40s} [{kind:22s}] {len(out):6d} rows")
        parts.append(out)
    if not parts:
        return pd.DataFrame(columns=["text", "label", "source"])
    return pd.concat(parts, ignore_index=True).drop_duplicates(subset="text").reset_index(drop=True)


def load_directory(root: str) -> pd.DataFrame:
    frames = {}
    for p in find_csv_files(root):
        frames[p], enc = load_csv_safely(p)
        print(f"loaded {os.path.basename(p)} ({enc}) {frames[p].shape}")
    if not frames:
        raise FileNotFoundError(f"no CSV files under {root}")
    return unify(frames)
