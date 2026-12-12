"""Upload the trained model folder to the Hugging Face Hub.

The weights (about 268 MB) are larger than GitHub allows, so they live on the
Hub and ``JobGuard.from_pretrained()`` downloads them on first use.

Usage (after ``huggingface-cli login`` or with HF_TOKEN set):

    python scripts/push_to_hub.py --folder path/to/deploy_bundle --repo-id YOUR_NAME/jobguard-distilbert

The folder is the deploy bundle written by the notebook (model.safetensors,
config.json, tokenizer files, label_encoder.pkl) or by training/train.py.
The script:
  1. writes labels.json (from label_encoder.pkl when present),
  2. fixes id2label / label2id in config.json (the notebook saved LABEL_0..2),
  3. adds a model card (README.md) built from docs/model_card.md,
  4. creates the repository if needed and uploads everything.
Use --dry-run to do steps 1 to 3 without uploading.
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS = ["Fake", "Invalid", "Real"]
REQUIRED = ["config.json", "model.safetensors"]

CARD_HEADER = """---
language: en
license: mit
library_name: transformers
pipeline_tag: text-classification
base_model: distilbert-base-uncased
tags:
  - job-postings
  - fraud-detection
  - recruitment-scam
  - distilbert
metrics:
  - accuracy
  - f1
---

"""


def read_labels(folder: Path) -> list[str]:
    labels_json = folder / "labels.json"
    if labels_json.is_file():
        return json.loads(labels_json.read_text(encoding="utf-8"))
    pkl = folder / "label_encoder.pkl"
    if pkl.is_file():
        try:
            with pkl.open("rb") as fh:
                encoder = pickle.load(fh)  # noqa: S301 - your own file from your own notebook
            return [str(c) for c in encoder.classes_]
        except Exception as exc:  # noqa: BLE001 - scikit-learn missing or version mismatch
            print(f"could not read label_encoder.pkl ({exc}); using {DEFAULT_LABELS}")
    return list(DEFAULT_LABELS)


def prepare_folder(folder: Path, model_card: Path | None = None) -> list[str]:
    missing = [f for f in REQUIRED if not (folder / f).is_file()]
    if missing and not (folder / "pytorch_model.bin").is_file():
        raise FileNotFoundError(f"{folder} is missing {missing}")

    labels = read_labels(folder)
    (folder / "labels.json").write_text(json.dumps(labels), encoding="utf-8")

    cfg_path = folder / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["id2label"] = {str(i): n for i, n in enumerate(labels)}
    cfg["label2id"] = {n: i for i, n in enumerate(labels)}
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    card_src = model_card or ROOT / "docs" / "model_card.md"
    if card_src.is_file():
        (folder / "README.md").write_text(CARD_HEADER + card_src.read_text(encoding="utf-8"), encoding="utf-8")
    return labels


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True, type=Path)
    ap.add_argument("--repo-id", default="Laskenta/jobguard-distilbert")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--copy", action="store_true", help="work on a copy instead of editing the folder in place")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    folder = args.folder
    if args.copy:
        dst = folder.with_name(folder.name + "_hub")
        shutil.copytree(folder, dst, dirs_exist_ok=True)
        folder = dst
    labels = prepare_folder(folder)
    print(f"prepared {folder} with labels {labels}")
    if args.dry_run:
        return 0

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=args.repo_id, repo_type="model",
                      ignore_patterns=["*.pkl", "*.npy", "training_log.json", ".ipynb_checkpoints/*"],
                      commit_message="Upload JobGuard DistilBERT model")
    print(f"done: https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
