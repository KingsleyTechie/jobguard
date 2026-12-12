"""Evaluate a saved model on the test split and write metrics plus figures.

    python training/evaluate.py --model models/jobguard-distilbert --data data/processed

Works with a local folder or a Hugging Face Hub id.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, labels: list[str]) -> dict:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                                 confusion_matrix, roc_auc_score)

    y_pred = probs.argmax(1)
    report = classification_report(y_true, y_pred, labels=list(range(len(labels))), target_names=labels,
                                   output_dict=True, zero_division=0)
    auc = {}
    for i, name in enumerate(labels):
        binary = (y_true == i).astype(int)
        auc[name] = float(roc_auc_score(binary, probs[:, i])) if 0 < binary.sum() < len(binary) else None
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "per_class": {n: {k: float(report[n][k]) for k in ("precision", "recall", "f1-score", "support")}
                          for n in labels},
            "auc": auc,
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(labels)))).tolist()}


def plot_confusion(cm, labels, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Greys")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i][j], ha="center", va="center",
                    color="white" if cm[i][j] > np.max(cm) / 2 else "black")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="folder or Hub id (default: JOBGUARD_MODEL or the Hub model)")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args(argv)

    from jobguard import JobGuard

    guard = JobGuard.from_pretrained(args.model)
    test = pd.read_csv(os.path.join(args.data, "test.csv"))
    name_to_id = {n: i for i, n in enumerate(guard.labels)}
    y_true = test["label"].map(name_to_id).to_numpy()

    t0 = time.time()
    probs = np.asarray(guard.predict_proba(test["text"].fillna("").tolist(), batch_size=args.batch_size))
    per_sample_ms = (time.time() - t0) / len(test) * 1000

    metrics = compute_metrics(y_true, probs, list(guard.labels))
    metrics["ms_per_sample"] = per_sample_ms
    metrics["device"] = guard.device
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    plot_confusion(metrics["confusion_matrix"], list(guard.labels), os.path.join(args.out, "confusion_matrix.png"))
    print(json.dumps({k: metrics[k] for k in ("accuracy", "balanced_accuracy", "auc", "ms_per_sample")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
