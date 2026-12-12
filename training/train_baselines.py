"""BiLSTM and BiRNN baselines on the same splits (section 13 of the notebook).

    python training/train_baselines.py --data data/processed --out results/baselines

Embedding 128, hidden 128, vocabulary 20,000, Adam 1e-3, batch 16, 4 epochs,
class weighted loss, best validation loss checkpoint (as in the notebook).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter

import numpy as np
import pandas as pd

TOKEN_RE = re.compile(r"\b\w+\b")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


def build_vocab(texts, size: int = 20000) -> dict[str, int]:
    counts = Counter(t for text in texts for t in tokenize(text))
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, _ in counts.most_common(size - 2):
        vocab[word] = len(vocab)
    return vocab


def encode(texts, vocab: dict[str, int], max_len: int = 256) -> np.ndarray:
    out = np.zeros((len(texts), max_len), dtype=np.int64)
    for i, text in enumerate(texts):
        ids = [vocab.get(t, 1) for t in tokenize(text)][:max_len]
        out[i, : len(ids)] = ids
    return out


def make_model(kind: str, vocab_size: int, n_classes: int, embed: int = 128, hidden: int = 128):
    import torch
    from torch import nn

    class Recurrent(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, embed, padding_idx=0)
            cell = nn.LSTM if kind == "lstm" else nn.RNN
            self.rnn = cell(embed, hidden, batch_first=True, bidirectional=True)
            self.drop = nn.Dropout(0.3)
            self.fc = nn.Linear(hidden * 2, n_classes)

        def forward(self, x):
            _, hidden = self.rnn(self.emb(x))
            if kind == "lstm":
                hidden = hidden[0]
            return self.fc(self.drop(torch.cat((hidden[-2], hidden[-1]), dim=1)))

    torch.manual_seed(42)
    return Recurrent()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results/baselines")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--models", nargs="+", default=["lstm", "rnn"], choices=["lstm", "rnn"])
    args = ap.parse_args(argv)

    import torch
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.utils.class_weight import compute_class_weight

    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = {s: pd.read_csv(os.path.join(args.data, f"{s}.csv")) for s in ("train", "val", "test")}
    vocab = build_vocab(splits["train"]["text"].fillna(""))
    X = {s: torch.tensor(encode(df["text"].fillna("").tolist(), vocab)) for s, df in splits.items()}
    Y = {s: torch.tensor(df["label_id"].to_numpy()) for s, df in splits.items()}
    n_classes = int(Y["train"].max()) + 1
    os.makedirs(args.out, exist_ok=True)

    summary = {}
    for kind in args.models:
        model = make_model(kind, len(vocab), n_classes).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        w = compute_class_weight("balanced", classes=np.arange(n_classes), y=Y["train"].numpy())
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float, device=device))
        best_val, best_state = float("inf"), None
        t0 = time.time()
        for epoch in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(len(Y["train"]))
            for i in range(0, len(perm), 16):
                idx = perm[i : i + 16]
                opt.zero_grad()
                loss = loss_fn(model(X["train"][idx].to(device)), Y["train"][idx].to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(X["val"].to(device)), Y["val"].to(device)).item()
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"{kind} epoch {epoch} val_loss {val_loss:.4f}")
        train_s = time.time() - t0
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(X["test"][i : i + 256].to(device)).argmax(-1).cpu()
                              for i in range(0, len(Y["test"]), 256)])
        params = sum(p.numel() for p in model.parameters())
        summary[kind] = {"test_accuracy": accuracy_score(Y["test"], pred),
                         "macro_f1": f1_score(Y["test"], pred, average="macro"),
                         "parameters": params, "size_mb": params * 4 / 1024**2, "train_seconds": train_s}
        print(kind, summary[kind])
    with open(os.path.join(args.out, "baselines.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
