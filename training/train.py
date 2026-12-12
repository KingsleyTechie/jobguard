"""Fine-tune DistilBERT on the prepared splits (section 7 of the notebook).

    python training/prepare_data.py --data-dir data/raw --out data/processed
    python training/train.py --data data/processed --out models/jobguard-distilbert

Hyperparameters match the thesis run: max length 256, batch 16, AdamW 2e-5,
4 epochs, 10% linear warmup, class weighted cross entropy, gradient clipping 1.0.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PostingDataset:
    def __init__(self, texts, labels, tokenizer, max_length):
        self.enc = tokenizer(list(texts), truncation=True, padding="max_length", max_length=max_length,
                             return_tensors="pt")
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        import torch

        return {"input_ids": self.enc["input_ids"][i], "attention_mask": self.enc["attention_mask"][i],
                "labels": torch.tensor(self.labels[i], dtype=torch.long)}


def run_epoch(model, loader, device, loss_fn, optimizer=None, scheduler=None, clip=1.0):
    import torch

    train = optimizer is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    all_probs, all_labels = [], []
    with torch.set_grad_enabled(train):
        for batch in loader:
            ids, mask, y = (batch[k].to(device) for k in ("input_ids", "attention_mask", "labels"))
            logits = model(input_ids=ids, attention_mask=mask).logits
            loss = loss_fn(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
                scheduler.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(-1) == y).sum().item()
            total += len(y)
            all_probs.append(torch.softmax(logits.float(), -1).detach().cpu().numpy())
            all_labels.append(y.cpu().numpy())
    return loss_sum / total, correct / total, np.concatenate(all_probs), np.concatenate(all_labels)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="models/jobguard-distilbert")
    ap.add_argument("--base-model", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--warmup", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    import torch
    from sklearn.utils.class_weight import compute_class_weight
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(os.path.join(args.data, "labels.json"), encoding="utf-8") as fh:
        labels = json.load(fh)
    splits = {s: pd.read_csv(os.path.join(args.data, f"{s}.csv")) for s in ("train", "val", "test")}

    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=len(labels),
        id2label=dict(enumerate(labels)), label2id={n: i for i, n in enumerate(labels)}).to(device)

    loaders = {s: DataLoader(PostingDataset(df["text"].fillna(""), df["label_id"], tok, args.max_length),
                             batch_size=args.batch_size, shuffle=(s == "train"))
               for s, df in splits.items()}

    y_train = splits["train"]["label_id"].to_numpy()
    weights = compute_class_weight("balanced", classes=np.arange(len(labels)), y=y_train)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps = len(loaders["train"]) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * steps), steps)

    history, best_acc = [], -1.0
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, *_ = run_epoch(model, loaders["train"], device, loss_fn, optimizer, scheduler)
        va_loss, va_acc, *_ = run_epoch(model, loaders["val"], device, loss_fn)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc})
        print(f"epoch {epoch}: train {tr_loss:.4f}/{tr_acc:.4f}  val {va_loss:.4f}/{va_acc:.4f}")
        if va_acc > best_acc:
            best_acc = va_acc
            model.save_pretrained(args.out)
            tok.save_pretrained(args.out)
    train_seconds = time.time() - t0

    model = AutoModelForSequenceClassification.from_pretrained(args.out).to(device)
    _, te_acc, probs, y_true = run_epoch(model, loaders["test"], device, loss_fn)
    np.save(os.path.join(args.out, "test_probs.npy"), probs)
    with open(os.path.join(args.out, "labels.json"), "w", encoding="utf-8") as fh:
        json.dump(labels, fh)
    with open(os.path.join(args.out, "training_log.json"), "w", encoding="utf-8") as fh:
        json.dump({"history": history, "test_accuracy": te_acc, "train_seconds": train_seconds,
                   "args": vars(args)}, fh, indent=2)
    print(f"test accuracy {te_acc:.4f}; saved to {args.out}")
    print(f"next: python training/evaluate.py --model {args.out} --data {args.data}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
