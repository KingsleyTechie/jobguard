"""Loading the fine-tuned DistilBERT model and running predictions."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .lexicon import red_flags
from .text import prepare

__all__ = ["DEFAULT_LABELS", "DEFAULT_MODEL_ID", "JobGuard", "Prediction", "resolve_labels"]

#: Hugging Face Hub repository holding the weights (override with JOBGUARD_MODEL).
DEFAULT_MODEL_ID = "Laskenta/jobguard-distilbert"

#: Order produced by scikit-learn's LabelEncoder in the training notebook.
DEFAULT_LABELS = ("Fake", "Invalid", "Real")

MAX_LENGTH = 256


@dataclass(frozen=True)
class Prediction:
    """Result for one posting."""

    label: str
    confidence: float
    probabilities: dict[str, float]
    red_flags: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_labels(id2label: dict[Any, str] | None, model_dir: str | Path | None = None) -> tuple[str, ...]:
    """Human readable class names.

    The notebook saved its checkpoint before naming the classes, so its config
    holds LABEL_0, LABEL_1, LABEL_2. A ``labels.json`` next to the weights, or
    the LabelEncoder order, is used in that case.
    """
    if model_dir is not None:
        labels_file = Path(model_dir) / "labels.json"
        if labels_file.is_file():
            return tuple(json.loads(labels_file.read_text(encoding="utf-8")))
    if id2label:
        names = [id2label[k] for k in sorted(id2label, key=lambda k: int(k))]
        if not all(n.upper().startswith("LABEL_") for n in names):
            return tuple(names)
    return DEFAULT_LABELS


class JobGuard:
    """Classifies job postings as Real, Fake or Invalid.

    >>> guard = JobGuard.from_pretrained()                     # doctest: +SKIP
    >>> guard.predict("URGENT HIRING! Pay a processing fee ...")  # doctest: +SKIP
    Prediction(label='Fake', confidence=0.999, ...)
    """

    def __init__(self, model: Any, tokenizer: Any, labels: tuple[str, ...], device: str = "cpu",
                 max_length: int = MAX_LENGTH, pad_short: bool = True) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.labels = labels
        self.device = device
        self.max_length = max_length
        self.pad_short = pad_short

    @classmethod
    def from_pretrained(cls, model_name_or_path: str | None = None, device: str | None = None,
                        **kwargs: Any) -> "JobGuard":
        """Load from a local directory or a Hugging Face Hub repository.

        Resolution order: argument, environment variable ``JOBGUARD_MODEL``,
        :data:`DEFAULT_MODEL_ID`.
        """
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        source = model_name_or_path or os.environ.get("JOBGUARD_MODEL") or DEFAULT_MODEL_ID
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(source)
        model = AutoModelForSequenceClassification.from_pretrained(source).to(device).eval()
        local = source if Path(source).is_dir() else None
        labels = resolve_labels(getattr(model.config, "id2label", None), local)
        return cls(model, tokenizer, labels, device=device, **kwargs)

    # ------------------------------------------------------------------ predict

    def predict_proba(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Class probabilities for each text, in the order of :attr:`labels`."""
        import torch

        out: list[list[float]] = []
        prepared = [prepare(t, self.pad_short) for t in texts]
        for start in range(0, len(prepared), batch_size):
            chunk = prepared[start:start + batch_size]
            enc = self.tokenizer(chunk, truncation=True, padding="max_length",
                                 max_length=self.max_length, return_tensors="pt").to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self.model(**enc).logits, dim=-1)
            out.extend(probs.cpu().tolist())
        return out

    def predict_batch(self, texts: list[str], batch_size: int = 32) -> list[Prediction]:
        results = []
        for text, probs in zip(texts, self.predict_proba(texts, batch_size)):
            best = max(range(len(probs)), key=probs.__getitem__)
            results.append(Prediction(
                label=self.labels[best],
                confidence=round(float(probs[best]), 6),
                probabilities={lbl: round(float(p), 6) for lbl, p in zip(self.labels, probs)},
                red_flags=red_flags(text),
            ))
        return results

    def predict(self, text: str) -> Prediction:
        """Classify one posting."""
        return self.predict_batch([text])[0]

    def info(self) -> dict[str, Any]:
        n_params = sum(p.numel() for p in self.model.parameters())
        return {"labels": list(self.labels), "device": self.device, "max_length": self.max_length,
                "parameters": n_params, "base_model": "distilbert-base-uncased"}
