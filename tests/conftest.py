import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "scripts"))

from jobguard.model import JobGuard  # noqa: E402


class FakeGuard(JobGuard):
    """JobGuard with a rule based ``predict_proba``: no torch, no download."""

    def __init__(self):
        super().__init__(model=None, tokenizer=None, labels=("Fake", "Invalid", "Real"))
        self.seen: list[str] = []

    def predict_proba(self, texts, batch_size=32):
        self.seen.extend(texts)
        out = []
        for t in texts:
            low = t.lower()
            if "fee" in low or "whatsapp" in low:
                out.append([0.90, 0.02, 0.08])
            elif len(low.split()) < 4:
                out.append([0.05, 0.90, 0.05])
            else:
                out.append([0.10, 0.05, 0.85])
        return out

    def info(self):
        return {"labels": list(self.labels), "device": "cpu", "max_length": 256,
                "parameters": 0, "base_model": "fake"}


@pytest.fixture
def guard():
    return FakeGuard()
