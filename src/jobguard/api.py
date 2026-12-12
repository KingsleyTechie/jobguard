"""REST API (FastAPI).

Run with ``jobguard serve`` or ``uvicorn jobguard.api:app``. The model is
loaded once, on the first request or at start up.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from . import __version__
from .text import build_text

MAX_BATCH = 64


class PostingIn(BaseModel):
    """Either free ``text`` or the individual posting fields."""

    text: str | None = Field(None, description="Full posting text")
    title: str | None = None
    company: str | None = None
    company_profile: str | None = None
    description: str | None = None
    requirements: str | None = None
    benefits: str | None = None

    @model_validator(mode="after")
    def _not_empty(self) -> "PostingIn":
        if not ((self.text or "").strip() or build_text(self.model_dump(exclude={"text"})).strip()):
            raise ValueError("provide 'text' or at least one posting field")
        return self

    def as_text(self) -> str:
        if self.text and self.text.strip():
            return self.text
        return build_text(self.model_dump(exclude={"text"}))


class BatchIn(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_BATCH)


class PredictionOut(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]
    red_flags: dict[str, list[str]]


def create_app(guard: Any = None) -> FastAPI:
    """Build the application. Pass a loaded :class:`~jobguard.JobGuard` (or a test double)."""
    app = FastAPI(title="JobGuard API", version=__version__,
                  description="Classify job postings as Real, Fake or Invalid with DistilBERT.")
    state: dict[str, Any] = {"guard": guard}

    def get_guard() -> Any:
        if state["guard"] is None:
            from .model import JobGuard
            state["guard"] = JobGuard.from_pretrained()
        return state["guard"]

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model_loaded": state["guard"] is not None, "version": __version__}

    @app.get("/model")
    def model_info() -> dict[str, Any]:
        return get_guard().info()

    @app.post("/predict", response_model=PredictionOut)
    def predict(posting: PostingIn) -> dict[str, Any]:
        return get_guard().predict(posting.as_text()).to_dict()

    @app.post("/predict/batch", response_model=list[PredictionOut])
    def predict_batch(batch: BatchIn) -> list[dict[str, Any]]:
        if any(not t.strip() for t in batch.texts):
            raise HTTPException(status_code=422, detail="texts must not be empty")
        return [p.to_dict() for p in get_guard().predict_batch(batch.texts)]

    return app


app = create_app()
