"""Token level explanations with SHAP (install the ``explain`` extra).

Follows the notebook: a SHAP ``Explainer`` around a transformers text
classification pipeline with a ``Text`` masker (Lundberg and Lee, 2017).
"""

from __future__ import annotations

from typing import Any

from .text import prepare


def explain(guard: Any, texts: list[str], max_chars: int = 400) -> Any:
    """Return SHAP values for ``texts`` (each truncated to ``max_chars`` for speed)."""
    import shap
    from transformers import TextClassificationPipeline

    guard.model.config.id2label = dict(enumerate(guard.labels))
    guard.model.config.label2id = {lbl: i for i, lbl in enumerate(guard.labels)}
    pipe = TextClassificationPipeline(model=guard.model, tokenizer=guard.tokenizer, top_k=None,
                                      truncation=True, max_length=guard.max_length,
                                      device=0 if str(guard.device).startswith("cuda") else -1)
    explainer = shap.Explainer(pipe, shap.maskers.Text(guard.tokenizer))
    return explainer([prepare(t, guard.pad_short)[:max_chars] for t in texts])


def explain_html(guard: Any, text: str) -> str:
    """Token highlighted HTML explanation of one posting."""
    import shap
    return shap.plots.text(explain(guard, [text])[0], display=False)
