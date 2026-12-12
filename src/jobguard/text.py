"""Text preparation, identical to the training notebook.

The model was fine-tuned on postings built by concatenating the title, company
profile, description, requirements and benefits, then cleaned with
:func:`clean_text`. Inference must prepare text the same way.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

__all__ = ["FIELDS", "SHORT_TEXT_PADDING", "build_text", "clean_text", "prepare"]

#: Posting fields, in the order the training text was assembled.
FIELDS = ("title", "company_profile", "company", "description", "requirements", "benefits")

#: Appended to very short inputs during the notebook's qualitative evaluation.
SHORT_TEXT_PADDING = " job position employment company hiring"

_TAG = re.compile(r"<.*?>")
_SPACE = re.compile(r"\s+")
_ALLOWED = re.compile(r"[^\w\s\.\,\!\?\-\:]")


def clean_text(text: object) -> str:
    """Strip HTML tags, collapse whitespace and keep basic punctuation."""
    if text is None:
        return ""
    if isinstance(text, float) and text != text:  # NaN from pandas
        return ""
    text = str(text)
    text = _TAG.sub(" ", text)
    text = _SPACE.sub(" ", text)
    text = _ALLOWED.sub(" ", text)
    return text.strip()


def build_text(posting: Mapping[str, object]) -> str:
    """Concatenate the known posting fields (missing ones are skipped)."""
    parts = [str(posting[f]) for f in FIELDS if posting.get(f) not in (None, "")]
    return " ".join(parts)


def prepare(text: str, pad_short: bool = True) -> str:
    """Clean ``text``; optionally pad inputs shorter than 50 characters.

    Padding reproduces the notebook's ``predict_with_confidence`` behaviour,
    under which the reported qualitative results were obtained.
    """
    cleaned = clean_text(text)
    if pad_short and len(cleaned) < 50:
        cleaned = cleaned + SHORT_TEXT_PADDING
    return cleaned
