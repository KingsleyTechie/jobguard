"""Scam indicator lexicon grounded in FTC and BBB job scam guidance (2026).

The lexicon is NOT an input to the classifier. It is reported next to each
prediction as human readable "red flags", and was used in the notebook to steer
augmentation of the Fake class and to check construct validity.
"""

from __future__ import annotations

__all__ = ["SCAM_KEYWORD_LEXICON", "ALL_SCAM_PHRASES", "red_flags", "scam_keyword_hits"]

SCAM_KEYWORD_LEXICON: dict[str, list[str]] = {
    "upfront_payment": [
        "processing fee", "registration fee", "starter kit", "training materials fee",
        "pay for your own equipment", "purchase a laptop from our vendor",
        "send money to unlock", "deposit and send back", "wire transfer",
        "gift card payment", "cryptocurrency payment", "pay to get this job",
    ],
    "urgency_pressure": [
        "urgent hiring", "immediate start", "act now", "limited positions available",
        "apply immediately", "hurry", "spots filling fast", "respond within 24 hours",
    ],
    "too_good_to_be_true_pay": [
        "$5000 per week", "unlimited income", "earn thousands from home",
        "no experience needed high pay", "guaranteed income", "easy money",
    ],
    "unsolicited_or_wrong_channel": [
        "we found your resume online", "contact us on whatsapp", "message us on telegram",
        "text this number to apply", "no interview necessary", "hired without interview",
    ],
    "personal_or_financial_info_early": [
        "send your social security number", "bank account details required",
        "upload a photo of your id", "routing number needed", "send a voided check",
    ],
    "vague_legitimacy": [
        "confidential company", "company name withheld", "no company website",
        "personal email only", "free email account contact",
    ],
    "task_scam": [
        "rate videos for money", "like products for cash", "complete simple online tasks",
        "unlock higher paying tasks", "app based task job",
    ],
}

ALL_SCAM_PHRASES: list[str] = [p for group in SCAM_KEYWORD_LEXICON.values() for p in group]


def scam_keyword_hits(text: str) -> int:
    """Number of lexicon phrases that occur in ``text`` (case insensitive)."""
    t = text.lower()
    return sum(1 for phrase in ALL_SCAM_PHRASES if phrase in t)


def red_flags(text: str) -> dict[str, list[str]]:
    """Matched phrases grouped by scam mechanism; empty categories are omitted."""
    t = text.lower()
    found = {cat: [p for p in phrases if p in t] for cat, phrases in SCAM_KEYWORD_LEXICON.items()}
    return {cat: hits for cat, hits in found.items() if hits}
