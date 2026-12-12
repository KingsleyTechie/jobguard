"""JobGuard: detect real, fake and invalid job postings with DistilBERT."""

from .lexicon import SCAM_KEYWORD_LEXICON, red_flags
from .model import DEFAULT_LABELS, DEFAULT_MODEL_ID, JobGuard, Prediction
from .text import build_text, clean_text

__version__ = "1.0.0"
__all__ = ["DEFAULT_LABELS", "DEFAULT_MODEL_ID", "JobGuard", "Prediction", "SCAM_KEYWORD_LEXICON",
           "build_text", "clean_text", "red_flags", "__version__"]
