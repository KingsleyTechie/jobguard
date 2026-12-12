# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0]

### Added
- `jobguard` Python package: `JobGuard.from_pretrained`, `predict`, `predict_batch`, `predict_proba`.
- Weights hosted on the Hugging Face Hub (`Laskenta/jobguard-distilbert`), downloaded on first use.
- FTC/BBB scam lexicon (47 phrases, 7 categories) returned as red flags with every prediction.
- CLI: `jobguard predict` (text, stdin, CSV), `jobguard serve`, `jobguard info`.
- FastAPI service with `/health`, `/model`, `/predict`, `/predict/batch`.
- Gradio web demo.
- SHAP explanations (`jobguard.explain`).
- Training pipeline: data unification, augmentation, split-then-augment protocol, DistilBERT training,
  BiLSTM and BiRNN baselines, evaluation.
- `scripts/push_to_hub.py` to publish weights with corrected label names and a model card.
- Docker image, docker compose, Makefile, CI on Python 3.10 to 3.12.
- Original Kaggle notebooks (v1, v2, extended v3), all figures and result tables.
