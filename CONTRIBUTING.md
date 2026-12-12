# Contributing

Thank you for helping improve JobGuard.

## Development setup

```bash
git clone https://github.com/KingsleyTechie/jobguard.git
cd jobguard
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,demo]"
pytest
ruff check .
```

The tests use a stand-in model, so they run in seconds and never download the
weights.

## Good first contributions

- Report postings the model gets wrong (use the "Wrong prediction" issue template,
  and remove personal data first).
- Add phrases to the scam lexicon with a source (FTC, BBB, national fraud agency).
- Add a test for an edge case.
- Improve the documentation or translate the README.

## Pull requests

1. Create a branch from `main`.
2. Keep changes focused; one topic per pull request.
3. Make sure `ruff check .` and `pytest` pass.
4. Never commit model weights, datasets or files containing personal data.

## Changing the model

If you retrain, report results under the default split-then-augment protocol
and include the command you ran, the seed and the hardware.
