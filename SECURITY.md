# Security policy

## Reporting a vulnerability

Please do not open a public issue for security problems. Email
**jolicity2021@gmail.com** with a description and steps to reproduce. You will get
a reply within seven days.

## Scope

- The REST API has no authentication or rate limiting by design. Put it behind a
  reverse proxy with authentication before exposing it to the internet.
- `scripts/push_to_hub.py` reads `label_encoder.pkl` with `pickle`. Only run it
  on files you created yourself.
- Inputs are capped at 256 tokens and batches at 64 texts to limit resource use.
