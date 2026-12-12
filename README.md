<div align="center">

# JobGuard

**Real, Fake or Invalid? A DistilBERT classifier for online job postings.**

[![CI](https://github.com/KingsleyTechie/jobguard/actions/workflows/ci.yml/badge.svg)](https://github.com/KingsleyTechie/jobguard/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20model-jobguard--distilbert-yellow)](https://huggingface.co/Laskenta/jobguard-distilbert)
![Test accuracy](https://img.shields.io/badge/test%20accuracy-98.9%25-brightgreen)

</div>

Recruitment scams take money and personal data from job seekers every day: an
"employer" asks for a processing fee, a starter kit payment or your bank details,
or moves the conversation to WhatsApp. Job boards are also full of adverts that
are not scams but are not usable either: placeholder text, a single line, HTML
debris.

JobGuard reads the text of a job advert and returns one of three labels, with
probabilities and the scam phrases it found:

| Label | Meaning |
|---|---|
| **Real** | A genuine, usable job advert |
| **Fake** | A recruitment scam |
| **Invalid** | Not a usable advert (gibberish, placeholders, far too short) |

It is the software companion of the MSc thesis *Job Offer Category Detection
System Using DistilBERT* (Department of Computer Science, University of Port
Harcourt).

```text
> jobguard predict "URGENT HIRING! Work from home and earn $5000 per week, no experience needed! Contact us on WhatsApp immediately. A small processing fee and starter kit purchase is required before we can send your equipment. Limited positions, act now!"
Fake  (confidence 0.999)
  Fake     0.999  #######################################
  Invalid  0.001
  Real     0.001
  red flag [upfront_payment]: processing fee, starter kit
  red flag [urgency_pressure]: urgent hiring, act now
  red flag [too_good_to_be_true_pay]: $5000 per week
  red flag [unsolicited_or_wrong_channel]: contact us on whatsapp
```

(Probabilities as reported for this example in the notebook's qualitative test.)

## Contents

* [Highlights](#highlights)
* [Quick start](#quick-start)
* [Python, CLI, REST API, web demo, Docker](#usage)
* [Results](#results)
* [How it works](#how-it-works)
* [Reproduce the training](#reproduce-the-training)
* [Limitations](#limitations)
* [Repository layout](#repository-layout)
* [Citation](#citation)

## Highlights

* **98.9% accuracy** on a balanced held-out test set (1,350 postings), ROC AUC
  of 0.999 or higher for every class.
* **Three classes, not two.** Separating unusable adverts from scams keeps the
  Fake class meaningful.
* **Explainable output.** Every prediction lists the matching phrases from a
  47 phrase scam lexicon built from FTC and BBB guidance; SHAP explanations
  are available with `jobguard[explain]`.
* **Compared against baselines** (BiLSTM, BiRNN) on the same split, with model
  size, training time and inference time.
* **Ready to deploy**: Python package, CLI with CSV batch mode, FastAPI service,
  Gradio demo, Docker image, CI.
* **Weights on the Hugging Face Hub**, downloaded automatically on first use.
* **Honest evaluation notes.** The limitations section explains where the
  reported numbers are optimistic and how to get a stricter estimate.

## Quick start

```bash
pip install "jobguard[api] @ git+https://github.com/KingsleyTechie/jobguard"
jobguard predict "Hiring now!!"
```

The first call downloads the model (about 268 MB) from
[huggingface.co/Laskenta/jobguard-distilbert](https://huggingface.co/Laskenta/jobguard-distilbert)
and caches it. A GPU is used automatically when available.

Windows (Command Prompt), from a clone:

```bat
git clone https://github.com/KingsleyTechie/jobguard.git
cd jobguard
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[api,demo]"
jobguard predict "Send your bank account details to start today"
```

## Usage

### Python

```python
from jobguard import JobGuard

guard = JobGuard.from_pretrained()          # or a local folder / another Hub id

p = guard.predict(
    "Simple online job: rate videos and like products for cash. Complete easy tasks to unlock higher "
    "paying tasks. No interview necessary, hired the same day. Message us on Telegram to start earning today."
)
print(p.label, round(p.confidence, 3))      # Fake 0.999
print(p.red_flags)
# {'unsolicited_or_wrong_channel': ['message us on telegram', 'no interview necessary'],
#  'task_scam': ['like products for cash', 'unlock higher paying tasks']}

# many postings at once
preds = guard.predict_batch(list_of_texts, batch_size=32)

# structured postings: fields are joined in the training order
from jobguard import build_text
guard.predict(build_text({"title": "Nurse", "description": "...", "benefits": "..."}))
```

### Command line

```bash
jobguard predict "text of the advert"            # one posting
type advert.txt | jobguard predict               # from stdin (Windows; use cat on Linux/macOS)
jobguard predict --json "text"                   # JSON output
jobguard predict --file jobs.csv --column description --out jobs_scored.csv
jobguard info                                    # labels, device, parameter count
jobguard serve --port 8000                       # start the REST API
```

CSV mode keeps every original column and adds `label`, `confidence`, `p_Fake`,
`p_Invalid` and `p_Real`.

### REST API

```bash
jobguard serve
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"text\": \"Hiring now!!\"}"
```

Endpoints: `GET /health`, `GET /model`, `POST /predict` (text or structured
fields), `POST /predict/batch` (up to 64 texts). Interactive docs at
`http://localhost:8000/docs`. Full reference in [docs/api.md](docs/api.md).

### Web demo

```bash
pip install -e ".[demo]"
python app/gradio_app.py
```

Paste an advert, get the probabilities and the red flags. The same file runs as
a free Hugging Face Space (see [docs/deployment.md](docs/deployment.md)).

### Docker

```bash
docker compose up --build        # API on http://localhost:8000
```

## Results

All figures and numbers come from the saved outputs of
[the training notebook](notebooks/distilbert_job_offer_classification.ipynb).
More detail in [docs/results.md](docs/results.md).

### Test set (450 postings per class)

| Class | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| Fake | 0.97 | 1.00 | 0.98 | 0.999 |
| Invalid | 1.00 | 1.00 | 1.00 | 1.000 |
| Real | 1.00 | 0.97 | 0.98 | 0.999 |
| **Accuracy** | | | **0.9889** | |

<p align="center">
  <img src="assets/figures/confusion_matrix_distilbert.png" width="45%" alt="Confusion matrix">
  <img src="assets/figures/roc_curves_distilbert.png" width="45%" alt="ROC curves">
</p>

Almost every error is a Real advert flagged as Fake. For a job seeker this is
the safer mistake: a genuine advert gets a second look, a scam does not slip
through.

### Training

Validation accuracy rose from 0.958 after the first epoch to 0.990 after the
fourth, with validation loss falling from 0.135 to 0.051 and no sign of
overfitting.

<p align="center"><img src="assets/figures/training_history_distilbert.png" width="80%" alt="Training history"></p>

### Against simpler models (same split)

| Model | Test accuracy | Parameters | Size | Training time (T4) |
|---|---|---|---|---|
| **DistilBERT (JobGuard)** | **0.9889** | 67.0 M | 255 MB | 686 s |
| BiLSTM | 0.9844 | 2.82 M | 10.8 MB | 15.4 s |
| BiRNN | 0.9704 | 2.63 M | 10.0 MB | 11.8 s |

DistilBERT is the most accurate model. The BiLSTM comes close on this test set,
which says as much about the test set as about the models (see
[Limitations](#limitations)); `training/train_baselines.py` lets you rerun the
comparison under the stricter protocol.

### Speed

About 9 to 12 ms per posting on an NVIDIA T4, constant with length because
inputs are padded to 256 tokens. 42% smaller and with 39% fewer parameters than
BERT-base.

<p align="center"><img src="assets/figures/complexity_analysis.png" width="80%" alt="Complexity analysis"></p>

### What the model looks at (SHAP)

<p align="center">
  <img src="assets/figures/shap_top_tokens_fake.png" width="32%" alt="SHAP Fake">
  <img src="assets/figures/shap_top_tokens_invalid.png" width="32%" alt="SHAP Invalid">
  <img src="assets/figures/shap_top_tokens_real.png" width="32%" alt="SHAP Real">
</p>

```python
from jobguard.explain import explain_html      # pip install "jobguard[explain]"
open("why.html", "w").write(explain_html(guard, ["text of the advert"]))
```

## How it works

```
 job advert ──► clean text ──► DistilBERT (6 layers, 256 tokens) ──► softmax ──► Real / Fake / Invalid
                    │                                                               │
                    └──────────► FTC/BBB scam lexicon (47 phrases) ──► red flags ───┘
```

1. **Text.** Title, company profile, company, description, requirements and
   benefits are joined, HTML is removed and only letters, digits and basic
   punctuation are kept, exactly as in training.
2. **Data.** EMSCAD (17,766 postings) and DIFRAUD (17,879) supply Real and Fake
   adverts; a generated set supplies Invalid ones. After de-duplication the
   classes are 30,269 Real, 1,390 Fake and 2,666 Invalid, a 21.8 to 1 imbalance.
3. **Balancing.** Each class is brought to 3,000 postings: Real is down-sampled,
   Fake is augmented with EDA (synonym replacement, swaps, deletions) and scam
   phrase insertion, Invalid is completed with seven generators.

   <img src="assets/figures/class_distribution_original.png" width="45%" alt="Before balancing">
   <img src="assets/figures/class_distribution_balanced.png" width="45%" alt="After balancing">
4. **Fine-tuning.** `distilbert-base-uncased`, AdamW 2e-5, batch 16, 4 epochs,
   10% linear warmup, class weighted cross entropy, gradient clipping 1.0.
5. **Red flags.** A separate, transparent phrase matcher shows the user which
   known scam patterns appear. It never changes the label.

## Reproduce the training

```bash
pip install -e ".[train]"
# put EMSCAD.csv, Difraud.csv, invalid_synthetic.csv in data/raw  (see docs/dataset.md)
python training/prepare_data.py --data-dir data/raw --out data/processed
python training/train.py        --data data/processed --out models/jobguard-distilbert
python training/evaluate.py     --model models/jobguard-distilbert --data data/processed
python training/train_baselines.py --data data/processed
```

`prepare_data.py` splits **before** augmenting by default, so test postings are
never augmented copies of training postings. Add `--augment-before-split` to
reproduce the notebook protocol exactly. The full original pipeline, including
all figures, is in [notebooks/](notebooks/) (runs on a free Kaggle T4 GPU).

To publish your own weights: [docs/deployment.md](docs/deployment.md#2-publishing-your-own-copy-of-the-weights).

## Limitations

Please read these before relying on the numbers.

* **The reported test scores are optimistic.** In the notebook, Fake postings
  were augmented before the train/test split, so a test posting can be a
  slightly edited copy of a training posting. The stricter default in
  `training/prepare_data.py` avoids this.
* **The test set is balanced.** Real job boards contain far fewer than one
  third scams, so in practice the share of Fake predictions that are truly scams
  (precision) will be lower than 0.97.
* **The Invalid class is synthetic**, which is why it scores a perfect 1.00.
  Messy real world invalid adverts will be harder.
* **Location shortcut.** SHAP shows place names such as NZ, Berlin, Scotland
  and UK pushing predictions away from Fake. That reflects where the source
  adverts came from, not a sensible rule.
* **English only, and dated.** Most training adverts are from the 2012 to 2014
  EMSCAD period. Newer schemes (task scams, crypto payments, messaging app
  recruitment) are only covered by augmentation and the lexicon.
* **A decision aid, not a verdict.** Do not remove adverts or accuse employers
  on the model's output alone.

Found a posting it gets wrong? [Open an issue](https://github.com/KingsleyTechie/jobguard/issues/new?template=misclassification.md).

## Repository layout

```
jobguard/
├── src/jobguard/          package: model, text cleaning, lexicon, API, CLI, SHAP
├── app/gradio_app.py      web demo (Hugging Face Spaces ready)
├── training/              data preparation, augmentation, training, evaluation, baselines
├── scripts/push_to_hub.py upload trained weights to the Hugging Face Hub
├── notebooks/             original Kaggle notebook (+ earlier versions in history/)
├── results/               metrics and tables as JSON / CSV
├── assets/figures/        every figure produced by the notebook
├── docs/                  model card, results, data, API, deployment
├── examples/              sample postings, quick start and API client scripts
├── tests/                 pytest suite (runs without downloading the model)
├── Dockerfile, docker-compose.yml, Makefile
└── pyproject.toml
```

## Why the model is not in this repository

The trained weights are about 268 MB. GitHub rejects files over 100 MB, and Git
LFS bandwidth on free accounts is small. The Hugging Face Hub is built for
model files: free, versioned, fast, and `transformers` downloads from it
natively. The code always points at the Hub copy, so cloning this repository
stays fast and nobody has to fetch the weights by hand.

## Citation

```bibtex
@mastersthesis{ugwumba2026jobguard,
  author = {Ugwumba, Nnaemeka Kingsley},
  title  = {Job Offer Category Detection System Using DistilBERT},
  school = {Department of Computer Science, University of Port Harcourt},
  year   = {2026},
  note   = {Software: https://github.com/KingsleyTechie/jobguard}
}
```

## Acknowledgements

Supervised by Dr. U. A. Okengwu and Dr. C. B. Ndeekor. Data from the Employment
Scam Aegean Dataset (University of the Aegean) and the DIFrauD benchmark.
Built with Hugging Face Transformers, PyTorch, FastAPI and Gradio.

## License

[MIT](LICENSE) © Nnaemeka Kingsley Ugwumba
