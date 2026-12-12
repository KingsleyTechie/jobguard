# JobGuard DistilBERT: job posting classifier

Classifies an online job posting as **Real**, **Fake** (recruitment scam) or
**Invalid** (gibberish, placeholder, too short to be a usable advert).

Code, training scripts and notebooks: <https://github.com/KingsleyTechie/jobguard>

## Model details

| Item | Value |
|---|---|
| Base model | `distilbert-base-uncased` |
| Task | 3 class sequence classification |
| Labels (index order) | 0 Fake, 1 Invalid, 2 Real |
| Parameters | 67.0 M |
| Size on disk | about 255 MB (fp32 safetensors) |
| Max input length | 256 WordPiece tokens |
| Author | Nnaemeka Kingsley Ugwumba (MSc, University of Port Harcourt) |
| Licence | MIT |

## Intended use

A decision aid for job seekers, job boards and researchers who want to flag
suspicious or unusable job adverts before a human looks at them. It is not a
verdict and must not be the only basis for removing a posting or accusing an
employer.

## How to use

```python
from jobguard import JobGuard

guard = JobGuard.from_pretrained("Laskenta/jobguard-distilbert")
print(guard.predict("URGENT HIRING! Pay a small processing fee to receive your starter kit."))
```

Plain `transformers` also works:

```python
from transformers import pipeline

clf = pipeline("text-classification", model="Laskenta/jobguard-distilbert", top_k=None)
clf("Software Engineer, 3+ years Python, apply through our careers page.")
```

For results that match the paper, clean the text the same way as in training
(`jobguard.text.prepare`): HTML stripped, whitespace collapsed, only letters,
digits and `. , ! ? - :` kept, and inputs shorter than 50 characters padded with
a neutral phrase.

## Training data

* **EMSCAD** (Employment Scam Aegean Dataset): 17,766 usable postings.
* **DIFRAUD** job postings subset: 17,879 usable postings.
* **invalid_synthetic.csv**: 2,891 generated invalid postings.

After de-duplication: 30,269 Real, 1,390 Fake, 2,666 Invalid (imbalance 21.8 to 1).
Each class was brought to 3,000 rows: Real down-sampled, Fake augmented with EDA
(synonym replacement, random swap, random deletion) plus insertion of FTC/BBB scam
phrases, Invalid topped up with seven synthetic generators. Split 70/15/15
stratified (6,299 / 1,351 / 1,350).

## Training procedure

AdamW, learning rate 2e-5, batch 16, 4 epochs, linear schedule with 10% warmup,
class weighted cross entropy, gradient clipping at 1.0, seed 42, one NVIDIA T4
(686 s in total).

## Evaluation (balanced held-out test set, 450 per class)

| Class | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| Fake | 0.97 | 1.00 | 0.98 | 0.999 |
| Invalid | 1.00 | 1.00 | 1.00 | 1.000 |
| Real | 1.00 | 0.97 | 0.98 | 0.999 |
| **Accuracy** | | | **0.9889** | |

Baselines on the same split: BiLSTM 0.9844, BiRNN 0.9704.

## Limitations and risks

* **Possible leakage.** Augmentation happened before the train/test split, so
  augmented variants of one Fake posting can sit in both training and test data.
  The reported scores are therefore optimistic. The repository's
  `training/prepare_data.py` splits first by default.
* **Balanced test set.** Real world prevalence of scams is far lower than one
  third, so precision for Fake will be lower in deployment.
* **Synthetic Invalid class.** Invalid examples are generated, which makes that
  class unrealistically easy (F1 1.00).
* **Location shortcut.** SHAP shows place names (NZ, Berlin, Scotland, UK) among
  the strongest signals against Fake, a dataset artefact rather than a real cue.
* **English only**, mostly US and UK adverts from 2012 to 2014 (EMSCAD era).
  Newer scam styles (task scams, crypto, messaging app recruitment) are
  under represented.

## Citation

```bibtex
@mastersthesis{ugwumba2026jobguard,
  author = {Ugwumba, Nnaemeka Kingsley},
  title  = {Job Offer Category Detection System Using DistilBERT},
  school = {Department of Computer Science, University of Port Harcourt},
  year   = {2026}
}
```
