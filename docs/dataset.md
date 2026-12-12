# Data

The datasets are **not** stored in this repository. Download them yourself and
respect each licence.

| File | Source | Rows used | Labels |
|---|---|---|---|
| `EMSCAD.csv` | Employment Scam Aegean Dataset, University of the Aegean (Vidros et al., 2017). Also on Kaggle as "Real or Fake Job Posting Prediction". | 17,766 | `fraudulent` = `f` / `t` |
| `Difraud.csv` | DIFrauD benchmark, job scams subset (Boumber et al., 2024) | 17,879 | `fraudulent` = 0 / 1 |
| `invalid_synthetic.csv` | Generated for this project | 2,891 | `label` = Invalid |

Put the three files in one folder, for example `data/raw/`. The loader walks the
folder, detects the label scheme of every CSV automatically and tries several
encodings (EMSCAD needs latin1).

## Text field

The model reads one string made of these columns, in this order, when present:
`title`, `company_profile`, `company`, `description`, `requirements`, `benefits`.
Each piece is cleaned by `jobguard.text.clean_text`:

1. HTML tags removed.
2. Whitespace collapsed.
3. Characters other than letters, digits, whitespace and `. , ! ? - :` removed.

Postings with 20 characters or fewer after cleaning are dropped; exact duplicate
texts are dropped.

## Balancing

The combined data is 30,269 Real, 1,390 Fake and 2,666 Invalid. Every class is
brought to the same size (3,000 by default):

* **Real**: random down-sampling.
* **Fake**: EDA augmentation (WordNet synonym replacement, random swap, random
  deletion) and, for half of the new rows, insertion of one FTC/BBB scam phrase.
* **Invalid**: seven generators: random alphanumeric strings, symbol noise,
  very short adverts, HTML debris, template placeholders, contact only adverts
  and shuffled filler words.

## Two protocols

```bat
:: default: split first, then augment the training split only
python training\prepare_data.py --data-dir data\raw --out data\processed

:: exact notebook protocol: augment, then split (scores are optimistic)
python training\prepare_data.py --data-dir data\raw --out data\processed --augment-before-split
```

The default keeps every augmented copy inside the training split, so validation
and test only contain original postings (the synthetic Invalid rows from
`invalid_synthetic.csv` count as originals). Because only about 1,390 genuine
Fake postings exist, the test split then holds roughly 200 Fake postings instead
of 450, and scores are usually a little lower than the notebook's, but they are
a fairer estimate of performance on unseen adverts.

## References

* Vidros, S., Kolias, C., Kambourakis, G., Akoglu, L. (2017). Automatic detection
  of online recruitment frauds: characteristics, methods, and a public dataset.
  *Future Internet* 9(1), 6.
* Boumber, D., Qachfar, F. Z., Verma, R. M. (2024). Domain-agnostic adapter
  architecture for deception detection: extensive evaluations with the DIFrauD
  benchmark. *LREC-COLING 2024*.
* Wei, J., Zou, K. (2019). EDA: easy data augmentation techniques for boosting
  performance on text classification tasks. *EMNLP-IJCNLP 2019*.
* Federal Trade Commission. Job scams. consumer.ftc.gov.
* Better Business Bureau. BBB Scam Tracker and employment scam studies.
