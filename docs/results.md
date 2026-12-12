# Results

All numbers come from the outputs saved in
[`notebooks/distilbert_job_offer_classification.ipynb`](../notebooks/distilbert_job_offer_classification.ipynb)
(Kaggle, NVIDIA Tesla T4, seed 42). Machine readable copies are in [`results/`](../results).

## 1. Data

| Stage | Real | Fake | Invalid | Total |
|---|---|---|---|---|
| Combined, de-duplicated | 30,269 | 1,390 | 2,666 | 34,325 |
| Balanced | 3,000 | 3,000 | 3,000 | 9,000 |
| Train / Val / Test | | | | 6,299 / 1,351 / 1,350 |

![Original class distribution](../assets/figures/class_distribution_original.png)
![Balanced class distribution](../assets/figures/class_distribution_balanced.png)
![Text length distribution](../assets/figures/text_length_distribution.png)

### Scam lexicon density

47 phrases from FTC and BBB guidance, grouped in 7 categories (upfront payment,
urgency pressure, too good to be true pay, unsolicited or wrong channel, early
requests for personal or financial information, vague legitimacy, task scams). Mean phrase hits per posting:

| Real | Fake | Invalid |
|---|---|---|
| 0.0063 | 0.0209 | 0.0083 |

Fake postings contain about three times as many lexicon phrases as Real ones,
but the absolute rate is low: most scams in the data do not use textbook
wording, which suggests a learned model is needed rather than a keyword filter.

![Scam keyword density](../assets/figures/scam_keyword_density.png)

## 2. DistilBERT training

| Epoch | Val accuracy | Val loss |
|---|---|---|
| 1 | 0.9578 | 0.1353 |
| 2 | 0.9756 | 0.0899 |
| 3 | 0.9882 | 0.0539 |
| 4 | 0.9904 | 0.0514 |

![Training history](../assets/figures/training_history_distilbert.png)

## 3. Test set

Accuracy 0.9889, balanced accuracy 0.9889.

| Class | Precision | Recall | F1 | AUC |
|---|---|---|---|---|
| Fake | 0.97 | 1.00 | 0.98 | 0.999 |
| Invalid | 1.00 | 1.00 | 1.00 | 1.000 |
| Real | 1.00 | 0.97 | 0.98 | 0.999 |

The errors are almost entirely Real postings predicted as Fake (recall for Real
0.97). For a job seeker this is the safer direction: a genuine advert gets a
second look rather than a scam getting through.

![Confusion matrix](../assets/figures/confusion_matrix_distilbert.png)
![Per class accuracy](../assets/figures/per_class_accuracy_distilbert.png)
![ROC curves](../assets/figures/roc_curves_distilbert.png)

## 4. Baselines (same split, same epochs)

| Model | Test accuracy | Params | Size | Training time |
|---|---|---|---|---|
| **DistilBERT** | **0.9889** | 67.0 M | 255 MB | 686 s |
| BiLSTM | 0.9844 | 2.82 M | 10.8 MB | 15.4 s |
| BiRNN | 0.9704 | 2.63 M | 10.0 MB | 11.8 s |

The BiLSTM is within half a point of DistilBERT at 4% of the size. On this
balanced and partly synthetic test set the gap is small; the transformer's
advantage is expected to grow on unseen, naturally written scams where context
matters more than vocabulary.

| BiLSTM | BiRNN |
|---|---|
| ![](../assets/figures/confusion_matrix_lstm.png) | ![](../assets/figures/confusion_matrix_rnn.png) |
| ![](../assets/figures/training_history_lstm.png) | ![](../assets/figures/training_history_rnn.png) |
| ![](../assets/figures/roc_curves_lstm.png) | ![](../assets/figures/roc_curves_rnn.png) |

## 5. Cost

| Metric | DistilBERT | BERT-base (reference) |
|---|---|---|
| Size | 255 MB | 440 MB |
| Inference @100 / 500 / 1000 words | 12.25 / 8.94 / 9.25 ms | about 15 / 18 / 22 ms |
| Training per epoch | 171 s | about 300 s |
| Parameters | 67.0 M | 110 M |

Inference time is flat with input length because every input is padded or
truncated to 256 tokens.

![Complexity analysis](../assets/figures/complexity_analysis.png)
![Inference time distribution](../assets/figures/inference_time_distribution.png)

## 6. Explainability (SHAP)

Mean absolute SHAP value per token over a sample of test postings:

| Fake | Invalid | Real |
|---|---|---|
| ![](../assets/figures/shap_top_tokens_fake.png) | ![](../assets/figures/shap_top_tokens_invalid.png) | ![](../assets/figures/shap_top_tokens_real.png) |

Place names (NZ, Berlin, Scotland, UK) are among the strongest signals against
Fake. This most likely reflects where the genuine adverts in the source datasets
were posted, not a rule a human would accept, so it is listed as a limitation.

## 7. Qualitative checks

| Input | Expected | Predicted (probability) |
|---|---|---|
| Software Engineer at a fintech company, requirements and benefits listed | Real | Real (0.985) |
| "URGENT HIRING ... small processing fee and starter kit" | Fake | Fake (0.999) |
| "Rate videos and like products ... message us on Telegram" | Fake | Fake (0.999) |
| `asdfghjkl qwertyuiop ...` | Invalid | Invalid (1.000) |
| "Hiring now!!" | Invalid | Invalid (1.000) |

## 8. Run history

| Version | Test accuracy |
|---|---|
| v1 | 0.9889 |
| v2 | 0.9874 |
| v3 (extended, current) | 0.9889 |
