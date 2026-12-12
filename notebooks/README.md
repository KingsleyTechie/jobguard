# Notebooks

| Notebook | Test accuracy | What it adds |
|---|---|---|
| [`distilbert_job_offer_classification.ipynb`](distilbert_job_offer_classification.ipynb) | 0.9889 | Current version: scam lexicon, SHAP, BiLSTM and BiRNN baselines, complexity analysis |
| [`history/v2_distilbert_job_offer_classification.ipynb`](history/v2_distilbert_job_offer_classification.ipynb) | 0.9874 | Rerun of the first pipeline |
| [`history/v1_distilbert_job_offer_classification.ipynb`](history/v1_distilbert_job_offer_classification.ipynb) | 0.9889 | First complete pipeline |

All were run on Kaggle with one NVIDIA Tesla T4 and seed 42. Outputs are kept so
every figure and number can be checked without rerunning.

## Running on Kaggle

1. Create a new notebook and upload the `.ipynb` file (File, Import notebook).
2. Add a dataset containing `EMSCAD.csv`, `Difraud.csv` and `invalid_synthetic.csv`
   (see [docs/dataset.md](../docs/dataset.md)).
3. Settings: Accelerator GPU T4, Internet on.
4. Run all. The deploy bundle is written to `/kaggle/working/`.
5. Upload it to the Hugging Face Hub with `scripts/push_to_hub.py`.
