# Deployment

## 1. Where the weights live

The fine-tuned model is about 268 MB. GitHub refuses files over 100 MB and Git
LFS has a small free quota, so the weights are on the Hugging Face Hub:
<https://huggingface.co/Laskenta/jobguard-distilbert>. `JobGuard.from_pretrained()`
downloads them once and caches them (`%USERPROFILE%\.cache\huggingface` on
Windows, `~/.cache/huggingface` on Linux and macOS).

Choose another model with the `JOBGUARD_MODEL` environment variable or the
`--model` option. It accepts a Hub id or a local folder:

```bat
set JOBGUARD_MODEL=C:\models\jobguard-distilbert
jobguard predict "Hiring now!!"
```

## 2. Publishing your own copy of the weights

1. Download the deploy bundle from the Kaggle notebook output
   (`model.safetensors`, `config.json`, `tokenizer.json`,
   `tokenizer_config.json`, `label_encoder.pkl`) into one folder.
2. Create a write token at <https://huggingface.co/settings/tokens>.
3. Run:

```bat
pip install huggingface_hub scikit-learn
huggingface-cli login
python scripts\push_to_hub.py --folder C:\path\to\deploy_bundle --repo-id YOUR_NAME/jobguard-distilbert
```

The script fixes the label names in `config.json`, writes `labels.json`, adds the
model card and uploads. Add `--dry-run` to check the folder without uploading.

## 3. Docker

```bash
docker build -t jobguard .
docker run -p 8000:8000 jobguard
# or
docker compose up
```

The image installs CPU only PyTorch (about 1 GB smaller than the CUDA build).
The model is downloaded on first request into a volume, so restarts are fast
with docker compose.

To bake the model into the image (no network needed at run time):

```bash
docker build --build-arg PRELOAD_MODEL=1 -t jobguard:offline .
```

## 4. Hugging Face Spaces (free demo)

1. Create a new Space, SDK **Gradio**.
2. Upload `app/gradio_app.py` renamed to `app.py`, and a `requirements.txt` with:

```
jobguard @ git+https://github.com/KingsleyTechie/jobguard
gradio>=4.44
torch
```

The Space downloads the model from the Hub on start.

## 5. CPU performance

Every input is padded to 256 tokens, so CPU latency is roughly constant per
posting and depends mainly on the processor. Batch requests (`/predict/batch` or `jobguard predict --file`) for throughput. Set
`OMP_NUM_THREADS` to the number of physical cores when running several workers.
