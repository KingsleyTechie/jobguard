# JobGuard REST API, CPU only.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf

WORKDIR /app

# CPU PyTorch wheel keeps the image small (no CUDA libraries).
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[api]"

# Optional: download the model at build time so the container works offline.
ARG PRELOAD_MODEL=0
ARG JOBGUARD_MODEL=Laskenta/jobguard-distilbert
ENV JOBGUARD_MODEL=${JOBGUARD_MODEL}
RUN if [ "$PRELOAD_MODEL" = "1" ]; then python -c "from jobguard import JobGuard; JobGuard.from_pretrained()"; fi

RUN useradd --create-home appuser && mkdir -p /models && chown -R appuser /models
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "jobguard.api:app", "--host", "0.0.0.0", "--port", "8000"]
