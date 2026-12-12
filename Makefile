.PHONY: install dev test lint format serve demo docker data train baselines evaluate

install:
	pip install -e ".[api]"

dev:
	pip install -e ".[dev,demo]"

test:
	pytest

lint:
	ruff check .

format:
	ruff format . && ruff check --fix .

serve:
	jobguard serve --port 8000

demo:
	python app/gradio_app.py

docker:
	docker compose up --build

data:
	python training/prepare_data.py --data-dir data/raw --out data/processed

train:
	python training/train.py --data data/processed --out models/jobguard-distilbert

baselines:
	python training/train_baselines.py --data data/processed --out results/baselines

evaluate:
	python training/evaluate.py --model models/jobguard-distilbert --data data/processed
