.PHONY: install train experiments figures reports test lint gate serve docker all

install:
	pip install -r requirements-dev.txt

train:
	python -m src.train

experiments:
	python -m src.experiments

figures:
	python -m src.figures

reports: train experiments figures

lint:
	ruff check .

test:
	python -m pytest

gate:
	python -m src.quality_gate

serve:
	uvicorn serving.app:app --reload --port $${PORT:-8000}

docker:
	docker build -t bank-marketing-api:local .

all: lint test gate
