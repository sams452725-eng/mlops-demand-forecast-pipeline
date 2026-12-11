.PHONY: install lint test up down pipeline serve drift

install:
	pip install -r requirements-dev.txt && pip install -e .

lint:
	ruff check .

test:
	pytest -q

up:
	docker compose -f infra/docker-compose.yml --env-file .env up -d --build

down:
	docker compose -f infra/docker-compose.yml down

pipeline:
	python -m pipelines.prefect_flow

dvc-repro:
	dvc repro

serve:
	uvicorn serving.app:app --host 0.0.0.0 --port 8000 --reload

drift:
	python -m monitoring.drift_job --reference data/processed/train.parquet --current data/raw/current.csv
