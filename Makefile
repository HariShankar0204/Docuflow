.PHONY: lint format test audit-dups split check-data baseline dvc-repro

PYTHON ?= .venv/bin/python

lint:
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .

format:
	.venv/bin/ruff check --fix .
	.venv/bin/ruff format .

test:
	.venv/bin/pytest tests/unit -v

audit-dups:
	$(PYTHON) -m docuflow.data.dedup --config configs/data.yaml

split:
	$(PYTHON) -m docuflow.data.split --config configs/data.yaml

check-data:
	$(PYTHON) -m docuflow.data.checks --config configs/data.yaml

baseline:
	$(PYTHON) -m docuflow.models.train_baseline --data-config configs/data.yaml --baseline-config configs/baseline.yaml

dvc-repro:
	.venv/bin/dvc repro
