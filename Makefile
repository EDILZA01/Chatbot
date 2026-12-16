PYTHON ?= python3
VENV ?= .venv
VENV_BIN := $(VENV)/bin
PIP := $(VENV_BIN)/pip
PY := $(VENV_BIN)/python

.PHONY: install test lint format run eval clean

install:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install --no-deps --no-build-isolation -e .
	$(PY) scripts/descargar_modelos.py

test:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) -m ruff check app src scripts tests
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) -m black -W 1 --check app src scripts tests
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) -m pytest

lint:
	$(PY) -m ruff check app src scripts tests
	$(PY) -m black -W 1 --check app src scripts tests

format:
	$(PY) -m ruff check --fix app src scripts tests
	$(PY) -m black -W 1 app src scripts tests

run:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) -m uvicorn app.main:app --host 127.0.0.1 --port 8000

eval:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) scripts/evaluar.py

clean:
	rm -rf $(VENV) .pytest_cache .hypothesis .ruff_cache
