.PHONY: help setup data merge analyse train all dashboard test lint clean distclean

PY ?= python
export PYTHONPATH := src
export PYTHONIOENCODING := utf-8

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

setup:  ## Install the package and dev tools
	$(PY) -m pip install -e ".[dev]"

data:  ## Re-extract raw CSVs from CDC / NOAA / Census (needs internet)
	$(PY) -m dengue.extract

merge:  ## Build data/processed/dengue_master.csv
	$(PY) -m dengue.data_loader

analyse:  ## EDA, PCA and clustering plots
	$(PY) -m dengue.features

train:  ## Cross-validate models, write artefacts
	$(PY) -m dengue.models

robustness:  ## Re-score models with folds grouped by state (leakage check)
	$(PY) -m dengue.robustness

all: merge analyse train robustness  ## Full pipeline from committed raw data

dashboard:  ## Launch the Streamlit dashboard
	streamlit run dashboard/app.py

test:  ## Run the offline test suite
	$(PY) -m pytest -m "not network"

test-network:  ## Run every test, including live API checks
	$(PY) -m pytest

lint:  ## Check formatting and lint rules
	$(PY) -m ruff check src tests dashboard

clean:  ## Remove generated plots, models and processed data
	rm -rf outputs/plots/*.png outputs/models/*.pkl data/processed/*.csv

distclean: clean  ## Also drop the HTTP cache of upstream payloads
	rm -rf data/cache
