PY := .venv/bin/python

.PHONY: setup data
setup:  ## create the virtualenv and install pinned dependencies
	python3.12 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e . --no-deps

data:  ## download every shot from StatsBomb Open Data (~4 min, ~35 MB on disk)
	$(PY) -m xg.ingest

.PHONY: eda
eda:  ## execute the exploratory notebook in place (writes reports/figures/eda_*.png)
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

.PHONY: features
features:  ## build the model matrix (geometry, context, freeze-frame features)
	$(PY) -m xg.features

.PHONY: train
train:  ## random search + 5-fold grouped CV + final fit (~4 min); writes reports/metrics.json
	$(PY) -m xg.train

.PHONY: explain
explain:  ## SHAP importance, beeswarm, dependence and waterfall plots
	$(PY) -m xg.explain

.PHONY: arsenal
arsenal:  ## Invincibles analysis: player table, shot maps, cumulative xG, season simulation
	$(PY) -m xg.arsenal

.PHONY: test lint all
test:  ## unit tests (no network, no data needed)
	$(PY) -m pytest

lint:  ## ruff lint + format check
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

all: data features train explain arsenal eda  ## full pipeline from scratch

.PHONY: app
app:  ## launch the Streamlit app (xG calculator + Invincibles shot explorer)
	$(PY) -m streamlit run app.py
