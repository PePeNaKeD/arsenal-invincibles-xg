PY := .venv/bin/python

.PHONY: setup data
setup:  ## create the virtualenv and install pinned dependencies
	python3.12 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e . --no-deps

data:  ## download every shot from StatsBomb Open Data (~4 min, ~35 MB on disk)
	$(PY) -m xg.ingest
