PYTHON ?= python3

.PHONY: help test check build compile dedupe push status output submit watch clean

help:
	@echo "CASMI26 workspace targets"
	@echo "  make test      run pytest"
	@echo "  make check     verify the checked-in v46 notebook is byte-identical to builder output"
	@echo "  make build     rebuild the v46 notebook and manifest"
	@echo "  make compile   compile all Python sources"
	@echo "  make dedupe    report duplicate large files (add ARGS=--apply to hard-link)"
	@echo "  make push      upload notebooks/casmi26-v46-submit to Kaggle"
	@echo "  make status    show the active kernel status"
	@echo "  make output    download the active kernel output"
	@echo "  make watch     wait for completion, download output (ARGS='--submit' to submit)"
	@echo "  make submit FILE=path/to/submission.csv"

test:
	$(PYTHON) -m pytest tests -q

check:
	$(PYTHON) pipelines/build_v46_submit.py --check

build:
	$(PYTHON) pipelines/build_v46_submit.py

compile:
	$(PYTHON) -m compileall -q src pipelines scripts tests

dedupe:
	$(PYTHON) scripts/dedupe_artifacts.py $(ARGS)

push:
	$(PYTHON) scripts/kaggle_workflow.py push

status:
	$(PYTHON) scripts/kaggle_workflow.py status

output:
	$(PYTHON) scripts/kaggle_workflow.py output

submit:
	@test -n "$(FILE)" || (echo "usage: make submit FILE=path/to/submission.csv" >&2; exit 2)
	$(PYTHON) scripts/kaggle_workflow.py submit "$(FILE)"

watch:
	$(PYTHON) scripts/kaggle_workflow.py watch --download $(ARGS)

clean:
	rm -rf .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
