PYTHON ?= python3

.PHONY: help test test-v75 check build compile dedupe push status output submit submit-code watch clean

help:
	@echo "CASMI26 workspace targets"
	@echo "  make test         run unit and packaging test suite (excludes slow E2E smoke)"
	@echo "  make test-v75     run fast v75 packaging and adjudication unit tests"
	@echo "  make check        verify the checked-in v75 notebook matches builder output"
	@echo "  make build        rebuild notebooks/casmi26-v75-grandmaster-ensemble + manifest"
	@echo "  make compile      compile all Python sources"
	@echo "  make dedupe       report duplicate large files (add ARGS=--apply to hard-link)"
	@echo "  make push         upload notebooks/casmi26-v75-grandmaster-ensemble to Kaggle"
	@echo "  make status       show the active kernel status"
	@echo "  make output       download the active kernel output"
	@echo "  make watch        wait for completion, download output (ARGS='--submit-code' to submit)"
	@echo "  make submit-code  submit the active notebook version (kernels-only)"
	@echo "  make submit FILE=path/to/submission.csv  (CSV competitions)"

test:
	$(PYTHON) -m pytest tests -k "not RealEndToEndSmoke" -q

test-v75:
	$(PYTHON) -m pytest tests/test_v75_winner.py -k "not TestV75RealEndToEndSmoke" -q

check:
	$(PYTHON) pipelines/build_v75_winner.py --check

build:
	$(PYTHON) pipelines/build_v75_winner.py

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

submit-code:
	$(PYTHON) scripts/kaggle_workflow.py submit-code $(ARGS)

watch:
	$(PYTHON) scripts/kaggle_workflow.py watch --download $(ARGS)

clean:
	rm -rf .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
