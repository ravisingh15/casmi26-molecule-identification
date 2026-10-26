# CASMI 2026 — Molecule Identification from Mass Spectra

Research workspace for the [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
competition. The active artifact is a frozen Kaggle notebook that ranks candidate structures for 400 unknown
molecules from MS/MS spectra, adducts and precursor masses.

The repository keeps two layers separate:

- **Active path** — a small, reproducible submission pipeline (`v41` base → `v46` submission).
- **Research archive** — every earlier kernel, audit, experiment and dataset snapshot, retained on disk for
  provenance but kept out of the active path.

## Current state

| Item | Location | Status |
|---|---|---|
| Active submission kernel | [`notebooks/casmi26-v46-submit/`](notebooks/casmi26-v46-submit/) | built, not yet scored |
| Frozen reproduction base | [`notebooks/casmi26-v41-neural025-reproduction/`](notebooks/casmi26-v41-neural025-reproduction/) | public LB `0.466` |
| Active builder | [`pipelines/build_v46_submit.py`](pipelines/build_v46_submit.py) | byte-identical check passes |
| Next experiment | [`pipelines/experimental/build_v47_pop4.py`](pipelines/experimental/build_v47_pop4.py) | not built |
| Shared library | [`src/casmi26/`](src/casmi26/) | paths, frozen-notebook helpers, scoring |

`v46` changes one rule: aggressive PubChem slots are selected when the `v41` channel margin exceeds `600`
**or** the top PubChem candidate has popularity `>= 4`. On the development panel it adds `+0.0397` on the
PubChem-present stress test, `-0.0008` on truly novel molecules and `-0.0009 / 0.0000` on library-present
tests. It has no measured leaderboard score yet. See the generated
[`build_manifest.json`](notebooks/casmi26-v46-submit/build_manifest.json) for hashes and provenance.

## Layout

```text
.
├── data/           competition data (raw ignored by git) and derived caches
├── notebooks/      active kernels, frozen bases, archived public/version notebooks
├── pipelines/      reproducible notebook builders (active / experimental / archive)
├── src/casmi26/    importable helpers: paths, notebook freeze, probe core, isomer scoring
├── scripts/        operational tools (Kaggle loop, dedupe, audit summaries)
├── tests/          pytest suite for the active scoring code
├── benchmarks/     natural-product panel, replay tables and evaluation scripts
├── experiments/    research branches and one-off studies (code/small summaries tracked)
├── audits/         downloaded kernel outputs and validation evidence (ignored)
├── external/       third-party code, model weights and downloaded assets (ignored)
├── artifacts/      frozen baselines, submissions and generated reports
├── archive/        pre-reorganization Kaggle runs, public notebooks and runtime junk
└── docs/           migration map, dedupe report and other repository metadata
```

See the section READMEs for details: [data](data/README.md), [notebooks](notebooks/README.md),
[pipelines](pipelines/README.md), [scripts](scripts/README.md), [archive](archive/README.md).

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,kaggle]"

make test          # 6 unit tests
make check         # verify the checked-in v46 notebook is byte-identical
make build         # rebuild notebooks/casmi26-v46-submit + manifest
```

The repository resolves its own paths from `src/casmi26/paths.py`, so it can be cloned or moved without editing
scripts. Kaggle notebooks intentionally keep `/kaggle/input` paths because that is where data is mounted at
runtime.

## Data

Competition files live in `data/raw/` and are not committed:

```bash
mkdir -p data/raw
kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data/raw
unzip data/raw/enveda-CASMI26-molecule-id-mass-spectra.zip -d data/raw
```

Expected files: `train.parquet`, `test.parquet`, `sample_submission.csv`.

## Kaggle workflow

[`scripts/kaggle_workflow.py`](scripts/kaggle_workflow.py) consolidates the old one-off push/watch/submit
scripts:

```bash
python scripts/kaggle_workflow.py push
python scripts/kaggle_workflow.py status
python scripts/kaggle_workflow.py watch --download
python scripts/kaggle_workflow.py submit artifacts/kaggle/casmi26-v46-submit/submission.csv
```

Every command accepts `--kernel`; `watch --submit` downloads the output and submits it in one step. The
Kernel is still private and must be made public from the Kaggle UI before the competition will accept its
output, if the competition requires a public notebook.

## Reproducibility notes

- Notebooks under `notebooks/` are generated artifacts. Change the builder or the frozen base, then rebuild;
  do not hand-edit them.
- `v46` wraps `v41` as a base64-encoded frozen payload. The builder patches one frozen cell, re-encodes the
  payload and pins both hashes. `--check` compares the full notebook byte-for-byte.
- The test suite covers the physics-informed isomer ranker and the overlay behaviour against a downloaded
  `v40` run.
- `eng/` contains the legacy scoring engine kept as reference; active submission code lives in `src/casmi26/`.

## Repository hygiene

The workspace was reorganized on 2026-10-26. Details:

- [`docs/migration.json`](docs/migration.json) — every move (source, destination, area).
- [`docs/dedupe-report.json`](docs/dedupe-report.json) — 21 duplicate groups; 52 redundant paths replaced
  with hard links, reclaiming ~43 GB (workspace now ~32 GB).
- [`archive/README.md`](archive/README.md) — what was archived and how to navigate it.
- Git history preserves the pre-reorganization state in commit `3410513`.

Large research outputs are intentionally ignored by `.gitignore`; run `git status` to see the tracked code,
notebooks and metadata. Use `python scripts/dedupe_artifacts.py --apply` after copying large run outputs to
avoid duplicating identical parquet/array files.
