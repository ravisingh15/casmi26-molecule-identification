# Data

```
data/
├── raw/       competition download (ignored by git)
└── derived/   local caches and intermediate arrays (ignored by git)
```

## Raw competition data

`data/raw/` must contain:

| File | Description |
|---|---|
| `train.parquet` | Labelled spectra and structures, including the `enveda-np-examples` natural-product panel. |
| `test.parquet` | 400 hidden-test molecules with measured spectra. |
| `sample_submission.csv` | Required submission schema. |
| `enveda-CASMI26-molecule-id-mass-spectra.zip` | Original Kaggle download (kept for provenance). |

Download:

```bash
mkdir -p data/raw
kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data/raw
unzip data/raw/enveda-CASMI26-molecule-id-mass-spectra.zip -d data/raw
```

The files are excluded by `data/raw/*` in `.gitignore`. Only
[`data/raw/README.md`](raw/README.md) is tracked.

## Derived data

Use `data/derived/` for local caches. It is entirely ignored. Prefer reading the canonical paths from
`src/casmi26/paths.py` rather than hard-coding paths:

```python
from casmi26 import paths

train = paths.TRAIN_PATH
test = paths.TEST_PATH
sample = paths.SAMPLE_SUBMISSION_PATH
```

## Duplicate handling

Identical large files across audit and archive snapshots are hard-linked, not copied. The inventory and savings
are recorded in [`docs/dedupe-report.json`](../docs/dedupe-report.json). Re-run the check with:

```bash
python scripts/dedupe_artifacts.py            # report only
python scripts/dedupe_artifacts.py --apply    # replace duplicates with hard links
```
