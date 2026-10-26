# Pipelines

Notebook builders live here. Each builder reads a frozen source notebook, applies a small deterministic patch,
re-encodes the frozen payload and writes the notebook, kernel metadata and build manifest.

```
pipelines/
├── build_v46_submit.py              active submission builder
├── experimental/
│   └── build_v47_pop4.py            next candidate (popularity threshold 4, not built)
└── archive/                         historical builders (v2 through v46)
```

## Active builder

```bash
python pipelines/build_v46_submit.py          # write
python pipelines/build_v46_submit.py --check  # verify checked-in bytes
```

Inputs:

- source: `notebooks/casmi26-v41-neural025-reproduction/`
- output: `notebooks/casmi26-v46-submit/`

The builder uses [`src/casmi26/notebook_builder.py`](../src/casmi26/notebook_builder.py) for frozen-payload
encoding, hash replacement, JSON writing and syntax checks. Keep new builders on the same helpers.

## Experimental

`build_v47_pop4.py` tests a lower popularity threshold (`top_pop >= 4`) and forces the full visible audit path.
It writes to `notebooks/experimental/` and is deliberately not part of the active submission loop.

## Archive

Historical builders are kept for provenance. They were written against the old top-level `kaggle_submission_*`
and `clean_notebooks/` layout; path strings have been updated to the new `archive/kaggle_runs/` and
`notebooks/archive/versions/` locations. They are not expected to be part of routine development.

Conventions for new builders:

1. Resolve `ROOT` from `Path(__file__)`, never from the current working directory.
2. Use `casmi26.paths` for canonical data/notebook locations.
3. Reuse the frozen-notebook helpers and verify hashes before writing.
4. Emit a manifest with source, change list, kernel and output SHA-256.
