# Archive

Pre-reorganization runs, public notebooks and runtime leftovers. Everything here is retained for provenance and
is ignored by git (except this README).

```
archive/
├── kaggle_runs/        old Kaggle kernel folders: notebooks, metadata, outputs, downloads
├── kaggle_assets/      generative and other uploaded Kaggle assets
├── runtime/            old work directories, smoke runs and runtime caches
└── legacy_metadata/    displaced top-level metadata that no longer had a home
```

## What moved here

- Old top-level `kaggle_submission_*`, `kaggle_matched_validation*`, `kaggle_research_*` folders →
  `kaggle_runs/`.
- Root public and community notebooks → [`../notebooks/archive/public/`](../notebooks/archive/public/).
- Old clean-notebook versions (`v38`–`v46`) → [`../notebooks/archive/versions/`](../notebooks/archive/versions/).
- `work/`, `gl_work/`, `ice_work/`, `test_out/`, smoke competitions and numba caches → `runtime/`.
- Old top-level scripts/builders → [`../scripts/archive/`](../scripts/archive/) and
  [`../pipelines/archive/`](../pipelines/archive/).

The complete source/destination map is in [`../docs/migration.json`](../docs/migration.json).

## Disk usage and hard links

`archive/kaggle_runs/` is ~11 GB apparent, but many files are hard links to identical files in `audits/` or
`experiments/`. Deleting one path does not free space until every link is removed. Avoid `cp -r` when copying
runs; use `python ../scripts/dedupe_artifacts.py --apply` afterwards if you do.

## Using archived material

Archived notebooks and builders are preserved as-is apart from path updates made during the reorganization.
They are useful for reconstructing a result or comparing policy changes, but they are not part of the active
submission loop. The active kernel is [`../notebooks/casmi26-v46-submit/`](../notebooks/casmi26-v46-submit/).
