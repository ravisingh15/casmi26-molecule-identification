# Experiments

Research branches, ablations and validation studies. The directory is large because it contains embeddings,
candidate tables and model checkpoints; only code and small summaries are tracked by git.

```
experiments/
├── clean/                 controlled experiments derived from the clean notebooks
│   ├── exp1_mist/         MIST treatment builder
│   ├── exp2_ranker/       intra-formula hard-negative ranker
│   ├── exp3_msalign/      MSAlign dual-encoder
│   ├── exp4_coverage/     candidate lifecycle audit
│   └── validation_repair/ frozen v484 repair notebook
├── dreams_*/              DreaMS representation and head experiments
├── matched_validation_*/  identity-disjoint validation harnesses
├── local_*/               local retrieval and NP complementarity studies
├── revised_mist_canary_v1/
├── timstof_mist_v1/
└── ...                    earlier research branches
```

## Active clean experiments

The four clean experiments resolve the repository root from `Path(__file__).parents[3]` and write results back
to `experiments/clean/...`:

```bash
python experiments/clean/exp2_ranker/train_intra_formula_ranker.py
python experiments/clean/exp3_msalign/train_msalign_clean.py
python experiments/clean/exp4_coverage/run_lifecycle_audit.py
python experiments/clean/exp1_mist/build_v39_clean_mist.py   # rebuilds an archived notebook
```

Inputs are read from canonical locations (`data/raw/`, `benchmarks/`, `external/`, `experiments/`). Large
inputs and outputs (`*.parquet`, `*.npy`, `*.pt`) are ignored by git.

## Legacy notes

Many branches were written before the 2026-10-26 reorganization. Their path references were updated to the new
layout where they pointed at moved data or archived runs, but they are not part of the active submission path.
See [`../docs/migration.json`](../docs/migration.json) for the move map.
