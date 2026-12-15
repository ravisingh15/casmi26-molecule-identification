# Scripts

Operational CLI and data-curation tools for the CASMI 2026 workspace.

| Script | Purpose |
|---|---|
| [`kaggle_workflow.py`](kaggle_workflow.py) | Consolidated `push`, `status`, `output`, `submit-code`, `submit`, and `watch` commands for Kaggle kernels (`casmi26-v75-grandmaster-ensemble` default) |
| [`curate_np_candidate_bank.py`](curate_np_candidate_bank.py) | Consolidates 10 open-access NP/biological databases into `1,125,172` mass-sorted structures |
| [`build_class3_scaffold_harness.py`](build_class3_scaffold_harness.py) | Builds zero-prior scaffold-disjoint Class-3 evaluation harness and training triples |
| [`build_np_mmp_library.py`](build_np_mmp_library.py) | Extracts natural-product matched molecular pair (NP-MMP) substituent transforms |
| [`train_class3_ranker.py`](train_class3_ranker.py) | Trains and exports the Class-3 `HistGradientBoosting` ranker artifact |
| [`evaluate_holdout_panel.py`](evaluate_holdout_panel.py) | Runs zero-prior holdout evaluation on the 250-molecule natural-product panel |
| [`run_class3_benchmark.py`](run_class3_benchmark.py) | Runs Class-3 generation reachability benchmarks across parent budgets |
| [`dedupe_artifacts.py`](dedupe_artifacts.py) | Reports duplicate large files and optionally replaces them with hard links |
| [`analyze_merge_audit.py`](analyze_merge_audit.py) | Summarizes and compares full-run merge audit CSVs |
| `archive/` | Historical watch/submit helper scripts retained for provenance |

## Kaggle Workflow

```bash
python scripts/kaggle_workflow.py push
python scripts/kaggle_workflow.py status
python scripts/kaggle_workflow.py watch --download
python scripts/kaggle_workflow.py submit-code
```

`submit-code` targets kernels-only competitions and reads the kernel version recorded by `push` under `artifacts/kaggle/<slug>/kernel_version.txt` (or accepts `--version`).
