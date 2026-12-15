# Notebooks

Generated Kaggle submission notebooks and pinned upstream bases.

Each kernel directory contains:
- `<kernel>.ipynb` — generated notebook (rebuild via `pipelines/`; do not hand-edit)
- `kernel-metadata.json` — Kaggle API push configuration (`enable_gpu=true`, `enable_internet=false`)
- `build_manifest.json` — pinned input SHA-256 hashes and dataset inventory (where built by `pipelines/`)

## Key Kernels

| Kernel | Built By | Role |
|---|---|---|
| `casmi26-v75-grandmaster-ensemble` | [`pipelines/build_v75_winner.py`](../pipelines/build_v75_winner.py) | **Final best submission** (`ref 59854005`: `0.483` Public / `0.398` Private LB) |
| `casmi26-v74-silver0532` | upstream base | Pinned upstream multi-stage base (`v66ag` + `e160` + `c2a` + `neon17`) consumed by `build_v75_winner.py` |
| `casmi26-v70-dual-neural-sota` .. `casmi26-v73-tri-modal-pmd-physics` | `pipelines/build_v70..v73*.py` | Dual-neural, polarity-aware physics, and tri-modal `PMD_FPNet` submissions |
| `casmi26-v62-midx-dedup` .. `casmi26-v69-dual-channel-sota` | `pipelines/build_v62..v69*.py` | `InChIKey14` zero-dedup, 1.125M NP Bank integration, calibrated priors, and *de novo* ablations |
| `casmi26-v54-variant-m` .. `casmi26-v61-isomer-ranker` | `pipelines/build_v54..v61*.py` | Variant M frontier, physics overlays, and hard-negative isomer experiments |
| `casmi26-v46-submit` .. `casmi26-v50-gen20` | `pipelines/build_v46..v50*.py` | PubChem slot/threshold gates, consensus tail, and analogue-generation ablations |
| `casmi26-v41-neural025-reproduction` | historical base | Frozen base payload for `v46`–`v50` |
| `casmi26-class3-ranker` | [`pipelines/build_class3_submission.py`](../pipelines/build_class3_submission.py) | Standalone Class-3 scaffold ranker packaging target |
| `archive/` | historical | Pre-reorganization development and public reference notebooks |

Verify the active `v75` notebook deterministically:

```bash
python pipelines/build_v75_winner.py --check
```
