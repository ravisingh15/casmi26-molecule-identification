# Pipelines

Deterministic notebook builders for CASMI 2026 submissions. Every builder reads an upstream base notebook, embeds or patches target cells using [`src/casmi26/notebook_builder.py`](../src/casmi26/notebook_builder.py), compiles all cells, and writes the notebook, `kernel-metadata.json`, and `build_manifest.json` with SHA-256 provenance.

## Active Builder

| Builder | Target | Status |
|---|---|---|
| [`build_v75_winner.py`](build_v75_winner.py) | `notebooks/casmi26-v75-grandmaster-ensemble/` | Best submitted entry (`0.483` Public / `0.398` Private LB) |

```bash
python pipelines/build_v75_winner.py          # rebuild notebook, metadata, and manifest
python pipelines/build_v75_winner.py --check  # verify byte-exact match on disk
```

## Milestone Builders

- `build_v70_dual_neural_sota.py` – `build_v73_tri_modal_pmd_physics.py`: symmetric dual-neural, negative-carrier physics, and tri-modal `PMD_FPNet` pipelines.
- `build_v62_midx_dedup.py` – `build_v69_dual_channel.py`: strict `InChIKey14` zero-duplicate enforcement, 1.125M NP Bank retrieval, calibrated response surface, and *de novo* generation ablations.
- `build_v54_variant_m.py` – `build_v61_isomer_ranker.py`: Variant M reproduction, physical rescoring overlays, and isomer ranker variants.
- `build_v46_submit.py` – `build_v50_generation.py`: PubChem slot/threshold gates, consensus tail, and generation budget ablations on the frozen `v41` base.
- `build_class3_submission.py` / `update_derive_hybrid.py`: Class-3 ranker packaging and hybrid derivation helpers.
- `archive/`: historical `v2`–`v46` builders retained for provenance.

## Conventions

1. Resolve paths from [`casmi26.paths`](../src/casmi26/paths.py) or `Path(__file__)`, never from the working directory.
2. Validate every generated cell with `compile_notebook` before writing.
3. Support `--check` to assert deterministic reproducibility against disk artifacts.
