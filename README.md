# CASMI 2026 — Molecule Identification from Mass Spectra

Research workspace for the [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
competition. The active artifact is a frozen Kaggle notebook that ranks candidate structures for 400 unknown
molecules from MS/MS spectra, adducts and precursor masses.

The repository keeps two layers separate:

- **Active path** — a small, reproducible submission pipeline (`v41` base → `v50` submission).
- **Research archive** — every earlier kernel, audit, experiment and dataset snapshot, retained on disk for
  provenance but kept out of the active path.

## Current state

| Item | Location | Status |
|---|---|---|
| Active Tri-Modal PMD Physics (v73) | [`notebooks/casmi26-v73-tri-modal-pmd-physics/`](notebooks/casmi26-v73-tri-modal-pmd-physics/) | Tri-Modal Orthogonal Neural Ensembling (0.425 sanpier v1 + 0.425 bgunshui converged + 0.150 miaoyu PMD_FPNet ResNet-MLP) across primary and outsider candidates + Polarity-Aware Physics ([M-H]-, [M+HCOO]-) + LIB_HIT_GATE 0.80 + Locked Rank 1 + Zero-Dedup; **Submitted to LB** (ref 57945456, scoring in progress) |
| Active Polarity-Aware Physics (v72) | [`notebooks/casmi26-v72-polarity-aware-physics/`](notebooks/casmi26-v72-polarity-aware-physics/) | Polarity-Aware Negative Carrier Rescoring ([M-H]-, [M+HCOO]-) + Unblocked GLACIER-NaN Gate + Symmetric Dual-Space Neural Ensemble + Zero-Dedup; **Submitted to LB** (ref 57940937, scoring in progress) |
| Active Symmetric Dual Neural (v71) | [`notebooks/casmi26-v71-symmetric-dual-neural/`](notebooks/casmi26-v71-symmetric-dual-neural/) | Symmetrical dual-space neural ensemble (0.35 public + 0.65 converged scorer across primary AND outsider candidates) + LIB_HIT_GATE 0.80 + Locked Rank 1 + Zero-Dedup; **Submitted to LB** (ref 57939001, scoring in progress) |
| Active Dual Neural Ensemble (v70) | [`notebooks/casmi26-v70-dual-neural-sota/`](notebooks/casmi26-v70-dual-neural-sota/) | v62 SOTA (0.479 base + strict zero-dedup) + Dual-Model Neural Ensemble (sanpier v1 0.35 + bgunshui converged 0.65) on ranks 2–25 + protected Rank 1; **Scored 0.477** (ref 57934466) |
| Decommissioned Dual-Channel De Novo (v69) | [`notebooks/casmi26-v69-dual-channel-sota/`](notebooks/casmi26-v69-dual-channel-sota/) | FP-seeded candidate pool derivation channel; **Scored 0.431** (ref 57915754, regression caused by decoy dilution of in-pool candidates) |
| Decommissioned Hybrid De Novo (v68) | [`notebooks/casmi26-v68-hybrid-denovo/`](notebooks/casmi26-v68-hybrid-denovo/) | 55 SMARTS + 3,252 NP-MMP transforms; **Scored 0.454** (ref 57913191, candidate dilution regression) |
| Decommissioned De Novo Generation (v67) | [`notebooks/casmi26-v67-denovo/`](notebooks/casmi26-v67-denovo/) | 21 symmetric biotransforms ($K=30$, cap 300); **Scored 0.454** (ref 57909758, candidate dilution regression) |
| Active Calibrated SOTA (v66) | [`notebooks/casmi26-v66-calibrated-sota/`](notebooks/casmi26-v66-calibrated-sota/) | v65 (0.479 SOTA locked Rank 1 + 1.125M NP Bank V3) + Calibrated Doc/NP response surface (`POP_W=0.10, SPEC_W=0.08, NP_W=0.06, GATE=0.82`); **Scored 0.479** (ref 57896326) |
| Active SOTA Candidate Bank (v65) | [`notebooks/casmi26-v65-np-sota/`](notebooks/casmi26-v65-np-sota/) | v62 (0.479 SOTA locked Rank 1) + Pillar 1 NP Bank retrieval for ranks 2–25 + zero dedup; **Scored 0.479** (ref 57890773) |
| Active SOTA deduplicated (v62) | [`notebooks/casmi26-v62-midx-dedup/`](notebooks/casmi26-v62-midx-dedup/) | 0.479 base + strict zero-duplicate InChIKey14 assertion; **Scored 0.479** (ref 57875350, Rank 313) |
| Baseline reproduction | [`artifacts/kaggle/casmi26-lb479-midx-copy/`](artifacts/kaggle/casmi26-lb479-midx-copy/) | public LB 0.479 reproduction; **Scored 0.479** (ref 57872993) |
| Natural Product Candidate Bank (Pillar 1 V3) | [`data/curated/natural_products_candidate_bank.parquet`](data/curated/natural_products_candidate_bank.parquet) | 1,125,172 unique NP & biological structures (COCONUT+LOTUS+ChEBI+LMSD+NPAtlas+FooDB+HMDB+PubChem Lit+PubChemLite), sorted by mass; published as `ravisinghiitbhu/casmi26-curated-np-bank` (v3) |
| Active NP Expansion submission (v64 v2) | [`notebooks/casmi26-v64-np-expanded/`](notebooks/casmi26-v64-np-expanded/) | v63 + Pillar 1 V3 (1.125M NP/PubChem bank) exact-mass retrieval + FPNet neural scoring; **Scored 0.472** (ref 57878356) |
| Active Rank-1 promoter (v63) | [`notebooks/casmi26-v63-r1-promoter/`](notebooks/casmi26-v63-r1-promoter/) | v62 + intra-formula Rank-1 promotion gate; **Scored 0.472** (ref 57875366) |
| Active builders | [`pipelines/build_v62_midx_dedup.py`](pipelines/build_v62_midx_dedup.py), [`pipelines/build_v63_r1_promoter.py`](pipelines/build_v63_r1_promoter.py), [`pipelines/build_v64_np_expanded.py`](pipelines/build_v64_np_expanded.py), [`pipelines/build_v65_np_sota.py`](pipelines/build_v65_np_sota.py), [`pipelines/build_v66_calibrated_sota.py`](pipelines/build_v66_calibrated_sota.py) | all byte-identical and syntax checks pass (22/22 unit tests pass) |
| Shared library | [`src/casmi26/`](src/casmi26/) | paths, frozen-notebook helpers, scoring |

`v46` (popularity-gated aggressive PubChem slots) and `v48` (lower PubChem promotion gate) both scored
`0.454`, within run noise of the `0.466` control; threshold promotion is closed.

`v50` is `v41` with a wider analogue-generation budget: both `EngineCfg` constructions use
`gen_n_analog=20`, `gen_max_total=300` (v41: 6, 150). Paired replay on the 250-molecule natural-product
panel with the truth structure and its reference spectra hidden gives MRR@25 `0.3618 → 0.4391`
(**+0.0773**) and top-25 truths `104 → 135` (+31), with 36 gains and 7 losses. Class-2 displacement
(truth in the pool) is negligible. See
[`experiments/generation_ranker_replay/`](experiments/generation_ranker_replay/) for the full evidence and
[`build_manifest.json`](notebooks/casmi26-v50-gen20/build_manifest.json) for hashes and provenance.

`v49` keeps `v41`'s one-knob rank-1 choice and reorders only ranks 2–25 with the public leader-safe
consensus (`w_mid = 0.50`, offset 3.0). Rank 1 and the candidate set are asserted invariant for every
molecule. It is the control for any future v50 + consensus combination.

`v51` = `v50` + the `v49` consensus cell, reused byte for byte. It is built and smoke-pushed but **not
submitted**; the submit gate is `v49 >= 0.466` and `v50 >= 0.466`, since the two changes are independent
and both must be non-negative before they are stacked.

`v52` = `v41` with `gen_n_analog=30`, `gen_max_total=300`. The cap stays at v50's 300 because the K=30 /
cap-450 replay gives the **same truth rank on all 250 panel molecules**; the wider cap adds nothing. The
paired class-3 result is MRR@25 `0.4391 → 0.4628` (**+0.0237**), top-25 truths `135 → 143`, rank-1 truths
`99 → 104` (11 gains / 2 losses). Class-2 displacement is `-0.0002` (249/250 top-25; only
`FBWWXAGANVJTLU` 19→31). v52 is built and smoke-pushed, not submitted; submit after v50 confirms the
generation gain on the hidden score.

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
make check         # verify the checked-in v50 notebook is byte-identical
make build         # rebuild notebooks/casmi26-v50-gen20 + manifest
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
python scripts/kaggle_workflow.py submit-code --kernel ravisinghiitbhu/casmi26-v50-gen20
```

This is a kernels-only competition, so `submit-code` submits the notebook version (not a local CSV).
`push` records the returned kernel version under `artifacts/kaggle/<slug>/`; `submit-code` reads it. Every
command accepts `--kernel`; `watch --submit-code` downloads the output and submits the version in one step.
The kernel may remain private.

## Reproducibility notes

- Notebooks under `notebooks/` are generated artifacts. Change the builder or the frozen base, then rebuild;
  do not hand-edit them.
- `v50` wraps `v41` as a base64-encoded frozen payload and patches only the two `EngineCfg` constructions in
  frozen cell 36 (plus one docstring in cell 37); `--check` compares the full notebook byte-for-byte.
  `v49` leaves the frozen payload untouched and appends one outer consensus cell. `v46`/`v48` patch frozen
  cell 43.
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
