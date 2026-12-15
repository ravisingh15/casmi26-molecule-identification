# CASMI 2026 — Molecule Identification from Mass Spectra

![CASMI 2026 Solution Card](docs/assets/casmi26-solution-card.jpg)

Production research codebase and reproducible submission pipeline for the [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) Kaggle competition (ranking up to 25 candidate molecular structures for 400 unknown natural products from MS/MS spectra, adducts, collision energies, and precursor masses under **MRR@25**).

For full architectural details, zero-leakage validation methodology, and experimental ablations, see [SOLUTION_WRITEUP.md](SOLUTION_WRITEUP.md).

## Final Submitted Solution (`v75`)

- **Kernel:** `ravisinghiitbhu/casmi26-v75-grandmaster-ensemble` (Submission Ref `59854005`)
- **Official Scores:** **Public LB `0.483`** | **Private LB `0.398`** (`+0.045` Private LB over earlier stacks)
- **Implementation:** [`src/casmi26/v75_ensemble.py`](src/casmi26/v75_ensemble.py), packaged deterministically by [`pipelines/build_v75_winner.py`](pipelines/build_v75_winner.py)

### System Highlights
1. **Curated 1.125M Natural Product Bank ([`scripts/curate_np_candidate_bank.py`](scripts/curate_np_candidate_bank.py)):** Consolidates 10 open-access natural product and biological metabolite databases (COCONUT 2.0, PubChemLite, PubChem Literature Top-250k, LOTUS, HMDB 5.0, ChEBI, FooDB, NPAtlas, LIPID MAPS LMSD, and the CASMI26 Knowledge Table) into `1,125,172` unique InChIKey-14 entries sorted by monoisotopic mass.
2. **Stage-1 Full-Pool Recall Rescue (`BiEnc-5`, Top-45):** Scores the `±10 ppm` neutral-mass union of `v2_pool`, the NP Bank, and overflow candidates with five orthogonal bi-encoders (`cos_em_fpformer`, `cos_specconv`, `fpnet_full1`, `fe_D_dreams`, `dreamsfp_d3`), expanding non-library slates (`lib_max < 0.85`) up to 45 tautomer-canonical unique structures.
3. **Stage-2 Multi-Paradigm Scoring (33 Models across 7 Families + `F_WRRF`):** Combines contrastive FP & foundation encoders (`F_BiEnc4`), exact-mass/2D-graph/atom-peak transformers (`F_Cos8`), atom-gated forward cleavage GPS (`F_V10Ens`), cleavage cross-physics & multi-spectrum isomer attention (`F_JNCross`), generative fragmentation DAGs & Neural RRKM (`F_CombDAG`), graph-spectrum & set-isomer rankers (`F_Qingyu`), and 64-feature analytical submass/neutral-loss physics (`F_Phys`), alongside reliability-weighted RRF (`F_WRRF`) and upstream `ICEBERG`/`GLACIER` simulation scores.
4. **Fail-Closed Adjudication:** Preserves `lib_max >= 0.85` untouched, locks Rank 1 on `0.80 <= lib_max < 0.85`, requires `>= 3/7` core-family consensus to replace Rank 1 on `lib_max < 0.80`, deduplicates final predictions via stereochemistry-stripped `TautomerEnumerator` `InChIKey[:14]`, and verifies atomic CSV roundtrips with automatic `submission_pre_v75.csv` rollback.

## Submitted Progression Summary

| Version | Submission Ref | Key Change | Public LB | Private LB |
|---|---:|---|---:|---:|
| `v41` | `57621546` | Corrected PubChem baseline + `CUSTOM` neural rerank | `0.466` | `0.355` |
| `v54` | `57746656` | Variant M (Spectral Parallax limited to V2 Rank-1 moves) | `0.477` | `0.348` |
| `v62` | `57875350` | Strict `InChIKey14` zero-duplicate skeletal deduplication | `0.479` | `0.352` |
| `v66` | `57896326` | 1.125M Curated NP Bank + calibrated `DocPrior`/`LIB_HIT_GATE` | `0.479` | `0.352` |
| `v70`–`v72` | `57934466`–`57940937` | Symmetric dual-space neural ensemble + negative-carrier physics | `0.477` | `0.352` |
| `v73` | `57945456` | Tri-Modal `PMD_FPNet` + Dual Neural + polarity physics | `0.469` | `0.353` |
| **`v75`** | **`59854005`** | **Stage-1 `BiEnc-5` Pool+NP Rescue + 7-Family (`33`-Model) Ensemble** | **`0.483`** | **`0.398`** |

## Repository Layout

```text
.
├── src/casmi26/       Core Python package (v75 ensemble engine, Class-3 ranker, harness, paths, builder)
├── pipelines/         Deterministic Kaggle notebook builders (--check verified)
├── notebooks/         Generated Kaggle notebooks, kernel-metadata.json, and SHA-256 manifests
├── scripts/           Operational tools (NP bank curation, Kaggle CLI workflow, holdout evaluation)
├── research/bench/    Zero-leakage Track A/B validation builders and OOF Plackett-Luce optimizers
├── benchmarks/        250-NP development panel replay scripts and fold definitions
├── tests/             Pytest suite (packaging determinism, math/adjudication invariants, holdout integrity)
├── eng/               Reference scoring engine retained for baseline provenance
├── docs/              Repository migration and deduplication metadata
├── archive/           Historical scripts and logs (artifacts/weights excluded via .gitignore)
├── SOLUTION_WRITEUP.md
├── Makefile
└── pyproject.toml
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,kaggle]"

# Verify syntax, deterministic v75 notebook build, and self-contained v75 unit tests
make compile
make check
make test-v75
```

Full end-to-end tests (`make test`) and benchmark scripts under `research/bench/` expect local competition files (`data/raw/`), the curated NP bank parquet (`data/curated/`), and downloaded model assets (`external/`, `research/public_assets/`), which are excluded from git via `.gitignore`.

## Rebuilding & Kaggle Workflow

Notebooks under `notebooks/` are generated artifacts—modify [`src/casmi26/v75_ensemble.py`](src/casmi26/v75_ensemble.py) or [`pipelines/build_v75_winner.py`](pipelines/build_v75_winner.py) and rebuild rather than hand-editing `.ipynb` JSON:

```bash
make build                               # rebuild notebooks/casmi26-v75-grandmaster-ensemble + manifest
make check                               # verify byte-exact determinism
python scripts/kaggle_workflow.py push   # push kernel and record version
python scripts/kaggle_workflow.py status # check remote execution status
python scripts/kaggle_workflow.py watch --submit-code
```

Competition data download:

```bash
mkdir -p data/raw
kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data/raw
unzip data/raw/enveda-CASMI26-molecule-id-mass-spectra.zip -d data/raw
```
