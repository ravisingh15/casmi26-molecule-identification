# CASMI 2026 Solution Write-Up: Stage-1 BiEnc-5 Pool Rescue & 7-Family (33-Model) Meta-Ensemble (`v75`)

**Competition:** [Enveda CASMI 2026 — Molecule Identification from Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)  
**Highest-Scoring Submitted Entry:** `ravisinghiitbhu/casmi26-v75-grandmaster-ensemble` (`v75`, Submission Ref `59854005`, `2026-12-14`)  
**Official Scores (`v75`):** **Public LB `0.483`** | **Private LB `0.398`** *(our best Public and Private LB across all submissions; **`+0.045` Private LB** over `v73`'s `0.353` and `v66`'s `0.352`)*  
**Metric:** MRR@25 over 400 hidden unknown molecules (`<= 25` unique SMILES per molecule, evaluated by 2D structural connectivity)  
**Runtime Constraint:** Kernels-only offline Kaggle T4 GPU, Internet OFF, notebook source `< 1 MB`

---

## 1. TL;DR

Our highest-scoring submitted system (`v75`) wraps a multi-stage upstream base (`v66ag` + `e160` 6P H1N1 + `c2a` Rank-1 swap + `neon17_12arch_fdb`) and appends **Cell 41b** (`src/casmi26/v75_ensemble.py`) to tackle the two dominant failure modes in MS/MS molecular identification: **candidate slate truncation** and **single-paradigm overfitting to seen training scaffolds**.

Core components of `v75`:

1. **Zero-Leakage Dual-Track Validation:** Rather than optimizing against training-set accuracy (where fingerprint models achieve `89%` Top-1 on seen compounds vs. `42%` on unseen natural products), we constructed **Track B (`N = 408` strictly non-train queries)** and **Track A (`N = 496` fold-safe `TimNP-CV-500` queries)** and calibrated our 8-family ensemble weights via 5-fold out-of-fold (OOF) Plackett–Luce optimization.
2. **1.125M Curated Natural Product Bank + Stage-1 Recall Rescue (`BiEnc-5`, Top-45):** We consolidated 10 open-access biological and natural-product databases into `1,125,172` unique InChIKey-14 structures (`ravisinghiitbhu/casmi26-curated-np-bank`). For non-library molecules (`lib_max < 0.85`), `v75` scores the full `±10 ppm` neutral-mass union (`v2_pool` + NP Bank + `e004` overflow) with 5 fast orthogonal bi-encoders (`BiEnc-5`), expanding each candidate slate from Top-25 up to **Top-45 tautomer-canonical unique structures**.
3. **33-Model Multi-Paradigm Stage-2 Scoring + `F_WRRF` + `ICEBERG`/`GLACIER`:** On the expanded Top-45 slates, `v75` evaluates **33 models** spanning **7 orthogonal paradigms**—contrastive FP & foundation encoders (`F_BiEnc4`), exact-mass transformers / 2D graphormers / atom-peak cross-attention (`F_Cos8`), atom-gated forward cleavage GPS (`F_V10Ens`), cleavage cross-physics & multi-spectrum isomer attention (`F_JNCross`), generative fragmentation DAGs & Neural RRKM (`F_CombDAG`), graph-spectrum & set-isomer transformers (`F_Qingyu`), and 64-feature analytical physics (`F_Phys`)—plus family-balanced reliability-weighted reciprocal rank fusion (`F_WRRF`, $k=4.0$) and upstream `ICEBERG` + `GLACIER` (`0.08` weight).
4. **Polarity-Calibrated Base Prior & Consensus Rank-1 Adjudication:** `v75` protects strong spectral library hits (`lib_max >= 0.85` untouched; `0.80 <= lib_max < 0.85` Rank-1 locked), applies polarity-calibrated base rank priors (`wb = 0.12` negative/dual vs. `0.22` positive), requires **`>= 3 / 7`** core family agreement before swapping Rank 1 when `lib_max < 0.80`, and executes fail-closed under an `8.4`-hour guard with `submission_pre_v75.csv` rollback.
5. **Leaderboard & CV Validation:** `v75` jumped **`+0.045` Private LB** (`0.353 → 0.398`) and improved Public LB (`0.479 → 0.483`) over our earlier submitted pipelines, while improving strictly unseen Track B CV over `Neon17` (`0.6031 → 0.6081` pure 7-family + WRRF meta; `0.6055` stacked; `0.6155` OOF `Fam8` calibration with $P(>0) = 0.9155$).

---

## 2. Problem Analysis & Core Insights

Inspecting the competition dataset (`data/raw/train.parquet`: `2,539,608` MS/MS spectra across `275,810` unique `inchikey14`s; visible `test.parquet`: `1,213` Bruker `timsTOF` spectra across `400` molecules) surfaced four critical phenomena across our submitted iterations:

1. **Memorization vs. Out-of-Distribution Generalization:** In `train.parquet`, `enveda-180` accounts for `1,153,785` spectra, while `enveda-np-examples` contains only `1,184` spectra (`250` natural products). On our 250-NP development panel (`benchmarks/README.md`), `FPNet` dropped from **`89%` Top-1 (`0.934` MRR@25)** on training structures to **`42%` Top-1 (`0.581` MRR@25)** when unseen—even though the answer appeared inside Top-25 **`95%`** of the time. Closing the gap required orthogonal physical/generative scorers rather than more training-set recall.
2. **Negative-Mode Scarcity & Paradigm Asymmetry:** In the visible test file, `226 / 1,213` spectra (`18.6%`) are negative mode (`25.2%` of `train.parquet`). Forward fragmentation DAGs, `V10` ion-channel models, and `PhysBreak` dominate on negative/dual queries (e.g., `rayk_v12c` hits `0.8000` MRR@25 on `Track B HAS_NEG`), whereas contrastive FP encoders like `dreamsfp_d3` drop (`0.6250` `HAS_NEG` relative to forward models). `v75` reflects this by relaxing the base rank prior in negative mode (`wb = 0.12` vs. `0.22`) so multi-family Stage-2 consensus can override weaker positive-biased Stage-1 rankings.
3. **Tautomer Duplicate Slot Waste:** Evaluation collapses 2D connectivity (`inchikey14`). Prototropic tautomers with distinct SMILES wasted Top-25 slots until we enforced strict `InChIKey14` deduplication (`v62`) and stereochemistry-stripped `TautomerEnumerator` canonicalization (`v75`).
4. **Decoy Dilution in *De Novo* Generation (`v67`–`v69`):** Expanding slates via unconstrained SMARTS biotransforms or NP-MMP edits flooded Top-25 slates with near-isobaric decoys, dropping Public LB from `0.479` (`v66`) to `0.454` (`v67`/`v68`) and `0.431` (`v69`). Replacing *de novo* generation with exact-mass lookup over verified natural product databases + multi-encoder Stage-1 filtering solved recall cleanly.

---

## 3. Submitted Competition Progression (`v22` → `v75`)

Every row below corresponds to a completed official submission on the Kaggle leaderboard (`kaggle competitions submissions`):

| Version | Submission Ref | Key Approach | Public LB | Private LB |
|---|---:|---|---:|---:|
| **`v22`–`v27`** | `57512756`–`57557368` | Early baselines, 5-fold FPNet, LOTUS knowledge prior, E2R2 | `0.463`–`0.464` | `0.354`–`0.357` |
| **`v41`** | `57621546` | Corrected PubChem baseline + `CUSTOM` neural rerank (`w_top=0.25, w_mid=0.75`) | `0.466` | `0.355` |
| **`v46` / `v48`** | `57655893` / `57661260` | Popularity-gated PubChem slots & relaxed promotion thresholds (`S > 4, pop >= 8`) | `0.454` | `0.353` |
| **`v49`** | `57668373` | Leader-safe consensus tail (`w_mid=0.50`, offset `3.0`, Rank-1 invariant) | `0.468` | `0.353` |
| **`v50`** | `57669728` | Wider 20-parent / 300-cap analogue generation | `0.453` | `0.348` |
| **`v54`** | `57746656` | **Variant M:** Spectral Parallax check restricted to `V2` Rank-1 moves; `CUSTOM` 2–25 | `0.477` | `0.348` |
| **`v62`** | `57875350` | **Strict `InChIKey14` Zero-Dedup** on `0.479` base + outsider backfill | `0.479` | `0.352` |
| **`v64`–`v66`** | `57878356`–`57896326` | **1.125M Curated NP Bank (Pillar 1 V3)** + calibrated `POP/SPEC/NP` response (`v66`) | `0.472`–`0.479` | `0.348`–`0.352` |
| **`v67`–`v69`** | `57909758`–`57915754` | *De novo* SMARTS / NP-MMP / FP-seeded pool expansion *(hurt precision)* | `0.431`–`0.454` | `0.341`–`0.349` |
| **`v70`–`v72`** | `57934466`–`57940937` | Symmetric dual-space neural ensemble (`sanpier_v1` + `bgunshui`) + `[M-H]-`/`[M+HCOO]-` physics | `0.477` | `0.352` |
| **`v73`** | `57945456` | Tri-Modal `PMD_FPNet` (`0.15`) + Dual Neural (`0.425`/`0.425`) + polarity physics | `0.469` | `0.353` |
| **`v75` (Best)** | **`59854005`** | **Stage-1 `BiEnc-5` Pool+NP Rescue (Top-45) + 7-Family (`33`-Model) Meta-Ensemble + Consensus Adjudication** | **`0.483`** | **`0.398`** |

---

## 4. Architecture of `v75` (`casmi26-v75-grandmaster-ensemble`)

```text
  MS/MS Spectra (test.parquet)
         │
         ▼
  ┌──────────────────────────────────────────────────────────────────────────────────────────┐
  │ Upstream Cells 0..41: Multi-Stage Base Stack                                             │
  │  - v66ag retrieval, Variant M, DocPrior, K14 Dedup, v8 timsTOF -1.5 ppm mass prior,      │
  │    Omni-Adduct N-1c, Dual-Mode Mass Sync, ExtLib, P5 Tail, FR 3-25, APRIOR, UNIQ, NPX    │
  │  - e160 (6P H1N1 KEEP1: V10, V9, V7-CrossPhys, V11, ICEBERG, GLACIER) + c2a R1 Swap      │
  │  - Cell 41: neon17_12arch_fdb (Ranks 2-25 KEEP1) -> submission_pre_v75.csv               │
  └──────────────────────────────────────────────────────────────────────────────────────────┘
         │  passes submission.csv, _C2_E160_STATE (ICE/GL), e004_candidate_inputs.json
         ▼
  ┌──────────────────────────────────────────────────────────────────────────────────────────┐
  │ Cell 41b: v75 Grandmaster Engine (src/casmi26/v75_ensemble.py)                           │
  │                                                                                          │
  │  [1] Active Query Filter: skip strong library matches (lib_max >= 0.85 untouched)        │
  │                                                                                          │
  │  [2] Stage-1 Full-Pool (+NP Bank + e004 Overflow) Recall Rescue (max_slate = 45)         │
  │      ±10 ppm union over v2_pool (710,701) + NP Bank (1,125,172) + e004 overflow          │
  │      Deduplicate via tautomer-canonical InChIKey-14 -> score with BiEnc-5 -> Top-45      │
  │                                                                                          │
  │  [3] Stage-2 Multi-Paradigm Scoring across 7 Orthogonal Families (33 Models)             │
  │      F_Cos8 (8) | F_BiEnc4 (4) | F_V10Ens (4) | F_JNCross (5) | F_CombDAG (5)            │
  │      | F_Qingyu (4) | F_Phys (3)                                                         │
  │                                                                                          │
  │  [4] Family Meta-Fusion & F_WRRF                                                         │
  │      Per-family zvec weighted mean -> F_WRRF (k_rrf=4.0) -> 8-family weighted meta      │
  │      -> 0.92 * meta_z + 0.08 * z(ICE+GL) + polarity base rank prior (0.12 NEG / 0.22 POS)│
  │                                                                                          │
  │  [5] Adjudication & Fail-Closed Guard                                                    │
  │      Lock Rank 1 if lib_max >= 0.80; else swap R1 only if >= 3/7 core families agree     │
  │      Deduplicate Top-25 via tautomer-canonical ik14 + atomic write & rollback backup     │
  └──────────────────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
  Final Verified submission.csv (400 molecules, 1..25 unique SMILES)
```

### 4.1 Upstream Base Stack & Packaging (`Cells 0–41`)

Built reproducibly via `pipelines/build_v75_winner.py` across **32 offline Kaggle datasets** (`enable_gpu=true`, `enable_internet=false`, `44` total cells `< 1 MB` via lossless `lzma` compaction of Cell 41 and Cell 41b):

- **Upstream Stages 1–8 (`v66ag`):** Combines `v2_pool` + PubChem + analogue retrieval, `sanpier_v1` + `v80` dual-neural scoring, `Variant M` spectral parallax checks, `DocPrior`, `InChIKey14` dedup, `v8` `timsTOF` mass-accuracy prior (`-1.5 ppm`), `Omni-Adduct N-1c`, Dual-Mode Mass Sync (`<= 3.0 ppm`), `ExtLib` overlay, `P5` Tail Engine-1 recall, `FR 3–25` fragment re-ranker, `APRIOR`, `UNIQ 1.1`, and `NPX`.
- **Late Neural & Physical Layers (`e160` + `c2a` + `neon17`):** `e160_0524_strat_k1_6p_h1n1` fuses `V10`, `V9`, `V7-CrossPhys`, `V11`, `ICEBERG`, and `GLACIER` (exporting `_C2_E160_STATE` with `ICEBERG` & `GLACIER` candidate scores); `c2a` executes 4/4-agreement Rank-1 swaps on ICE-blind lists; and `neon17` performs Ranks 2–25 `KEEP1` fusion before handing off to Cell 41b.

### 4.2 Stage 1: Curated 1.125M NP Bank & `BiEnc-5` Pool Rescue (`Top-45`)

Upstream pipelines cap slates at 25 candidates too early—before slow physical/cross-attention models ever inspect candidates outside the initial shortlist. `v75` fixes this in `build_rescue_slates`:

1. **Curated Natural Product Candidate Bank (`ravisinghiitbhu/casmi26-curated-np-bank` v3):** Built by `scripts/curate_np_candidate_bank.py` from 10 open-access sources into **`1,125,172`** unique `inchikey14` structures (`393,823` literature-confirmed), sorted by `monoisotopic_mass` for $O(\log N)$ binary search:
   - COCONUT 2.0 (`435,074`), PubChemLite (`347,250`), PubChem Literature Top-250k (`250,000`), LOTUS (`149,983`), HMDB 5.0 (`116,286`), ChEBI (`77,997`), FooDB (`53,449`), NPAtlas (`33,497`), LIPID MAPS LMSD (`20,436`), and the CASMI26 Knowledge Table.
2. **Full `±10 ppm` Union + Tautomer Canonicalization:** For every active molecule (`lib_max < 0.85`), `v75` retains the upstream Top-25 (`base_len`) and gathers `e004` overflow (`fusion_overflow`, `engine2`, `base_tail`, `pubchem`) plus all `±10 ppm` neutral-mass candidates from `v2_pool` (`710,701` rows) and NP Bank (`1,125,172` rows), deduplicating by stereochemistry-stripped RDKit `TautomerEnumerator` `InChIKey[:14]`.
3. **BiEnc-5 Scoring & Slate Expansion:** All candidates in the `±10 ppm` window are scored using 5 fast bi-encoders (`cos_em_fpformer: 0.25`, `cos_specconv: 0.20`, `fpnet_full1: 0.20`, `fe_D_dreams: 0.20`, `dreamsfp_d3: 0.15`), and top additions expand each active molecule's slate up to **`max_slate = 45`**. Cached `BiEnc-5` scores are sliced directly into Stage 2 with zero recomputation.

### 4.3 Stage 2: The 7 Orthogonal Model Families (`33` Models + `ICEBERG`/`GLACIER`)

`score_stage2_models` scores all **33** models across **7 distinct model families** on the Top-45 slates (verified in `casmi26-v75-grandmaster-ensemble.log`, scoring all 33 models in `82.63s` on 4 smoke molecules on Kaggle T4 GPU):

| Family | Models & Intra-Family Weights | Architecture & Inductive Bias |
|---|---|---|
| **`F_Cos8`** (8 models) | `cos_fragdiff_emformer` (0.21), `cos_em_fpformer` (0.19), `cos_specconv` (0.15), `cos_atompeak_bridge` (0.11), `cos_cross_attn` (0.10), `cos_fragdiff_bridge` (0.10), `cos_isoset_crossattn` (0.07), `cos_molgraph_2d` (0.07) | Exact-mass SwiGLU Transformers, 1D dilated MS2+NL ResNets, pure 2D Graphormers (zero-FP), Atom↔Peak / FragDiff bidirectional cross-attention, and same-formula listwise set cross-attention |
| **`F_BiEnc4`** (4 models) | `dreamsfp_d3` (0.33), `fpnet_full1` (0.30), `fe_D_dreams` (0.22), `c0nn1e_np4` (0.15) | Self-supervised DreaMS foundation spectrum transformers & contrastive fingerprint encoders |
| **`F_V10Ens`** (4 models) | `harrystalin_s9` (0.38), `superallen_v10l` (0.25), `harrystalin_s10` (0.22), `jn_v10` (0.15) | Atom-gated 14-channel MAGMa forward rearrangement GPS networks conditioned on adduct, polarity, stepped CE, and `timsTOF` instrument flags |
| **`F_JNCross`** (5 models) | `jn_v7cp` (0.48), `jn_v11` (0.18), `jn_v7g_xinst` (0.16), `jn_v9` (0.12), `jn_v7x_xinst` (0.06) | Peak-atom cleavage cross-physics (`V7-CrossPhys`), multi-spectrum isomer cross-attention (`V11`), cross-instrument graph/FP encoders (`V7-XInst`), and coalesced forward fragmentation (`V9`) |
| **`F_CombDAG`** (5 models) | `rayk_v12c` (0.25), `rayk_rrkm` (0.25), `rayk_v12a` (0.20), `rayk_v12b` (0.20), `zjzdgrzh_v14` (0.10) | 100% generative combinatorial fragmentation DAGs (`GenFwdDAG-V12` with 40 physical ion channels, `V14` edge-attention DAG) & differentiable `NeuralRRKM` kinetic cascade |
| **`F_Qingyu`** (4 models) | `qingyu_sgx_w174` (0.45), `qingyu_isorankx_1` (0.25), `qingyu_sgx_w193c` (0.20), `qingyu_isorankx_2` (0.10) | `SpecGraphX` (25 adducts, 6-basis CE B-spline, GINEConv + sparse forward MS2/NL) and `IsoRankX` (pairwise-$\Delta m/z$ ladder attention + analytical cleavage matcher + set transformer) |
| **`F_Phys`** (3 models) | `physbreak_st` (0.55), `physbreak_col0` (0.35), `physbreak_lgb` (0.10) | Zero-lookup 64-feature submass-conservation, CE-breakdown trajectory, and 30-channel NP neutral-loss physics (`PhysBreak` Set-Transformer + LightGBM) |
| **`F_WRRF`** (derived) | `F_V10Ens` (0.20), `F_Cos8` (0.18), `F_BiEnc4` (0.18), `F_CombDAG` (0.16), `F_JNCross` (0.12), `F_Phys` (0.10), `F_Qingyu` (0.06) | Family-balanced reliability-weighted reciprocal rank fusion ($k_{\text{rrf}} = 4.0$) |
| **Upstream Sim** | `ICEBERG` + `GLACIER` (`0.08` blend weight) | Preserved fragmentation simulation scores from `_C2_E160_STATE` |

### 4.4 Meta-Fusion, Polarity Prior & Consensus Rank-1 Adjudication

In `compute_family_meta_scores`:

1. Each active family $f$ aggregates its member Z-scores (`zvec`) using `FAMILY_MEMBER_WEIGHTS[f]` and re-normalizes to `fam_vecs[f]`.
2. `F_WRRF` computes a family-balanced reciprocal rank consensus across all completed families (`k_rrf = 4.0`).
3. The 8 family vectors are combined with OOF-calibrated global meta-weights (`META_FAMILY_WEIGHTS`: `F_BiEnc4: 0.26`, `F_JNCross: 0.18`, `F_Cos8: 0.14`, `F_V10Ens: 0.14`, `F_CombDAG: 0.10`, `F_Phys: 0.09`, `F_WRRF: 0.06`, `F_Qingyu: 0.03`).
4. When upstream `ICEBERG` or `GLACIER` scores are present for the molecule, `meta_z = zvec(0.92 * meta_z + 0.08 * zvec(mean(ICE, GL)))`.
5. A smooth polarity-dependent upstream base rank prior (`-log1p(min(r, n_base_len))`) is added with weight `wb = 0.12` for negative/dual queries and `wb = 0.22` for positive-only queries.

In `adjudicate_order`:
- **`lib_max >= 0.85`:** Upstream list is kept untouched (only deduplicated by `canon_ik14`).
- **`0.80 <= lib_max < 0.85`:** Base Rank 1 is strictly locked; Ranks 2–25 are reordered by `meta_scores`.
- **`lib_max < 0.80`:** A challenger replaces base Rank 1 only if **`>= 3 / 7`** core families strictly score it higher than base Rank 1 (`consensus_k_req = 3`).
- **Fail-Closed Execution:** `submission_pre_v75.csv` is backed up prior to execution; every output row is validated via atomic `os.replace` + CSV roundtrip check, and restored automatically on error in hidden reruns.

---

## 5. Validation & Experimental Results

### 5.1 Zero-Leakage Benchmarks (`research/bench/`)

1. **Track B (`N = 408` strictly non-train queries):**
   - **`Track B1` (`81` queries):** `eval492` natural/multi-MS queries strictly absent from `train.parquet`.
   - **`Track B2` (`327` queries):** Strictly non-train Natural Products from `extlib_v3` (excluding `MSnLib`), stratified across dual-polarity (`80`), negative-only (`35`), QTOF-positive (`45`), and other-positive spectra, with up to 25 same-formula / `±15 ppm` decoys sampled from the NP Bank and Class-3 pool.
2. **Track A (`N = 496` `TimNP-CV-500` real Bruker `timsTOF` queries):** `202` `enveda-np-examples` (`ENP206`) + `294` `timnp_other` evaluated strictly out-of-fold using `_cv` checkpoints.

### 5.2 Individual Model & Family Benchmarks on Unseen Track B (`N = 408`)

| Model / Family | ALL MRR@25 | Top-1 | R@5 | B1 (`81`) | B2 (`327`) | POS | NEG+Dual |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`F_WRRF` (7-Family Consensus)** | **0.5955** | **0.468** | **0.745** | **0.4952** | **0.6203** | **0.5083** | **0.8638** |
| `F_JNCross` (family) | 0.5750 | 0.439 | 0.735 | 0.4637 | 0.6026 | 0.5046 | 0.7919 |
| `F_Cos8` (family) | 0.5687 | 0.439 | 0.718 | 0.4250 | 0.6043 | 0.5052 | 0.7642 |
| `F_V10Ens` (family) | 0.5477 | 0.426 | 0.672 | 0.4907 | 0.5618 | 0.4615 | 0.8133 |
| `F_CombDAG` (family) | 0.5247 | 0.407 | 0.640 | 0.4741 | 0.5372 | 0.4365 | 0.7961 |
| `F_Qingyu` (family) | 0.5120 | 0.373 | 0.672 | 0.3632 | 0.5488 | 0.4522 | 0.6962 |
| `F_BiEnc4` (family) | 0.5058 | 0.341 | 0.716 | 0.3971 | 0.5328 | 0.4495 | 0.6792 |
| `F_Phys` (family) | 0.5011 | 0.368 | 0.642 | 0.4223 | 0.5207 | 0.4239 | 0.7391 |
| *Top single:* `jn_v7cp` | 0.5453 | 0.402 | 0.718 | 0.4505 | 0.5687 | 0.4835 | 0.7356 |
| *Top single:* `cos_fragdiff_emformer` | 0.5434 | 0.404 | 0.711 | 0.3960 | 0.5799 | 0.4832 | 0.7288 |
| *Top single:* `harrystalin_s9` (`c75`) | 0.5434 | 0.417 | 0.669 | 0.4796 | 0.5591 | 0.4683 | 0.7744 |
| *Top single:* `rayk_v12c` | 0.5269 | 0.412 | 0.635 | 0.4502 | 0.5459 | 0.4382 | 0.8000 |
| *Stage-1 baseline:* `v80` / `sanpier_v1` | 0.3735 / 0.3059 | 0.206 / 0.142 | 0.569 / 0.493 | 0.2823 / 0.2406 | 0.3961 / 0.3220 | 0.3291 / 0.3062 | 0.5104 / 0.3047 |

### 5.3 Ensemble Ablations on Track B (`N = 408`) & Track A (`N = 496`)

| System / Variant | Track B ALL | Top-1 | R@5 | B1 (`81`) | B2 (`327`) | POS | NEG+Dual | $\Delta$ vs `Neon17` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage-1 `v1 + v80` | 0.3536 | 0.184 | 0.549 | 0.2547 | — | 0.3284 | 0.4311 | -0.2495 |
| `JN4` (`v10+v9+v7cp+v11`) | 0.5486 | 0.422 | 0.679 | 0.4815 | 0.5652 | 0.4721 | 0.7843 | -0.0545 |
| `Cosmorin-8` (hyb `0.25` RRF) | 0.5627 | 0.434 | 0.699 | 0.4258 | 0.5965 | 0.5012 | 0.7519 | -0.0404 |
| Upstream `Neon17` (12-arch) | 0.6031 | 0.480 | 0.748 | 0.4922 | 0.6305 | 0.5299 | 0.8283 | *ref* |
| **`v75` Stacked** (`wb=0.12/0.22, k_req=3`) | **0.6055** | 0.475 | **0.750** | **0.5049** | 0.6304 | **0.5301** | **0.8378** | **+0.0024** ($P>0=0.7295$) |
| **`v75` Pure 7-Family + WRRF Meta** | **0.6081** | **0.480** | 0.748 | **0.5175** | **0.6306** | 0.5253 | **0.8633** | **+0.0051** ($P>0=0.7235$) |
| `Fam8` 5-Fold OOF (`l2 = 6.0`) | **0.6155** | **0.488** | **0.757** | **0.5254** | **0.6379** | **0.5375** | **0.8560** | **+0.0125** ($P>0=0.9155$) |

On **Track A (`496` real `timsTOF` queries, `202` `enveda-np-examples`)**, our fold-safe All-Family OOF Plackett–Luce ensemble improved MRR@25 from **`0.8845` (`JN4-CV`) → `0.8980`** (`Top-1: 0.827 → 0.841`, `R@5: 0.962 → 0.980`, `ENP206: 0.7342 → 0.7769`, $\Delta = +0.0135$, $P(>0) = 0.9560$).

---

## 6. Key Takeaways: What Worked vs. What Did Not Work

### What Worked
- **Multi-paradigm orthogonality across 7 families:** Pairing contrastive FP bi-encoders, atom-peak bidirectional cross-attention, forward cleavage GPS/DAGs, Neural RRKM, and analytical submass physics pushed Private LB by **`+0.045`** (`0.353 → 0.398`) over all earlier stacks.
- **Stage-1 `BiEnc-5` recall rescue (`v2_pool` + 1.125M NP Bank):** Expanding non-library slates from Top-25 to Top-45 before Stage-2 scoring allowed heavy graph/DAG models to rescue structures missed by the initial shortlist.
- **Strict tautomer-canonical `InChIKey14` deduplication:** Eliminated stereoisomer/tautomer duplicate slots in both Stage-1 rescue and final Top-25 assembly.
- **Consensus Rank-1 gating + Library Shields:** Locking `lib_max >= 0.80` and requiring `>= 3/7` core family agreement protected strong base leaders while enabling multi-family overrides on uncertain slates.

### What Did Not Work
- ***De novo* biotransform & NP-MMP candidate injection (`v67`–`v69`):** Flooded candidate pools with uncalibrated decoys (`0.479 → 0.431` Public LB).
- **Thresholded PubChem promotions (`v46`, `v48`):** Loose popularity/score cutoffs hurt precision (`0.466 → 0.454` Public LB).
- **In-fold training validation:** Seen-compound Top-1 (`~89%`) hid generalization failures; only strictly unseen natural product CV (Track B + fold-safe Track A) prevented overfitting.

---

## 7. Repository & Verification Map

| Component | Path | Purpose |
|---|---|---|
| **Winning Engine (`v75`)** | `src/casmi26/v75_ensemble.py` | Stage-1 `BiEnc-5` ±10 ppm rescue (Top-45), 33-model Stage-2 scoring, `F_WRRF` + 8-family meta, consensus adjudication |
| **Deterministic Builder** | `pipelines/build_v75_winner.py` | Embeds `v75_ensemble.py` as Cell 41b, `lzma`-compacts Cell 41 (`< 1 MB`), attaches 32 offline datasets |
| **Submitted Notebook** | `notebooks/casmi26-v75-grandmaster-ensemble/casmi26-v75-grandmaster-ensemble.ipynb` | Exact notebook submitted for ref `59854005` (`0.483` Public / `0.398` Private) |
| **Curated NP Bank** | `scripts/curate_np_candidate_bank.py` | Consolidates 10 open databases into `1,125,172` unique NP/bio structures sorted by mass |
| **Dual-Track CV Suite** | `research/bench/build_cv_tracks.py`, `optimize_family_meta.py`, `optimize_r1_and_recall.py` | Builds Track A/B & runs 5-fold OOF Plackett–Luce calibration |
| **Tests** | `tests/test_v75_winner.py` | Deterministic `--check`, metadata/dataset invariants, `zvec`/`WRRF`, library shield & consensus gate, E2E smoke |

### Verification Commands
```bash
python3 pipelines/build_v75_winner.py --check
pytest tests/test_v75_winner.py -k "not TestV75RealEndToEndSmoke" -v
```
