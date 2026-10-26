# CASMI26 Natural-Product Panel Benchmark

A ready-to-use development benchmark for the [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
structure-ranking task: **250 natural products with known answers, measured on timsTOF (1,184 spectra)**, together with
every candidate the public v4 pipeline considers for them and the scores it assigns.

The hidden test contains natural products from biological extracts. The `enveda-np-examples` library in the training
file is the closest labelled material, and the training code of the public FPNet A/B models excludes this library by
default. The benchmark turns it into three simulated situations and stores the complete candidate tables, so a change to
retrieval depth, a prior, a merge rule or a new ranker can be replayed in seconds, without a GPU.

## Quick start

```python
import pandas as pd, numpy as np
D = '/kaggle/input/casmi26-natural-product-panel-benchmark'
cand = pd.read_parquet(f'{D}/pubchem_candidates.parquet')      # 1.94 M rows: every PubChem candidate of every molecule
cand = cand[np.isfinite(cand.fpnet_score)]                     # 99 rows could not be parsed

def mrr25(score):                                              # your scoring rule -> MRR@25 of the PubChem channel
    out = []
    for mol, g in cand.assign(s=score).groupby('molecule', observed=True):
        g = g[~g.in_pool | g.is_truth].sort_values('s', ascending=False)
        ident = np.where(g.scorer_key != '', g.scorer_key, g.connectivity)
        first = ~pd.Series(ident).duplicated().values           # one guess per scored identity
        rank = np.flatnonzero(g.is_truth.values[first])
        out.append(1 / (rank[0] + 1) if len(rank) and rank[0] < 25 else 0)
    return np.mean(out + [0] * (250 - len(out)))

z = cand.groupby('molecule', observed=True).fpnet_score.transform(lambda x: (x - x.mean()) / x.std())
print(mrr25(z), mrr25(z + 0.25 * (cand.log_substances + cand.log_pubmed)))   # 0.51 and 0.97 with this simplified protocol
```

The tables below follow the notebook exactly (5,000-row shortlist, its pool-exclusion rule), which gives 0.51 and 0.95.

## Files

| File | Rows | Content |
|---|---:|---|
| `panel.parquet` | 250 | The molecules: scorer key, measured and true neutral mass, spectra, adducts, window sizes. |
| `pubchem_candidates.parquet` | 1,939,476 | Every row of each molecule's 10-ppm PubChem window with the partial and full FPNet A+B scores, connectivity and scorer keys, truth flag, pool membership, popularity, patent and natural-product annotations. |
| `main_candidates.parquet` | 89,418 | Ranked main-channel candidates (pool and generated structures) with ranker scores for the three scenarios. |
| `results_pubchem_channel.json` | | PubChem-channel variants: retrieval depth, de-duplication, popularity weights. |
| `results_main_channel.json` | | Main-list popularity weights per scenario. |
| `results_merge_rules.json` | | End-to-end merge rules per scenario. |
| `results_fingerprint_seen_unseen.json` | | Pool-window retrieval of three public fingerprint checkpoints on the panel and on other training structures. |
| `*.py` | | The scripts that produced every file. |

### The three scenarios

| Scenario in `main_candidates` | What is hidden from the pipeline | Simulates |
|---|---|---|
| `reference_in_other_libraries` | the molecule's NP-example spectra | an answer with reference spectra from other instruments |
| `structure_in_pool_no_reference` | every reference spectrum of the molecule | a known natural product without any reference spectrum |
| `structure_removed_from_pool` | every spectrum and the structure itself in the candidate pool | an answer found only in PubChem, or a new structure |

## What it shows

**PubChem channel** (answer removed from the pool; 246 of 250 answers are present in the PubChem window):

| Variant | MRR@25 | Top-1 | Answer in shortlist |
|---|---:|---:|---:|
| FPNet A+B only, 1,000-row shortlist | 0.510 | 40% | 90% |
| FPNet A+B only, 5,000-row shortlist | 0.512 | 40% | 98% |
| FPNet A+B only, whole window | 0.511 | 40% | 98% |
| + popularity prior 0.25 (as in the notebook) | **0.951** | **93%** | 98% |
| + popularity prior 1.00 | 0.952 | 93% | 98% |
| + popularity and patents | 0.942 | 91% | 98% |

Retrieval depth is not the bottleneck on this panel: the answer is among the best 1,000 rows of the cheap first pass for 91%
of the molecules and among the best 5,000 for 99.6%. Documentation is decisive: the correct structure is better documented
than 99.7% of its mass-window neighbours (median).

**Fingerprint model alone: molecules it has seen and molecules it has not.** The answer stays in the pool and is ranked among
the pool structures within 10 ppm of its mass (median window: 54 structures on the panel, 93 on the training sample) by
the fingerprint score `f·z` only. Queries merge the spectra of one structure and polarity.

| Checkpoint | Trained on the panel | Training structures: top-1 | MRR@25 | Panel: top-1 | MRR@25 | Panel: top-25 |
|---|---|---:|---:|---:|---:|---:|
| FPNet A (main engine of the v4 pipeline) | no | 89% | 0.934 | **42%** | **0.581** | 95% |
| FPNet A+B (PubChem channel) | no | 90% | 0.941 | **43%** | **0.589** | 96% |
| FPNet full1 (trained on all folds) | yes | 90% | 0.938 | **89%** | **0.928** | 100% |

The same architecture puts the answer first for about 89% of the molecules it was trained on and for about 42% of the
panel molecules it never saw; once the panel is part of training (full1) the panel reaches 89% as well. Most of the
fingerprint model's apparent accuracy on training molecules is recall of those molecules. The 42% is the number that
matters for a hidden answer without reference spectra, and the answer is still inside the best 25 for 95%: ordering,
not coverage, is what a better encoder or a second evidence source has to improve.

**Merge rules** (MRR@25 of the final 25-structure list):

| Rule | Reference in other libraries | In pool, no reference | Removed from pool |
|---|---:|---:|---:|
| Main list only | 0.980 | 0.988 | 0.361 |
| Fixed slots (PubChem from rank 2 or 4) | 0.980 | 0.988 | 0.519 |
| Promote the best PubChem proposal when `S > 6` | 0.980 | 0.986 | 0.681 |
| Promote when `S > 6` and `pop ≥ 5`; early slots when `S > 5` | 0.980 | 0.988 | **0.718** |

`S = z(FPNet) + 0.25 · pop` is the score of the best PubChem proposal. With `S > 6` alone the rule fired for 100 molecules of
the pool-removal scenario, always with the correct structure, and for one of 246 molecules whose answer was in the pool: a
proposal with a very high fingerprint score and almost no documentation. Requiring `pop ≥ 5` as well removed that case and kept
all 100 correct promotions. The replay does not include the ICEBERG and GLACIER re-ordering.

## Read the numbers with care

* The panel is a **development proxy**. The training code of FPNet A/B excludes this library by default and the table
  above agrees with that (42% on the panel against 89% on training structures), yet the exact training rosters of the
  public checkpoints are not published, and the main ranker and its feature resources may have seen these molecules.
  The full1 checkpoint was trained on the panel, so the panel cannot evaluate it. The two pool scenarios (0.98–0.99) are therefore optimistic. Thresholds were chosen on these same
  molecules, so the paired differences describe this panel and transfer to other chemistry is untested.
* The answers are **well-documented natural products** (249 of 250 are in COCONUT). A prior based on documentation looks
  better here than it will for rarely studied compounds.
* The removed-from-pool scenario lets the analogue generator rebuild a known structure from its close relatives, which
  overstates what generation achieves for truly new chemistry.
* Masses are measured, not theoretical: the median precursor error in the panel is +1.45 ppm.

## Method

`np_tables.py` scores every row of each PubChem window with the public FPNet A+B models (the code of the v4 pipeline);
`main_tables.py` runs the public main engine with its own simulation switches (`exclude`, `exclude_sid`, `drop_pid`);
`np_eval.py`, `main_eval.py` and `merge_eval.py` replay the variants and compute molecule-level bootstrap intervals;
`fpnet_window_eval.py` scores the pool windows with a fingerprint checkpoint alone.
Inputs: the [attributed v4g assets](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets)
and the [PubChem popularity prior](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior).

## Terms

Identifiers, masses and scores are derived from the competition training file and remain under the
[competition data terms](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data); PubChem
annotations follow the terms described in the popularity dataset. No spectra and no hidden test data are included.
