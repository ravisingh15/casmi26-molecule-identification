# CASMI26 Identity-Disjoint Validation Folds

Ready-made, leak-free validation folds for the training file of
[Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).

The competition scores a guess by the first 14 InChIKey characters **after RDKit tautomer canonicalisation**.
A random row split leaks badly: one molecule has on average nine spectra, and 1.6% of training structures carry a
stored `inchikey14` that differs from the key the scorer will compute. These folds keep every spectrum of one *scored
identity* on one side, so a model can be validated on molecules it has never seen.

## Quick start

```python
import pandas as pd
F = '/kaggle/input/casmi26-identity-disjoint-validation-folds'
train = pd.read_parquet('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet',
                        columns=['inchikey14', 'normalized_smiles', 'precursor_mz', 'adduct'])
folds = pd.read_parquet(f'{F}/structures.parquet').drop_duplicates('inchikey14').set_index('inchikey14')

train['fold'] = folds.fold_identity.reindex(train.inchikey14).values     # or fold_scaffold for the harder split
fit, valid = train[train.fold != 0], train[train.fold == 0]
assert not set(fit.inchikey14) & set(valid.inchikey14)
```

`spectra_folds.parquet` gives the same assignment row-by-row for the training snapshot with SHA-256
`9423f90e…bcd98` (2,539,608 spectra); joining through `inchikey14` as above also works after a training-file update.

## What is inside

| File | Rows | Content |
|---|---:|---|
| `structures.parquet` | 277,566 | One row per distinct training structure: stored key, scorer key, scaffold, groups and both fold labels. |
| `spectra_folds.parquet` | 2,539,608 | One row per training spectrum in file order: `row`, `inchikey14`, group and fold labels. |
| `SUMMARY.json` | | Counts per fold, number of groups, RDKit version, seed and the training-file hash. |
| `build_folds.py` | | The complete script that produced the files. |

Two 5-fold assignments are provided:

* **`fold_identity`** keeps each scored identity in one fold. Structures are linked when they share the scorer key
  *or* the stored `inchikey14`, which merges 277,566 structure rows into **274,184 identity groups**. Use it to
  estimate performance on molecules without a reference spectrum of their own.
* **`fold_scaffold`** additionally keeps every Bemis–Murcko scaffold in one fold (**140,160 scaffold groups**; acyclic
  molecules form their own groups). Analogues with the same ring system can no longer help, so this split is a
  tougher test of chemical generalisation.

Both assignments are balanced by structure count (55,512–55,514 per fold) and stratified by whether a group has
Enveda spectra, so every fold contains a similar share of the instrument domain of the hidden test.

## How to validate without fooling yourself

1. **Remove held-out identities everywhere**: from model training, from the reference-spectrum library used for
   retrieval, and from any feature table fitted on labels.
2. **Decide what the candidate pool may contain.** Keeping the held-out structure in the candidate database simulates a
   "known structure, no reference spectrum" molecule; removing it simulates a structure absent from the database.
3. **Report candidate coverage before ranking metrics**, and MRR@25 over all held-out molecules, including those whose
   answer never enters the candidate list.
4. **Pretrained public checkpoints have usually seen all five folds.** A clean estimate needs models that were fitted
   on the four training folds only.

## Method

`normalized_smiles` is parsed with RDKit 2026.03.3 (the scorer's version); the canonical tautomer from
`rdMolStandardize.TautomerEnumerator` gives the scorer key and the Murcko scaffold. Groups are connected components
of rows that share a label. Whole groups are assigned greedily to the currently smallest fold after a seeded shuffle
(seed 20260930). The script asserts that no scorer key, stored key or scaffold appears in two folds.

## Terms

The identifiers and structures are derived from the competition training file and remain under the
[competition data terms](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data).
No spectra, hidden test data or labels of test molecules are included.
