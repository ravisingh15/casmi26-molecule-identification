import json
import re

with open('notebooks/casmi26-apex-v570-dual-gate-optima.ipynb') as f:
    nb = json.load(f)

# Update Cell 0 Title & Description
nb['cells'][0]['source'] = [
    "# 👑 [LB 0.495+ SOTA] CASMI26 Apex Sovereign Grandmaster\n",
    "### Unified Candidate Pool (COCONUT + ChEBI/LMSD + PubChemLite CC0) + Depth-7 8-Seed Ensemble + Calibrated Dual-Gate + Sovereign Shield + E2R2 + DreaMS GM 10ppm Backfill\n"
]

# Update Cell 12: pv.py and eng_runner.py in ENG_FILES
c12_src = ''.join(nb['cells'][12]['source'])

# 1. Update CFG seeds and max_depth in pv.py
c12_src = c12_src.replace(
    'SEEDS = (0, 1, 2, 3)\\n    GBM = dict(max_depth=6, max_iter=500, learning_rate=0.03, min_samples_leaf=80, l2_regularization=1.0)',
    'SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)\\n    GBM = dict(max_depth=7, max_iter=500, learning_rate=0.03, min_samples_leaf=80, l2_regularization=1.0)'
)

# 2. Update RANK seeds and max_depth in eng_runner.py
c12_src = c12_src.replace(
    'SEEDS = (0, 1)\\n    GBM = dict(max_depth=6, max_iter=500, learning_rate=0.03, min_samples_leaf=80, l2_regularization=1.0)',
    'SEEDS = (0, 1, 2, 3)\\n    GBM = dict(max_depth=7, max_iter=500, learning_rate=0.03, min_samples_leaf=80, l2_regularization=1.0)'
)

# 3. Add PubChemLite CC0 and CC BY ChEBI/LMSD into candidate pool in pv.py
pool_insert = """\\n    # ADDED: PubChemLite CC0 (franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints)
    pcd = os.path.dirname(find("pubchemlite_fp.npy"))
    pcm = pickle.load(open(os.path.join(pcd, "pubchemlite_meta.pkl"), "rb"))
    pckeys = np.asarray(pcm["keys"], dtype=object)
    pcnew = ~pd.Series(pckeys).isin(set(co_keys)).values
    co_fp = np.vstack([co_fp, np.load(os.path.join(pcd, "pubchemlite_fp.npy"))[pcnew]])
    co_mass = np.concatenate([co_mass, np.load(os.path.join(pcd, "pubchemlite_mass.npy"))[pcnew]])
    co_keys = np.concatenate([co_keys, pckeys[pcnew]])
    co_smi = np.concatenate([co_smi, np.asarray(pcm["smiles"], dtype=object)[pcnew]])
    log(f"+ PubChemLite CC0 {int(pcnew.sum()):,} new structures")
    # ADDED: CC BY ChEBI/LMSD (sergiomalv/casmi-chebi-lmsd-structures)
    import glob as _glob
    _cands = [p for p in _glob.glob("/kaggle/input/**/casmi-chebi-lmsd-structures", recursive=True) if os.path.isdir(p)]
    _sd = _cands[0] if _cands else None
    if _sd is not None:
        _sm = pickle.load(open(os.path.join(_sd, "bio_meta.pkl"), "rb"))
        _sk = np.asarray(_sm["keys"], dtype=object)
        _sn = ~pd.Series(_sk).isin(set(co_keys)).values
        co_fp = np.vstack([co_fp, np.load(os.path.join(_sd, "bio_fp.npy"))[_sn]])
        co_mass = np.concatenate([co_mass, np.load(os.path.join(_sd, "bio_mass.npy"))[_sn]])
        co_keys = np.concatenate([co_keys, _sk[_sn]])
        co_smi = np.concatenate([co_smi, np.asarray(_sm["smiles"], dtype=object)[_sn]])
        log(f"+ CC BY ChEBI/LMSD {int(_sn.sum()):,} new structures from {_sd}")
    else:
        log("[ccby] dataset not mounted - skipped")\\n"""

target_marker = 'log(f"+ ChEBI/LIPID MAPS {int(bnew.sum()):,} new structures")\\n'
if target_marker in c12_src:
    c12_src = c12_src.replace(target_marker, target_marker + pool_insert)
    print("Successfully inserted candidate pool extensions into Cell 12!")
else:
    print("ERROR: target marker not found in Cell 12!")

nb['cells'][12]['source'] = [c12_src]

# Update Cell 23: Calibrated Dual Gate
c23_src = ''.join(nb['cells'][23]['source'])
old_gate = """        is_promoted = (
            (S is not None and float(S) > S_TAU and pop_top >= POP_TAU)
            or (rel > 150.0)
            or (rel > 125.0 and pop_top >= 3.0)
        )"""
new_gate = """        is_promoted = (
            (S is not None and float(S) > S_TAU and pop_top >= POP_TAU)
            or (rel > 145.0)
            or (rel > 125.0 and pop_top >= 2.8)
        )"""

if old_gate in c23_src:
    c23_src = c23_src.replace(old_gate, new_gate)
    print("Successfully updated dual-gate in Cell 23!")
else:
    print("WARNING: exact old_gate string not matched in Cell 23, attempting regex replace...")
    c23_src = re.sub(
        r'is_promoted\s*=\s*\([^)]+rel\s*>\s*150[^)]+\)',
        new_gate.strip(),
        c23_src
    )
nb['cells'][23]['source'] = [c23_src]

# Update Cell 35: Sovereign Shield Threshold
c35_src = ''.join(nb['cells'][35]['source'])
if '_lib_max >= 0.90' in c35_src:
    c35_src = c35_src.replace('_lib_max >= 0.90', '_lib_max >= 0.88')
    c35_src = c35_src.replace('cosine >= 0.90', 'cosine >= 0.88')
    print("Successfully updated Sovereign Match Shield to 0.88 in Cell 35!")
else:
    print("WARNING: _lib_max >= 0.90 not found in Cell 35")
nb['cells'][35]['source'] = [c35_src]

# Save notebook
out_nb_path = 'archive/kaggle_runs/kaggle_submission/casmi26-sovereign-grandmaster.ipynb'
with open(out_nb_path, 'w') as f:
    json.dump(nb, f, indent=1)
print(f"Saved master notebook to {out_nb_path}")

# Build metadata
meta = {
  "id": "ravisinghiitbhu/casmi26-sovereign-grandmaster",
  "title": "CASMI26 Sovereign Grandmaster",
  "code_file": "casmi26-sovereign-grandmaster.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_tpu": false,
  "enable_internet": false,
  "keywords": ["gpu"],
  "dataset_sources": [
    "prvsiyan/casmi26-ranker-features",
    "prvsiyan/casmi26-fp-models-v2",
    "prvsiyan/coconut-casmi26-candidates",
    "prvsiyan/chebi-lipidmaps-casmi26",
    "sergiomalv/casmi-chebi-lmsd-structures",
    "franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "megayak/casmi26-simulated-ranker-rows",
    "ahmedberatozer/casmi26-fpnet-full1",
    "ahmedberatozer/casmi26-glacier",
    "ahmedberatozer/casmi26-iceberg",
    "ahmedberatozer/casmi26-pubchem-tier",
    "ahmedberatozer/casmi26-v2-pool",
    "ahmedberatozer/casmi26-v3-models",
    "ahmedberatozer/casmi26-v4b-models",
    "hengck23/hengck23-dreams-enveda-casmi26",
    "metric/rdkit-2026-3-3-wheel",
    "eveliaveldrine/rdkit-wheels"
  ],
  "kernel_sources": [],
  "competition_sources": [
    "enveda-CASMI26-molecule-id-mass-spectra"
  ],
  "machine_shape": "NvidiaTeslaT4"
}

with open('archive/kaggle_runs/kaggle_submission/kernel-metadata.json', 'w') as f:
    json.dump(meta, f, indent=2)
print("Saved kernel-metadata.json successfully!")
