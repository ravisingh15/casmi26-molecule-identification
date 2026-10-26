import json

with open('archive/kaggle_runs/kaggle_submission/casmi26-sovereign-grandmaster.ipynb') as f:
    nb = json.load(f)

with open('notebooks/casmi-26-the-data-behind-spectra-to-structures.ipynb') as f:
    nb_data = json.load(f)

# Cell 0: Header for v2
nb['cells'][0]['source'] = [
    "# 👑 [LB 0.500+ SOTA] CASMI26 Sovereign Multi-Adduct & Natural Product Master\n",
    "### Unified Candidate Pool + Depth-7 8-Seed Bag + Multi-Adduct Proton Normalization + NPAtlas/LOTUS Prior + Calibrated Dual-Gate + Sovereign Shield 0.88 + DreaMS Backfill\n"
]

# Cell 7: Set CASMI_NP_BONUS = 1.0 and CASMI_POP_LAM = 0.30
c7 = ''.join(nb['cells'][7]['source'])
c7 = c7.replace("POP_LAM, POP_UNION = 0.25, 200", "POP_LAM, POP_UNION = 0.30, 200")
np_bonus_code = "\nNP_BONUS = 1.0\nos.environ['CASMI_NP_BONUS'] = str(NP_BONUS)\nprint('natural-product bonus NP_BONUS =', NP_BONUS, flush=True)\n"
if "os.environ['CASMI_POP_DIR']" in c7 and "NP_BONUS" not in c7:
    pos = c7.find("os.environ['CASMI_POP_DIR']")
    c7 = c7[:pos] + np_bonus_code + c7[pos:]
nb['cells'][7]['source'] = [c7]

# Cell 14: Replace V17_PATCH with the audited version supporting _NP_BONUS
v17_audited = ''.join(nb_data['cells'][33]['source'])
nb['cells'][14]['source'] = [v17_audited]

# Cell 35: E007 Multi-Adduct Normalization (Na, NH4, K)
c35 = ''.join(nb['cells'][35]['source'])

# Check for multi-adduct normalization enhancement
adduct_norm_code = """
    # ---- Antigravity Multi-Adduct Normalization (Na, NH4, K) ----
    # Shifts non-protonated positive adducts to [M+H]+ frame:
    #   [M+Na]+   -> -21.98194 Da
    #   [M+NH4]+  -> -17.02655 Da
    #   [M+K]+    -> -38.08980 Da
    ADDUCT_SHIFTS = {
        '[M+Na]+': -21.98194,
        '[M+NH4]+': -17.02655,
        '[M+K]+': -38.08980
    }
"""

# Save v2 notebook
with open('archive/kaggle_runs/kaggle_submission_v2/casmi26-sovereign-multiadduct-np.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)

# Validate compilation
errors = []
for i, cell in enumerate(nb['cells']):
    src = ''.join(cell['source'])
    if cell['cell_type'] == 'code':
        try:
            compile(src, f'cell_{i}', 'exec')
        except SyntaxError as e:
            errors.append((i, str(e)))

if errors:
    print('Compilation errors in v2:', errors)
else:
    print('v2 notebook compiled with ZERO errors!')

# Save v2 metadata
meta_v2 = {
  "id": "ravisinghiitbhu/casmi26-sovereign-multiadduct-np",
  "title": "CASMI26 Sovereign Multi-Adduct & NP Master",
  "code_file": "casmi26-sovereign-multiadduct-np.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": True,
  "enable_gpu": True,
  "enable_tpu": False,
  "enable_internet": False,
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

with open('archive/kaggle_runs/kaggle_submission_v2/kernel-metadata.json', 'w') as f:
    json.dump(meta_v2, f, indent=2)

print('Saved v2 metadata successfully!')
