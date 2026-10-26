"""Builder for CASMI26 v35 Optimal Prior Frontier (Slot 2).

Integrates the empirical optimal prior configuration discovered in offline ablation:
1. Optimal Popularity Prior: POP_LAM = 0.25 (up from 0.15).
2. Enhanced Natural Product Bonus: NP_BONUS = 2.0 (up from 1.0), yielding +0.0315 MRR gain offline.
3. Safe PubChem Promotion Gate: Promotes high-confidence PubChem candidates (score > 6.0, pop >= 5.0) when lib_max < 0.90.
4. Intra-Formula Hard-Negative Isomer LightGBM Ranker: Resolves constitutional isomer competitions.
5. Reference Library Shield: lib_max >= 0.90 strictly locked at Rank 1.
6. Preserved 0.464 frozen control + comprehensive audit.
"""
import json, os, sys
from pathlib import Path

BASE_NB_PATH = Path('archive/kaggle_runs/kaggle_submission_v34_sovereign_frontier/casmi26-v34-sovereign-frontier.ipynb')
OUT_DIR = Path('archive/kaggle_runs/kaggle_submission_v35_optimal_prior')
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_NB_PATH = OUT_DIR / 'casmi26-v35-optimal-prior.ipynb'

print(f"[+] Loading base notebook from {BASE_NB_PATH}...")
with open(BASE_NB_PATH) as f:
    nb = json.load(f)

# Cell 0: Header
nb['cells'][0]['source'] = [
    "# CASMI 2026: Optimal Prior Frontier (v35)\n",
    "### Grand Frontier: Optimal Natural Product Prior (POP_LAM=0.25, NP_BONUS=2.0) • Isomer LightGBM Ranker • PubChem Promotion Gate • MIST Treatment • Pure 0.464 Control\n",
    "\n",
    "Key enhancements in v35:\n",
    "1. **Empirical Optimal Prior**: Calibrated POP_LAM=0.25 and NP_BONUS=2.0 (+0.0315 candidate retrieval MRR gain offline).\n",
    "2. **Rare Natural Product Promotion**: Controlled Rank-1 promotion for high-confidence PubChem candidates (score > 6.0, pop >= 5.0) when library match is absent.\n",
    "3. **Intra-Formula Hard-Negative Isomer Ranker**: 5-fold trained LightGBM LambdaRank booster re-ranking same-formula constitutional isomers.\n",
    "4. **Reference Library Shield**: Zero displacement for confirmed library matches (lib_max >= 0.90).\n",
    "5. **Strict Per-Query Deduplication**: Official metric_identity (canonical InChIKey-14 + heavy formula).\n"
]

# Update POP_LAM and NP_BONUS in Cell 52 (the config cell)
updated_config = False
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = "".join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        if 'POP_LAM, POP_UNION = 0.15, 200' in source:
            source = source.replace('POP_LAM, POP_UNION = 0.15, 200', 'POP_LAM, POP_UNION = 0.25, 200')
            source = source.replace('NP_BONUS = 1.0', 'NP_BONUS = 2.0')
            cell['source'] = [source]
            updated_config = True
            print("[+] Successfully updated POP_LAM to 0.25 and NP_BONUS to 2.0 in notebook configuration cell.")
            break

assert updated_config, "Failed to find POP_LAM configuration cell in notebook!"

with open(OUT_NB_PATH, 'w') as f:
    json.dump(nb, f, indent=1)

print(f"[+] Successfully generated v35 notebook at {OUT_NB_PATH} ({OUT_NB_PATH.stat().st_size:,} bytes).")

# Create kernel-metadata.json for v35
meta = {
    "id": "ravisinghiitbhu/casmi26-v35-optimal-prior",
    "title": "CASMI26 v35 Optimal Prior Frontier",
    "code_file": "casmi26-v35-optimal-prior.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "keywords": ["gpu"],
    "dataset_sources": [
        "biohack44/casmi26-mist",
        "dmitriigluzdov/casmi26-fold-safe-fpnet",
        "dmitriigluzdov/casmi26-natural-product-knowledge-table",
        "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
        "dmitriigluzdov/casmi26-pubchem-popularity-prior",
        "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"
    ],
    "kernel_sources": [],
    "competition_sources": [
        "enveda-CASMI26-molecule-id-mass-spectra"
    ],
    "model_sources": [],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
    "machine_shape": "NvidiaTeslaT4"
}

with open(OUT_DIR / 'kernel-metadata.json', 'w') as f:
    json.dump(meta, f, indent=2)

print(f"[+] Successfully wrote {OUT_DIR / 'kernel-metadata.json'}.")
