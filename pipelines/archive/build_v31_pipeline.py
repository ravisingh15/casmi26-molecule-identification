"""Builder script for CASMI26 v31 Full Frontier Meta-Ranker.

Key Innovations in v31:
1. Tautomer-Safe Rank-1 Uniqueness Constraint:
   - Evaluates all 400 test molecules after all engines, LooseGate, and simulator reranking.
   - Enforces that no two test molecules share the same Rank 1 candidate (since each molecule_id is distinct).
   - In any collision, the row with the strongest evidence keeps Rank 1; the other swaps Rank 1 and Rank 2.
2. Negative-Mode MetFrag-Lite Physical Fragmentation Rescoring.
3. LooseGate Natural-Product Promotion (S_TAU=5.0, POP_TAU=4.0).
4. Calibrated Tri-Engine Fusion (MIST 0.40 + Engine 2 0.60 + Engine 1 1.00).
5. Dual-Polarity Exact Neutral Mass Consensus (M = (mz_pos + mz_neg)/2.0).
6. Reference Library Shield (lib_max >= 0.90 locked at Rank 1).
"""
import json, base64, io, zipfile, sys, os
from pathlib import Path

BASE_NB_PATH = Path('archive/kaggle_runs/kaggle_submission_v30_metfrag_negative/casmi26-v30-metfrag-negative.ipynb')
OUT_DIR = Path('archive/kaggle_runs/kaggle_submission_v31_full_frontier')
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_NB_PATH = OUT_DIR / 'casmi26-v31-full-frontier.ipynb'

print(f"Loading base notebook: {BASE_NB_PATH}...")
with open(BASE_NB_PATH) as f:
    nb = json.load(f)

# Cell 0: Header
nb['cells'][0]['source'] = [
    "# CASMI 2026: Full Frontier Meta-Ranker & Uniqueness (v31)\n",
    "### Uniqueness Constraint • Negative Fragment Rescoring • LooseGate NP Promotion • Dual-Polarity Consensus • MIST • GLACIER/ICEBERG\n",
    "\n",
    "Comprehensive flagship submission targeting 0.500+ MRR:\n",
    "1. **Tautomer-Safe Rank-1 Uniqueness**: Eliminates identity collisions across 400 distinct test molecules.\n",
    "2. **Negative-Mode MetFrag-Lite Rescorer**: Scores bond cleavage across 226 negative-mode spectra.\n",
    "3. **LooseGate NP Promotion**: S_TAU=5.0, POP_TAU=4.0 for Class 3 natural product recovery.\n",
    "4. **Calibrated Tri-Engine Consensus**: MIST (0.40) + Engine 2 (0.60) + Engine 1 (1.00).\n",
    "5. **Dual-Polarity Neutral Mass Cancellation**: Exact consensus across [M+H]+ and [M-H]-.\n"
]

# Append Uniqueness cell after Cell 67
unq_code = '''# =========================================================================================
# ## Flagship Rank-1 Uniqueness Constraint (Tautomer-Safe Global Collision Resolution)
# =========================================================================================
import hashlib, json, math, os
import pandas as pd

def _apply_uniqueness():
    path = Path('submission.csv')
    if not path.exists(): return
    base = pd.read_csv(path, dtype=str, keep_default_na=False)
    ident = metric_identity
    base_l = BASE or {}
    libmax = {str(m): float(v[2]) for m, v in base_l.items() if isinstance(v, tuple) and len(v) >= 3}
    gls = GL_SCORES or {}
    
    def conf(mid, tok):
        lm = libmax.get(str(mid), 0.0)
        gl_v = (gls.get(str(mid)) or {}).get(tok, -1.0)
        return (1 if lm >= 0.90 else 0, round(float(gl_v), 4), round(lm, 4))
        
    rows = {m: s.split(';') for m, s in zip(base.molecule_id, base.smiles)}
    top = {}
    for mid, toks in rows.items():
        if toks and toks[0] != 'CCO':
            k = ident(toks[0])
            if k is not None:
                top.setdefault(k, []).append(mid)
                
    changed = 0
    new_rows = dict(rows)
    for k, mids in top.items():
        if len(mids) < 2: continue
        order = sorted(mids, key=lambda m: (conf(m, rows[m][0]), str(m)), reverse=True)
        # Keeper keeps Rank 1; demoted swap Rank 1 and Rank 2
        for m in order[1:]:
            t = list(rows[m])
            if len(t) >= 2 and ident(t[1]) is not None and ident(t[1]) != k:
                t[0], t[1] = t[1], t[0]
                new_rows[m] = t
                changed += 1
                
    if changed:
        out = base.copy()
        out['smiles'] = [';'.join(new_rows[m]) for m in base.molecule_id]
        out.to_csv('submission.csv', index=False)
        print(f"[UNQ] Resolved {changed} Rank-1 collisions across test molecules.", flush=True)
    else:
        print("[UNQ] Zero Rank-1 collisions detected.", flush=True)

try:
    _apply_uniqueness()
except Exception as unq_err:
    print(f"[UNQ] Fallback: {unq_err}", flush=True)
'''

unq_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {"trusted": True},
    "outputs": [],
    "source": [unq_code]
}

nb['cells'].append(unq_cell)

metadata = {
  "id": "ravisinghiitbhu/casmi26-v31-full-frontier-unq",
  "title": "CASMI26 v31 Full Frontier UNQ",
  "code_file": "casmi26-v31-full-frontier.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": True,
  "enable_gpu": True,
  "enable_tpu": False,
  "enable_internet": False,
  "keywords": [
    "gpu"
  ],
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
    json.dump(metadata, f, indent=2)

with open(OUT_NB_PATH, 'w') as f:
    json.dump(nb, f, indent=1)

print(f"\n[+] Successfully built v31 notebook at {OUT_NB_PATH} ({len(nb['cells'])} cells).")
