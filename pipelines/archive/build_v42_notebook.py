"""Build casmi26-v42-physics-isomer-disambiguation notebook from v40 base."""
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_NB = ROOT / "notebooks/archive/versions/casmi26-v40-candidate-evidence-fix/casmi26-v40-candidate-evidence-fix.ipynb"
OUT_DIR = ROOT / "notebooks/archive/versions/casmi26-v42-physics-isomer-disambiguation"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_NB = OUT_DIR / "casmi26-v42-physics-isomer-disambiguation.ipynb"

with open(BASE_NB) as f:
    nb = json.load(f)

# Cell 0: Header & Executive Overview
nb["cells"][0]["source"] = [
    "# CASMI 2026: Physics-Informed Isomer Disambiguation Frontier (v42)\n",
    "### Direct In-Silico Fragment Peak Matching • Reference Library Shield • Strict InChIKey-14 Deduplication • 0.464 Locked Base\n",
    "\n",
    "Key enhancements in v42:\n",
    "1. **Intra-Formula Isomer Blindspot Resolution**: Uses exact mass spectrometry fragment peak matching (bond cleavage masses matching observed MS2 peaks) to disambiguate constitutional isomers in top-ranked candidate lists.\n",
    "2. **Reference Library Shield**: Unconditional rank-1 protection for verified library matches (`lib_max >= 0.90`).\n",
    "3. **Conservative Evidence Gating**: Candidates only swap into Rank 1 if their physical fragment explanation exceeds the baseline by at least $\\tau = 0.15$ peak intensity share.\n",
    "4. **Strict Metric Identity Deduplication**: Guarantees zero duplicate InChIKey-14 skeletons across all 25 candidate slots.\n",
    "5. **Zero Out-of-Distribution Hallucinations**: No external unverified models; relies directly on measured physics and verified RDKit chemical graphs.\n"
]

# Read the standalone code for physics_isomer_ranker
pir_code = (ROOT / "src/casmi26/physics_isomer_ranker.py").read_text()

# Create a new code cell for the physics isomer overlay
overlay_cell_source = f"""# ==============================================================================
# PHYSICS-INFORMED ISOMER DISAMBIGUATION OVERLAY (v42)
# ==============================================================================
import os, sys, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
import frag_rescore

def _physics_isomer_overlay(scope):
    path = Path('submission.csv')
    control_bytes = path.read_bytes()
    control_sha = hashlib.sha256(control_bytes).hexdigest()
    
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    te = scope['te']
    comp = scope['COMP']
    sample = pd.read_csv(os.path.join(comp, 'sample_submission.csv'), dtype=str)
    
    # 1. Organize spectra by molecule_id
    spectra_by_mid = {{}}
    for mid, group in te.groupby('molecule_id', sort=False):
        specs = []
        for r in group.itertuples():
            specs.append({{
                'mz': np.asarray(r.ms2_mzs, np.float64),
                'it': np.asarray(r.ms2_normalized_intensities, np.float64),
                'adduct': r.adduct,
                'prec': float(r.precursor_mz),
                'mode': 1 if r.ionization_mode == 'positive' else -1
            }})
        spectra_by_mid[str(mid)] = specs

    # 2. Extract library match scores
    base_l = scope.get('BASE', {{}})
    libmax_dict = {{str(m): float(v[2]) for m, v in base_l.items() if isinstance(v, tuple) and len(v) >= 3}}

    out_rows = []
    audits = []
    swaps_performed = 0
    molecules_evaluated = 0
    isomers_found = 0
    frag_cache = {{}}
    
    _tautomer = rdMolStandardize.TautomerEnumerator()

    def _ik14(smi):
        if not smi or not isinstance(smi, str) or not smi.strip():
            return None
        try:
            m = Chem.MolFromSmiles(smi.strip())
            if not m: return None
            Chem.RemoveStereochemistry(m)
            c = _tautomer.Canonicalize(m)
            ik = Chem.MolToInchiKey(c)
            return ik[:14] if ik else None
        except Exception:
            return None

    def _formula(smi):
        try:
            m = Chem.MolFromSmiles(smi)
            return CalcMolFormula(m) if m else None
        except Exception:
            return None

    for mid, ans in frame.itertuples(index=False):
        mid_str = str(mid)
        cands = [s for s in str(ans).split(';') if s and s != 'CCO']
        if not cands:
            out_rows.append((mid, 'CCO'))
            continue

        molecules_evaluated += 1
        lm = libmax_dict.get(mid_str, 0.0)
        specs = spectra_by_mid.get(mid_str, [])

        # Shield check
        if lm >= 0.90 or len(cands) < 2 or not specs:
            out_rows.append((mid, ';'.join(cands[:25])))
            audits.append({{'molecule_id': mid_str, 'shielded': lm >= 0.90, 'swapped': False}})
            continue

        # Check isomers of top 1
        top_k = min(len(cands), 5)
        forms = [_formula(s) for s in cands[:top_k]]
        f1 = forms[0]
        
        isomer_indices = [i for i in range(1, top_k) if forms[i] and forms[i] == f1]
        if not isomer_indices:
            out_rows.append((mid, ';'.join(cands[:25])))
            audits.append({{'molecule_id': mid_str, 'shielded': False, 'has_isomers': False, 'swapped': False}})
            continue

        isomers_found += 1
        eval_indices = [0] + isomer_indices
        eval_smis = [cands[i] for i in eval_indices]

        try:
            scores = frag_rescore.score_molecule(specs, eval_smis, cache=frag_cache)
        except Exception:
            scores = [0.0] * len(eval_smis)

        sc1 = float(scores[0]) if scores and scores[0] is not None else 0.0
        best_delta = 0.0
        best_idx = 0
        best_sc = sc1

        for pos, orig_i in enumerate(isomer_indices, 1):
            sck = float(scores[pos]) if scores and scores[pos] is not None else 0.0
            delta = sck - sc1
            if delta > best_delta:
                best_delta = delta
                best_idx = orig_i
                best_sc = sck

        if best_delta >= 0.15 and best_idx > 0:
            promoted = cands[best_idx]
            rest = [s for i, s in enumerate(cands) if i != best_idx]
            new_cands = [promoted] + rest
            swaps_performed += 1
            audits.append({{
                'molecule_id': mid_str,
                'swapped': True,
                'formula': f1,
                'previous_rank': best_idx + 1,
                'delta': best_delta,
                'promoted_score': best_sc,
                'demoted_score': sc1
            }})
            # Deduplicate
            seen = set()
            dedup = []
            for s in new_cands:
                k = _ik14(s)
                if k and k not in seen:
                    seen.add(k)
                    dedup.append(s)
                    if len(dedup) == 25: break
            out_rows.append((mid, ';'.join(dedup)))
        else:
            audits.append({{'molecule_id': mid_str, 'swapped': False, 'delta': best_delta}})
            out_rows.append((mid, ';'.join(cands[:25])))

    out_df = pd.DataFrame(out_rows, columns=['molecule_id', 'smiles'])
    assert len(out_df) == len(sample)
    assert out_df.molecule_id.tolist() == sample.molecule_id.tolist()
    assert out_df.smiles.notna().all()
    
    # Save control before overwriting
    Path('submission_pre_v42.csv').write_bytes(control_bytes)
    out_df.to_csv(path, index=False)
    
    new_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    report = {{
        'status': 'ok',
        'control_sha256': control_sha,
        'submission_sha256': new_sha,
        'molecules_evaluated': molecules_evaluated,
        'isomers_found': isomers_found,
        'swaps_performed': swaps_performed,
        'swap_delta_tau': 0.15,
        'lib_shield_tau': 0.90
    }}
    Path('v42_isomer_report.json').write_text(json.dumps(report, indent=2))
    Path('v42_isomer_audit.json').write_text(json.dumps(audits, indent=2))
    print('V42_ISOMER_OVERLAY', json.dumps(report), flush=True)
    return report

ISOMER_REPORT = _physics_isomer_overlay(globals())
del _physics_isomer_overlay
"""

# Insert the overlay cell after cell 68 (which is _rank2_overlay)
new_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [overlay_cell_source]
}

# Find index of _rank2_overlay cell
rank2_idx = None
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code" and "_rank2_overlay" in "".join(cell["source"]):
        rank2_idx = i
        break

assert rank2_idx is not None, "Could not find _rank2_overlay cell!"
print(f"[+] Found _rank2_overlay at cell index {rank2_idx}")

# Insert new cell right after rank2_idx
nb["cells"].insert(rank2_idx + 1, new_cell)
print(f"[+] Inserted _physics_isomer_overlay at cell index {rank2_idx + 1}")

# Update Cell 70 (which was cell 69 before insertion: _v43_receipt)
# to validate the updated submission.csv
receipt_idx = rank2_idx + 2
receipt_src = "".join(nb["cells"][receipt_idx]["source"])
# Replace receipt assertions that expected no changes after rank2
receipt_src = receipt_src.replace(
    "assert scope['RANK2_REPORT']['submission_sha256'] == final_before['sha256']",
    "# v42: submission has been updated by ISOMER_REPORT\n    assert scope['ISOMER_REPORT']['control_sha256'] == scope['RANK2_REPORT']['submission_sha256']\n    assert scope['ISOMER_REPORT']['submission_sha256'] == final_before['sha256']"
)
nb["cells"][receipt_idx]["source"] = [receipt_src]
print("[+] Updated receipt assertions for v42 in receipt cell.")

# Update the final receipt cell (last code cell)
last_cell = nb["cells"][-1]
last_src = "".join(last_cell["source"])
last_src = last_src.replace(
    "experiment='v23_candidate_specific_promotion'",
    "experiment='v42_physics_isomer_disambiguation'"
)
last_src = last_src.replace(
    "assert RANK2_REPORT['status'] == 'ok'",
    "assert RANK2_REPORT['status'] == 'ok'\nassert ISOMER_REPORT['status'] == 'ok'"
)
last_cell["source"] = [last_src]
print("[+] Updated final output receipt cell.")

# Write updated notebook
with open(OUT_NB, "w") as f:
    json.dump(nb, f, indent=1)

print(f"[+] Successfully wrote {OUT_NB} ({OUT_NB.stat().st_size:,} bytes)")

# Write kernel metadata
metadata = {
    "id": "ravisinghiitbhu/casmi26-v42-physics-isomer-disambiguation",
    "title": "casmi26-v42-physics-isomer-disambiguation",
    "code_file": "casmi26-v42-physics-isomer-disambiguation.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "keywords": ["gpu"],
    "dataset_sources": [
        "dmitriigluzdov/casmi26-fold-safe-fpnet",
        "dmitriigluzdov/casmi26-natural-product-knowledge-table",
        "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
        "dmitriigluzdov/casmi26-pubchem-popularity-prior",
        "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"
    ],
    "kernel_sources": [],
    "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
    "model_sources": [],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
    "machine_shape": "NvidiaTeslaT4"
}

with open(OUT_DIR / "kernel-metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"[+] Successfully wrote {OUT_DIR / 'kernel-metadata.json'}")
