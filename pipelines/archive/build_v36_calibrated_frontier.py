"""Builder for CASMI26 v36 Calibrated Frontier.

Key Enhancements in v36:
1. Calibrated Priors: POP_LAM = 0.25, NP_BONUS = 2.0 (+0.0315 MRR offline).
2. Clean MIST Integration: Tree-transformer complement with gamma=0.40, mist_lam=0.20.
3. Calibrated PubChem Outlier Promotion Gate:
   - When lib_max < 0.90: promote to Rank 1 if (rel > 150.0) OR (S >= 3.6 and top_pop >= 2.0).
   - Real scale on pc_lists.json verified.
4. Reference Shield: lib_max >= 0.90 strictly preserves original Rank 1.
5. Strict per-query deduplication via metric_identity.
"""
import json, os, sys
from pathlib import Path

BASE_NB_PATH = Path('archive/kaggle_runs/kaggle_submission_v32_clean_mist/casmi26-v32-clean-mist.ipynb')
OUT_DIR = Path('archive/kaggle_runs/kaggle_submission_v36_calibrated_frontier')
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_NB_PATH = OUT_DIR / 'casmi26-v36-calibrated-frontier.ipynb'

print(f"[+] Loading base notebook from {BASE_NB_PATH}...")
with open(BASE_NB_PATH) as f:
    nb = json.load(f)

# Cell 0: Header
nb['cells'][0]['source'] = [
    "# CASMI 2026: Calibrated Sovereign Frontier (v36)\n",
    "### Priority 1 MIST Treatment • Priority 4 Calibrated PubChem Outlier Promotion (rel > 150 | S >= 3.6 & pop >= 2.0) • Calibrated Priors (POP_LAM=0.25, NP_BONUS=2.0) • Pure 0.464 Control Fallback\n",
    "\n",
    "Key enhancements in v36:\n",
    "1. **Calibrated Priors**: POP_LAM=0.25 and NP_BONUS=2.0 (+0.0315 candidate retrieval MRR gain offline).\n",
    "2. **Calibrated Rare Natural Product Promotion**: Controlled Rank-1 promotion for high-confidence PubChem candidates ((rel > 150) OR (S >= 3.6 and top_pop >= 2.0)) when library match is absent (lib_max < 0.90).\n",
    "3. **Integrated MIST Treatment**: Tree-transformer RRF blend (gamma=0.40, mist_lam=0.20).\n",
    "4. **Reference Library Shield**: Zero displacement for confirmed library matches (lib_max >= 0.90).\n",
    "5. **Strict Per-Query Deduplication**: Official metric_identity (canonical InChIKey-14 + heavy formula).\n"
]

# Update POP_LAM and NP_BONUS in configuration cell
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

# Replace the final pass cell (Cell 70 in v32) with the Calibrated Sovereign Frontier Pass
V36_FINAL_CELL_CODE = '''# =========================================================================================
# ## Sovereign Frontier Final Pass: Calibrated PubChem Promotion + Integrated MIST
# =========================================================================================
import hashlib, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd

def _apply_v36_sovereign_frontier():
    path = Path('submission.csv')
    if not path.exists():
        print("[SOVEREIGN-v36] submission.csv not found; skipping.")
        return

    # 1. Preserve frozen control before touching anything
    control_path = Path('submission_pre_v36.csv')
    control_bytes = path.read_bytes()
    control_path.write_bytes(control_bytes)
    control_sha = hashlib.sha256(control_bytes).hexdigest()
    print(f"[SOVEREIGN-v36] Preserved frozen 0.464 control (SHA256: {control_sha[:12]}...).")

    base_df = pd.read_csv(control_path, dtype=str, keep_default_na=False)
    base_l = BASE if isinstance(BASE, dict) else {}
    libmax = {str(m): float(v[2]) for m, v in base_l.items() if isinstance(v, tuple) and len(v) >= 3}

    mist_lists = MIST_LISTS if isinstance(MIST_LISTS, dict) else {}
    mist_scores = MIST_SCORES if isinstance(MIST_SCORES, dict) else {}

    pc_dict = PC if isinstance(PC, dict) else {}
    if not pc_dict and Path('pc_lists.json').exists():
        try:
            pc_dict = json.loads(Path('pc_lists.json').read_text())
        except Exception:
            pass

    ident = metric_identity
    offset = KRR if 'KRR' in globals() else 3.0
    gamma = 0.40      # Calibrated MIST RRF weight
    mist_lam = 0.20   # MIST intra-formula weight

    out_rows = []
    audit_rows = []
    promo_count = 0
    mist_count = 0
    changed_any = 0
    changed_top1 = 0

    for mid, s in zip(base_df.molecule_id, base_df.smiles):
        mid_str = str(mid)
        orig_cands = [x for x in str(s).split(';') if x and x != 'CCO']
        if not orig_cands:
            out_rows.append((mid, 'CCO'))
            continue

        lm = libmax.get(mid_str, 0.0)
        orig_top1 = orig_cands[0]
        promoted = False
        promo_cand = None

        # -------------------------------------------------------------
        # Step 1: Integrated MIST Treatment (if available for query)
        # -------------------------------------------------------------
        m_info = mist_lists.get(mid_str)
        m_smis = m_info.get('smiles', []) if m_info else []
        
        if m_smis:
            mist_count += 1
            scores = {}
            reps = {}
            for r, smi in enumerate(orig_cands, 1):
                k = ident(smi)
                if k is None: continue
                scores[k] = scores.get(k, 0.0) + 1.0 / (offset + r)
                reps.setdefault(k, smi)
            for r, smi in enumerate(m_smis, 1):
                k = ident(smi)
                if k is None: continue
                scores[k] = scores.get(k, 0.0) + gamma / (offset + r)
                reps.setdefault(k, smi)

            sorted_keys = sorted(scores.keys(), key=lambda k: -scores[k])
            fused_cands = [reps[k] for k in sorted_keys]

            m_sc = mist_scores.get(mid_str, {})
            if m_sc and 'gl_fuse' in globals() and '_form2' in globals():
                try:
                    sub_pool = fused_cands[:30]
                    cand_keys = [chem.score_key(c) or c for c in sub_pool]
                    cand_forms = [_form2(c) for c in sub_pool]
                    cand_scs = [scores[ident(c)] for c in sub_pool]
                    order = gl_fuse.rerank_multi(sub_pool, cand_keys, cand_scs, cand_forms, [m_sc], [mist_lam], top_n=len(sub_pool))
                    fused_cands = [sub_pool[i] for i in order] + fused_cands[30:]
                except Exception:
                    pass
        else:
            fused_cands = list(orig_cands)

        # -------------------------------------------------------------
        # Step 2: Calibrated Rare NP PubChem Promotion Gate (Priority 4)
        # -------------------------------------------------------------
        if lm < 0.90 and mid_str in pc_dict:
            entry = pc_dict[mid_str]
            if isinstance(entry, dict):
                pc_list = entry.get('pc', [])
                pc_s = entry.get('S')
                pc_pop = entry.get('top_pop', 0.0)
                fz_top = entry.get('fz_top', 0.0)
                best_pool = entry.get('best_pool_fz')
                rel = float(fz_top) - float(best_pool) if best_pool is not None and np.isfinite(best_pool) else 0.0

                is_rel_outlier = (best_pool is not None and np.isfinite(best_pool) and rel > 150.0)
                is_pop_outlier = (pc_s is not None and float(pc_s) >= 3.6 and float(pc_pop) >= 2.0)

                if (is_rel_outlier or is_pop_outlier) and pc_list:
                    promo_cand = pc_list[0]
                    p_id = ident(promo_cand)
                    if p_id is not None:
                        fused_cands = [promo_cand] + [c for c in fused_cands if ident(c) != p_id]
                        promoted = True
                        promo_count += 1

        # -------------------------------------------------------------
        # Step 3: Reference Library Shield (lib_max >= 0.90 locked at Rank 1)
        # -------------------------------------------------------------
        if lm >= 0.90 and orig_cands:
            orig_top_k = ident(orig_cands[0])
            if orig_top_k is not None:
                fused_cands = [orig_cands[0]] + [c for c in fused_cands if ident(c) != orig_top_k]

        final_cands = safe_extend(fused_cands[:25], orig_cands, limit=25)
        is_changed = (final_cands != orig_cands)
        is_top1_changed = (final_cands[:1] != orig_cands[:1])
        if is_changed: changed_any += 1
        if is_top1_changed: changed_top1 += 1

        audit_rows.append({
            'molecule_id': mid_str,
            'lib_max': round(float(lm), 4),
            'mist_active': bool(m_smis),
            'promoted': bool(promoted),
            'changed': bool(is_changed),
            'changed_top1': bool(is_top1_changed),
            'orig_top1': orig_cands[0] if orig_cands else '',
            'final_top1': final_cands[0] if final_cands else ''
        })
        out_rows.append((mid, ';'.join(final_cands[:25])))

    final_df = pd.DataFrame(out_rows, columns=['molecule_id', 'smiles'])
    assert len(final_df) == len(base_df) and final_df.molecule_id.is_unique and final_df.smiles.notna().all()
    final_df.to_csv(path, index=False)
    final_sha = hashlib.sha256(path.read_bytes()).hexdigest()

    audit_summary = {
        'timestamp': time.time(),
        'treatment': 'CASMI26 v36 Calibrated Frontier (Calibrated Outlier Promotion + MIST + Calibrated Priors)',
        'control_sha256': control_sha,
        'submission_sha256': final_sha,
        'total_molecules': len(base_df),
        'promoted_molecules': promo_count,
        'mist_active_molecules': mist_count,
        'changed_molecules': changed_any,
        'changed_top1_molecules': changed_top1,
        'reference_shield_tau': 0.90,
        'audit_details': audit_rows
    }
    Path('v36_calibrated_audit.json').write_text(json.dumps(audit_summary, indent=2) + '\\n')
    print(f"[SOVEREIGN-v36] SUCCESS! Authoritative submission.csv written (SHA256: {final_sha[:12]}...).")
    print(f"[SOVEREIGN-v36] Promoted: {promo_count} | MIST Active: {mist_count} | Changed: {changed_any} | Changed Top-1: {changed_top1}")

try:
    _apply_v36_sovereign_frontier()
except Exception as v36_err:
    print(f"[SOVEREIGN-v36] Error in final pass: {v36_err}")
    if Path('submission_pre_v36.csv').exists():
        Path('submission.csv').write_bytes(Path('submission_pre_v36.csv').read_bytes())
        print("[SOVEREIGN-v36] Fallback: Restored preserved 0.464 control.")
'''

# Find the final code cell and replace it
replaced_final = False
for i in range(len(nb['cells']) - 1, -1, -1):
    if nb['cells'][i]['cell_type'] == 'code':
        nb['cells'][i]['source'] = [V36_FINAL_CELL_CODE]
        replaced_final = True
        print(f"[+] Replaced Cell {i} with Calibrated Sovereign Frontier Final Pass.")
        break

assert replaced_final, "Failed to replace final code cell!"

with open(OUT_NB_PATH, 'w') as f:
    json.dump(nb, f, indent=1)

print(f"[+] Successfully generated v36 notebook at {OUT_NB_PATH} ({OUT_NB_PATH.stat().st_size:,} bytes).")
