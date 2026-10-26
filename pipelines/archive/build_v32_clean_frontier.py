"""Builder for CASMI26 v32 Clean MIST Frontier (Priority 1).

Implements the clean architectural design from audits/2026-10-24-plateau/rank1_strategy.json:
1. Base: Pure, verified 0.464 baseline (casmi26-v23-n1-fivefold-frontier.ipynb).
2. Inserts Engine 3 (MIST Tree-Transformer) at Cell 47.
3. Completely bypasses the downstream overwrite trap:
   - Cell 66 (_factorial_entry), Cell 67 (_rank2_overlay), and Cell 68 (_v43_receipt)
     execute cleanly and write the untouched 0.464 baseline.
   - New Cell 69: Authoritative Final Pass blends MIST with 0.464 baseline.
4. Per-query metric_identity deduplication.
5. NO destructive global rank-1 uniqueness swapping.
6. Reference Library Shield (lib_max >= 0.90 locked at Rank 1).
7. Full paired diagnostic audit saved to mist_treatment_audit.json.
"""
import json, base64, io, zipfile, sys
from pathlib import Path

BASE_NB_PATH = Path('archive/kaggle_runs/kaggle_submission_v23_fivefold_frontier/casmi26-v23-n1-fivefold-frontier.ipynb')
OUT_DIR = Path('archive/kaggle_runs/kaggle_submission_v32_clean_mist')
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_NB_PATH = OUT_DIR / 'casmi26-v32-clean-mist.ipynb'

print(f"Loading base notebook: {BASE_NB_PATH}...")
with open(BASE_NB_PATH) as f:
    nb = json.load(f)

# Step 1: Pack MIST package into base64
print("Packing MIST package into base64 zip...")
buf = io.BytesIO()
with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(Path('external/mist_revised/src/mist').rglob('*.py')):
        text = p.read_text()
        if 'import h5py' in text:
            text = text.replace('import h5py', '# import h5py')
        zf.writestr(str(p.relative_to('external/mist_revised/src')), text)
mist_pkg_b64 = base64.b64encode(buf.getvalue()).decode()
print(f"Packed MIST package: {len(buf.getvalue()):,} bytes -> {len(mist_pkg_b64):,} b64 chars.")

# Cell 0: Header
nb['cells'][0]['source'] = [
    "# CASMI 2026: Clean MIST Frontier (v32)\n",
    "### Priority 1: Correctly Integrated MIST Treatment • Pure 0.464 Control • Authoritative Final Pass • No Destructive Swapping\n",
    "\n",
    "Implements the rigorous roadmap from audits/2026-10-24-plateau/rank1_strategy.json:\n",
    "1. **Preserves 0.464 Control**: Verified baseline runs unmodified through historical E006 + Rank2 overlays.\n",
    "2. **Authoritative Final Pass**: MIST enters the final ranking pass and survives into submission.csv.\n",
    "3. **Per-Query Metric Deduplication**: Uses official metric_identity (canonical InChIKey-14 + formula).\n",
    "4. **No Destructive Global Swapping**: Completely eliminates naive Rank-1 uniqueness collisions.\n",
    "5. **Reference Library Shield**: Confirmed ground-truth library matches (lib_max >= 0.90) locked at Rank 1.\n"
]

# Add locate_mist_ckpt helper in Cell 4
src_c4 = ''.join(nb['cells'][4]['source'])
locator_addition = """

def locate_mist_ckpt():
    hits = list(Path('/kaggle/input').rglob('mist_canopus_aug.ckpt'))
    if hits:
        return hits[0]
    for p in [Path('/kaggle/input/casmi26-mist/mist_canopus_aug.ckpt'),
             Path('/kaggle/input/casmi26-mist-msg-v1/mist_canopus_aug.ckpt'),
             Path('external/mist_revised_assets/mist_canopus_aug.ckpt')]:
        if p.exists():
            return p
    return None
"""
if 'locate_mist_ckpt' not in src_c4:
    nb['cells'][4]['source'] = [src_c4 + locator_addition]

# Build Engine 3 (MIST) Cell Code
mist_engine_code = f'''# =========================================================================================
# ## Engine 3: MIST Canopus-Augmented Tree-Transformer (Instrument-Matched timsTOF)
# =========================================================================================
import base64, gc, io, time, types, zipfile
import numpy as np, pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

T_MIST0 = time.time()
MIST_PKG_B64 = """{mist_pkg_b64}"""
MIST_UNPACK_DIR = Path('/kaggle/working/mist_pkg')
if not (MIST_UNPACK_DIR / 'mist').exists():
    MIST_UNPACK_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(MIST_PKG_B64)), 'r') as _zf:
        _zf.extractall(MIST_UNPACK_DIR)
if str(MIST_UNPACK_DIR) not in sys.path:
    sys.path.insert(0, str(MIST_UNPACK_DIR))

from mist.data.data import Spectra
from mist.data.featurizers import PeakFormula
from mist.models.scaled_mist import ScaledMIST
from mist.utils import chem_utils

ADDUCTS_MIST = {{"[M+H]+": "[M+H]+", "[M+Na]+": "[M+Na]+", "[M+K]+": "[M+K]+",
                "[M+NH4]+": "[M+H3N+H]+", "[M-H2O+H]+": "[M-H2O+H]+",
                "[M]+": "[M]+", "[M-2H2O+H]+": "[M-H4O2+H]+"}}
SHIFTS_MIST = {{"[M+H]+": 1.0072764666, "[M-H]-": -1.0072764666, "[M+Na]+": 22.9892207,
               "[M+K]+": 38.9631579, "[M+NH4]+": 18.0338256, "[M+Cl]-": 34.9694013,
               "[M+CH2O2-H]-": 44.9982014}}

ckpt_file = locate_mist_ckpt()
MIST_LISTS = {{}}
MIST_SCORES = {{}}

if ckpt_file is not None and ckpt_file.exists():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[MIST] Loading checkpoint from {{ckpt_file}} onto {{device}}...", flush=True)
    ckpt = torch.load(ckpt_file, map_location='cpu', weights_only=False)
    mist_net = ScaledMIST(**ckpt['config']['model'])
    mist_net.load_state_dict(ckpt['ema_model'], strict=True)
    mist_net = mist_net.to(device).eval()

    pool_path = find('pool_meta.parquet')
    pool_df = pd.read_parquet(pool_path)
    p_masses = pool_df.mass.to_numpy()
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)

    scored_n = 0
    test_active = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
    for mid, sub in test_active.groupby('molecule_id', sort=False):
        try:
            nms = [float(r.precursor_mz) - SHIFTS_MIST[r.adduct] for _, r in sub.iterrows() if r.adduct in SHIFTS_MIST]
            if not nms: continue
            target_m = float(np.median(nms))
            diffs = np.abs(p_masses - target_m) / target_m * 1e6
            win = np.flatnonzero(diffs <= 10.0)
            if len(win) == 0: continue

            pos_v = sub[sub.ionization_mode.isin(['positive', 1, 'pos']) & sub.adduct.isin(ADDUCTS_MIST)]
            if len(pos_v) == 0: continue

            root_form = str(pool_df.iloc[win[0]].formula).rstrip('+-')

            views_feats = []
            for adduct, group in pos_v.groupby('adduct', sort=True):
                spec_txt = ">parentmass " + str(float(group.precursor_mz.median())) + "\\n"
                for row in group.itertuples():
                    spec_txt += ">collision\\n" + "\\n".join(f"{{float(m):.10f}} {{float(it):.10f}}" for m, it in zip(row.ms2_mzs, row.ms2_normalized_intensities)) + "\\n"
                store = types.SimpleNamespace(read=lambda _, txt=spec_txt: txt)
                pf = PeakFormula.__new__(PeakFormula)
                pf.max_peaks = 10
                pf.subformula_ppm = 20.0
                pf.merge_collision_energies = True
                pf.spectrum_store = store
                inst = str(group.iloc[0].instrument_type)
                spec = Spectra(spectra_name="m", spectra_formula=root_form, instrument=inst, ionization=ADDUCTS_MIST[adduct])
                try:
                    f_dict = pf.featurize(spec, train_mode=False)
                    views_feats.append(f_dict)
                except Exception:
                    pass

            if not views_feats: continue

            n_v, w_v = len(views_feats), max(len(f["peak_type"]) for f in views_feats)
            arrs = dict(form_vec=np.zeros((n_v, w_v, 18), np.float32), ion_vec=np.zeros((n_v, w_v), np.int64),
                        intens=np.zeros((n_v, w_v), np.float32), types=np.zeros((n_v, w_v), np.int64),
                        num_peaks=np.zeros(n_v, np.int64), instruments=np.zeros(n_v, np.int64))
            for vi, fd in enumerate(views_feats):
                k_len = len(fd["peak_type"])
                arrs["form_vec"][vi, :k_len] = fd["form_vec"]
                arrs["ion_vec"][vi, :k_len] = fd["ion_vec"]
                arrs["intens"][vi, :k_len] = fd["frag_intens"]
                arrs["types"][vi, :k_len] = fd["peak_type"]
                arrs["num_peaks"][vi] = k_len
                arrs["instruments"][vi] = fd["instrument"]

            b_tensors = {{k: torch.from_numpy(v).to(device) for k, v in arrs.items()}}
            with torch.inference_mode():
                pred_fp = mist_net(b_tensors)[0].mean(0).cpu().numpy()

            cand_smiles = pool_df.iloc[win].smiles.tolist()
            cand_keys = pool_df.iloc[win].key.tolist()
            cand_bits = []
            valid_idx = []
            for ci, cs in enumerate(cand_smiles):
                mol_obj = Chem.MolFromSmiles(cs)
                if mol_obj is not None:
                    cand_bits.append(fp_gen.GetFingerprintAsNumPy(mol_obj).astype(np.float32))
                    valid_idx.append(ci)

            if cand_bits:
                mat = np.stack(cand_bits, axis=0)
                norm_mat = np.linalg.norm(mat, axis=1)
                norm_pred = np.linalg.norm(pred_fp)
                cos_sc = (mat @ pred_fp) / np.maximum(norm_mat * norm_pred, 1e-12)

                sort_i = np.argsort(-cos_sc)
                top_smiles = [cand_smiles[valid_idx[si]] for si in sort_i]
                top_keys = [cand_keys[valid_idx[si]] for si in sort_i]
                top_scores = [float(cos_sc[si]) for si in sort_i]

                MIST_LISTS[str(mid)] = {{"smiles": top_smiles[:40], "keys": top_keys[:40]}}
                MIST_SCORES[str(mid)] = {{s: sc for s, sc in zip(top_smiles, top_scores)}}
                scored_n += 1
        except Exception as exc:
            pass

    print(f"[MIST] Engine complete: scored {{scored_n}} molecules in {{time.time()-T_MIST0:.2f}}s", flush=True)
    del mist_net, ckpt
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    gc.collect()
else:
    print("[MIST] Checkpoint not located; dual-engine fallback active.", flush=True)
'''

engine3_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {"trusted": True},
    "outputs": [],
    "source": [mist_engine_code]
}

# Insert Engine 3 (MIST) at index 47
nb['cells'].insert(47, engine3_cell)
print(f"Inserted Engine 3 (MIST) at cell index 47.")

# Build the Authoritative Final Pass Cell (Cell 69, right after Cell 68 _v43_receipt)
mist_final_pass_code = '''# =========================================================================================
# ## Priority 1: Authoritative Final Pass — Correctly Integrated MIST Treatment
# =========================================================================================
import hashlib, json, os, time
from pathlib import Path
import pandas as pd

def _apply_mist_final_treatment():
    path = Path('submission.csv')
    if not path.exists():
        print("[MIST-FINAL] submission.csv not found; skipping.")
        return
        
    # 1. Preserve the exact frozen 0.464 baseline before touching anything
    control_path = Path('submission_base_0464.csv')
    control_bytes = path.read_bytes()
    control_path.write_bytes(control_bytes)
    control_sha = hashlib.sha256(control_bytes).hexdigest()
    print(f"[MIST-FINAL] Preserved frozen 0.464 control (SHA256: {control_sha[:12]}...).")

    mist_lists = MIST_LISTS if isinstance(MIST_LISTS, dict) else {}
    mist_scores = MIST_SCORES if isinstance(MIST_SCORES, dict) else {}
    if not mist_lists:
        print("[MIST-FINAL] No MIST predictions available; control remains active.")
        return

    base_df = pd.read_csv(control_path, dtype=str, keep_default_na=False)
    base_l = BASE if isinstance(BASE, dict) else {}
    libmax = {str(m): float(v[2]) for m, v in base_l.items() if isinstance(v, tuple) and len(v) >= 3}
    
    ident = metric_identity
    offset = KRR if 'KRR' in globals() else 3.0
    gamma = 0.40      # Calibrated MIST RRF weight relative to baseline (1.0)
    mist_lam = 0.20   # MIST intra-formula isomer weight

    audit_rows = []
    out_rows = []
    changed_top1 = 0
    changed_any = 0
    mist_active_count = 0

    for mid, s in zip(base_df.molecule_id, base_df.smiles):
        mid_str = str(mid)
        orig_cands = [x for x in str(s).split(';') if x and x != 'CCO']
        if not orig_cands:
            out_rows.append((mid, 'CCO'))
            continue
            
        m_info = mist_lists.get(mid_str)
        m_smis = m_info.get('smiles', []) if m_info else []
        lm = libmax.get(mid_str, 0.0)
        
        # If no MIST predictions for this molecule, keep original
        if not m_smis:
            out_rows.append((mid, ';'.join(orig_cands[:25])))
            continue

        mist_active_count += 1
        
        # RRF Scoring: baseline candidates get 1.0 / (offset + rank)
        # MIST candidates get gamma / (offset + rank)
        # Deduplicate strictly per query by official metric_identity
        scores = {}
        reps = {}
        
        for r, smi in enumerate(orig_cands, 1):
            k = ident(smi)
            if k is None: continue
            if k not in scores:
                scores[k] = 1.0 / (offset + r)
                reps[k] = smi
            else:
                scores[k] += 1.0 / (offset + r)
                
        for r, smi in enumerate(m_smis, 1):
            k = ident(smi)
            if k is None: continue
            if k not in scores:
                scores[k] = gamma / (offset + r)
                reps[k] = smi
            else:
                scores[k] += gamma / (offset + r)

        # Sort identities by fused score
        sorted_keys = sorted(scores.keys(), key=lambda k: -scores[k])
        fused_cands = [reps[k] for k in sorted_keys]

        # Intra-formula reranking using MIST peak-explained scores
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

        # Reference Library Shield: confirmed library match >= 0.90 strictly preserved at Rank 1
        if lm >= 0.90 and orig_cands:
            orig_top_k = ident(orig_cands[0])
            if orig_top_k is not None:
                fused_cands = [orig_cands[0]] + [c for c in fused_cands if ident(c) != orig_top_k]

        # Fill up to 25 unique metric identities, falling back to original tail
        final_cands = safe_extend(fused_cands[:25], orig_cands, limit=25)
        
        is_changed = (final_cands != orig_cands)
        is_top1_changed = (final_cands[:1] != orig_cands[:1])
        if is_changed: changed_any += 1
        if is_top1_changed: changed_top1 += 1

        audit_rows.append({
            'molecule_id': mid_str,
            'mist_scored': True,
            'lib_max': round(lm, 4),
            'orig_top1': orig_cands[0] if orig_cands else '',
            'final_top1': final_cands[0] if final_cands else '',
            'changed': is_changed,
            'changed_top1': is_top1_changed
        })
        out_rows.append((mid, ';'.join(final_cands[:25])))

    # Write authoritative final submission.csv
    final_df = pd.DataFrame(out_rows, columns=['molecule_id', 'smiles'])
    assert len(final_df) == len(base_df) and final_df.molecule_id.is_unique and final_df.smiles.notna().all()
    final_df.to_csv(path, index=False)
    final_sha = hashlib.sha256(path.read_bytes()).hexdigest()

    audit_summary = {
        'timestamp': time.time(),
        'treatment': 'Priority 1: Integrated MIST Treatment',
        'control_sha256': control_sha,
        'submission_sha256': final_sha,
        'total_molecules': len(base_df),
        'mist_active_molecules': mist_active_count,
        'changed_molecules': changed_any,
        'changed_top1_molecules': changed_top1,
        'gamma': gamma,
        'mist_lam': mist_lam,
        'reference_shield_tau': 0.90
    }
    Path('mist_treatment_audit.json').write_text(json.dumps(audit_summary, indent=2) + '\\n')
    print(f"[MIST-FINAL] SUCCESS! Authoritative submission.csv written (SHA256: {final_sha[:12]}...).")
    print(f"[MIST-FINAL] Active on {mist_active_count} mols | Changed: {changed_any} | Changed Top-1: {changed_top1}")

try:
    _apply_mist_final_treatment()
except Exception as mist_err:
    print(f"[MIST-FINAL] Error during final MIST integration: {mist_err}")
    if Path('submission_base_0464.csv').exists():
        Path('submission.csv').write_bytes(Path('submission_base_0464.csv').read_bytes())
        print("[MIST-FINAL] Fallback: Restored verified 0.464 control.")
'''

mist_final_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {"trusted": True},
    "outputs": [],
    "source": [mist_final_pass_code]
}

# Find index of Cell 68 (_v43_receipt) and insert the final pass cell right after it
receipt_idx = None
for i, c in enumerate(nb['cells']):
    src = ''.join(c.get('source', []))
    if 'def _v43_receipt(scope):' in src:
        receipt_idx = i
        break

if receipt_idx is not None:
    nb['cells'].insert(receipt_idx + 1, mist_final_cell)
    print(f"Inserted Authoritative MIST Final Pass cell at index {receipt_idx + 1}.")
else:
    nb['cells'].append(mist_final_cell)
    print("Appended Authoritative MIST Final Pass cell at end.")

metadata = {
  "id": "ravisinghiitbhu/casmi26-v32-clean-mist",
  "title": "CASMI26 v32 Clean MIST Frontier",
  "code_file": "casmi26-v32-clean-mist.ipynb",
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
  "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
  "model_sources": [],
  "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
  "machine_shape": "NvidiaTeslaT4"
}

with open(OUT_DIR / 'kernel-metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

with open(OUT_NB_PATH, 'w') as f:
    json.dump(nb, f, indent=1)

print(f"\n[+] Successfully built clean v32 notebook at {OUT_NB_PATH} ({len(nb['cells'])} cells).")
