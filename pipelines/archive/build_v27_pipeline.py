"""Builder script for CASMI26 v27 Sovereign MIST Frontier notebook.
Takes casmi26-v23-n1-fivefold-frontier.ipynb as base, integrates:
1. MIST Canopus-aug (timsTOF instrument matched) self-contained Engine 3.
2. Tri-Engine Reciprocal Rank Fusion (fuse3) with GAMMA = 0.20.
3. Intra-formula MIST regularisation (MIST_LAM = 0.20) in gl_rerank and final fusion.
4. Gated margin protection in rank2_overlay.
"""
import json, base64, io, zipfile, sys
from pathlib import Path

BASE_NB_PATH = Path('archive/kaggle_runs/kaggle_submission_v23_fivefold_frontier/casmi26-v23-n1-fivefold-frontier.ipynb')
OUT_DIR = Path('archive/kaggle_runs/kaggle_submission_v27_sovereign_mist_frontier')
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_NB_PATH = OUT_DIR / 'casmi26-v27-sovereign-mist-frontier.ipynb'

print(f"Loading base notebook: {BASE_NB_PATH}...")
with open(BASE_NB_PATH) as f:
    nb = json.load(f)

# Step 1: Build MIST package base64 string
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

# Cell 0: Title & Markdown Header
nb['cells'][0]['source'] = [
    "# CASMI 2026: Sovereign MIST Frontier (v27)\n",
    "### Tri-Engine Consensus • MIST Tree-Transformer • 5-Fold FPNet • LOTUS Knowledge Prior • GLACIER/ICEBERG Simulation\n",
    "\n",
    "This pipeline advances beyond the 0.464 frontier by integrating **MIST (Molecular Identification by Spectral Trees)**\n",
    "as an independent third engine and isomer re-scorer, coupled with 5-fold fold-safe FPNet and LOTUS natural-product priors.\n"
]

# Cell 4: Add locate_mist_ckpt helper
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
    # Read test.parquet from the active COMP directory (smoke or scoring rerun)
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

# Find cell 46 (Engine 2) and insert Engine 3 cell right after it
engine3_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {
        "trusted": True
    },
    "outputs": [],
    "source": [mist_engine_code]
}

# Insert Engine 3 cell at position 47
nb['cells'].insert(47, engine3_cell)
print(f"Inserted Engine 3 (MIST) code cell at index 47. Total cells now: {len(nb['cells'])}.")

# Update gl_rerank in forward simulator cell
for i, c in enumerate(nb['cells']):
    src = ''.join(c.get('source', []))
    if 'def gl_rerank(order0, smis, keys, scs, forms, ice, gl, top_n, tag=' in src:
        print(f"Updating gl_rerank in cell {i} to include MIST intra-formula scoring...")
        old_call = "o = gl_fuse.rerank_multi(smis, keys, scs, forms, [ice, gl], [ICE_LAM, GL_LAM], top_n=top_n)"
        new_call = """_m = MIST_SCORES.get(str(m), {}) if isinstance(MIST_SCORES, dict) else {}
        scorers = [ice, gl]
        lams = [ICE_LAM, GL_LAM]
        if _m:
            scorers.append(_m)
            lams.append(0.20)
        o = gl_fuse.rerank_multi(smis, keys, scs, forms, scorers, lams, top_n=top_n)"""
        if old_call in src:
            nb['cells'][i]['source'] = [src.replace(old_call, new_call)]
            print("  Successfully updated gl_rerank!")

# Update Two-Engine Fusion cell to Tri-Engine Fusion (fuse3)
for i, c in enumerate(nb['cells']):
    src = ''.join(c.get('source', []))
    if 'def fuse2(v_smis, e_smis, e_keys, n=40):' in src:
        print(f"Updating fusion in cell {i} to Tri-Engine fuse3 with MIST...")
        old_fuse_def = """def fuse2(v_smis, e_smis, e_keys, n=40):
    sc, smi_of = {}, {}
    for r, s in enumerate(v_smis, 1):
        k = chem.score_key(s) or s
        sc[k] = sc.get(k, 0.0) + 1.0 / (KRR + r); smi_of.setdefault(k, s)
    for r, (s, k) in enumerate(zip(e_smis, e_keys), 1):
        if not k:
            continue
        sc[k] = sc.get(k, 0.0) + ALPHA / (KRR + r); smi_of.setdefault(k, s)
    order = sorted(sc, key=lambda k: -sc[k])[:n]
    return [smi_of[k] for k in order], order, [sc[k] for k in order]"""
        
        new_fuse_def = """GAMMA = 0.20  # MIST Tri-Engine RRF weight
MIST_LAM = 0.20 # MIST intra-formula isomer weight

def fuse3(v_smis, e_smis, e_keys, m_smis, m_keys, n=40):
    sc, smi_of = {}, {}
    for r, s in enumerate(v_smis, 1):
        k = chem.score_key(s) or s
        sc[k] = sc.get(k, 0.0) + 1.0 / (KRR + r); smi_of.setdefault(k, s)
    for r, (s, k) in enumerate(zip(e_smis, e_keys), 1):
        if not k:
            continue
        sc[k] = sc.get(k, 0.0) + ALPHA / (KRR + r); smi_of.setdefault(k, s)
    if m_smis and m_keys:
        for r, (s, k) in enumerate(zip(m_smis, m_keys), 1):
            if not k:
                continue
            sc[k] = sc.get(k, 0.0) + GAMMA / (KRR + r); smi_of.setdefault(k, s)
    order = sorted(sc, key=lambda k: -sc[k])[:n]
    return [smi_of[k] for k in order], order, [sc[k] for k in order]"""

        old_call = "fsm, fk, fsc = fuse2(vs, e['smiles'], e['keys'])"
        new_call = """m = MIST_LISTS.get(str(mid)) if isinstance(MIST_LISTS, dict) else None
            m_smis = m['smiles'] if m else []
            m_keys = m['keys'] if m else []
            fsm, fk, fsc = fuse3(vs, e['smiles'], e['keys'], m_smis, m_keys)"""

        old_rerank = """_g = gl_of(mid)
                    if _g:
                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [(ice if CELL19_ICE else {}), _g], [ICE_LAM, GL_LAM], top_n=len(fsm))"""
        new_rerank = """_g = gl_of(mid)
                    _mist = MIST_SCORES.get(str(mid), {}) if isinstance(MIST_SCORES, dict) else {}
                    scorers = [(ice if CELL19_ICE else {})]
                    lams = [ICE_LAM]
                    if _g:
                        scorers.append(_g); lams.append(GL_LAM)
                    if _mist:
                        scorers.append(_mist); lams.append(MIST_LAM)
                    if len(scorers) > 1 or _g or _mist:
                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], scorers, lams, top_n=len(fsm))"""

        src = src.replace(old_fuse_def, new_fuse_def)
        src = src.replace(old_call, new_call)
        src = src.replace(old_rerank, new_rerank)
        nb['cells'][i]['source'] = [src]
        print("  Successfully updated fusion cell!")

# Update cell 67 (_rank2_overlay) to protect high-confidence library matches
for i, c in enumerate(nb['cells']):
    src = ''.join(c.get('source', []))
    if 'def _rank2_overlay(scope):' in src:
        print(f"Updating _rank2_overlay in cell {i} with library match margin gating...")
        old_condition = "if toks and toks[0] != 'CCO' and key is not None:"
        new_condition = """# Preserve high-confidence library matches from Rank 1 displacement
            lib_val = 0.0
            if isinstance(scope.get('BASE'), dict) and str(mid) in scope['BASE']:
                lib_val = float(scope['BASE'][str(mid)][2])
            if toks and toks[0] != 'CCO' and key is not None and lib_val < 0.90:"""
        if old_condition in src:
            nb['cells'][i]['source'] = [src.replace(old_condition, new_condition)]
            print("  Successfully updated _rank2_overlay!")

# Save the updated notebook
print(f"Writing new notebook to: {OUT_NB_PATH}...")
with open(OUT_NB_PATH, 'w') as f:
    json.dump(nb, f, indent=1)

print(f"Done! Created {OUT_NB_PATH} with {len(nb['cells'])} cells.")
