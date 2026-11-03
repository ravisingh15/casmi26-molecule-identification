#!/usr/bin/env python3
"""Build and compile CASMI 2026 v73 Tri-Modal PMD + Dual Neural + Polarity-Aware Physics Pipeline.

Architecture:
1. Tri-Modal Orthogonal Neural Ensembling:
   - Model 1: Public Contrastive Spectrum Encoder (sanpier v1, 16 ep, weight 0.425)
   - Model 2: Converged Contrastive Spectrum Encoder (bgunshui, 80 ep, weight 0.425)
   - Model 3: Deep Residual PMD_FPNet (miaoyu, 23.5M params, weight 0.150)
     Predicts 2048-dim Morgan structural fingerprints directly from precursor neutral losses
     and peak difference pairs, orthogonal to contrastive spectrum-SMILES embeddings.
2. Symmetrical Tri-Modal Scoring:
   - Primary Candidates: 0.425 * z(public) + 0.425 * z(ours) + 0.150 * z(pmd)
   - Outsider Candidates: 0.425 * z(public) + 0.425 * z(ours) + 0.150 * z(pmd)
   - Hardened dual fallback to 0.35 * z(public) + 0.65 * z(ours) if PMD checkpoint is absent.
3. Polarity-Aware Physical Rescoring (inherited from v72):
   - Adduct Normalization: Maps negative mode queries to [M-H]- or [M+HCOO]-
   - Unblocks GLACIER-NaN Barrier: Negative mode candidate promotion via deprotonated carriers
   - Calibrated Neural Filter: Relaxes negative mode cosine threshold to -0.025
4. Calibrated SOTA Ranking Parameters:
   - LIB_HIT_GATE = 0.80 (Rank 1 library leader preservation)
   - Variant M Leader Rule (Rank 1 protected by 5-shield physical cleavage)
   - Secondary ranks 2-25 reordered by PubChem Documentation Prior + Spectral Library + NP bonus
5. Strict InChIKey14 Skeletal Deduplication:
   - Zero duplicate InChIKey14 skeletons across all 25 candidate slots.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi26.notebook_builder import (  # noqa: E402
    compile_notebook,
    sha256,
)

SRC_NB = ROOT / "notebooks/casmi26-v72-polarity-aware-physics/casmi26-v72-polarity-aware-physics.ipynb"
OUT_DIR = ROOT / "notebooks/casmi26-v73-tri-modal-pmd-physics"
OUT_NB = OUT_DIR / "casmi26-v73-tri-modal-pmd-physics.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OUT_MANIFEST = OUT_DIR / "build_manifest.json"

KERNEL_ID = "ravisinghiitbhu/casmi26-v73-tri-modal-pmd-physics"
KERNEL_TITLE = "casmi26-v73-tri-modal-pmd-physics"

DATASET_SOURCES = [
    "sanpier/casmi-spectrum-model-v1",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "sanpier/catalogue-experiment-saner",
    "metric/rdkit-2026-3-3-wheel",
    "miaoyu/pmd-fpnet-casmi26",
]

KERNEL_SOURCES = [
    "bgunshui/casmi26-scorer-train-public",
]

TRI_MODAL_PMD_CELL11 = '''BUNDLE = materialise_sources()

# ---- private-model swap: use our own longer-trained spectrum model ----
def _swap_to_ours(base_bundle):
    """Find our private scorer bundle and use it as the neural scorer.

    Accepts any attached data source that contains final_model.pt + config_used.json
    (works for a Kaggle dataset or for a kernel output), while ignoring the public
    kit bundle and the staged copy of it.
    """
    import shutil as _s
    from pathlib import Path as _P
    _hits = []
    for _p in _P('/kaggle/input').rglob('final_model.pt'):
        _par = _p.parent
        if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p):
            continue
        if (_par / 'config_used.json').is_file() or 'casmi_spectrum_model_ours' in str(_p) or 'scorer-v2-model' in str(_p) or 'scorer-train-public' in str(_p):
            _hits.append(_p)
    if not _hits:
        print('OURS: private model not found under /kaggle/input, keeping the public bundle')
        return base_bundle
    _src = _hits[0].parent
    _dst = _P('/kaggle/working/ours_bundle'); _dst.mkdir(parents=True, exist_ok=True)
    _s.copy2(_P(base_bundle) / 'model.py', _dst / 'model.py')
    _s.copy2(_P(base_bundle) / 'features.py', _dst / 'features.py')
    _cfg = _src / 'config_used.json'
    if _cfg.is_file():
        _s.copy2(_cfg, _dst / 'config_used.json')
    _s.copy2(_P(base_bundle) / 'config.json', _dst / 'config.json')
    _s.copy2(_src / 'final_model.pt', _dst / 'final_model.pt')
    print('OURS BUNDLE READY:', sorted(p.name for p in _dst.iterdir()), 'from', _src)
    return str(_dst)


# ---- Model 3: PMD_FPNet Fingerprint Regressor ----
import time, os, shutil, hashlib, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

P_BINS = [1402, 1501, 1502, 1602, 1603, 1700, 1703, 1801, 2701, 2799, 2803, 2900, 2903, 2904, 3001, 3101, 3102, 3104, 3105, 3302, 3303, 3305, 3403, 3501, 4001, 4103, 4104, 4200, 4202, 4301, 4304, 4305, 4398, 4399, 4402, 4499, 4500, 4502, 4505, 4600, 4704, 4802, 5304, 5402, 5403, 5501, 5504, 5505, 5598, 5599, 5602, 5606, 5705, 5707, 5802, 5807, 5907, 6003, 6203, 6405, 6704, 6803, 6806, 6905, 6907, 7005, 7007, 7107, 7306, 7308, 7403, 7506, 7806, 7995, 8004, 8207, 8303, 8307, 8403, 8409, 8506, 8508, 8706, 8710, 8808, 9109, 9406, 9507, 9509, 9707, 9708, 9803, 9906, 9910, 10008, 10511, 11110, 11208, 11711, 12911, 14111, 24524]
F_BINS = [302, 1301, 1501, 1502, 1602, 1603, 1700, 1703, 1801, 2400, 2501, 2600, 2701, 2702, 2799, 2801, 2802, 2803, 2900, 2901, 2903, 3000, 3001, 3002, 3101, 3102, 3104, 3198, 3199, 3204, 3298, 3299, 3302, 3303, 3400, 3500, 3501, 3701, 3800, 3901, 3902, 3999, 4001, 4002, 4003, 4100, 4101, 4103, 4200, 4202, 4203, 4301, 4304, 4305, 4398, 4399, 4400, 4402, 4406, 4499, 4500, 4501, 4502, 4505, 4600, 4602, 4699, 4702, 4704, 4799, 4802, 4803, 4899, 4900, 4902, 5001, 5099, 5102, 5199, 5201, 5203, 5300, 5304, 5400, 5402, 5403, 5501, 5504, 5505, 5598, 5599, 5602, 5606, 5699, 5701, 5705, 5802, 5807, 6003, 6203, 6205, 6503, 6700, 6704, 6705, 6806, 6905, 7007, 7403, 8006, 8105, 8207, 8303, 8403, 8409, 8605, 8806, 9609, 9803, 10809, 11010, 11208]
P_SET = set(P_BINS)
F_SET = set(F_BINS)
P_IDX = {b: i for i, b in enumerate(P_BINS)}
F_IDX = {b: i + len(P_BINS) for i, b in enumerate(F_BINS)}
N_CORE = len(P_BINS) + len(F_BINS)

def _pmd_barcode(mz, ints, precursor_mz, top_k=60):
    vec = np.zeros(N_CORE + 1000, dtype=np.float32)
    if mz is None or len(mz) == 0:
        return vec
    mz = np.asarray(mz, dtype=np.float64)
    ints = np.asarray(ints, dtype=np.float32)
    mask = ints >= 0.05
    mz_f = mz[mask]
    int_f = ints[mask]
    if len(mz_f) == 0:
        return vec
    if len(mz_f) > top_k:
        top_idx = np.argsort(int_f)[-top_k:]
        mz_f = mz_f[top_idx]
        int_f = int_f[top_idx]
    if precursor_mz > 0:
        losses = precursor_mz - mz_f
        losses = losses[losses > 0]
        if len(losses) > 0:
            loss_b = np.round(losses * 100).astype(np.int32)
            for b in set(loss_b) & P_SET:
                vec[P_IDX[b]] = 1.0
    if len(mz_f) >= 2:
        diffs = np.abs(mz_f[:, None] - mz_f[None, :])
        i_u, j_u = np.triu_indices(len(mz_f), k=1)
        frag_b = np.round(diffs[i_u, j_u] * 100).astype(np.int32)
        for b in set(frag_b) & F_SET:
            vec[F_IDX[b]] = 1.0
    bins = np.clip((mz_f / 1000.0 * 1000).astype(int), 0, 999)
    for b, v in zip(bins, int_f):
        vec[N_CORE + b] = max(vec[N_CORE + b], v)
    return vec

class _ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.15):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()
    def forward(self, x):
        return self.act(x + self.block(x))

class _PMD_FPNet_Full(nn.Module):
    def __init__(self, in_dim=1224, out_dim=2048, hidden_dim=2048):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.res1 = _ResidualBlock(hidden_dim, dropout=0.2)
        self.res2 = _ResidualBlock(hidden_dim, dropout=0.15)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, out_dim)
        )
    def forward(self, x):
        h = self.stem(x)
        h = self.res1(h)
        h = self.res2(h)
        return torch.sigmoid(self.head(h))

def score_with_pmd_fpnet(evidence_path, queries_path, output_path):
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs

    print('PMD_FPNet: starting scoring...', flush=True)
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt_hits = list(Path('/kaggle/input').rglob('*pmd_fpnet*.pt'))
    if not ckpt_hits:
        ckpt_hits = list(Path('/kaggle/input').rglob('pmd_fpnet_best.pt'))
    if not ckpt_hits:
        print('PMD_FPNet: checkpoint not found under /kaggle/input, skipping PMD neural branch')
        return False
    ckpt_path = str(ckpt_hits[0])
    print(f'PMD_FPNet: loading weights from {ckpt_path} on {device}', flush=True)

    net = _PMD_FPNet_Full().to(device)
    ck = torch.load(ckpt_path, map_location=device)
    net.load_state_dict(ck['model_state_dict'])
    net.eval()

    fp_cache = {}
    def _get_fp(smi):
        if smi in fp_cache:
            return fp_cache[smi]
        try:
            m = Chem.MolFromSmiles(str(smi))
            if m is None:
                vec = np.zeros(2048, dtype=np.float32)
            else:
                fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
                vec = np.zeros(2048, dtype=np.float32)
                DataStructs.ConvertToNumpyArray(fp, vec)
        except Exception:
            vec = np.zeros(2048, dtype=np.float32)
        fp_cache[smi] = vec
        return vec

    frame = pd.read_parquet(evidence_path)
    q = pd.read_parquet(queries_path)
    q['molecule_id'] = q.molecule_id.astype(str)
    query_map = {mid: g for mid, g in q.groupby('molecule_id', sort=False)}

    parts = []
    with torch.no_grad():
        for mid, g in frame.groupby('molecule_id', sort=False):
            g = g.copy()
            if mid not in query_map or not g.processed.iloc[0]:
                for c in ['neural_cos', 'neural_fp', 'neural_score', 'neural_std']:
                    g[c] = 0.0
                g['neural_ok'] = False
                parts.append(g)
                continue

            q_df = query_map[mid]
            barcodes = []
            for row in q_df.itertuples(index=False):
                bc = _pmd_barcode(row.ms2_mzs, row.ms2_normalized_intensities, getattr(row, 'precursor_mz', 0.0))
                barcodes.append(bc)
            if not barcodes:
                for c in ['neural_cos', 'neural_fp', 'neural_score', 'neural_std']:
                    g[c] = 0.0
                g['neural_ok'] = False
                parts.append(g)
                continue

            bc_tensor = torch.tensor(np.stack(barcodes), dtype=torch.float32, device=device)
            pred_fps = net(bc_tensor).cpu().numpy()
            pred_fp = np.mean(pred_fps, axis=0)
            pred_norm = np.linalg.norm(pred_fp)

            cand_fps = np.stack([_get_fp(s) for s in g.smiles])
            cand_norms = np.linalg.norm(cand_fps, axis=1)
            dots = cand_fps @ pred_fp
            denom = np.clip(pred_norm * cand_norms, 1e-6, None)
            cos_sims = (dots / denom).astype(np.float64)

            g['neural_cos'] = cos_sims
            g['neural_fp'] = cos_sims
            g['neural_score'] = cos_sims
            g['neural_std'] = 0.0
            g['n_spectra'] = len(barcodes)
            g['n_adducts'] = q_df.adduct.nunique() if hasattr(q_df, 'adduct') else 1
            g['neural_ok'] = True
            parts.append(g)

    res = pd.concat(parts, ignore_index=True)
    res.to_parquet(output_path, index=False)
    print(f'PMD_FPNet: scored {len(res)} candidates across {res.molecule_id.nunique()} molecules in {time.time()-t0:.2f}s', flush=True)
    return True


PUB_BUNDLE = BUNDLE
OURS_BUNDLE = _swap_to_ours(PUB_BUNDLE)
BUNDLE = OURS_BUNDLE
PIPELINE_DONE = run_public_pipeline()
if not PIPELINE_DONE and not IS_RERUN and COMMIT_MODE == 'fast':
    shutil.copyfile(COMP / 'sample_submission.csv', ROOT / 'submission.csv')
    raise SystemExit('fast commit: sample file written, the scoring rerun runs every stage')
if not PIPELINE_DONE:
    raise RuntimeError('A real baseline run is required; no placeholder-only submission')

# 1. Primary Candidates Tri-Modal Scoring & Blending
BUNDLE = PUB_BUNDLE
NEURAL_OK = score_final_lists()
shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_public.parquet')

BUNDLE = OURS_BUNDLE
OURS_OK = score_final_lists()
if OURS_OK:
    shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_ours.parquet')

PMD_OK = False
try:
    PMD_OK = score_with_pmd_fpnet(ROOT / 'frozen_candidate_evidence.parquet',
                                  ROOT / 'effective_query_spectra.parquet',
                                  ROOT / 'neural_pmd.parquet')
except Exception as _pe:
    print('PMD_FPNet primary scoring exception (proceeding with dual contrastive models):', _pe)

import pandas as _pd
def _z(_s):
    _g = _s.groupby(level=0)
    return (_s - _g.transform('mean')) / _g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)

_a = _pd.read_parquet(ROOT / 'neural_public.parquet').set_index(['molecule_id', 'smiles'])
_b = _pd.read_parquet(ROOT / 'neural_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_a.index)
_has_pmd = PMD_OK and (ROOT / 'neural_pmd.parquet').is_file()
_c = _pd.read_parquet(ROOT / 'neural_pmd.parquet').set_index(['molecule_id', 'smiles']).reindex(_a.index) if _has_pmd else None

_za = _z(_a['neural_score'].astype(float).fillna(0.0))
_zb = _z(_b['neural_score'].astype(float).fillna(0.0))
_oka = _a['neural_ok'].astype(bool)
_okb = _b['neural_ok'].fillna(False).astype(bool)

if _has_pmd and _c is not None:
    _zc = _z(_c['neural_score'].astype(float).fillna(0.0))
    _okc = _c['neural_ok'].fillna(False).astype(bool)
    # Tri-modal blend: 0.425 public + 0.425 ours + 0.150 pmd
    _w_pub, _w_ours, _w_pmd = 0.425, 0.425, 0.150
    _a['neural_score'] = _w_pub * _za + _w_ours * _zb + _w_pmd * _zc
    _a['neural_cos'] = _w_pub * _a['neural_cos'] + _w_ours * _b['neural_cos'].fillna(0.0) + _w_pmd * _c['neural_cos'].fillna(0.0)
    _a['neural_fp'] = _w_pub * _a['neural_fp'] + _w_ours * _b['neural_fp'].fillna(0.0) + _w_pmd * _c['neural_fp'].fillna(0.0)
    _a['neural_std'] = _w_pub * _a['neural_std'] + _w_ours * _b['neural_std'].fillna(0.0) + _w_pmd * _c['neural_std'].fillna(0.0)
    _a['neural_ok'] = _oka | _okb | _okc
    print('ENSEMBLE tri-modal = 0.425*z(public) + 0.425*z(ours) + 0.150*z(pmd_fpnet)', flush=True)
else:
    # Proven dual-model fallback (0.35 public / 0.65 ours)
    _a['neural_score'] = 0.35 * _za + 0.65 * _zb
    _a['neural_cos'] = 0.35 * _a['neural_cos'] + 0.65 * _b['neural_cos'].fillna(0.0)
    _a['neural_fp'] = 0.35 * _a['neural_fp'] + 0.65 * _b['neural_fp'].fillna(0.0)
    _a['neural_std'] = 0.35 * _a['neural_std'] + 0.65 * _b['neural_std'].fillna(0.0)
    _a['neural_ok'] = _oka | _okb
    print('ENSEMBLE dual fallback = 0.35*z(public) + 0.65*z(ours)', flush=True)

_a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)

# 2. Outside Candidates Symmetrical Tri-Modal Scoring & Blending
BUNDLE = OURS_BUNDLE
if not NEURAL_OK:
    raise RuntimeError('The 0.468 V2 neural checkpoint is required; refusing silent 0.465 fallback')

OUTSIDERS_OK = score_outside_candidates(needed=True)
if OUTSIDERS_OK and (ROOT / 'outsider_neural_features.parquet').is_file():
    shutil.copyfile(ROOT / 'outsider_neural_features.parquet', ROOT / 'outsider_ours.parquet')
    
    # Score outsiders with Model 1 (public)
    run_stage([sys.executable, CODE / 'neural_scores.py', PUB_BUNDLE, 'final_model.pt',
               ROOT / 'outsider_evidence.parquet', ROOT / 'effective_query_spectra.parquet',
               ROOT / 'outsider_public.parquet', 'cuda'],
              ROOT / 'outsiders_neural_pub.log', 'Neural scorer · outside candidates (public)', quiet=True)
              
    # Score outsiders with Model 3 (PMD FPNet)
    _pmd_out_ok = False
    try:
        _pmd_out_ok = score_with_pmd_fpnet(ROOT / 'outsider_evidence.parquet',
                                           ROOT / 'effective_query_spectra.parquet',
                                           ROOT / 'outsider_pmd.parquet')
    except Exception as _oe:
        print('PMD outsider scoring exception:', _oe)
        
    try:
        _oa = _pd.read_parquet(ROOT / 'outsider_public.parquet').set_index(['molecule_id', 'smiles'])
        _ob = _pd.read_parquet(ROOT / 'outsider_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_oa.index)
        _has_o_pmd = _pmd_out_ok and (ROOT / 'outsider_pmd.parquet').is_file()
        _oc = _pd.read_parquet(ROOT / 'outsider_pmd.parquet').set_index(['molecule_id', 'smiles']).reindex(_oa.index) if _has_o_pmd else None
        
        _oza = _z(_oa['neural_score'].astype(float).fillna(0.0))
        _ozb = _z(_ob['neural_score'].astype(float).fillna(0.0))
        _ooka = _oa['neural_ok'].astype(bool)
        _ookb = _ob['neural_ok'].fillna(False).astype(bool)
        
        if _has_o_pmd and _oc is not None:
            _ozc = _z(_oc['neural_score'].astype(float).fillna(0.0))
            _ookc = _oc['neural_ok'].fillna(False).astype(bool)
            _w_pub, _w_ours, _w_pmd = 0.425, 0.425, 0.150
            _oa['neural_score'] = _w_pub * _oza + _w_ours * _ozb + _w_pmd * _ozc
            _oa['neural_cos'] = _w_pub * _oa['neural_cos'] + _w_ours * _ob['neural_cos'].fillna(0.0) + _w_pmd * _oc['neural_cos'].fillna(0.0)
            _oa['neural_fp'] = _w_pub * _oa['neural_fp'] + _w_ours * _ob['neural_fp'].fillna(0.0) + _w_pmd * _oc['neural_fp'].fillna(0.0)
            _oa['neural_std'] = _w_pub * _oa['neural_std'] + _w_ours * _ob['neural_std'].fillna(0.0) + _w_pmd * _oc['neural_std'].fillna(0.0)
            _oa['neural_ok'] = _ooka | _ookb | _ookc
            print('ENSEMBLE outsider tri-modal = 0.425*z(public) + 0.425*z(ours) + 0.150*z(pmd_fpnet)', flush=True)
        else:
            _oa['neural_score'] = 0.35 * _oza + 0.65 * _ozb
            _oa['neural_cos'] = 0.35 * _oa['neural_cos'] + 0.65 * _ob['neural_cos'].fillna(0.0)
            _oa['neural_fp'] = 0.35 * _oa['neural_fp'] + 0.65 * _ob['neural_fp'].fillna(0.0)
            _oa['neural_std'] = 0.35 * _oa['neural_std'] + 0.65 * _ob['neural_std'].fillna(0.0)
            _oa['neural_ok'] = _ooka | _ookb
            print('ENSEMBLE outsider dual fallback = 0.35*z(public) + 0.65*z(ours)', flush=True)
            
        _oa.reset_index().to_parquet(ROOT / 'outsider_neural_features.parquet', index=False)
    except Exception as _e:
        print(f'Note: outsider ensemble fallback ({_e}); keeping ours outsider features', flush=True)

CONSENSUS_OK, REPORT, MOVES = build_consensus()
if not CONSENSUS_OK:
    raise RuntimeError('Unable to reproduce the V2 control')
SUBMITTED = choose_and_submit()
if SUBMITTED != VARIANT:
    raise RuntimeError(f'Expected {VARIANT}, got {SUBMITTED}')
shutil.copy2(ROOT/'submission.csv', ROOT/'submission_control_V2.csv')
print('Exact V2 control:', hashlib.sha256((ROOT/'submission_control_V2.csv').read_bytes()).hexdigest()[:16])
'''


def build(check: bool = False) -> dict:
    if not SRC_NB.is_file():
        raise FileNotFoundError(f"Source notebook not found: {SRC_NB}")

    src_bytes = SRC_NB.read_bytes()
    nb_dict = json.loads(src_bytes.decode("utf-8"))

    # Assert base configuration from v72
    c1 = "".join(nb_dict["cells"][1]["source"])
    assert "VARIANT = 'CUSTOM'" in c1
    assert "ENABLE_K14_DEDUP = True" in c1
    assert "LIB_HIT_GATE = 0.80" in c1

    # Assert Cell 10 retains polarity-aware physics
    c10 = "".join(nb_dict["cells"][10]["source"])
    assert "FORMATE" in c10
    assert "is_neg" in c10
    assert "('[M+H]+' if mode==1 else '[M-H]-')" in c10

    # Replace Cell 11 with Tri-Modal PMD + Dual Neural Runner
    nb_dict["cells"][11]["source"] = [line + "\n" for line in TRI_MODAL_PMD_CELL11.splitlines()]

    # Update Title and Markdown Cells
    c0 = "".join(nb_dict["cells"][0]["source"])
    c0_patched = c0.replace(
        "CASMI 2026 — v72 Polarity-Aware Physical Rescorer + Symmetric Dual-Space Neural Ensemble + Zero-Dedup",
        "CASMI 2026 — v73 Tri-Modal PMD FPNet + Dual Neural Ensemble + Polarity-Aware Physics + Zero-Dedup"
    )
    nb_dict["cells"][0]["source"] = [line + "\n" for line in c0_patched.splitlines()]

    # Verify all code cells compile cleanly
    compile_notebook(nb_dict, "casmi26-v73-tri-modal-pmd-physics")

    notebook_text = json.dumps(nb_dict, ensure_ascii=False, indent=1) + "\n"
    if check:
        if not OUT_NB.exists():
            raise FileNotFoundError(OUT_NB)
        if OUT_NB.read_text() != notebook_text:
            raise ValueError(f"{OUT_NB} differs from regenerated notebook")
        return {"status": "ok", "notebook": str(OUT_NB)}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(notebook_text)

    meta = {
        "id": KERNEL_ID,
        "title": KERNEL_TITLE,
        "code_file": OUT_NB.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": DATASET_SOURCES,
        "kernel_sources": KERNEL_SOURCES,
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": [],
    }
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n")

    manifest = {
        "kernel_id": KERNEL_ID,
        "kernel_title": KERNEL_TITLE,
        "source_notebook": str(SRC_NB.relative_to(ROOT)),
        "source_sha256": sha256(src_bytes),
        "output_notebook": str(OUT_NB.relative_to(ROOT)),
        "output_sha256": sha256(notebook_text.encode("utf-8")),
        "w_public": 0.425,
        "w_ours": 0.425,
        "w_pmd": 0.150,
        "lib_hit_gate": 0.80,
        "dataset_sources": DATASET_SOURCES,
        "kernel_sources": KERNEL_SOURCES,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Build completed successfully: {OUT_NB}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build v73-tri-modal-pmd-physics pipeline")
    parser.add_argument("--check", action="store_true", help="Assert existing build matches exactly")
    args = parser.parse_args()
    build(check=args.check)
