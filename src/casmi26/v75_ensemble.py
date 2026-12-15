"""CASMI 2026 v75 Grandmaster Multi-Paradigm Ensemble & Stage-1 Pool Rescue Engine.

Designed to sit cleanly downstream of the v74 0.532 stack (or run standalone over any
submission.csv + test.parquet + assets):
  1. Stage-1 Full-Pool (+NP-Bank + e004 Overflow) Recall Rescue via BiEnc-5:
     Scores ALL +-10 ppm unique InChIKey-14 candidates in v2_pool + np_bank using 5 fast
     orthogonal bi-encoders (fpnet_full1, fe_D, dreamsfp_d3, em_fpformer, specconv),
     expanding each non-library molecule's slate from Top-25 up to Top-45 unique structures.
  2. Multi-Paradigm Stage-2 Scoring across 7 Orthogonal Model Families (~30 models) + ICE+GL:
     - F_BiEnc4: fpnet_full1, fe_D, dreamsfp_d3, c0nn1e_np4
     - F_Cos8:   Cosmorin 8-architecture neural ensemble
     - F_V10Ens: harrystalin_s9/s10, superallen_v10l, jn_v10
     - F_JNCross: jn_v7cp, jn_v11, jn_v7g_xinst, jn_v7x_xinst, jn_v9
     - F_Qingyu: specgraphx (w174, w193c), isorankx (s1, s2)
     - F_Phys:   physbreak_st, physbreak_col0, physbreak_lgb (+ npx_prior opt.)
     - F_CombDAG: rayk_v12a/b/c, rayk_rrkm, zjzdgrzh_v14
     - F_WRRF:   Family-balanced reliability-weighted reciprocal-rank fusion
  3. Zero-Leakage Calibrated Meta-Fusion + Polarity/Consensus Rank-1 Adjudication:
     Preserves strong base leaders on direct spectral library hits (lib_max >= 0.80)
     while rescuing missed truths and promoting consensus Rank-1 winners cleanly.
"""
from __future__ import annotations

from collections import defaultdict
import gc
import importlib.util
import json
import math
import os
import pathlib
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
pathlib.WindowsPath = pathlib.PosixPath


# ==============================================================================
# 1. Calibrated Zero-Leakage Ensemble & Adjudication Configuration
# ==============================================================================

# Verified via 5-fold OOF Plackett-Luce on Track B (408 unseen) + Track A (496)
FAMILY_MEMBER_WEIGHTS: Dict[str, Dict[str, float]] = {
    "F_Cos8": {
        "cos_em_fpformer": 0.19,
        "cos_specconv": 0.15,
        "cos_cross_attn": 0.10,
        "cos_isoset_crossattn": 0.07,
        "cos_molgraph_2d": 0.07,
        "cos_atompeak_bridge": 0.11,
        "cos_fragdiff_emformer": 0.21,
        "cos_fragdiff_bridge": 0.10,
    },
    "F_BiEnc4": {
        "fpnet_full1": 0.30,
        "fe_D_dreams": 0.22,
        "dreamsfp_d3": 0.33,
        "c0nn1e_np4": 0.15,
    },
    "F_V10Ens": {
        "harrystalin_s9": 0.38,
        "harrystalin_s10": 0.22,
        "superallen_v10l": 0.25,
        "jn_v10": 0.15,
    },
    "F_JNCross": {
        "jn_v7cp": 0.48,
        "jn_v11": 0.18,
        "jn_v7g_xinst": 0.16,
        "jn_v9": 0.12,
        "jn_v7x_xinst": 0.06,
    },
    "F_CombDAG": {
        "rayk_v12c": 0.25,
        "rayk_rrkm": 0.25,
        "rayk_v12a": 0.20,
        "rayk_v12b": 0.20,
        "zjzdgrzh_v14": 0.10,
    },
    "F_Qingyu": {
        "qingyu_sgx_w174": 0.45,
        "qingyu_sgx_w193c": 0.20,
        "qingyu_isorankx_1": 0.25,
        "qingyu_isorankx_2": 0.10,
    },
    "F_Phys": {
        "physbreak_st": 0.55,
        "physbreak_col0": 0.35,
        "physbreak_lgb": 0.10,
    },
}

WRRF_FAMILY_PRIOR: Dict[str, float] = {
    "F_Cos8": 0.18,
    "F_BiEnc4": 0.18,
    "F_V10Ens": 0.20,
    "F_CombDAG": 0.16,
    "F_JNCross": 0.12,
    "F_Qingyu": 0.06,
    "F_Phys": 0.10,
}

# Global balanced 8-family weights anchored to Track B Fam8 OOF + Track A ENP-CV
META_FAMILY_WEIGHTS: Dict[str, float] = {
    "F_BiEnc4": 0.26,
    "F_JNCross": 0.18,
    "F_Cos8": 0.14,
    "F_V10Ens": 0.14,
    "F_CombDAG": 0.10,
    "F_Phys": 0.09,
    "F_WRRF": 0.06,
    "F_Qingyu": 0.03,
}


# ==============================================================================
# 2. Numeric, Chemical Identity & Path Discovery Utilities
# ==============================================================================

def zvec(x: Sequence[float] | np.ndarray, valid: Optional[np.ndarray] = None) -> np.ndarray:
    """Zero-mean unit-std normalization over finite unmasked entries."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    ok = np.isfinite(arr) & (arr > -1e8)
    if valid is not None:
        ok = ok & np.asarray(valid, dtype=bool)
    if ok.sum() < 2:
        return np.zeros_like(arr, dtype=np.float64)
    sd = float(np.std(arr[ok]))
    if sd < 1e-8:
        return np.zeros_like(arr, dtype=np.float64)
    mu = float(np.mean(arr[ok]))
    out = np.zeros_like(arr, dtype=np.float64)
    out[ok] = (arr[ok] - mu) / sd
    return out


def weighted_rrf_cols(cols: Sequence[np.ndarray], weights: Sequence[float], k_rrf: float = 4.0) -> np.ndarray:
    """Family-balanced reliability-weighted reciprocal rank fusion, returned Z-scored."""
    if not cols:
        return np.zeros(0, dtype=np.float64)
    K = len(cols[0])
    if K == 0:
        return np.zeros(0, dtype=np.float64)
    acc = np.zeros(K, dtype=np.float64)
    wsum = 0.0
    for c, w in zip(cols, weights):
        if w <= 0.0:
            continue
        arr = np.asarray(c, dtype=np.float64)
        ok = np.isfinite(arr) & (arr > -1e8)
        if ok.sum() < 2:
            continue
        ranks = np.full(K, (K + 1) / 2.0, dtype=np.float64)
        idx = np.flatnonzero(ok)
        ord_i = np.argsort(-arr[ok], kind="stable")
        for pos, j in enumerate(ord_i):
            ranks[idx[j]] = float(pos)
        acc += float(w) / (k_rrf + ranks)
        wsum += float(w)
    if wsum <= 0.0:
        return np.zeros(K, dtype=np.float64)
    return zvec(acc / wsum)


def build_canon_ik14_fn() -> Callable[[str], Optional[str]]:
    """Return a cached tautomer-canonical stereo-stripped InChIKey-14 helper."""
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(64)
    te.SetMaxTransforms(64)
    cache: Dict[str, Optional[str]] = {}

    def canon_ik14(smi: str) -> Optional[str]:
        s = str(smi).strip()
        if not s:
            return None
        if s in cache:
            return cache[s]
        try:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                cache[s] = None
                return None
            Chem.RemoveStereochemistry(mol)
            cm = te.Canonicalize(mol)
            ik = Chem.MolToInchiKey(cm)
            res = ik[:14] if ik else None
        except Exception:
            res = None
        cache[s] = res
        return res

    return canon_ik14


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _find_first(
    roots: Sequence[Path],
    filename: str,
    must_contain: Optional[str] = None,
    avoid: Optional[str] = None,
) -> Optional[Path]:
    hits: List[Path] = []
    for r in roots:
        if not r.exists():
            continue
        for p in r.rglob(filename):
            if not p.is_file():
                continue
            sp = str(p)
            if must_contain and must_contain not in sp:
                continue
            if avoid and avoid in sp:
                continue
            hits.append(p)
    if not hits:
        return None
    hits.sort(key=lambda x: len(str(x)))
    return hits[0]


def discover_assets(search_roots: Sequence[Path]) -> Dict[str, Any]:
    """Locate all datasets, code kits, and model weights across search_roots."""
    roots = [Path(p) for p in search_roots]
    fp_bits = _find_first(roots, "fp_bits.npy", must_contain="v2") or _find_first(roots, "fp_bits.npy")
    v2_dir = fp_bits.parent if fp_bits else None
    np_bank = _find_first(roots, "natural_products_candidate_bank.parquet")
    fpnet6_py = _find_first(roots, "fpnet6.py")
    casmi_dir = fpnet6_py.parent.parent if fpnet6_py else None

    em_pt = _find_first(roots, "em_fpformer_v1.pt")
    cos_dir = em_pt.parent if em_pt else None

    dreams_pt = _find_first(roots, "dreamsfp_d3_full_s1.pt")
    dreams_dir = dreams_pt.parent if dreams_pt else None

    c0_pt = _find_first(roots, "final_model.pt", must_contain="np4") or _find_first(roots, "final_model.pt", must_contain="c0nn1e")
    c0_dir = c0_pt.parent if c0_pt else None

    v10_pt = _find_first(roots, "final_v10_fwdfrag.pt")
    v10_dir = v10_pt.parent if v10_pt else None
    v9_pt = _find_first(roots, "final_v9_fwdfrag.pt")
    v9_dir = v9_pt.parent if v9_pt else None
    v11_pt = _find_first(roots, "final_v11_isomercross.pt")
    v11_dir = v11_pt.parent if v11_pt else None
    v7cp_pt = _find_first(roots, "final_crossphys.pt")
    v7cp_dir = v7cp_pt.parent if v7cp_pt else None
    v7g_pt = _find_first(roots, "final_model.pt", must_contain="v7_g_xinst_final")
    v7x_pt = _find_first(roots, "final_model.pt", must_contain="v7_x_xinst_final")
    v7xi_dir = v7g_pt.parent.parent if v7g_pt else None

    sgx_py = _find_first(roots, "specgraphx_model.py")
    qingyu_dir = sgx_py.parent if sgx_py else None

    v12_py = _find_first(roots, "ms_gen_fwd_dag_v12.py")
    rayk_dir = v12_py.parent if v12_py else None

    pb_pt = _find_first(roots, "physbreak_v1_bundle.pt")
    zj_dir = pb_pt.parent if pb_pt else None

    return {
        "v2_dir": v2_dir,
        "fp_bits": fp_bits,
        "np_bank": np_bank,
        "casmi_dir": casmi_dir,
        "cos_dir": cos_dir,
        "dreams_dir": dreams_dir,
        "dreams_pt": dreams_pt,
        "fpnet_full1": _find_first(roots, "fpnet_full1.pt"),
        "fe_D": _find_first(roots, "fe_D.pt"),
        "c0_dir": c0_dir,
        "harrystalin_s9": _find_first(roots, "v10ours_s9.pt"),
        "harrystalin_s10": _find_first(roots, "v10ours_s10.pt"),
        "superallen_v10l": _find_first(roots, "v10l_full_l1_final.pt"),
        "v10_dir": v10_dir,
        "v10_pt": v10_pt,
        "v9_dir": v9_dir,
        "v9_pt": v9_pt,
        "v11_dir": v11_dir,
        "v11_pt": v11_pt,
        "v7cp_dir": v7cp_dir,
        "v7cp_pt": v7cp_pt,
        "v7xi_dir": v7xi_dir,
        "v7g_pt": v7g_pt,
        "v7x_pt": v7x_pt,
        "qingyu_dir": qingyu_dir,
        "rayk_dir": rayk_dir,
        "zj_dir": zj_dir,
        "pb_pt": pb_pt,
        "v14_pt": _find_first(roots, "final_v14_timsnp_dag.pt"),
    }


def _clear_mem(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def _parse_ce(ce_val) -> Tuple[float, float, float, float]:
    if ce_val is None:
        return 30.0, 0.0, 0.0, 0.0
    if isinstance(ce_val, (list, tuple, np.ndarray)):
        vals = [float(v) for v in ce_val if v is not None and np.isfinite(float(v))]
        if not vals:
            return 30.0, 0.0, 0.0, 0.0
        span = float(max(vals) - min(vals))
        return float(np.mean(vals)), 1.0, (1.0 if span > 1.0 else 0.0), span
    v = float(ce_val)
    if not np.isfinite(v) or v <= 0.0:
        return 30.0, 0.0, 0.0, 0.0
    return v, 1.0, 0.0, 0.0


# ==============================================================================
# 3. Stage-1 Full-Pool (+NP-Bank + Overflow) Recall Rescue via BiEnc-5
# ==============================================================================

def _build_fp_by_mol(
    mol_ids: Sequence[str],
    cands_by_mid: Dict[str, List[str]],
    fp_bits: np.ndarray,
    pool_row_by_smi: Dict[str, int],
    pool_fp: Optional[np.ndarray],
    extra_fps: Dict[str, Optional[np.ndarray]],
    chem_mod,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Optional[np.ndarray]]]:
    """Fast pool_fp.npy unpacking + lazy cached RDKit computation for extra SMILES."""
    nbits = len(fp_bits)
    needed_extra = {
        s for mid in mol_ids for s in cands_by_mid[mid]
        if s not in pool_row_by_smi and s not in extra_fps
    }
    for s in sorted(needed_extra):
        raw = chem_mod.raw_fingerprint(s)
        extra_fps[s] = raw[fp_bits].astype(np.float32) if raw is not None else None

    fp_by_mol: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for mid in mol_ids:
        smis = cands_by_mid[mid]
        K = len(smis)
        mat = np.zeros((K, nbits), dtype=np.float32)
        val = np.zeros(K, dtype=bool)
        if pool_fp is not None:
            pi = [j for j, s in enumerate(smis) if s in pool_row_by_smi]
            if pi:
                pr = [pool_row_by_smi[smis[j]] for j in pi]
                mat[pi] = np.unpackbits(np.asarray(pool_fp[pr]), axis=1)[:, :nbits].astype(np.float32)
                val[pi] = True
        for j, s in enumerate(smis):
            if not val[j]:
                vec = extra_fps.get(s)
                if vec is not None:
                    mat[j] = vec
                    val[j] = True
        fp_by_mol[mid] = (mat, val)
    return fp_by_mol, extra_fps


def _score_cos_em_or_conv(
    ckpt_path: Path,
    arch: str,
    n_adduct: int,
    mol_ids: Sequence[str],
    s_items, s_spans, m_items, m_spans,
    fp_by_mol: Dict[str, Tuple[np.ndarray, np.ndarray]],
    n5_mod,
    device: str,
    bs: int = 128,
) -> Dict[str, np.ndarray]:
    """Exact cell_41 clean weights: EM (0.45*fz + 0.55*emb) or SpecConv (0.40*fz + 0.60*emb)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    cfg["n_adduct"] = n_adduct
    cls = n5_mod.EMFPFormer if arch == "em" else n5_mod.SpecConvResNetFP
    model = cls(**cfg).to(device).eval()
    model.load_state_dict(ck["state_dict"])

    @torch.inference_mode()
    def _run_spec(items):
        if not items:
            return np.zeros((0, model.nbits), np.float32), np.zeros((0, model.emb_dim), np.float32)
        zs, embs = [], []
        for i in range(0, len(items), bs):
            chunk = items[i : i + bs]
            if arch == "em":
                z, emb, _ = model.encode_spectra(*n5_mod._collate_items(chunk, device))
            else:
                N = max(1, min(128, max((len(x["mz"]) for x in chunk), default=1)))
                mz = np.zeros((len(chunk), N), np.float32)
                it = np.zeros((len(chunk), N), np.float32)
                pad = np.ones((len(chunk), N), bool)
                for j, x in enumerate(chunk):
                    n = min(len(x["mz"]), N)
                    mz[j, :n] = x["mz"][:n]
                    it[j, :n] = x["it"][:n]
                    pad[j, :n] = False
                prec = np.array([x["prec"] for x in chunk], np.float32)
                grid = n5_mod.spectra_to_binned_grid(mz, it, pad, prec)
                z, emb, _ = model.encode_spectra(
                    torch.as_tensor(grid, device=device),
                    torch.as_tensor(prec, device=device),
                    torch.as_tensor([x["adduct_ix"] for x in chunk], device=device, dtype=torch.long),
                    torch.as_tensor([x["ce"] for x in chunk], device=device, dtype=torch.float32),
                    torch.as_tensor([x["ce_known"] for x in chunk], device=device, dtype=torch.float32),
                    torch.as_tensor([min(x["n_merged"] / 4.0, 1.0) for x in chunk], device=device, dtype=torch.float32),
                    torch.as_tensor([x["mode"] for x in chunk], device=device, dtype=torch.float32),
                )
            zs.append(z.float().cpu().numpy())
            embs.append(emb.float().cpu().numpy())
        return np.concatenate(zs, 0), np.concatenate(embs, 0)

    sz, se = _run_spec(s_items)
    mz, me = _run_spec(m_items)
    wfz, wemb = (0.45, 0.55) if arch == "em" else (0.40, 0.60)
    out: Dict[str, np.ndarray] = {}
    with torch.inference_mode():
        for i, mid in enumerate(mol_ids):
            cfp, valid = fp_by_mol[mid]
            a, b = s_spans[i]
            ma, mb = m_spans[i]
            pz, pe = [], []
            if b > a:
                pz.append(sz[a:b].mean(0))
                pe.append(se[a:b].mean(0))
            if mb > ma:
                pz.append(mz[ma:mb].mean(0))
                pe.append(me[ma:mb].mean(0))
            if not pz or len(cfp) == 0:
                out[mid] = np.zeros(len(cfp), dtype=np.float64)
                continue
            mol_z = np.mean(pz, axis=0)
            em_v = np.mean(pe, axis=0)
            mol_emb = em_v / max(float(np.linalg.norm(em_v)), 1e-8)
            fz = cfp @ mol_z
            memb = model.encode_molecules(torch.as_tensor(cfp, device=device, dtype=torch.float32)).float().cpu().numpy()
            esim = memb @ mol_emb
            out[mid] = zvec(wfz * zvec(fz, valid) + wemb * zvec(esim, valid), valid)
    del model, ck
    _clear_mem(device)
    return out


def build_rescue_slates(
    active_mids: Sequence[str],
    base_cands_by_mid: Dict[str, List[str]],
    test_df: pd.DataFrame,
    assets: Dict[str, Any],
    e004_path: Optional[Path],
    canon_ik14: Callable[[str], Optional[str]],
    device: str,
    max_slate: int = 45,
    ppm_tol: float = 10.0,
) -> Tuple[
    Dict[str, List[str]],
    Dict[str, Dict[str, np.ndarray]],
    Dict[str, Optional[np.ndarray]],
    Any, Any, Any, Any, Any,
    np.ndarray,
    Dict[str, int],
    Optional[np.ndarray],
]:
    """Run BiEnc-5 over +-10ppm v2_pool + np_bank + e004 overflow to build Rescue-45 slates."""
    if assets["casmi_dir"] is not None:
        cdir = str(assets["casmi_dir"])
        for mk in [k for k in list(sys.modules) if k == "casmi" or k.startswith("casmi.")]:
            sys.modules.pop(mk, None)
        if cdir in sys.path:
            sys.path.remove(cdir)
        sys.path.insert(0, cdir)
    if assets["dreams_dir"] is not None and str(assets["dreams_dir"]) not in sys.path:
        sys.path.insert(0, str(assets["dreams_dir"]))

    from casmi import chem as chem_mod, dreams_model as dreams_mod, fpnet6 as fpnet6_mod  # type: ignore
    n5 = _load_mod(assets["cos_dir"] / "neon_5neural_fusion.py", "neon_5neural_fusion")

    fp_bits = np.load(assets["fp_bits"])
    v2_dir = assets["v2_dir"]
    pm = pd.read_parquet(v2_dir / "pool_meta.parquet", columns=["key", "smiles", "mass"])
    pm_keys = pm["key"].astype(str).to_numpy()
    pm_smis = pm["smiles"].astype(str).to_numpy()
    pm_mass = pm["mass"].to_numpy(dtype=np.float64)
    pm_ord = np.argsort(pm_mass, kind="mergesort")
    pm_smass = pm_mass[pm_ord]
    pool_row_by_smi: Dict[str, int] = {}
    for idx, s in enumerate(pm_smis):
        if s not in pool_row_by_smi:
            pool_row_by_smi[s] = idx
    pm_key_set = set(pm_keys)
    pool_fp = np.load(v2_dir / "pool_fp.npy", mmap_mode="r")

    ex_smis = np.empty(0, dtype=object)
    ex_keys = np.empty(0, dtype=object)
    ex_ord = np.empty(0, dtype=np.int64)
    ex_smass = np.empty(0, dtype=np.float64)
    if assets["np_bank"] is not None and Path(assets["np_bank"]).is_file():
        npb = pd.read_parquet(assets["np_bank"], columns=["inchikey14", "smiles", "monoisotopic_mass"])
        np_ex = npb.loc[~npb["inchikey14"].astype(str).isin(pm_key_set)].reset_index(drop=True)
        ex_keys = np_ex["inchikey14"].astype(str).to_numpy()
        ex_smis = np_ex["smiles"].astype(str).to_numpy()
        ex_m = np_ex["monoisotopic_mass"].to_numpy(dtype=np.float64)
        ex_ord = np.argsort(ex_m, kind="mergesort")
        ex_smass = ex_m[ex_ord]

    e004_payload = {}
    if e004_path and e004_path.is_file():
        try:
            e004_payload = json.loads(e004_path.read_text())
        except Exception:
            e004_payload = {}

    active_spec_df = test_df[test_df["molecule_id"].astype(str).isin(set(active_mids))]
    s_items, s_spans, m_items, m_spans = n5.build_items_for_molecules(active_mids, active_spec_df, chem_mod, fpnet6_mod)

    # Neutral mass lookup per active molecule
    spec_groups = {str(m): g for m, g in active_spec_df.groupby("molecule_id", sort=False)}
    full_cands: Dict[str, List[str]] = {}
    full_iks: Dict[str, List[str]] = {}
    base_len: Dict[str, int] = {}

    for mid in active_mids:
        seen_ik = set()
        smis: List[str] = []
        iks: List[str] = []

        def _add_cand(s: str, ik_hint: Optional[str] = None) -> None:
            k = ik_hint or canon_ik14(s)
            if not k or k in seen_ik:
                return
            seen_ik.add(k)
            smis.append(s)
            iks.append(k)

        for s in base_cands_by_mid[mid][:25]:
            _add_cand(s)
        base_len[mid] = len(smis)

        # Add e004 overflow candidates first (round-robin quality order)
        if e004_payload:
            eng = (e004_payload.get("engine2") or {}).get(mid) or {}
            pc = (e004_payload.get("pubchem") or {}).get(mid) or {}
            for src in [
                (e004_payload.get("fusion_overflow") or {}).get(mid) or [],
                eng.get("smiles") or [],
                (e004_payload.get("base_tail") or {}).get(mid) or [],
                pc.get("pc") or [],
            ]:
                for s in src[:30]:
                    _add_cand(str(s))

        # Add all +-10ppm candidates from v2_pool + np_bank
        g = spec_groups.get(mid)
        if g is not None and len(g):
            nms = chem_mod.neutral_mass(g["precursor_mz"].to_numpy(dtype=np.float64), g["adduct"].astype(str).to_numpy())
            nms = nms[np.isfinite(nms)]
            if len(nms):
                qm = float(np.median(nms))
                tol = max(0.005, qm * ppm_tol * 1e-6)
                lo_p = int(np.searchsorted(pm_smass, qm - tol, side="left"))
                hi_p = int(np.searchsorted(pm_smass, qm + tol, side="right"))
                for idx in pm_ord[lo_p:hi_p]:
                    _add_cand(pm_smis[idx], pm_keys[idx])
                if len(ex_smass):
                    lo_e = int(np.searchsorted(ex_smass, qm - tol, side="left"))
                    hi_e = int(np.searchsorted(ex_smass, qm + tol, side="right"))
                    for idx in ex_ord[lo_e:hi_e]:
                        _add_cand(ex_smis[idx], ex_keys[idx])

        full_cands[mid] = smis
        full_iks[mid] = iks

    extra_fps: Dict[str, Optional[np.ndarray]] = {}
    fp_full, extra_fps = _build_fp_by_mol(active_mids, full_cands, fp_bits, pool_row_by_smi, pool_fp, extra_fps, chem_mod)
    n_adduct = len(chem_mod.ADDUCT_LIST)

    bi_scores: Dict[str, Dict[str, np.ndarray]] = {}
    for nm, ckpt in [
        ("fpnet_full1", assets["fpnet_full1"]),
        ("fe_D_dreams", assets["fe_D"]),
        ("dreamsfp_d3", assets["dreams_pt"]),
    ]:
        if ckpt and Path(ckpt).is_file():
            bi_scores[nm] = n5._score_public_fpnet(ckpt, active_mids, s_items, s_spans, m_items, m_spans, fp_full, fpnet6_mod, dreams_mod, device=device, bs=64)
    if assets["cos_dir"] is not None:
        em_p = assets["cos_dir"] / "em_fpformer_v1.pt"
        cv_p = assets["cos_dir"] / "specconv_fp_v1.pt"
        if em_p.is_file():
            bi_scores["cos_em_fpformer"] = _score_cos_em_or_conv(em_p, "em", n_adduct, active_mids, s_items, s_spans, m_items, m_spans, fp_full, n5, device=device)
        if cv_p.is_file():
            bi_scores["cos_specconv"] = _score_cos_em_or_conv(cv_p, "conv", n_adduct, active_mids, s_items, s_spans, m_items, m_spans, fp_full, n5, device=device)

    # Slice top rescue additions -> slates (up to max_slate) AND slice cached BiEnc-5 scores!
    bi5_w = [("cos_em_fpformer", 0.25), ("cos_specconv", 0.20), ("fpnet_full1", 0.20), ("fe_D_dreams", 0.20), ("dreamsfp_d3", 0.15)]
    slates: Dict[str, List[str]] = {}
    sliced_scores: Dict[str, Dict[str, np.ndarray]] = {nm: {} for nm in bi_scores}
    for mid in active_mids:
        smis = full_cands[mid]
        K_f = len(smis)
        b_n = base_len[mid]
        comb = np.zeros(K_f, dtype=np.float64)
        w_tot = 0.0
        for nm, w in bi5_w:
            if nm in bi_scores:
                comb += w * zvec(bi_scores[nm][mid])
                w_tot += w
        if K_f <= max_slate or w_tot <= 0.0:
            keep = list(range(min(K_f, max_slate)))
        else:
            keep = list(range(b_n))
            have = set(keep)
            rest_ord = np.argsort(-comb[b_n:], kind="stable") + b_n
            for idx in rest_ord:
                j = int(idx)
                if j not in have:
                    keep.append(j)
                    have.add(j)
                    if len(keep) >= max_slate:
                        break
        slates[mid] = [smis[j] for j in keep]
        for nm in bi_scores:
            sliced_scores[nm][mid] = bi_scores[nm][mid][keep]

    return (
        slates, sliced_scores, extra_fps,
        chem_mod, fpnet6_mod, n5,
        (s_items, s_spans, m_items, m_spans),
        fp_bits, pool_row_by_smi, pool_fp,
    )


# ==============================================================================
# 4. Stage-2 Multi-Paradigm Scorers (All 7 Families, Cached & Time-Guarded)
# ==============================================================================

def score_stage2_models(
    active_mids: Sequence[str],
    slates: Dict[str, List[str]],
    test_df: pd.DataFrame,
    assets: Dict[str, Any],
    spec_bundle: Tuple,
    fp_bits: np.ndarray,
    pool_row_by_smi: Dict[str, int],
    pool_fp: Optional[np.ndarray],
    extra_fps: Dict[str, Optional[np.ndarray]],
    chem_mod,
    fpnet6_mod,
    n5,
    cached_scores: Dict[str, Dict[str, np.ndarray]],
    device: str,
    deadline: Optional[float] = None,
    raise_on_error: bool = False,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, float]]:
    """Run all remaining Stage-2 families on expanded Top-45 slates cleanly."""
    s_items, s_spans, m_items, m_spans = spec_bundle
    scores: Dict[str, Dict[str, np.ndarray]] = {k: dict(v) for k, v in cached_scores.items()}
    timings: Dict[str, float] = {}
    n_adduct = len(chem_mod.ADDUCT_LIST)

    def _time_left() -> float:
        return 1e9 if deadline is None else max(0.0, deadline - time.time())

    def _run_safe(name: str, fn: Callable[[], Dict[str, np.ndarray]]) -> None:
        if _time_left() < 90.0:
            print(f"[v75] TIME_GUARD skipping {name} (left={_time_left():.0f}s)", flush=True)
            return
        t0 = time.time()
        try:
            res = fn()
            if res:
                scores[name] = res
                timings[name] = round(time.time() - t0, 2)
                print(f"[v75] Scored {name:22s} ({timings[name]:5.1f}s) on {len(active_mids)} mols", flush=True)
        except Exception as exc:
            print(f"[v75] WARN {name} failed: {type(exc).__name__}: {exc}", flush=True)
            if raise_on_error:
                raise
        finally:
            _clear_mem(device)

    uniq_smis = sorted({s for m in active_mids for s in slates[m]})
    smi_to_u = {s: i for i, s in enumerate(uniq_smis)}
    fp_by_mol, extra_fps = _build_fp_by_mol(active_mids, slates, fp_bits, pool_row_by_smi, pool_fp, extra_fps, chem_mod)
    u_fp = np.zeros((len(uniq_smis), len(fp_bits)), dtype=np.float32)
    for mid in active_mids:
        mat, _ = fp_by_mol[mid]
        for j, s in enumerate(slates[mid]):
            u_fp[smi_to_u[s]] = mat[j]

    # Pre-organize scan dicts per molecule once
    scans_by_mid: Dict[str, List[dict]] = {mid: [] for mid in active_mids}
    active_set = set(active_mids)
    for r in test_df.itertuples(index=False):
        mid = str(r.molecule_id)
        if mid not in active_set:
            continue
        im = str(getattr(r, "ionization_mode", "positive")).lower()
        pol_i = -1 if im.startswith("neg") else 1
        scans_by_mid[mid].append({
            "mzs": np.asarray(r.ms2_mzs, dtype=np.float64),
            "intensities": np.asarray(r.ms2_normalized_intensities, dtype=np.float64),
            "precursor_mz": float(r.precursor_mz),
            "adduct": str(r.adduct),
            "ionization_mode": im,
            "pol": pol_i,
            "collision_energy_ev": getattr(r, "collision_energy_ev", np.nan),
            "instrument_type": str(getattr(r, "instrument_type", "")),
        })

    # --- Tier 1A: c0nn1e_np4 (fast Morgan BiEncoder) ---
    if assets["c0_dir"] is not None:
        def _run_c0():
            c0_d = str(assets["c0_dir"])
            for mk in ("features", "model", "inference"):
                sys.modules.pop(mk, None)
            if c0_d in sys.path:
                sys.path.remove(c0_d)
            sys.path.insert(0, c0_d)
            import inference as c0_inf  # type: ignore
            scorer = c0_inf.Scorer(c0_d, checkpoint="final_model.pt", device=device)
            out = {}
            for mid in active_mids:
                sp_list = [
                    dict(mzs=sp["mzs"], intensities=sp["intensities"], precursor_mz=sp["precursor_mz"],
                         adduct=sp["adduct"], ionization_mode=sp["ionization_mode"], collision_energy=sp["collision_energy_ev"])
                    for sp in scans_by_mid[mid]
                ]
                out[mid] = scorer.score_candidates(sp_list, slates[mid])
            sys.path.remove(c0_d)
            for mk in ("features", "model", "inference"):
                sys.modules.pop(mk, None)
            return out
        _run_safe("c0nn1e_np4", _run_c0)

    # --- Tier 1B: Remaining 6 Cosmorin-8 models ---
    cos_dir = assets["cos_dir"]
    if cos_dir is not None:
        n4 = _load_mod(cos_dir / "neon4_isoset_fusion.py", "neon4_isoset_fusion")
        n7 = _load_mod(cos_dir / "neon5_molgraph_fusion.py", "neon5_molgraph_fusion")
        n8 = _load_mod(cos_dir / "neon6_fragdiff_fusion.py", "neon6_fragdiff_fusion")
        n17 = _load_mod(cos_dir / "neon17_e160_12arch_fdb_fusion.py", "neon17_e160_12arch_fdb_fusion")

        _, el_map = n4._extract_formulas_and_elems(uniq_smis, chem_mod)
        u_atoms, u_pair, u_gdesc, u_gvalid = n7._featurize_2d_graphs(uniq_smis)
        el_by_mol: Dict[str, np.ndarray] = {}
        uidx_by_mol: Dict[str, np.ndarray] = {}
        for mid in active_mids:
            mat, _ = fp_by_mol[mid]
            K = len(slates[mid])
            el_cnt = np.zeros((K, len(n4.ELEMS)), dtype=np.float32)
            uidx = np.zeros(K, dtype=np.int32)
            for j, s in enumerate(slates[mid]):
                el_cnt[j] = el_map[s]
                uidx[j] = smi_to_u[s]
            el_by_mol[mid] = n4._elem_counts_to_feats(el_cnt, mat.sum(axis=1))
            uidx_by_mol[mid] = uidx

        # CrossAttn v3/v2
        xa_p = cos_dir / "cross_attn_v3.pt"
        if not xa_p.is_file():
            xa_p = cos_dir / "cross_attn_v2.pt"
        if xa_p.is_file():
            def _run_xa():
                if xa_p.name == "cross_attn_v3.pt":
                    ck = torch.load(xa_p, map_location="cpu", weights_only=False)
                    cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
                    mod = n5.CrossAttnSpecMol(**cfg).to(device).eval()
                    mod.load_state_dict(ck["state_dict"], strict=True)
                    with torch.inference_mode():
                        def _enc(items):
                            res = []
                            for i in range(0, len(items), 64):
                                st, sp = mod.encode_spectrum_tokens(*n5._collate_items(items[i : i + 64], device, max_p=128))
                                for j in range(st.shape[0]):
                                    res.append((st[j].cpu(), sp[j].cpu()))
                            return res
                        ps, pm_tok = _enc(s_items), (_enc(m_items) if m_items else [])
                        def _ev(sp_l, cq):
                            S = len(sp_l)
                            ml = max(t[0].shape[0] for t in sp_l)
                            stb = torch.zeros((S, ml, mod.d), device=device)
                            spb = torch.ones((S, ml), dtype=torch.bool, device=device)
                            for j, (sti, spi) in enumerate(sp_l):
                                L = sti.shape[0]; stb[j, :L] = sti.to(device); spb[j, :L] = spi.to(device)
                            return mod.cross_score(stb, spb, cq.unsqueeze(0).expand(S, -1, -1, -1)).mean(dim=0).float().cpu().numpy()
                        out = {}
                        for i, mid in enumerate(active_mids):
                            cfp, val = fp_by_mol[mid]
                            a, b = s_spans[i]; ma, mb = m_spans[i]
                            if (b <= a and mb <= ma) or len(cfp) == 0:
                                out[mid] = np.zeros(len(cfp), np.float64); continue
                            cq = mod.encode_candidates_tokens(torch.as_tensor(cfp, device=device, dtype=torch.float32))
                            ssc = _ev([ps[k] for k in range(a, min(b, a + 6))], cq) if b > a else np.zeros(len(cfp), np.float32)
                            if mb > ma:
                                msc = _ev([pm_tok[k] for k in range(ma, mb)], cq)
                                ssc = 0.5 * (ssc + msc) if b > a else msc
                            out[mid] = zvec(ssc, val)
                    return out
                return n5._score_cross_attn(xa_p, n_adduct, active_mids, s_items, s_spans, fp_by_mol, device=device)
            _run_safe("cos_cross_attn", _run_xa)

        # IsoSet v2/v1
        iso_p = cos_dir / "isoset_crossattn_v2.pt"
        if not iso_p.is_file():
            iso_p = cos_dir / "isoset_crossattn_v1.pt"
        if iso_p.is_file():
            def _run_iso():
                ck = torch.load(iso_p, map_location="cpu", weights_only=False)
                cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
                mod = n4.IsoSetCrossAttn(**cfg).to(device).eval()
                mod.load_state_dict(ck["state_dict"], strict=True)
                with torch.inference_mode():
                    ps = []
                    for i in range(0, len(s_items), 64):
                        st, sp, _ = mod.encode_spectrum_tokens(*n5._collate_items(s_items[i : i + 64], device))
                        for j in range(st.shape[0]):
                            ps.append((st[j].cpu(), sp[j].cpu()))
                    out = {}
                    for i, mid in enumerate(active_mids):
                        cfp, val = fp_by_mol[mid]
                        a, b = s_spans[i]
                        if b <= a or len(cfp) == 0:
                            out[mid] = np.zeros(len(cfp), np.float64); continue
                        sp_l = [ps[k] for k in range(a, min(b, a + 6))]
                        S = len(sp_l); ml = max(t[0].shape[0] for t in sp_l)
                        stb = torch.zeros((S, ml, mod.d), device=device)
                        spb = torch.ones((S, ml), dtype=torch.bool, device=device)
                        for j, (sti, spi) in enumerate(sp_l):
                            L = sti.shape[0]; stb[j, :L] = sti.to(device); spb[j, :L] = spi.to(device)
                        fp_t = torch.as_tensor(cfp, device=device, dtype=torch.float32)
                        el_t = torch.as_tensor(el_by_mol[mid], device=device, dtype=torch.float32).unsqueeze(0)
                        cand_pad = torch.as_tensor(~val, device=device, dtype=torch.bool).unsqueeze(0)
                        h_abs, h_rel = mod.project_unique_fps(fp_t)
                        cq, eh = mod.build_candidate_queries(h_abs.unsqueeze(0), h_rel.unsqueeze(0), el_t, cand_pad)
                        sc_set, sc_ind = mod.score_list(stb, spb, cq.expand(S, -1, -1, -1), eh.expand(S, -1, -1), cand_pad.expand(S, -1))
                        out[mid] = zvec((0.75 * sc_set + 0.25 * sc_ind).mean(dim=0).float().cpu().numpy(), val)
                return out
            _run_safe("cos_isoset_crossattn", _run_iso)

        # MolGraph-2D + AtomPeak-Bridge
        mg_p = cos_dir / "molgraph_2d_v2.pt"
        if not mg_p.is_file():
            mg_p = cos_dir / "molgraph_2d_v1.pt"
        apb_p = cos_dir / "atompeak_bridge_v1.pt"
        if mg_p.is_file():
            def _run_mg_apb():
                ck = torch.load(mg_p, map_location="cpu", weights_only=False)
                cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
                mod = n7.MolGraph2DInfer(**cfg).to(device).eval()
                sd = {k: v for k, v in ck["state_dict"].items() if not k.startswith(("fp_head.", "gdesc_head.", "log_fp_scale"))}
                mod.load_state_dict(sd, strict=True)
                want_apb = apb_p.is_file()
                out_mg = {}
                with torch.inference_mode():
                    sz_g = [mod.encode_spectra(*n5._collate_items(s_items[i : i + 128], device)).float().cpu().numpy() for i in range(0, len(s_items), 128)]
                    sz_g = np.concatenate(sz_g, 0) if sz_g else np.zeros((0, mod.emb_dim), np.float32)
                    mz_g = [mod.encode_spectra(*n5._collate_items(m_items[i : i + 128], device)).float().cpu().numpy() for i in range(0, len(m_items), 128)]
                    mz_g = np.concatenate(mz_g, 0) if mz_g else np.zeros((0, mod.emb_dim), np.float32)

                    all_ge = mod.encode_graphs(
                        torch.as_tensor(u_atoms, device=device), torch.as_tensor(u_pair, device=device), torch.as_tensor(u_gdesc, device=device), chunk_size=256,
                    ).float().cpu().numpy()
                    for i, mid in enumerate(active_mids):
                        _, val = fp_by_mol[mid]
                        uidx = uidx_by_mol[mid]
                        gvalid = val & u_gvalid[uidx]
                        a, b = s_spans[i]; ma, mb = m_spans[i]
                        pe = []
                        if b > a: pe.append(sz_g[a:b].mean(0))
                        if mb > ma: pe.append(mz_g[ma:mb].mean(0))
                        if not pe or len(uidx) == 0:
                            out_mg[mid] = np.zeros(len(uidx), np.float64); continue
                        em = np.mean(pe, 0); em /= max(float(np.linalg.norm(em)), 1e-8)
                        out_mg[mid] = zvec(all_ge[uidx] @ em, gvalid)
                    scores["cos_molgraph_2d"] = out_mg

                    if want_apb:
                        t_ap = time.time()
                        ck_b = torch.load(apb_p, map_location="cpu", weights_only=False)
                        br = n17.AtomPeakBridgeInfer(**ck_b["cfg"]).to(device).eval()
                        br.load_state_dict(ck_b["state_dict"], strict=True)
                        def _enc_br(items):
                            res = []
                            for st0 in range(0, len(items), 64):
                                args = n17._apb_collate_items(items[st0 : st0 + 64], device, max_p=96)
                                mzb, itb, padb = args[0], args[1], args[2]
                                xs, sp = n17._extract_mg2_spec_tokens_infer(mod, *args)
                                st = br.refine_spectra(xs, sp, mzb)
                                sit = torch.cat([torch.ones(mzb.shape[0], 1, device=device, dtype=mzb.dtype) * 0.25, itb.masked_fill(padb, 0.0)], dim=1)
                                for j in range(st.shape[0]):
                                    res.append((st[j].cpu(), sp[j].cpu(), sit[j].cpu()))
                            return res
                        per_s = _enc_br(s_items)
                        per_m = _enc_br(m_items) if m_items else []
                        def _eval_br(spl, at, ap, g_t, cpad_1):
                            S = len(spl); ml = max(t[0].shape[0] for t in spl)
                            stb = torch.zeros((S, ml, br.d), device=device)
                            spb = torch.ones((S, ml), dtype=torch.bool, device=device)
                            sitb = torch.zeros((S, ml), device=device)
                            for j, (sti, spi, sit) in enumerate(spl):
                                L = sti.shape[0]; stb[j, :L] = sti.to(device); spb[j, :L] = spi.to(device); sitb[j, :L] = sit.to(device)
                            Kc = at.shape[0]
                            c_idx = torch.arange(Kc, device=device, dtype=torch.long).unsqueeze(0).expand(S, -1)
                            sc_s, sc_i = br.score_candidates(stb, spb, sitb, at, ap, g_t, c_idx, cand_pad=cpad_1.expand(S, -1))
                            return (0.75 * sc_s + 0.25 * sc_i).mean(dim=0).float().cpu().numpy()
                        out_apb = {}
                        for i, mid in enumerate(active_mids):
                            uidx = uidx_by_mol[mid]
                            _, val = fp_by_mol[mid]
                            gvalid = val & u_gvalid[uidx]
                            K = len(uidx)
                            a, b = s_spans[i]; ma, mb = m_spans[i]
                            if (b <= a and mb <= ma) or K == 0:
                                out_apb[mid] = np.zeros(K, np.float64); continue
                            a_t = torch.as_tensor(u_atoms[uidx], device=device)
                            p_t = torch.as_tensor(u_pair[uidx], device=device)
                            g_t = torch.as_tensor(u_gdesc[uidx], device=device)
                            xa, ap, n_max = n17._extract_mg2_atom_tokens_infer(mod, a_t, p_t, g_t, chunk_size=64)
                            at = br.refine_atoms_chunked(xa, ap, a_t[:, :n_max, :], p_t[:, :n_max, :n_max], chunk_size=64)
                            cpad_1 = torch.as_tensor(~gvalid, device=device, dtype=torch.bool).unsqueeze(0)
                            s_sc = _eval_br([per_s[k] for k in range(a, min(b, a + 6))], at, ap, g_t, cpad_1) if b > a else np.zeros(K, np.float32)
                            if mb > ma:
                                m_sc = _eval_br([per_m[k] for k in range(ma, mb)], at, ap, g_t, cpad_1)
                                sm_sc = 0.5 * (s_sc + m_sc) if b > a else m_sc
                            else:
                                sm_sc = s_sc
                            out_apb[mid] = zvec(sm_sc, gvalid)
                        scores["cos_atompeak_bridge"] = out_apb
                        timings["cos_atompeak_bridge"] = round(time.time() - t_ap, 2)
                return out_mg
            _run_safe("cos_molgraph_2d", _run_mg_apb)

        # FragDiff-EMFormer + FragDiff-Bridge
        fd_p = cos_dir / "fragdiff_v2.pt"
        if not fd_p.is_file():
            fd_p = cos_dir / "fragdiff_v1.pt"
        fdb_p = cos_dir / "fragdiff_bridge_v1.pt"
        if fd_p.is_file():
            def _run_fd_fdb():
                ck = torch.load(fd_p, map_location="cpu", weights_only=False)
                cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
                mod = n8.FragDiffEMFormerInfer(**cfg).to(device).eval()
                sd = {k: v for k, v in ck["state_dict"].items() if not k.startswith(("gdesc_head.", "log_fp_scale", "log_tan_scale", "log_emb_scale"))}
                mod.load_state_dict(sd, strict=True)
                want_fdb = fdb_p.is_file()
                with torch.inference_mode():
                    def _rs(items, keep):
                        if not items:
                            return np.zeros((0, mod.nbits), np.float32), np.zeros((0, mod.emb_dim), np.float32), []
                        zs, embs, toks = [], [], []
                        for i in range(0, len(items), 128):
                            args = n8._collate_items_fd(items[i : i + 128], device)
                            if keep:
                                z, emb, xf, sp = n17._extract_fd2_spec_tokens_infer(mod, *args)
                                mzb, itb, padb = args[0], args[1], args[2]
                                sit = torch.cat([torch.ones(mzb.shape[0], 1, device=device) * 0.25, itb.masked_fill(padb, 0.0)], dim=1)
                                for j in range(xf.shape[0]):
                                    toks.append((xf[j].cpu(), sp[j].cpu(), mzb[j].cpu(), sit[j].cpu()))
                            else:
                                z, emb = mod.encode_spectra(*args)
                            zs.append(z.float().cpu().numpy()); embs.append(emb.float().cpu().numpy())
                        return np.concatenate(zs, 0), np.concatenate(embs, 0), toks
                    sz_f, se_f, stoks = _rs(s_items, want_fdb)
                    mz_f, me_f, _ = _rs(m_items, False)
                    U = len(uniq_smis)
                    all_m = np.zeros((U, mod.emb_dim), np.float32)
                    for i in range(0, U, 512):
                        all_m[i : i + 512] = mod.encode_molecules(torch.as_tensor(u_fp[i : i + 512], device=device), torch.as_tensor(u_gdesc[i : i + 512], device=device)).float().cpu().numpy()
                    out_fd = {}
                    for i, mid in enumerate(active_mids):
                        cfp, val = fp_by_mol[mid]
                        a, b = s_spans[i]; ma, mb = m_spans[i]
                        pz, pe = [], []
                        if b > a: pz.append(sz_f[a:b].mean(0)); pe.append(se_f[a:b].mean(0))
                        if mb > ma: pz.append(mz_f[ma:mb].mean(0)); pe.append(me_f[ma:mb].mean(0))
                        if not pz or len(cfp) == 0:
                            out_fd[mid] = np.zeros(len(val), np.float64); continue
                        mz_v = np.mean(pz, 0); ev = np.mean(pe, 0); ev /= max(float(np.linalg.norm(ev)), 1e-8)
                        fz = cfp @ mz_v
                        pp = 1.0 / (1.0 + np.exp(-np.clip(mz_v, -20.0, 20.0)))
                        inter = cfp @ pp
                        tan = inter / (cfp.sum(1) + float(pp.sum()) - inter + 1e-4)
                        esim = all_m[uidx_by_mol[mid]] @ ev
                        out_fd[mid] = zvec(0.30 * zvec(fz, val) + 0.20 * zvec(tan, val) + 0.50 * zvec(esim, val), val)
                    scores["cos_fragdiff_emformer"] = out_fd

                    if want_fdb:
                        t_b = time.time()
                        ck_b = torch.load(fdb_p, map_location="cpu", weights_only=False)
                        br = n17.FragDiffBridgeInfer(**ck_b["cfg"]).to(device).eval()
                        br.load_state_dict(ck_b["state_dict"], strict=True)
                        ref_s = []
                        for i in range(0, len(stoks), 64):
                            ch = stoks[i : i + 64]
                            ml = max(t[0].shape[0] for t in ch); Bc = len(ch)
                            xfb = torch.zeros((Bc, ml, ck["cfg"]["d"]), device=device)
                            spb = torch.ones((Bc, ml), dtype=torch.bool, device=device)
                            mzb = torch.zeros((Bc, ml - 1), device=device)
                            for j, (xfi, spi, mzi, _) in enumerate(ch):
                                L = xfi.shape[0]; xfb[j, :L] = xfi.to(device); spb[j, :L] = spi.to(device); mzb[j, :L - 1] = mzi.to(device)
                            stb = br.refine_spectra(xfb, spb, mzb).cpu()
                            for j, (_, spi, _, sit) in enumerate(ch):
                                ref_s.append((stb[j, :spi.shape[0]], spi, sit))
                        all_abs = np.zeros((U, 256), np.float32); all_dif = np.zeros((U, 192), np.float32)
                        for i in range(0, U, 512):
                            ua, ud = br.preproject_unique_fp(torch.as_tensor(u_fp[i : i + 512], device=device))
                            all_abs[i : i + 512] = ua.float().cpu().numpy(); all_dif[i : i + 512] = ud.float().cpu().numpy()
                        out_fdb = {}
                        for i, mid in enumerate(active_mids):
                            _, val = fp_by_mol[mid]; K = len(val)
                            a, b = s_spans[i]
                            if b <= a or K == 0:
                                out_fdb[mid] = np.zeros(K, np.float64); continue
                            spl = [ref_s[k] for k in range(a, min(b, a + 6))]
                            S = len(spl); ml = max(t[0].shape[0] for t in spl)
                            stb = torch.zeros((S, ml, br.d), device=device)
                            spb = torch.ones((S, ml), dtype=torch.bool, device=device)
                            sitb = torch.zeros((S, ml), device=device)
                            for j, (sti, spi, sit) in enumerate(spl):
                                L = sti.shape[0]; stb[j, :L] = sti.to(device); spb[j, :L] = spi.to(device); sitb[j, :L] = sit.to(device)
                            ui = uidx_by_mol[mid]
                            sc_s, sc_i = br.score_candidates(
                                stb, spb, sitb,
                                torch.as_tensor(all_abs[ui], device=device), torch.as_tensor(all_dif[ui], device=device),
                                torch.as_tensor(u_gdesc[ui], device=device),
                                torch.arange(K, device=device).unsqueeze(0).expand(S, -1),
                            )
                            out_fdb[mid] = zvec((0.75 * sc_s + 0.25 * sc_i).mean(dim=0).float().cpu().numpy(), val)
                        scores["cos_fragdiff_bridge"] = out_fdb
                        timings["cos_fragdiff_bridge"] = round(time.time() - t_b, 2)
                return out_fd
            _run_safe("cos_fragdiff_emformer", _run_fd_fdb)

    # --- Tier 1C: PhysBreak ST / LGB / Col0 ---
    if assets["zj_dir"] is not None and assets["pb_pt"] is not None:
        zj_d = str(assets["zj_dir"])
        for p_add in [zj_d, str(assets["rayk_dir"]) if assets["rayk_dir"] else "", str(assets["v10_dir"]) if assets["v10_dir"] else ""]:
            if p_add and p_add not in sys.path:
                sys.path.insert(0, p_add)
        import physbreak_features as pf_mod  # type: ignore
        import physbreak_model as pm_mod  # type: ignore

        def _predict_trees(tdict, X):
            X64 = np.asarray(X, np.float64)
            N = X64.shape[0]
            l, r, f, th, v = tdict["left"], tdict["right"], tdict["feat"], tdict["thresh"], tdict["val"]
            out = np.zeros(N, np.float64)
            for t in range(l.shape[0]):
                node = np.zeros(N, np.int32)
                while True:
                    ii = l[t][node] >= 0
                    if not np.any(ii): break
                    act = np.flatnonzero(ii); nd = node[act]
                    node[act] = np.where(X64[act, f[t][nd]] <= th[t][nd], l[t][nd], r[t][nd])
                out += v[t][node]
            return out

        def _run_physbreak():
            pb = torch.load(assets["pb_pt"], map_location="cpu", weights_only=False)
            cc = {}
            st_mods = []
            for sd in pb.get("st_folds_refit", pb.get("st_folds", [])):
                m_st = pm_mod.PhysBreakSetTransformer(in_dim=pb["in_dim"], d_model=pb["d_model"], n_layers=pb["n_layers"], n_heads=pb["n_heads"], dropout=0.0).to(device).eval()
                m_st.load_state_dict(sd)
                st_mods.append(m_st)
            sc_st, sc_lgb, sc_c0 = {}, {}, {}
            lgb_folds = pb.get("lgb_folds_refit", pb.get("lgb_folds", []))
            with torch.inference_mode():
                for mid in active_mids:
                    cs = slates[mid]
                    specs = scans_by_mid[mid]
                    is_tims = any("tims" in sp["instrument_type"].lower() for sp in specs)
                    Xp, Vp = pf_mod.extract_slate_phys_features(specs, cs, cand_cache=cc, tims_ppm_offset=(-1.5 if is_tims else 0.0))
                    Xt = torch.as_tensor(Xp, device=device, dtype=torch.float32)[None, :, :]
                    Vt = torch.as_tensor(Vp, device=device, dtype=torch.bool)[None, :]
                    sc_st[mid] = np.mean([m(Xt, Vt)[0].float().cpu().numpy() for m in st_mods], axis=0).astype(np.float64)
                    sc_lgb[mid] = np.mean([_predict_trees(t, Xp) for t in lgb_folds], axis=0).astype(np.float64)
                    sc_c0[mid] = Xp[:, 0].astype(np.float64)
            scores["physbreak_lgb"] = sc_lgb
            scores["physbreak_col0"] = sc_c0
            return sc_st
        _run_safe("physbreak_st", _run_physbreak)

    # --- Tier 2: Shared Graph & Magma Cleavage Cache for V10 / V9 / V11 / V7 / Rayk / V14 ---
    need_fwd = any(assets[k] is not None for k in ("harrystalin_s9", "superallen_v10l", "v10_pt", "v9_pt", "v11_pt", "v7cp_pt", "v7g_pt", "rayk_dir", "v14_pt"))
    if need_fwd and assets["v10_dir"] is not None:
        for p_add in [assets["v10_dir"], assets["v9_dir"], assets["v11_dir"], assets["v7cp_dir"], assets["v7xi_dir"], assets["rayk_dir"], assets["zj_dir"]]:
            if p_add and str(p_add) not in sys.path:
                sys.path.insert(0, str(p_add))
        import v6_phys_kit as kit6  # type: ignore
        import v10_fwdfrag_kit as kit10  # type: ignore
        import magma_v2_kit as mk  # type: ignore

        graphs = {s: kit6.smiles_to_graph(s, max_atoms=96) for s in uniq_smis}
        v10_fi = {s: mk.enumerate_cleavage_v2(s, max_frags_out=255, return_masks=True) for s in uniq_smis}
        dummy_g = (np.zeros((1, 8), np.uint8), np.zeros(0, np.uint8), np.zeros(0, np.uint8), np.zeros(0, np.uint8))

        def _score_v10_ckpt(ckpt_path: Path) -> Dict[str, np.ndarray]:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            mod = kit10.V10TimsFwdFragGPS(ck["cfg"]).to(device).eval()
            mod.load_state_dict(ck["state_dict"], strict=True)
            out = {}
            with torch.inference_mode():
                for mid in active_mids:
                    cs = slates[mid]; K = len(cs)
                    gs = [graphs.get(s) for s in cs]
                    if sum(g is not None for g in gs) < 2:
                        out[mid] = np.zeros(K, np.float64); continue
                    gb = kit6.collate_graphs([g if g is not None else dummy_g for g in gs], device)
                    H, av, gm, adj, ael = mod.encode_graphs(gb, edge_drop=0.0)
                    Ag = H.shape[1]
                    arrs = [kit10.build_frag_tensors_v10(v10_fi.get(s), max_atoms=Ag, max_frags=256) for s in cs]
                    vg = np.array([g is not None and a[3] > 0 for g, a in zip(gs, arrs)], dtype=bool)
                    mk_ = max(max(a[3] for a in arrs), 1)
                    mr_t = torch.zeros((K, mk_, Ag), device=device)
                    ff_t = torch.zeros((K, mk_, 11), device=device)
                    fv_t = torch.zeros((K, mk_), dtype=torch.bool, device=device)
                    for ci, (mr, ff, _, fn) in enumerate(arrs):
                        if fn > 0:
                            mr_t[ci, :fn] = torch.from_numpy(mr[:fn, :Ag]).to(device)
                            ff_t[ci, :fn] = torch.from_numpy(ff[:fn]).to(device)
                            fv_t[ci, :fn] = True
                        else:
                            fv_t[ci, 0] = True
                    cg = defaultdict(list)
                    for sp in scans_by_mid[mid][:16]:
                        cer, ckn, _, _ = _parse_ce(sp["collision_energy_ev"])
                        is_t = 1.0 if "tims" in sp["instrument_type"].lower() else 0.0
                        cg[(sp["adduct"], kit6.adduct_to_index(sp["adduct"]), round(cer / 5.0) * 5.0, ckn, sp["pol"], is_t, round(sp["precursor_mz"], 1))].append(sp)
                    s75, nsp = np.zeros(K, np.float64), 0
                    ael_np, mr_np = ael.cpu().numpy(), mr_t.cpu().numpy()
                    for (ad, aid, cer, ckn, pol, is_t, prr), grp in cg.items():
                        _, cha = kit10.get_ion_channel_offsets_v10(ad, pol)
                        cht = torch.from_numpy(cha).to(device).unsqueeze(0).expand(K, -1)
                        cond = mod.encode_condition(
                            torch.full((K,), aid, dtype=torch.long, device=device), torch.full((K,), cer, device=device),
                            torch.full((K,), ckn, device=device), torch.full((K,), float(pol), device=device),
                            torch.full((K,), is_t, device=device), torch.full((K,), prr, device=device),
                        )
                        pred = mod.predict_from_graph_tokens(H, av, gm, adj, ael, mr_t, ff_t, fv_t, cond, cht).float().cpu().numpy()
                        fgl = [kit10.compute_frag_channel_gate(mr_np[ci, :arrs[ci][3]], ael_np[ci], cha)[0] if vg[ci] else None for ci in range(K)]
                        for sp in grp:
                            for ci in range(K):
                                if vg[ci]:
                                    _, c75, _, _ = kit10.score_forward_v10_multi_metric(sp["mzs"], sp["intensities"], sp["precursor_mz"], pol, ad, arrs[ci][2], fgl[ci], pred[ci, :arrs[ci][3], :])
                                    s75[ci] += c75
                            nsp += 1
                    out[mid] = np.where(vg, s75 / max(nsp, 1), -1e9)
            return out

        for nm, key in [("harrystalin_s9", "harrystalin_s9"), ("harrystalin_s10", "harrystalin_s10"), ("superallen_v10l", "superallen_v10l"), ("jn_v10", "v10_pt")]:
            if assets[key] and Path(assets[key]).is_file():
                _run_safe(nm, lambda p=assets[key]: _score_v10_ckpt(Path(p)))

        # jn_v7g_xinst, jn_v7cp, jn_v7x_xinst
        if assets["v7xi_dir"] is not None and assets["v7g_pt"] is not None:
            import v7_xinst_kit as kit7  # type: ignore
            import v7_crossphys_kit as kitc  # type: ignore
            r2_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
            te_r2 = rdMolStandardize.TautomerEnumerator(); te_r2.SetMaxTautomers(64); te_r2.SetMaxTransforms(64)
            fp2048, forms = {}, {}
            for s in uniq_smis:
                m = Chem.MolFromSmiles(s)
                if m is not None:
                    forms[s] = rdMolDescriptors.CalcMolFormula(m)
                    mn = Chem.Mol(m); Chem.RemoveStereochemistry(mn)
                    try: mn = te_r2.Canonicalize(mn)
                    except Exception: pass
                    fp2048[s] = r2_gen.GetFingerprintAsNumPy(mn).astype(np.uint8)
                else:
                    forms[s] = ""

            def _run_v7g_and_cp():
                ck_g = torch.load(assets["v7g_pt"], map_location="cpu", weights_only=False)
                m_g = kit7.V7GraphXInst(ck_g["cfg"]).to(device).eval(); m_g.load_state_dict(ck_g["state_dict"], strict=True)
                temp_g = float(ck_g["cfg"]["temperature"])
                m_cp = None
                if assets["v7cp_pt"] and Path(assets["v7cp_pt"]).is_file():
                    ck_cp = torch.load(assets["v7cp_pt"], map_location="cpu", weights_only=False)
                    m_cp = kitc.V7CrossPhysHead(**ck_cp["cfg"]).to(device).eval(); m_cp.load_state_dict(ck_cp["state_dict"], strict=True)
                sc_g, sc_cp = {}, {}
                P_CP = 48
                with torch.inference_mode():
                    for mid in active_mids:
                        cs = slates[mid]; K = len(cs)
                        gs = [graphs.get(s) for s in cs]; vg = np.array([g is not None for g in gs], dtype=bool)
                        if vg.sum() < 2:
                            sc_g[mid] = np.zeros(K, np.float64); sc_cp[mid] = np.zeros(K, np.float64); continue
                        gb = kit6.collate_graphs([g if g is not None else dummy_g for g in gs], device)
                        g_mol, h_tok, a_w, a_m = m_g.encode_graphs(gb, edge_drop=0.0)
                        h_at, av_t, _, _, _ = kitc.extract_v7g_graph_tokens(m_g, gb)
                        Ag = h_at.shape[1]
                        x96_l, l96_l, m4_l, a4_l, x48_l, l48_l, raw_sp = [], [], [], [], [], [], []
                        for sp in scans_by_mid[mid][:16]:
                            mz, it, prec, ad, pol = sp["mzs"], sp["intensities"], sp["precursor_mz"], sp["adduct"], sp["pol"]
                            cev, cek, _, _ = _parse_ce(sp["collision_energy_ev"])
                            m4 = kit6.build_meta_v4(prec, cev if cek else 0.0, cek, float(pol))
                            aid = kit6.adduct_to_index(ad)
                            p96, n96 = kit6.build_peak_tensor_v4(mz.astype(np.float32), it.astype(np.float32), prec, max_peaks=96)
                            p48, n48 = kit6.build_peak_tensor_v4(mz.astype(np.float32), it.astype(np.float32), prec, max_peaks=P_CP)
                            x96_l.append(p96); l96_l.append(n96); m4_l.append(m4); a4_l.append(aid); x48_l.append(p48); l48_l.append(n48)
                            ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
                            mf, if_ = mz[ok], it[ok]
                            if len(mf) > P_CP:
                                ix = np.argsort(-if_)[:P_CP]; ix.sort(); mf, if_ = mf[ix], if_[ix]
                            raw_sp.append((mf, if_, prec, pol, ad))
                        x96 = torch.as_tensor(np.stack(x96_l), device=device); l96 = torch.as_tensor(l96_l, device=device, dtype=torch.long)
                        m4t = torch.as_tensor(np.stack(m4_l), device=device); a4t = torch.as_tensor(a4_l, device=device, dtype=torch.long)
                        z_s, ptok, pw, pv, _, _, qs_g = m_g.encode_spectra_with_quality(x96, l96, m4t, a4t)
                        ns = len(raw_sp)
                        s_tot = (z_s.float() @ g_mol.float().T) / temp_g + m_g.maxsim_pair_scores(ptok, pw, pv, h_tok.unsqueeze(0).expand(ns, -1, -1, -1), a_w.unsqueeze(0).expand(ns, -1, -1), a_m.unsqueeze(0).expand(ns, -1, -1))
                        wg = torch.softmax(qs_g.float(), dim=0)
                        sc_g[mid] = np.where(vg, (wg[:, None] * s_tot).sum(0).cpu().numpy().astype(np.float64), -1e9)
                        if m_cp is not None:
                            x48 = torch.as_tensor(np.stack(x48_l), device=device); l48 = torch.as_tensor(l48_l, device=device, dtype=torch.long)
                            hpb, pvb, _, _, _, fpb, qlb = kitc.extract_v7g_tokens(m_g, x48, l48, m4t, a4t)
                            wcp = torch.softmax(qlb.float(), dim=0).cpu().numpy()
                            ft_a, _ = kit6.parse_formula_targets([forms.get(s, "") for s in cs])
                            ft_t = torch.as_tensor(ft_a, device=device)
                            acc_cp = np.zeros(K, np.float64)
                            for bi, (m48, i48, prec, pol, ad) in enumerate(raw_sp):
                                fl1 = (fpb[bi : bi + 1].float() - ft_t).abs().mean(-1)
                                pf_np = np.zeros((K, P_CP, Ag, 6), np.float32); pp_np = np.zeros((K, P_CP, 4), np.float32)
                                ms_np = np.zeros((K, 4), np.float32); cm_np = np.zeros((K, 3), np.float32)
                                for ci, s in enumerate(cs):
                                    fi = v10_fi.get(s); na = min(Ag, int(fi["n_atoms"])) if fi is not None else 0
                                    cal, rm, cov1, fexp = mk.score_spectrum_magma_v2(m48, i48, prec, pol, ad, fi, ppm_sigma=7.0)
                                    ms_np[ci] = [cal, rm, cov1, fexp]
                                    nf = float(len(fi["mass"])) if fi is not None else 0.0; nr = float(fi["n_rings"]) if fi is not None else 0.0
                                    cm_np[ci] = [math.log1p(max(na, 1)) / 4.5, math.log1p(nr) / 2.5, math.log1p(nf / max(prec - 55.0, 100.0))]
                                    if len(m48) > 0 and na > 0:
                                        pf, pp = mk.build_peak_atom_cleavage_features(m48, prec, pol, ad, fi, int(fi["n_atoms"]), ppm_sigma=7.0)
                                        pf_np[ci, :len(m48), :na, :] = pf[:, :na, :]; pp_np[ci, :len(m48), :] = pp
                                ms_t = torch.as_tensor(ms_np, device=device); cm_t = torch.as_tensor(cm_np, device=device)
                                cphys = torch.cat([ms_t, (fl1.clamp_max(5.0) / 5.0).unsqueeze(-1), cm_t], dim=-1)
                                scc, _ = m_cp(hpb[bi:bi+1].float().expand(K, P_CP, -1), pvb[bi:bi+1].expand(K, P_CP), h_at.float(), av_t, torch.as_tensor(pf_np, device=device), torch.as_tensor(pp_np, device=device), cphys, ms_t[:, 0])
                                acc_cp += float(wcp[bi]) * scc.float().cpu().numpy()
                            sc_cp[mid] = np.where(vg, acc_cp, -1e9)
                if m_cp is not None:
                    scores["jn_v7cp"] = sc_cp
                return sc_g
            _run_safe("jn_v7g_xinst", _run_v7g_and_cp)

            if assets["v7x_pt"] and Path(assets["v7x_pt"]).is_file():
                def _run_v7x():
                    ck_x = torch.load(assets["v7x_pt"], map_location="cpu", weights_only=False)
                    m_x = kit7.V7SpecXInst(ck_x["cfg"]).to(device).eval(); m_x.load_state_dict(ck_x["state_dict"], strict=True)
                    tx = float(ck_x["cfg"]["temperature"]); fb = int(ck_x["cfg"].get("fp_bits", 2048)); fw = float(ck_x["cfg"].get("fp_score_weight", 2.0))
                    out = {}
                    with torch.inference_mode():
                        for mid in active_mids:
                            cs = slates[mid]; K = len(cs)
                            fps = [fp2048.get(s) for s in cs]; vf = np.array([fp is not None for fp in fps], dtype=bool)
                            if vf.sum() < 2: out[mid] = np.zeros(K, np.float64); continue
                            fpt = torch.as_tensor(np.stack([f.astype(np.float32) if f is not None else np.zeros(fb, np.float32) for f in fps]), device=device)
                            me = m_x.encode_molecules(fpt).float()
                            xl, ll, ml, al = [], [], [], []
                            for sp in scans_by_mid[mid][:16]:
                                cev, cek, _, _ = _parse_ce(sp["collision_energy_ev"])
                                p, n = kit6.build_peak_tensor_v4(sp["mzs"].astype(np.float32), sp["intensities"].astype(np.float32), sp["precursor_mz"], max_peaks=96)
                                xl.append(p); ll.append(n); ml.append(kit6.build_meta_v4(sp["precursor_mz"], cev if cek else 0.0, cek, float(sp["pol"]))); al.append(kit6.adduct_to_index(sp["adduct"]))
                            zs, ps, _, qs_ = m_x.encode_spectra_with_quality(torch.as_tensor(np.stack(xl), device=device), torch.as_tensor(ll, device=device, dtype=torch.long), torch.as_tensor(np.stack(ml), device=device), torch.as_tensor(al, device=device, dtype=torch.long))
                            wx = torch.softmax(qs_.float(), 0)
                            vec = (((me @ (wx[:, None] * zs.float()).sum(0)) / tx) + fw * ((fpt @ (wx[:, None] * ps.float()).sum(0)) / fb)).cpu().numpy().astype(np.float64)
                            out[mid] = np.where(vf, vec, -1e9)
                    return out
                _run_safe("jn_v7x_xinst", _run_v7x)

        # jn_v9 & jn_v11
        if assets["v9_pt"] and Path(assets["v9_pt"]).is_file():
            import v9_fwdfrag_kit as kit9  # type: ignore
            def _run_v9():
                ck = torch.load(assets["v9_pt"], map_location="cpu", weights_only=False)
                mod = kit9.V9TimsFwdFrag(ck["cfg"]).to(device).eval(); mod.load_state_dict(ck["state_dict"], strict=True)
                out = {}
                with torch.inference_mode():
                    for mid in active_mids:
                        cs = slates[mid]; K = len(cs); gs = [graphs.get(s) for s in cs]
                        if sum(g is not None for g in gs) < 2: out[mid] = np.zeros(K, np.float64); continue
                        gb = kit6.collate_graphs([g if g is not None else dummy_g for g in gs], device)
                        H, av, gm, adj = mod.encode_graphs(gb, edge_drop=0.0); Ag = H.shape[1]
                        arrs = [kit9.build_frag_tensors_from_finfo(v10_fi.get(s), max_atoms=Ag, max_frags=256) for s in cs]
                        vg = np.array([g is not None and a[3] > 0 for g, a in zip(gs, arrs)], dtype=bool)
                        mk_ = max(max(a[3] for a in arrs), 1)
                        mr_t = torch.zeros((K, mk_, Ag), device=device); ff_t = torch.zeros((K, mk_, 10), device=device); fv_t = torch.zeros((K, mk_), dtype=torch.bool, device=device)
                        for ci, (mr, ff, _, fn) in enumerate(arrs):
                            if fn > 0:
                                mr_t[ci, :fn] = torch.from_numpy(mr[:fn, :Ag]).to(device); ff_t[ci, :fn] = torch.from_numpy(ff[:fn]).to(device); fv_t[ci, :fn] = True
                            else:
                                fv_t[ci, 0] = True
                        cg = defaultdict(list)
                        for sp in scans_by_mid[mid][:16]:
                            cer, ckn, _, _ = _parse_ce(sp["collision_energy_ev"])
                            is_t = 1.0 if "tims" in sp["instrument_type"].lower() else 0.0
                            cg[(sp["adduct"], kit6.adduct_to_index(sp["adduct"]), round(cer / 5.0) * 5.0, ckn, sp["pol"], is_t, round(sp["precursor_mz"], 1))].append(sp)
                        s9, nsp = np.zeros(K), 0
                        for (ad, aid, cer, ckn, pol, is_t, prr), grp in cg.items():
                            _, cha = kit9.get_ion_channel_offsets(ad, pol)
                            cht = torch.from_numpy(cha).to(device).unsqueeze(0).expand(K, -1)
                            cond = mod.encode_condition(torch.full((K,), aid, dtype=torch.long, device=device), torch.full((K,), cer, device=device), torch.full((K,), ckn, device=device), torch.full((K,), float(pol), device=device), torch.full((K,), is_t, device=device), torch.full((K,), prr, device=device))
                            pred = mod.predict_from_graph_tokens(H, av, gm, adj, mr_t, ff_t, fv_t, cond, cht).float().cpu().numpy()
                            for sp in grp:
                                for ci in range(K):
                                    if vg[ci]:
                                        s9[ci] += kit9.score_forward_merged_stein_scott(sp["mzs"], sp["intensities"], sp["precursor_mz"], pol, ad, arrs[ci][2], pred[ci, :arrs[ci][3], :], mz_pow=0.75)[0]
                                nsp += 1
                        out[mid] = np.where(vg, s9 / max(nsp, 1), -1e9)
                return out
            _run_safe("jn_v9", _run_v9)

        if assets["v11_pt"] and Path(assets["v11_pt"]).is_file():
            import v11_isomer_crossphys_kit as kit11  # type: ignore
            def _run_v11():
                ck = torch.load(assets["v11_pt"], map_location="cpu", weights_only=False)
                mod = kit11.V11MultiSpecIsomerCrossPhys(ck["cfg"]).to(device).eval(); mod.load_state_dict(ck["state_dict"], strict=True)
                out = {}
                with torch.inference_mode():
                    for mid in active_mids:
                        cs = slates[mid]; K = len(cs); gs = [graphs.get(s) for s in cs]
                        if sum(g is not None for g in gs) < 2: out[mid] = np.zeros(K, np.float64); continue
                        gb = kit6.collate_graphs([g if g is not None else dummy_g for g in gs], device); A = int(gb["max_a"])
                        arrs = [kit11.build_v11_frag_arrays(v10_fi.get(s), max_atoms=A, max_frags=192) for s in cs]
                        vg = np.array([g is not None and a[4] > 0 for g, a in zip(gs, arrs)], dtype=bool)
                        Fm = max(max(a[4] for a in arrs), 1)
                        mr11 = torch.zeros((K, Fm, A), device=device); fm11 = torch.zeros((K, Fm), device=device)
                        fc11 = torch.zeros((K, Fm), device=device); fd11 = torch.zeros((K, Fm), dtype=torch.uint8, device=device); fv11 = torch.zeros((K, Fm), dtype=torch.bool, device=device)
                        for ci, (mr, fm, fc, fd, fn) in enumerate(arrs):
                            if fn > 0:
                                mr11[ci, :fn, :A] = torch.from_numpy(mr[:, :A]).to(device); fm11[ci, :fn] = torch.from_numpy(fm).to(device)
                                fc11[ci, :fn] = torch.from_numpy(fc).to(device); fd11[ci, :fn] = torch.from_numpy(fd).to(device); fv11[ci, :fn] = True
                            else:
                                fv11[ci, 0] = True
                        spt = []
                        for sp in scans_by_mid[mid][:4]:
                            cer, ckn, _, _ = _parse_ce(sp["collision_energy_ev"])
                            is_t = 1.0 if "tims" in sp["instrument_type"].lower() else 0.0
                            spt.append((sp["mzs"], sp["intensities"], sp["precursor_mz"], kit6.adduct_to_index(sp["adduct"]), sp["pol"], cer, ckn, is_t))
                        s0 = kit11.pack_multi_spectra_peaks(spt, max_specs=4, peaks_per_spec=32)
                        lg11, _, _ = mod.forward_slates({k: torch.from_numpy(v[None, ...]).to(device) for k, v in s0.items()}, gb, mr11, fm11, fc11, fd11, fv11, K=K)
                        out[mid] = np.where(vg, lg11[0].float().cpu().numpy().astype(np.float64), -1e9)
                return out
            _run_safe("jn_v11", _run_v11)

        # --- Tier 3: Qingyu SpecGraphX + IsoRankX ---
        if assets["qingyu_dir"] is not None:
            qdir = assets["qingyu_dir"]
            if str(qdir) not in sys.path:
                sys.path.insert(0, str(qdir))
            import specgraphx_model as sgx_mod  # type: ignore
            import isorankx_model as irx_mod  # type: ignore

            def _safe_sgx_mol(s: str):
                try:
                    return sgx_mod.featurize_molecule(s)
                except Exception:
                    return None

            def _safe_irx_mol(s: str):
                try:
                    return irx_mod.featurize_molecule(s)
                except Exception:
                    return None

            sgx_feats = {s: _safe_sgx_mol(s) for s in uniq_smis}
            irx_cands = {s: _safe_irx_mol(s) for s in uniq_smis}

            def _run_sgx(ckpt_p: Path) -> Dict[str, np.ndarray]:
                ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                drop = float((ck.get("config") or {}).get("dropout", 0.10))
                mod = sgx_mod.SpecGraphXAllAdduct(dropout=drop).to(device).eval()
                mod.load_state_dict(ck.get("model_state", ck.get("model", {})), strict=True)
                max_p = int(getattr(sgx_mod, "MAX_PEAKS", 64))
                out = {}
                with torch.inference_mode():
                    for mid in active_mids:
                        cs = slates[mid]; K = len(cs)
                        gs = [sgx_feats.get(s) for s in cs]
                        vg = np.array([g is not None for g in gs], dtype=bool)
                        if vg.sum() < 2:
                            out[mid] = np.zeros(K, np.float64); continue
                        d0 = gs[int(np.flatnonzero(vg)[0])]
                        nc = torch.as_tensor(np.stack([g["node_cats"] if g is not None else np.zeros_like(d0["node_cats"]) for g in gs]), device=device).unsqueeze(0)
                        ncont = torch.as_tensor(np.stack([g["node_cont"] if g is not None else np.zeros_like(d0["node_cont"]) for g in gs]), device=device).unsqueeze(0)
                        nm = torch.as_tensor(np.stack([g["node_mask"] if g is not None else np.zeros_like(d0["node_mask"]) for g in gs]), device=device).unsqueeze(0)
                        eu = torch.as_tensor(np.stack([g["edge_uv"] if g is not None else np.zeros_like(d0["edge_uv"]) for g in gs]), device=device).unsqueeze(0)
                        ef = torch.as_tensor(np.stack([g["edge_feats"] if g is not None else np.zeros_like(d0["edge_feats"]) for g in gs]), device=device).unsqueeze(0)
                        em = torch.as_tensor(np.stack([g["edge_mask"] if g is not None else np.zeros_like(d0["edge_mask"]) for g in gs]), device=device).unsqueeze(0)
                        comp_t = torch.as_tensor(np.stack([g["comp"] if g is not None else np.zeros_like(d0["comp"]) for g in gs]), device=device).unsqueeze(0)
                        fp_arr = np.stack([
                            np.unpackbits(g["fp_packed"])[:sgx_mod.FP_BITS].astype(np.float32) if g is not None
                            else np.zeros(sgx_mod.FP_BITS, np.float32) for g in gs
                        ])
                        fp_t = torch.as_tensor(fp_arr, device=device).unsqueeze(0)
                        cm_t = torch.as_tensor(vg, device=device, dtype=torch.bool).unsqueeze(0)
                        acc, nsp = np.zeros(K, np.float64), 0
                        for sp in scans_by_mid[mid][:12]:
                            pks, nk, meta, aid, iid, fwd = sgx_mod.extract_spectrum_features(
                                sp["mzs"], sp["intensities"], sp["precursor_mz"], sp["adduct"],
                                sp["ionization_mode"], sp["collision_energy_ev"],
                                instrument=sp["instrument_type"], max_peaks=max_p,
                            )
                            res = mod(
                                torch.as_tensor(pks, device=device).unsqueeze(0),
                                torch.tensor([nk], dtype=torch.long, device=device),
                                torch.as_tensor(meta, device=device).unsqueeze(0),
                                torch.tensor([aid], dtype=torch.long, device=device),
                                torch.tensor([iid], dtype=torch.long, device=device),
                                nc, ncont, nm, eu, ef, em, fp_t, comp_t,
                                cand_mask=cm_t, fwd_target=torch.as_tensor(fwd, device=device).unsqueeze(0), augment=False,
                            )
                            acc += res["total"][0].float().cpu().numpy(); nsp += 1
                        out[mid] = np.where(vg, acc / max(nsp, 1), -1e9)
                return out

            def _run_irx(ckpt_p: Path) -> Dict[str, np.ndarray]:
                ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                mod = irx_mod.IsoRankXNet(**ck["config"]).to(device).eval()
                mod.load_state_dict(ck.get("model", ck.get("model_state", {})), strict=True)
                P_IRX = 64
                out = {}
                with torch.inference_mode():
                    for mid in active_mids:
                        cs = slates[mid]; K = len(cs)
                        cc = [irx_cands.get(s) for s in cs]; vg = np.array([c is not None for c in cc], bool)
                        if vg.sum() < 2: out[mid] = np.zeros(K, np.float64); continue
                        d0 = cc[int(np.flatnonzero(vg)[0])]
                        cf = torch.as_tensor(np.stack([c[0] if c is not None else np.zeros_like(d0[0]) for c in cc]), device=device)
                        cd = torch.as_tensor(np.stack([c[1] if c is not None else np.zeros_like(d0[1]) for c in cc]), device=device)
                        cfr = torch.as_tensor(np.stack([c[2] if c is not None else np.zeros_like(d0[2]) for c in cc]), device=device)
                        cem = torch.tensor([c[3] if c is not None else 0.0 for c in cc], dtype=torch.float32, device=device)
                        cm = torch.as_tensor(vg, device=device, dtype=torch.bool)
                        sps = scans_by_mid[mid][:12]
                        if not sps: out[mid] = np.zeros(K, np.float64); continue
                        S = len(sps)
                        pmz_b = np.zeros((S, P_IRX), np.float32); pint_b = np.zeros((S, P_IRX), np.float32); pmask_b = np.zeros((S, P_IRX), bool)
                        prec_b = np.zeros(S, np.float32); aid_b = np.zeros(S, np.int64); ion_b = np.zeros(S, np.int64)
                        inst_b = np.zeros(S, np.int64); ce_b = np.zeros((S, 6), np.float32); npk_b = np.zeros(S, np.float32); pool_b = np.zeros(S, np.float32)
                        valid_s = 0
                        for si, sp in enumerate(sps):
                            mz = np.asarray(sp["mzs"], np.float32); it = np.asarray(sp["intensities"], np.float32)
                            ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
                            mz, it = mz[ok], it[ok]
                            if len(mz) == 0:
                                continue
                            npk_b[valid_s] = float(len(mz))
                            ix = np.argsort(-it, kind="stable")[:P_IRX]
                            mz, it = mz[ix], it[ix]
                            it = it / max(float(it.max()), 1e-8)
                            n_k = len(mz)
                            pmz_b[valid_s, :n_k] = mz; pint_b[valid_s, :n_k] = it; pmask_b[valid_s, :n_k] = True
                            prec_b[valid_s] = float(sp["precursor_mz"])
                            aid = irx_mod.parse_adduct(sp["adduct"])
                            aid_b[valid_s] = aid
                            ion_b[valid_s] = irx_mod.parse_ion_mode(sp["ionization_mode"], aid)
                            inst_b[valid_s] = irx_mod.parse_instrument(sp["instrument_type"])
                            cer, _, _, csp = _parse_ce(sp["collision_energy_ev"])
                            ce_b[valid_s] = irx_mod.ce_bspline_6(cer)
                            pool_b[valid_s] = 1.0 if csp > 1.0 else 0.0
                            valid_s += 1
                        if valid_s == 0: out[mid] = np.zeros(K, np.float64); continue
                        pmz_t = torch.as_tensor(pmz_b[:valid_s], device=device)
                        pint_t = torch.as_tensor(pint_b[:valid_s], device=device)
                        pmask_t = torch.as_tensor(pmask_b[:valid_s], device=device)
                        prec_t = torch.as_tensor(prec_b[:valid_s], device=device)
                        zs, hp, _ = mod.encode_spectra(
                            pmz_t, pint_t, pmask_t, prec_t,
                            torch.as_tensor(aid_b[:valid_s], device=device),
                            torch.as_tensor(ion_b[:valid_s], device=device),
                            torch.as_tensor(inst_b[:valid_s], device=device),
                            torch.as_tensor(ce_b[:valid_s], device=device),
                            torch.as_tensor(npk_b[:valid_s], device=device),
                            torch.as_tensor(pool_b[:valid_s], device=device),
                        )
                        set_lg, _, _, _ = mod.score_candidates(
                            zs, hp, pmz_t, pint_t, pmask_t, prec_t,
                            cf.unsqueeze(0).expand(valid_s, -1, -1),
                            cd.unsqueeze(0).expand(valid_s, -1, -1),
                            cfr.unsqueeze(0).expand(valid_s, -1, -1),
                            cem.unsqueeze(0).expand(valid_s, -1),
                            cm.unsqueeze(0).expand(valid_s, -1),
                        )
                        out[mid] = np.where(vg, set_lg.mean(dim=0).float().cpu().numpy(), -1e9)
                return out

            for nm, fn_c, fname in [
                ("qingyu_sgx_w174", _run_sgx, "best_sgx_w174.pt"),
                ("qingyu_sgx_w193c", _run_sgx, "best_sgx_w193c_s2.pt"),
                ("qingyu_isorankx_1", _run_irx, "best_isorankx.pt"),
                ("qingyu_isorankx_2", _run_irx, "best_isorankx_s2.pt"),
            ]:
                if (qdir / fname).is_file():
                    _run_safe(nm, lambda p=qdir / fname, f=fn_c: f(p))

        # --- Tier 4: CombDAG models (Rayk V12abc / RRKM + Zjzdgrzh V14) ---
        if assets["rayk_dir"] is not None or assets["v14_pt"] is not None:
            import build_comb_dag_cache as bcdc  # type: ignore
            import ms_gen_fwd_dag_v12 as v12_mod  # type: ignore
            import ms_neural_rrkm_v1 as rrkm_mod  # type: ignore
            import ms_edge_attn_dag_v14 as v14_mod  # type: ignore
            import train_v14_timsnp_dag as tv14  # type: ignore

            dags = {s: bcdc.build_one_compact_dag(s, max_atoms=96, max_frags=192) for s in uniq_smis}

            def _score_dag(ckpt_p: Path, arch: str) -> Dict[str, np.ndarray]:
                ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                cls = v12_mod.GenFwdDAGV12 if arch == "v12" else (rrkm_mod.NeuralRRKMV1 if arch == "rrkm" else v14_mod.TimsNPEdgeAttnDAGV14)
                mod = cls(ck["cfg"]).to(device).eval(); mod.load_state_dict(ck["state_dict"], strict=True)
                out = {}
                with torch.inference_mode():
                    for mid in active_mids:
                        cs = slates[mid]; K = len(cs); gs = [graphs.get(s) for s in cs]
                        if sum(g is not None for g in gs) < 2: out[mid] = np.zeros(K, np.float64); continue
                        gb = kit6.collate_graphs([g if g is not None else dummy_g for g in gs], device)
                        H, av, gm, adj, ael = mod.encode_graphs(gb, edge_drop=0.0); Ag = H.shape[1]; ael_np = ael.cpu().numpy()
                        unpacked = [tv14.unpack_compact_dag_rec(dags.get(s), max_atoms_cap=Ag) for s in cs]
                        vg = np.array([g is not None and u[6] > 0 for g, u in zip(gs, unpacked)], dtype=bool)
                        if vg.sum() < 2: out[mid] = np.zeros(K, np.float64); continue
                        mk_ = max(max(u[6] for u in unpacked), 1)
                        mr_t = torch.zeros((K, mk_, Ag), device=device); ff_t = torch.zeros((K, mk_, 13), device=device); fv_t = torch.zeros((K, mk_), dtype=torch.bool, device=device)
                        dbl, dsl, ddl, mr_full_l = [], [], [], []
                        for ci, (mr, ff13, _, _, ds, dd, fn, na) in enumerate(unpacked):
                            if fn > 0:
                                mrp = np.zeros((fn, Ag), np.float32); mrp[:, :min(na, Ag)] = mr[:, :min(na, Ag)]
                                mr_full_l.append(mrp); mr_t[ci, :fn] = torch.from_numpy(mrp).to(device); ff_t[ci, :fn] = torch.from_numpy(ff13).to(device); fv_t[ci, :fn] = True
                                if len(ds) > 0:
                                    dbl.append(torch.full((len(ds),), ci, dtype=torch.long, device=device)); dsl.append(torch.from_numpy(ds).to(device)); ddl.append(torch.from_numpy(dd).to(device))
                            else:
                                fv_t[ci, 0] = True; mr_full_l.append(None)
                        z0 = torch.zeros(0, dtype=torch.long, device=device)
                        db = torch.cat(dbl) if dbl else z0; ds_t = torch.cat(dsl) if dsl else z0; dd_t = torch.cat(ddl) if ddl else z0
                        cg = defaultdict(list)
                        for sp in scans_by_mid[mid][:16]:
                            cer, ckn, cst, csp = _parse_ce(sp["collision_energy_ev"])
                            is_t = 1.0 if "tims" in sp["instrument_type"].lower() else 0.0
                            cg[(sp["adduct"], kit6.adduct_to_index(sp["adduct"]), round(cer / 5.0) * 5.0, ckn, cst, round(csp / 5.0) * 5.0, sp["pol"], is_t, round(sp["precursor_mz"], 1))].append(sp)
                        acc, wtot = np.zeros(K, np.float64), 0.0
                        for (ad, aid, cer, ckn, cst, csp, pol, is_t, prr), grp in cg.items():
                            aid_t = torch.full((K,), aid, dtype=torch.long, device=device); ce_t = torch.full((K,), cer, device=device)
                            ck_t = torch.full((K,), ckn, device=device); st_t = torch.full((K,), cst, device=device); sp_t = torch.full((K,), csp, device=device)
                            pol_t = torch.full((K,), float(pol), device=device); it_t = torch.full((K,), is_t, device=device); pr_t = torch.full((K,), prr, device=device)
                            if arch == "v14":
                                _, cha = v14_mod.get_ion_channel_offsets_v14(ad, pol)
                                cht = torch.from_numpy(cha).to(device).unsqueeze(0).expand(K, -1)
                                cond = mod.encode_condition(aid_t, ce_t, ck_t, st_t, sp_t, pol_t, it_t, pr_t)
                                pred = mod.predict_from_graph_tokens(H, av, gm, adj, ael, mr_t, ff_t, fv_t, db, ds_t, dd_t, cond, cht).float().cpu().numpy()
                                fgl = [v14_mod.compute_frag_channel_gate_v14(mr_full_l[ci], ael_np[ci], cha)[0] if vg[ci] else None for ci in range(K)]
                            elif arch == "v12":
                                _, cha = v12_mod.get_ion_channel_offsets_v12(ad, pol)
                                cht = torch.from_numpy(cha).to(device).unsqueeze(0).expand(K, -1)
                                cond = mod.encode_condition(aid_t, ce_t, ck_t, st_t, sp_t, pol_t, it_t, pr_t)
                                pred = mod.predict_from_graph_tokens(H, av, gm, adj, ael, mr_t, ff_t, fv_t, db, ds_t, dd_t, cond, cht).float().cpu().numpy()
                                fgl = [v12_mod.compute_frag_channel_gate_v12(mr_full_l[ci], ael_np[ci], cha)[0] if vg[ci] else None for ci in range(K)]
                            else:
                                _, cha = v12_mod.get_ion_channel_offsets_v12(ad, pol)
                                cht = torch.from_numpy(cha).to(device).unsqueeze(0).expand(K, -1)
                                cc = mod.encode_chem_condition(aid_t, pol_t, it_t, pr_t); cf = mod.encode_full_condition(aid_t, ce_t, ck_t, st_t, sp_t, pol_t, it_t, pr_t)
                                pred = mod.predict_from_graph_tokens(H, av, gm, adj, ael, mr_t, ff_t, fv_t, db, ds_t, dd_t, cc, cf, ce_t, st_t, sp_t, cht).float().cpu().numpy()
                                fgl = [v12_mod.compute_frag_channel_gate_v12(mr_full_l[ci], ael_np[ci], cha)[0] if vg[ci] else None for ci in range(K)]
                            tims_off = -1.5 if is_t > 0.5 else 0.0
                            for sp in grp:
                                wsp = 1.0
                                for ci in range(K):
                                    if vg[ci]:
                                        if arch == "v14":
                                            cs_, _, _, ws = v14_mod.score_forward_v14_tims_cal(sp["mzs"], sp["intensities"], sp["precursor_mz"], pol, ad, unpacked[ci][2], fgl[ci], pred[ci, :unpacked[ci][6], :], tims_offset_ppm=tims_off)
                                            acc[ci] += ws * cs_; wsp = ws
                                        else:
                                            c05, c75, c10, ent = v12_mod.score_forward_v12_multi_metric(sp["mzs"], sp["intensities"], sp["precursor_mz"], pol, ad, unpacked[ci][2], fgl[ci], pred[ci, :unpacked[ci][6], :])
                                            acc[ci] += 0.25 * c05 + 0.25 * c75 + 0.20 * c10 + 0.30 * ent
                                wtot += wsp
                        out[mid] = np.where(vg, acc / max(wtot, 1e-8), -1e9)
                return out

            rdir = assets["rayk_dir"]
            dag_jobs = []
            if rdir:
                dag_jobs.extend([
                    ("rayk_v12c", "v12", rdir / "v12c_ep24_final.pt"),
                    ("rayk_rrkm", "rrkm", rdir / "rrkm_v1_ep20_best.pt"),
                    ("rayk_v12a", "v12", rdir / "v12_ep18_best.pt"),
                    ("rayk_v12b", "v12", rdir / "v12b_ep14_best.pt"),
                ])
            if assets["v14_pt"]:
                dag_jobs.append(("zjzdgrzh_v14", "v14", Path(assets["v14_pt"])))
            for nm, ar, p in dag_jobs:
                if p.is_file():
                    _run_safe(nm, lambda p=p, ar=ar: _score_dag(p, ar))

    return scores, timings


# ==============================================================================
# 5. Family Meta-Fusion, Rank-1 Adjudication & Submission Invariant Assembly
# ==============================================================================

def compute_family_meta_scores(
    mid: str,
    slate: List[str],
    scores_by_model: Dict[str, Dict[str, np.ndarray]],
    ice_scores: Optional[Dict[str, Optional[float]]] = None,
    gl_scores: Optional[Dict[str, Optional[float]]] = None,
    base_rank_weight: float = 0.20,
    n_base_len: int = 25,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Combine available Stage-2 models into 8 orthogonal family composites + ICE/GL + base prior."""
    K = len(slate)
    fam_vecs: Dict[str, np.ndarray] = {}

    for fname, mems in FAMILY_MEMBER_WEIGHTS.items():
        acc = np.zeros(K, dtype=np.float64)
        wsum = 0.0
        for mname, mw in mems.items():
            mdict = scores_by_model.get(mname)
            if mdict is None or mid not in mdict:
                continue
            v = np.asarray(mdict[mid], dtype=np.float64)
            if len(v) != K:
                continue
            ok = np.isfinite(v) & (v > -1e8)
            if ok.sum() < 2:
                continue
            acc += mw * zvec(v, ok)
            wsum += mw
        if wsum > 0.0:
            fam_vecs[fname] = zvec(acc / wsum)

    # Family-balanced reliability-weighted RRF across completed families
    active_fams = [f for f in WRRF_FAMILY_PRIOR if f in fam_vecs]
    if active_fams:
        fam_vecs["F_WRRF"] = weighted_rrf_cols(
            [fam_vecs[f] for f in active_fams],
            [WRRF_FAMILY_PRIOR[f] for f in active_fams],
            k_rrf=4.0,
        )

    meta = np.zeros(K, dtype=np.float64)
    fw_sum = 0.0
    for fn, fw in META_FAMILY_WEIGHTS.items():
        if fn in fam_vecs:
            meta += fw * fam_vecs[fn]
            fw_sum += fw
    meta_z = zvec(meta / max(fw_sum, 1e-8)) if fw_sum > 0.0 else np.zeros(K, dtype=np.float64)

    # Add preserved e160 ICEBERG + GLACIER signals for Stage-1 candidates they scored (neutral 0.0 otherwise)
    sim_cols = []
    for sd_raw in (ice_scores, gl_scores):
        if not sd_raw:
            continue
        arr = np.array([float(sd_raw[s]) if (s in sd_raw and sd_raw[s] is not None and np.isfinite(float(sd_raw[s]))) else np.nan for s in slate], dtype=np.float64)
        if np.isfinite(arr).sum() >= 2:
            z_s = np.zeros(K, dtype=np.float64)
            ok = np.isfinite(arr)
            z_s[ok] = zvec(arr[ok])
            sim_cols.append(z_s)
    if sim_cols:
        meta_z = zvec(0.92 * meta_z + 0.08 * zvec(np.mean(sim_cols, axis=0)))

    # Smooth base rank prior (-log1p(rank) for incoming 0.532 candidates; tail -log1p(n_base_len) for rescued)
    if base_rank_weight > 0.0 and K > 1:
        r_idx = np.minimum(np.arange(K, dtype=np.float64), float(n_base_len))
        rk_prior = zvec(-np.log1p(r_idx))
        final = zvec(meta_z + base_rank_weight * rk_prior)
    else:
        final = meta_z

    return final, fam_vecs


def adjudicate_order(
    slate: List[str],
    meta_scores: np.ndarray,
    fam_vecs: Dict[str, np.ndarray],
    has_neg: bool,
    lib_max: float,
    canon_ik14: Callable[[str], Optional[str]],
    consensus_k_req: int = 3,
    consensus_tau_pos: float = 0.0,
    consensus_tau_neg: float = 0.0,
) -> List[str]:
    """Select final unique <=25 SMILES list with library shield & consensus Rank-1 gating."""
    K = len(slate)
    if K <= 1 or lib_max >= 0.85:
        out_s, seen = [], set()
        for s in slate:
            k = canon_ik14(s)
            if k and k not in seen:
                seen.add(k); out_s.append(s)
                if len(out_s) == 25: break
        return out_s

    ord_idx = np.argsort(-meta_scores, kind="stable")
    if lib_max >= 0.80:
        # Strict library-hit Rank-1 preservation; rerank slots 2..25
        chosen = [0] + [int(i) for i in ord_idx if int(i) != 0]
    else:
        top_cand = int(ord_idx[0])
        if top_cand == 0:
            chosen = list(map(int, ord_idx))
        else:
            # Verify whether challenger truly wins multi-family consensus or is already far ahead
            margin = float(meta_scores[top_cand] - meta_scores[0])
            tau = consensus_tau_neg if has_neg else consensus_tau_pos
            core_fams = [f for f in ("F_BiEnc4", "F_Cos8", "F_V10Ens", "F_JNCross", "F_CombDAG", "F_Qingyu", "F_Phys") if f in fam_vecs]
            n_agree = sum(1 for f in core_fams if fam_vecs[f][top_cand] > fam_vecs[f][0])
            # Stronger safeguard if Rank 1 was kept by v74 vs rescued candidate >= 25
            req = consensus_k_req if len(core_fams) >= consensus_k_req else max(1, len(core_fams))
            if margin >= tau and n_agree >= req:
                chosen = [top_cand] + [int(i) for i in ord_idx if int(i) != top_cand]
            else:
                chosen = [0] + [int(i) for i in ord_idx if int(i) != 0]

    deduped, seen = [], set()
    for i in chosen:
        s = slate[int(i)]
        k = canon_ik14(s)
        if k and k not in seen:
            seen.add(k)
            deduped.append(s)
            if len(deduped) == 25:
                break
    return deduped


def _load_lib_max(work_dir: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    ev_p = work_dir / "frozen_candidate_evidence.parquet"
    if ev_p.is_file():
        try:
            ev = pd.read_parquet(ev_p, columns=["molecule_id", "library_max"])
            for mid, val in ev.groupby("molecule_id")["library_max"].max().items():
                if np.isfinite(val):
                    out[str(mid)] = max(out.get(str(mid), 0.0), float(val))
        except Exception:
            pass
    aa_p = work_dir / "analog_audit.csv"
    if aa_p.is_file():
        try:
            aa = pd.read_csv(aa_p)
            if "molecule_id" in aa.columns and "direct" in aa.columns:
                for mid, val in zip(aa["molecule_id"].astype(str), aa["direct"].astype(float)):
                    if np.isfinite(val):
                        out[mid] = max(out.get(mid, 0.0), float(val))
        except Exception:
            pass
    return out


def run_v75_grandmaster_pipeline(
    work_dir: Path = Path("/kaggle/working"),
    sub_path: Path = Path("/kaggle/working/submission.csv"),
    search_roots: Sequence[Path] = (Path("/kaggle/input"), Path("/kaggle/working")),
    test_parquet: Optional[Path] = None,
    e160_state: Optional[dict] = None,
    is_rerun: bool = True,
    nb_t0: Optional[float] = None,
    time_guard_hours: float = 8.4,
    max_slate: int = 45,
    max_smoke_mols: int = 4,
    dry_run_no_write: bool = False,
    device: Optional[str] = None,
) -> dict:
    """Execute fail-closed v75 Stage-1 Rescue + Multi-Paradigm Fam8 Ensemble + Adjudication."""
    t0 = time.time()
    work_dir = Path(work_dir)
    sub_path = Path(sub_path)
    audit: Dict[str, Any] = {"status": "started", "is_rerun": is_rerun, "max_slate": max_slate}

    if not sub_path.is_file():
        audit["status"] = f"skipped: missing {sub_path}"
        return audit

    backup_p = work_dir / "submission_pre_v75.csv"
    if not dry_run_no_write:
        shutil.copyfile(sub_path, backup_p)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    audit["device"] = device
    deadline = (float(nb_t0) + time_guard_hours * 3600.0) if nb_t0 is not None else None

    if test_parquet is None:
        test_parquet = _find_first([Path(p) for p in search_roots], "test.parquet", avoid="sample_submission")
    if test_parquet is None or not Path(test_parquet).is_file():
        audit["status"] = "skipped: test.parquet not found"
        return audit

    assets = discover_assets(search_roots)
    if assets["v2_dir"] is None or assets["fp_bits"] is None or assets["casmi_dir"] is None:
        audit["status"] = "skipped: missing v2_pool or casmi package"
        return audit

    sub_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    col = "smiles" if "smiles" in sub_df.columns else "predicted_smiles"
    test_df = pd.read_parquet(test_parquet)
    test_mids = set(test_df["molecule_id"].astype(str).unique())

    lib_max_map = _load_lib_max(work_dir)
    base_cands: Dict[str, List[str]] = {}
    seps: Dict[str, str] = {}
    active_mids: List[str] = []
    for row in sub_df.itertuples(index=False):
        mid = str(row.molecule_id)
        raw = str(getattr(row, col))
        sep = ";" if ";" in raw else " "
        cands = [s.strip() for s in raw.split(sep) if s.strip()]
        base_cands[mid] = cands
        seps[mid] = sep
        if mid in test_mids and len(cands) >= 2 and lib_max_map.get(mid, 0.0) < 0.85:
            active_mids.append(mid)

    # In smoke commit mode (12 visible mols), test a small sample ignoring lib_shield if all were shielded
    if not is_rerun and len(active_mids) == 0:
        active_mids = [str(m) for m in sorted(test_mids) if len(base_cands.get(str(m), [])) >= 2][:max_smoke_mols]
        smoke_dry_selftest = True
    else:
        smoke_dry_selftest = False
        if not is_rerun:
            active_mids = active_mids[:max_smoke_mols]

    audit["n_active_mols"] = len(active_mids)
    audit["smoke_dry_selftest"] = smoke_dry_selftest
    if not active_mids:
        audit["status"] = "no active molecules: submission unchanged"
        return audit

    canon_ik14 = build_canon_ik14_fn()
    e004_p = work_dir / "e004_candidate_inputs.json"
    (
        slates, bi_scores, extra_fps,
        chem_mod, fpnet6_mod, n5,
        spec_bundle, fp_bits, pool_row_by_smi, pool_fp,
    ) = build_rescue_slates(
        active_mids, base_cands, test_df, assets, e004_p if e004_p.is_file() else None,
        canon_ik14, device=device, max_slate=max_slate,
    )
    audit["rescued_avg_slate"] = round(float(np.mean([len(slates[m]) for m in active_mids])), 2)
    audit["rescued_added"] = int(sum(max(0, len(slates[m]) - len(base_cands[m][:25])) for m in active_mids))

    all_scores, timings = score_stage2_models(
        active_mids, slates, test_df, assets, spec_bundle, fp_bits,
        pool_row_by_smi, pool_fp, extra_fps, chem_mod, fpnet6_mod, n5,
        bi_scores, device=device, deadline=deadline, raise_on_error=(not is_rerun),
    )
    audit["models_scored"] = sorted(all_scores.keys())
    audit["timings_s"] = timings

    # Polarity flags per active molecule + optional ICEBERG/GLACIER scores from e160
    has_neg_map = (
        test_df.assign(_neg=test_df["ionization_mode"].astype(str).str.lower().str.startswith("neg"))
        .groupby("molecule_id")["_neg"].any().to_dict()
    )
    ice_all = (e160_state or {}).get("_ice_out") or {}
    gl_all = (e160_state or {}).get("_gl_out") or {}

    active_set = set(active_mids)
    new_preds: List[str] = []
    n_changed = 0
    n_r1_changed = 0
    n_rescued_top25 = 0
    n_rescued_r1 = 0

    for row in sub_df.itertuples(index=False):
        mid = str(row.molecule_id)
        orig = base_cands[mid]
        sep = seps[mid]
        if mid not in active_set or smoke_dry_selftest:
            # Verify scoring still works during dry selftest without overwriting shielded commit
            if mid in active_set:
                meta_s, fvecs = compute_family_meta_scores(mid, slates[mid], all_scores, ice_all.get(mid), gl_all.get(mid), base_rank_weight=0.20)
                test_ord = adjudicate_order(slates[mid], meta_s, fvecs, bool(has_neg_map.get(mid, False)), 0.0, canon_ik14)
                assert 1 <= len(test_ord) <= 25
            new_preds.append(sep.join(orig[:25]))
            continue

        is_neg = bool(has_neg_map.get(mid, False))
        wb = 0.12 if is_neg else 0.22
        meta_s, fvecs = compute_family_meta_scores(mid, slates[mid], all_scores, ice_all.get(mid), gl_all.get(mid), base_rank_weight=wb)
        out_list = adjudicate_order(
            slates[mid], meta_s, fvecs, is_neg, lib_max_map.get(mid, 0.0), canon_ik14,
            consensus_k_req=3, consensus_tau_pos=0.0, consensus_tau_neg=0.0,
        )
        assert 1 <= len(out_list) <= 25 and all(";" not in x and x for x in out_list)

        orig_set = {canon_ik14(x) for x in orig[:25]}
        if out_list != orig[:25]:
            n_changed += 1
        if out_list[0] != orig[0]:
            n_r1_changed += 1
            if canon_ik14(out_list[0]) not in orig_set:
                n_rescued_r1 += 1
        n_rescued_top25 += sum(1 for x in out_list if canon_ik14(x) not in orig_set)
        new_preds.append(sep.join(out_list))

    audit.update({
        "n_changed": n_changed,
        "n_r1_changed": n_r1_changed,
        "n_rescued_top25": n_rescued_top25,
        "n_rescued_r1": n_rescued_r1,
        "elapsed_s": round(time.time() - t0, 2),
    })

    if not dry_run_no_write:
        out_df = sub_df.copy()
        out_df[col] = new_preds
        assert len(out_df) == len(sub_df) and (out_df["molecule_id"].values == sub_df["molecule_id"].values).all()
        tmp_p = work_dir / "submission.v75_tmp.csv"
        out_df.to_csv(tmp_p, index=False)
        rt = pd.read_csv(tmp_p, dtype=str, keep_default_na=False)
        assert rt.equals(out_df)
        os.replace(tmp_p, sub_path)
        (work_dir / "v75_grandmaster_audit.json").write_text(json.dumps(audit, indent=2))
    audit["status"] = "applied"
    print("[v75]", json.dumps(audit), flush=True)
    return audit
