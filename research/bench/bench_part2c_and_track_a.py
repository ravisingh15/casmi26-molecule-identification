"""Benchmark Part 2C (Track B: V7-G_XINST, V7-X_XINST, V7-CrossPhys) + Track A (496 TimNP-CV-500 Zero-Leakage Stage-1 CV)."""
from __future__ import annotations

from collections import defaultdict
import math
import multiprocessing as mp
import pathlib
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

pathlib.WindowsPath = pathlib.PosixPath
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent


def mrr_at_25(scores: np.ndarray, truth_idx: int) -> tuple[float, int]:
    order = np.argsort(-scores, kind="stable")[:25]
    pos = np.flatnonzero(order == truth_idx)
    if len(pos) == 0:
        return 0.0, 0
    rk = int(pos[0]) + 1
    return 1.0 / rk, rk


def eval_track_b(name: str, queries: list[dict], truth_indices: list[int], score_map: dict[str, np.ndarray]) -> dict:
    groups = {"ALL": [], "B1_eval492": [], "B2_ext3": [], "POS_ONLY": [], "HAS_NEG": []}
    t1s, r5s = [], []
    for q, tidx in zip(queries, truth_indices):
        sc = np.where(np.isfinite(score_map[q["molecule_id"]]), score_map[q["molecule_id"]], -1e9)
        mrr, rk = mrr_at_25(sc, tidx)
        t1s.append(1.0 if rk == 1 else 0.0)
        r5s.append(1.0 if 1 <= rk <= 5 else 0.0)
        groups["ALL"].append(mrr)
        groups["B1_eval492" if q["dataset"].startswith("eval492") else "B2_ext3"].append(mrr)
        pols = {s["ionization_mode"] for s in q["scans"]}
        groups["HAS_NEG" if "negative" in pols else "POS_ONLY"].append(mrr)
    res = {k: (float(np.mean(v)) if v else 0.0) for k, v in groups.items()}
    res["TOP1"], res["R5"] = float(np.mean(t1s)), float(np.mean(r5s))
    print(
        f"{name:24s} | ALL={res['ALL']:.4f} (T1={res['TOP1']:.3f}, R5={res['R5']:.3f}) | "
        f"B1={res['B1_eval492']:.4f} | B2={res['B2_ext3']:.4f} | "
        f"POS={res['POS_ONLY']:.4f} | NEG+DUAL={res['HAS_NEG']:.4f}",
        flush=True,
    )
    return res


def eval_track_a(name: str, queries: list[dict], truth_indices: list[int], score_map: dict[str, np.ndarray]) -> dict:
    groups = {"ALL": [], "ENP206": [], "TIMNP_OTHER": [], "POS_ONLY": [], "HAS_NEG": []}
    t1s, r5s = [], []
    for q, tidx in zip(queries, truth_indices):
        sc = np.where(np.isfinite(score_map[q["molecule_id"]]), score_map[q["molecule_id"]], -1e9)
        mrr, rk = mrr_at_25(sc, tidx)
        t1s.append(1.0 if rk == 1 else 0.0)
        r5s.append(1.0 if 1 <= rk <= 5 else 0.0)
        groups["ALL"].append(mrr)
        groups["ENP206" if q["dataset"] == "enp206" else "TIMNP_OTHER"].append(mrr)
        pols = {s["ionization_mode"] for s in q["scans"]}
        groups["HAS_NEG" if "negative" in pols else "POS_ONLY"].append(mrr)
    res = {k: (float(np.mean(v)) if v else 0.0) for k, v in groups.items()}
    res["TOP1"], res["R5"] = float(np.mean(t1s)), float(np.mean(r5s))
    print(
        f"{name:24s} | TIMNP={res['ALL']:.4f} (T1={res['TOP1']:.3f}, R5={res['R5']:.3f}) | "
        f"ENP206={res['ENP206']:.4f} | OTHER={res['TIMNP_OTHER']:.4f} | "
        f"POS={res['POS_ONLY']:.4f} | NEG+DUAL={res['HAS_NEG']:.4f}",
        flush=True,
    )
    return res


def _worker_track_a_mols(smis: list[str]) -> list[tuple]:
    RDLogger.DisableLog("rdApp.*")
    for p in (
        str(ROOT / "research/public_assets/jn_v7xi"),
        str(ROOT / "research/public_assets/jn_v10"),
        str(ROOT / "research/public_assets/zjzdgrzh_full"),
        str(ROOT / "research/public_assets/rayk_full"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)
    import v6_phys_kit as kit6  # type: ignore
    import magma_v2_kit as mk  # type: ignore
    import build_comb_dag_cache as bcdc  # type: ignore

    r2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    morg512 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(64)
    te.SetMaxTransforms(64)
    pats = {
        "amide": Chem.MolFromSmarts("[CX3](=O)[NX3]"),
        "ester": Chem.MolFromSmarts("[CX3](=O)[OX2][#6]"),
        "phenol": Chem.MolFromSmarts("[OX2H]c"),
        "aliph_oh": Chem.MolFromSmarts("[OX2H][CX4]"),
        "ether": Chem.MolFromSmarts("[OD2]([#6])[#6]"),
        "sulfonam": Chem.MolFromSmarts("[SX4](=O)(=O)[NX3]"),
        "urea": Chem.MolFromSmarts("[NX3][CX3](=O)[NX3]"),
        "nitrile": Chem.MolFromSmarts("[CX2]#[NX1]"),
        "cf3": Chem.MolFromSmarts("[CX4](F)(F)F"),
        "piperaz": Chem.MolFromSmarts("C1CNCCN1"),
    }

    out = []
    for s in smis:
        g, fi, dag, fp2048, fm = None, None, None, None, ""
        npx = np.zeros(552, dtype=np.float32)
        m = Chem.MolFromSmiles(str(s)) if s else None
        if m is not None and m.GetNumAtoms() > 0:
            fm = rdMolDescriptors.CalcMolFormula(m)
            try:
                g = kit6.smiles_to_graph(s, max_atoms=96)
            except Exception:
                g = None
            try:
                fi = mk.enumerate_cleavage_v2(s, max_frags_out=255, return_masks=True)
            except Exception:
                fi = None
            try:
                dag = bcdc.build_one_compact_dag(s, max_atoms=96, max_frags=192)
            except Exception:
                dag = None
            m_no = Chem.Mol(m)
            Chem.RemoveStereochemistry(m_no)
            try:
                m_t = te.Canonicalize(m_no)
            except Exception:
                m_t = m_no
            fp2048 = r2.GetFingerprintAsNumPy(m_t).astype(np.uint8)
            if m_no.GetNumAtoms() > 1:
                n_a = float(m_no.GetNumAtoms())
                cnt = {6: 0, 7: 0, 8: 0, 9: 0, 15: 0, 16: 0, 17: 0, 35: 0, 53: 0}
                for a in m_no.GetAtoms():
                    z = a.GetAtomicNum()
                    if z in cnt:
                        cnt[z] += 1
                n_c, n_o, n_n = max(float(cnt[6]), 1.0), float(cnt[8]), float(cnt[7])
                n_hal = float(cnt[9] + cnt[17] + cnt[35] + cnt[53])
                ars = m_no.GetRingInfo().AtomRings()
                r34 = sum(1 for r in ars if len(r) <= 4)
                r5 = sum(1 for r in ars if len(r) == 5)
                r6 = sum(1 for r in ars if len(r) == 6)
                r7p = sum(1 for r in ars if len(r) >= 7)
                try:
                    n_ch = len(Chem.FindMolChiralCenters(m_no, includeUnassigned=True, useLegacyImplementation=True))
                except Exception:
                    n_ch = 0
                npx[0:14] = [
                    n_a / 50.0, cnt[6] / 35.0, n_o / 12.0, n_n / 6.0, cnt[16] / 3.0, cnt[15] / 2.0,
                    cnt[9] / 3.0, cnt[17] / 3.0, (cnt[35] + cnt[53]) / 2.0, n_o / n_c, n_n / n_c,
                    (n_o + n_n) / n_c, float(n_hal > 0), float(n_n == 0 and n_o >= 2),
                ]
                npx[14:28] = [
                    rdMolDescriptors.CalcNumRings(m_no) / 6.0, rdMolDescriptors.CalcNumAromaticRings(m_no) / 4.0,
                    rdMolDescriptors.CalcNumAliphaticRings(m_no) / 5.0, rdMolDescriptors.CalcNumHeterocycles(m_no) / 4.0,
                    rdMolDescriptors.CalcNumAromaticCarbocycles(m_no) / 3.0, rdMolDescriptors.CalcNumAliphaticCarbocycles(m_no) / 4.0,
                    rdMolDescriptors.CalcNumAliphaticHeterocycles(m_no) / 3.0, rdMolDescriptors.CalcNumAromaticHeterocycles(m_no) / 3.0,
                    rdMolDescriptors.CalcNumSpiroAtoms(m_no) / 2.0, rdMolDescriptors.CalcNumBridgeheadAtoms(m_no) / 4.0,
                    r34 / 2.0, r5 / 3.0, r6 / 4.0, r7p / 2.0,
                ]
                npx[28:40] = [
                    rdMolDescriptors.CalcFractionCSP3(m_no), n_ch / 8.0, n_ch / n_a,
                    rdMolDescriptors.CalcNumRotatableBonds(m_no) / 10.0, min(Descriptors.TPSA(m_no), 250.0) / 250.0,
                    Lipinski.NumHDonors(m_no) / 6.0, Lipinski.NumHAcceptors(m_no) / 10.0,
                    len(m_no.GetSubstructMatches(pats["amide"])) / 4.0, len(m_no.GetSubstructMatches(pats["ester"])) / 4.0,
                    (len(m_no.GetSubstructMatches(pats["phenol"])) + len(m_no.GetSubstructMatches(pats["aliph_oh"]))) / 6.0,
                    sum(len(m_no.GetSubstructMatches(pats[k])) for k in ("sulfonam", "urea", "cf3", "piperaz", "nitrile")) / 3.0,
                    len(m_no.GetSubstructMatches(pats["ether"])) / 5.0,
                ]
                npx[40:] = morg512.GetFingerprintAsNumPy(m_no).astype(np.float32)
        out.append((s, g, fi, dag, fp2048, fm, npx))
    return out


def _worker_phys64_tims(mol_batch: list[tuple[str, list[dict], list[str]]]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    sys.path.insert(0, str(ROOT / "research/public_assets/zjzdgrzh_full"))
    import physbreak_features as pf  # type: ignore
    cache = {}
    out = []
    for mid, specs, cands in mol_batch:
        X, V = pf.extract_slate_phys_features(specs, cands, cand_cache=cache, tims_ppm_offset=-1.5)
        out.append((mid, X, V))
    return out


def predict_compiled_trees(tree_dict: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    X64 = np.asarray(X, dtype=np.float64)
    N = X64.shape[0]
    left, right, feat, thresh, val = (
        tree_dict["left"], tree_dict["right"], tree_dict["feat"], tree_dict["thresh"], tree_dict["val"]
    )
    out = np.zeros(N, dtype=np.float64)
    for t in range(left.shape[0]):
        lc_t, rc_t, ft_t, th_t, vl_t = left[t], right[t], feat[t], thresh[t], val[t]
        node = np.zeros(N, dtype=np.int32)
        while True:
            is_int = lc_t[node] >= 0
            if not np.any(is_int):
                break
            act = np.flatnonzero(is_int)
            nd = node[act]
            node[act] = np.where(X64[act, ft_t[nd]] <= th_t[nd], lc_t[nd], rc_t[nd])
        out += vl_t[node]
    return out


def _parse_ce(ce_val) -> tuple[float, float, float, float]:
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


def score_v7_family(
    queries: list[dict],
    shuffled_cands: list[list[str]],
    graphs: dict,
    v10_fi: dict,
    fp_map: dict,
    formula_map: dict[str, str],
    v7g_ckpt: Path,
    v7x_ckpt: Path,
    v7cp_ckpt: Path,
    device: torch.device,
) -> tuple[dict, dict, dict]:
    sys.path.insert(0, str(ROOT / "research/public_assets/jn_v7xi"))
    sys.path.insert(0, str(ROOT / "research/public_assets/jn_v7cp"))
    import v6_phys_kit as kit6  # type: ignore
    import v7_xinst_kit as kit7  # type: ignore
    import v7_crossphys_kit as kitc  # type: ignore
    import magma_v2_kit as mk  # type: ignore

    dummy_g = (np.zeros((1, 8), np.uint8), np.zeros(0, np.uint8), np.zeros(0, np.uint8), np.zeros(0, np.uint8))

    # 1. V7GraphXInst + V7CrossPhysHead
    ck_g = torch.load(v7g_ckpt, map_location="cpu", weights_only=False)
    m_g = kit7.V7GraphXInst(ck_g["cfg"]).to(device).eval()
    m_g.load_state_dict(ck_g["state_dict"], strict=True)
    temp_g = float(ck_g["cfg"]["temperature"])

    ck_cp = torch.load(v7cp_ckpt, map_location="cpu", weights_only=False)
    m_cp = kitc.V7CrossPhysHead(**ck_cp["cfg"]).to(device).eval()
    m_cp.load_state_dict(ck_cp["state_dict"], strict=True)

    sc_g, sc_cp = {}, {}
    P_CP = 48
    with torch.inference_mode():
        for q, cands in zip(queries, shuffled_cands):
            mid = q["molecule_id"]
            K = len(cands)
            gs = [graphs.get(s) for s in cands]
            vg = np.array([g is not None for g in gs], dtype=bool)
            if vg.sum() < 2:
                sc_g[mid] = np.zeros(K, dtype=np.float64)
                sc_cp[mid] = np.zeros(K, dtype=np.float64)
                continue
            gb = kit6.collate_graphs([g if g is not None else dummy_g for g in gs], device)
            g_mol, h_tok, a_w, a_m = m_g.encode_graphs(gb, edge_drop=0.0)
            h_atoms, a_valid, _, _, _ = kitc.extract_v7g_graph_tokens(m_g, gb)
            Ag = h_atoms.shape[1]

            # 96-peak batch for V7GraphXInst + 48-peak batch for CrossPhys
            x96_l, l96_l, m4_l, a4_l = [], [], [], []
            x48_l, l48_l, raw_sp = [], [], []
            for sp in q["scans"][:16]:
                mz = np.asarray(sp["mzs"], dtype=np.float64)
                it = np.asarray(sp["intensities"], dtype=np.float64)
                prec = float(sp["precursor_mz"])
                ad_s = str(sp["adduct"])
                pol_f = 1.0 if int(sp["pol"]) >= 0 else -1.0
                pol_i = 1 if pol_f >= 0 else -1
                cev, cek, _, _ = _parse_ce(sp.get("collision_energy_ev"))
                meta4 = kit6.build_meta_v4(prec, cev if cek else 0.0, cek, pol_f)
                aid = kit6.adduct_to_index(ad_s)
                pk96, n96 = kit6.build_peak_tensor_v4(mz.astype(np.float32), it.astype(np.float32), prec, max_peaks=96)
                pk48, n48 = kit6.build_peak_tensor_v4(mz.astype(np.float32), it.astype(np.float32), prec, max_peaks=P_CP)
                x96_l.append(pk96); l96_l.append(n96); m4_l.append(meta4); a4_l.append(aid)
                ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
                m_f, i_f = mz[ok], it[ok]
                if len(m_f) > P_CP:
                    ix = np.argsort(-i_f)[:P_CP]; ix.sort()
                    m_f, i_f = m_f[ix], i_f[ix]
                x48_l.append(pk48); l48_l.append(n48)
                raw_sp.append((m_f, i_f, prec, pol_i, ad_s))

            x96 = torch.as_tensor(np.stack(x96_l), device=device, dtype=torch.float32)
            l96 = torch.as_tensor(l96_l, device=device, dtype=torch.long)
            m4 = torch.as_tensor(np.stack(m4_l), device=device, dtype=torch.float32)
            a4 = torch.as_tensor(a4_l, device=device, dtype=torch.long)
            z_s, p_tok, p_w, p_v, _, _, q_s = m_g.encode_spectra_with_quality(x96, l96, m4, a4)
            ns = len(raw_sp)
            s_glob = (z_s.float() @ g_mol.float().T) / temp_g
            s_ms = m_g.maxsim_pair_scores(
                p_tok, p_w, p_v,
                h_tok.unsqueeze(0).expand(ns, -1, -1, -1),
                a_w.unsqueeze(0).expand(ns, -1, -1),
                a_m.unsqueeze(0).expand(ns, -1, -1),
            )
            w_g = torch.softmax(q_s.float(), dim=0)
            v7g_vec = (w_g[:, None] * (s_glob + s_ms)).sum(dim=0).cpu().numpy().astype(np.float64)
            sc_g[mid] = np.where(vg, v7g_vec, -1e9)

            # CrossPhys
            x48 = torch.as_tensor(np.stack(x48_l), device=device, dtype=torch.float32)
            l48 = torch.as_tensor(l48_l, device=device, dtype=torch.long)
            hp_b, pv_b, _, _, _, fp_b, ql_b = kitc.extract_v7g_tokens(m_g, x48, l48, m4, a4)
            w_cp = torch.softmax(ql_b.float(), dim=0).cpu().numpy()
            ft_arr, _ = kit6.parse_formula_targets([formula_map.get(s, "") for s in cands])
            ft_t = torch.as_tensor(ft_arr, device=device, dtype=torch.float32)

            acc_cp = np.zeros(K, dtype=np.float64)
            for bi, (m48, i48, prec, pol_i, ad_s) in enumerate(raw_sp):
                fl1 = (fp_b[bi : bi + 1].float() - ft_t).abs().mean(dim=-1)
                pf_np = np.zeros((K, P_CP, Ag, 6), dtype=np.float32)
                pp_np = np.zeros((K, P_CP, 4), dtype=np.float32)
                ms_np = np.zeros((K, 4), dtype=np.float32)
                cm_np = np.zeros((K, 3), dtype=np.float32)
                for ci, s in enumerate(cands):
                    fi = v10_fi.get(s)
                    na = min(Ag, int(fi["n_atoms"])) if fi is not None else 0
                    cal, raw_m, cov1, fexp = mk.score_spectrum_magma_v2(m48, i48, prec, pol_i, ad_s, fi, ppm_sigma=7.0)
                    ms_np[ci] = [cal, raw_m, cov1, fexp]
                    nf = float(len(fi["mass"])) if fi is not None else 0.0
                    nr = float(fi["n_rings"]) if fi is not None else 0.0
                    cm_np[ci] = [math.log1p(max(na, 1)) / 4.5, math.log1p(nr) / 2.5, math.log1p(nf / max(prec - 55.0, 100.0))]
                    if len(m48) > 0 and na > 0:
                        pf, pp = mk.build_peak_atom_cleavage_features(m48, prec, pol_i, ad_s, fi, int(fi["n_atoms"]), ppm_sigma=7.0)
                        pf_np[ci, : len(m48), :na, :] = pf[:, :na, :]
                        pp_np[ci, : len(m48), :] = pp
                ms_t = torch.as_tensor(ms_np, device=device)
                cm_t = torch.as_tensor(cm_np, device=device)
                cphys = torch.cat([ms_t, (fl1.clamp_max(5.0) / 5.0).unsqueeze(-1), cm_t], dim=-1)
                scc, _ = m_cp(
                    hp_b[bi : bi + 1].float().expand(K, P_CP, -1),
                    pv_b[bi : bi + 1].expand(K, P_CP),
                    h_atoms.float(), a_valid,
                    torch.as_tensor(pf_np, device=device), torch.as_tensor(pp_np, device=device),
                    cphys, ms_t[:, 0],
                )
                acc_cp += float(w_cp[bi]) * scc.float().cpu().numpy()
            sc_cp[mid] = np.where(vg, acc_cp, -1e9)
    del m_g, m_cp, ck_g, ck_cp

    # 2. V7SpecXInst
    ck_x = torch.load(v7x_ckpt, map_location="cpu", weights_only=False)
    m_x = kit7.V7SpecXInst(ck_x["cfg"]).to(device).eval()
    m_x.load_state_dict(ck_x["state_dict"], strict=True)
    temp_x = float(ck_x["cfg"]["temperature"])
    fp_bits = int(ck_x["cfg"].get("fp_bits", 2048))
    fp_w = float(ck_x["cfg"].get("fp_score_weight", 2.0))
    sc_x = {}
    with torch.inference_mode():
        for q, cands in zip(queries, shuffled_cands):
            mid = q["molecule_id"]
            K = len(cands)
            fps = [fp_map.get(s) for s in cands]
            vf = np.array([fp is not None for fp in fps], dtype=bool)
            if vf.sum() < 2:
                sc_x[mid] = np.zeros(K, dtype=np.float64)
                continue
            fp_arr = np.stack([fp.astype(np.float32) if fp is not None else np.zeros(fp_bits, np.float32) for fp in fps])
            fp_t = torch.as_tensor(fp_arr, device=device, dtype=torch.float32)
            me = m_x.encode_molecules(fp_t).float()
            x96_l, l96_l, m4_l, a4_l = [], [], [], []
            for sp in q["scans"][:16]:
                prec = float(sp["precursor_mz"])
                ad_s = str(sp["adduct"])
                pol_f = 1.0 if int(sp["pol"]) >= 0 else -1.0
                cev, cek, _, _ = _parse_ce(sp.get("collision_energy_ev"))
                pk96, n96 = kit6.build_peak_tensor_v4(np.asarray(sp["mzs"], np.float32), np.asarray(sp["intensities"], np.float32), prec, max_peaks=96)
                x96_l.append(pk96); l96_l.append(n96)
                m4_l.append(kit6.build_meta_v4(prec, cev if cek else 0.0, cek, pol_f))
                a4_l.append(kit6.adduct_to_index(ad_s))
            z_s, p_s, _, q_s = m_x.encode_spectra_with_quality(
                torch.as_tensor(np.stack(x96_l), device=device, dtype=torch.float32),
                torch.as_tensor(l96_l, device=device, dtype=torch.long),
                torch.as_tensor(np.stack(m4_l), device=device, dtype=torch.float32),
                torch.as_tensor(a4_l, device=device, dtype=torch.long),
            )
            w_x = torch.softmax(q_s.float(), dim=0)
            v7x_vec = (((me @ (w_x[:, None] * z_s.float()).sum(0)) / temp_x) + fp_w * ((fp_t @ (w_x[:, None] * p_s.float()).sum(0)) / fp_bits)).cpu().numpy().astype(np.float64)
            sc_x[mid] = np.where(vf, v7x_vec, -1e9)
    del m_x, ck_x
    return sc_g, sc_x, sc_cp


def main() -> None:
    # Run cleanly on CPU 8 threads to avoid Apple MPS sparse/attention SegFaults
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    if device_str == "cpu":
        torch.set_num_threads(8)
    device = torch.device(device_str)
    print(f"Bench Part 2C & Track A running on device={device_str}", flush=True)

    # ===== PART 1: Track B V7_G_XINST / V7_X_XINST / V7CrossPhys (scores_part2c.pkl) =====
    with open(BENCH_DIR / "scores_part1.pkl", "rb") as f:
        p1 = pickle.load(f)
    with open(BENCH_DIR / "shared_morgan_2048.pkl", "rb") as f:
        tb_fps = pickle.load(f)
    with open(BENCH_DIR / "fwd_feats_cache.pkl", "rb") as f:
        tb_fwd = pickle.load(f)

    tb_q, tb_c, tb_t = p1["queries"], p1["shuffled_cands"], p1["truth_indices"]
    tb_formulas = {}
    for cands in tb_c:
        for s in cands:
            if s not in tb_formulas:
                m = Chem.MolFromSmiles(str(s))
                tb_formulas[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ""

    if not (BENCH_DIR / "scores_part2c.pkl").is_file():
        t0 = time.time()
        sc_g, sc_x, sc_cp = score_v7_family(
            tb_q, tb_c, tb_fwd["graphs"], tb_fwd["v10_fi"], tb_fps, tb_formulas,
            ROOT / "research/public_assets/jn_v7xi/v7_g_xinst_final/final_model.pt",
            ROOT / "research/public_assets/jn_v7xi/v7_x_xinst_final/final_model.pt",
            ROOT / "research/public_assets/jn_v7cp/final_crossphys.pt",
            device,
        )
        print(f"\n--- Track B Part 2C ({time.time()-t0:.1f}s) ---")
        eval_track_b("jn_v7g_xinst", tb_q, tb_t, sc_g)
        eval_track_b("jn_v7x_xinst", tb_q, tb_t, sc_x)
        eval_track_b("jn_v7cp", tb_q, tb_t, sc_cp)
        with open(BENCH_DIR / "scores_part2c.pkl", "wb") as f:
            pickle.dump({"jn_v7g_xinst": sc_g, "jn_v7x_xinst": sc_x, "jn_v7cp": sc_cp}, f)
    else:
        print("Loaded cached scores_part2c.pkl", flush=True)
    del tb_fwd, tb_fps

    # ===== PART 2: Track A (496 TimNP-CV-500, Strict Zero-Leakage Stage-1 CV) =====
    with open(BENCH_DIR / "dual_track_cv.pkl", "rb") as f:
        cv = pickle.load(f)
    ta_q = cv["track_a_timnp"]
    rng = np.random.default_rng(20261214)
    ta_c, ta_t = [], []
    for q in ta_q:
        cs = list(q["candidates"])
        perm = rng.permutation(len(cs))
        sh = [cs[i] for i in perm]
        ta_c.append(sh)
        ta_t.append(sh.index(q["truth_smiles"]))

    uniq_ta = sorted({s for cs in ta_c for s in cs})
    feat_cache_p = BENCH_DIR / "track_a_feats.pkl"
    if feat_cache_p.is_file():
        with open(feat_cache_p, "rb") as f:
            fc = pickle.load(f)
        graphs_a, v10_a, dags_a, fps_a, forms_a, npx_a = (
            fc["graphs"], fc["v10_fi"], fc["dags"], fc["fps"], fc["forms"], fc["npx"]
        )
        print(f"Loaded Track A feat cache ({len(uniq_ta)} SMILES)", flush=True)
    else:
        t0 = time.time()
        chunks = [uniq_ta[i : i + 128] for i in range(0, len(uniq_ta), 128)]
        graphs_a, v10_a, dags_a, fps_a, forms_a, npx_a = {}, {}, {}, {}, {}, {}
        ctx = mp.get_context("spawn")
        with ctx.Pool(8) as pool:
            for batch in pool.imap_unordered(_worker_track_a_mols, chunks):
                for s, g, fi, dag, fp2048, fm, nx in batch:
                    graphs_a[s], v10_a[s], dags_a[s], fps_a[s], forms_a[s], npx_a[s] = g, fi, dag, fp2048, fm, nx
        with open(feat_cache_p, "wb") as f:
            pickle.dump({"graphs": graphs_a, "v10_fi": v10_a, "dags": dags_a, "fps": fps_a, "forms": forms_a, "npx": npx_a}, f)
        print(f"Featurized {len(uniq_ta)} Track A SMILES in {time.time()-t0:.1f}s", flush=True)

    ta_scores: dict[str, dict[str, np.ndarray]] = {}
    print("\n--- Track A Zero-Leakage Stage-1 CV (496 TimNP-CV-500, 206 ENP) ---", flush=True)

    # 1. V7_G_XINST, V7_X_XINST, V7CrossPhys (Stage-1 CV checkpoints!)
    sc_g_cv, sc_x_cv, sc_cp_cv = score_v7_family(
        ta_q, ta_c, graphs_a, v10_a, fps_a, forms_a,
        ROOT / "research/public_assets/jn_v7xi/v7_g_xinst_best/final_model.pt",
        ROOT / "research/public_assets/jn_v7xi/v7_x_xinst_best/final_model.pt",
        ROOT / "research/public_assets/jn_v7cp/best_validation_crossphys.pt",
        device,
    )
    ta_scores["jn_v7g_xinst_cv"] = sc_g_cv
    ta_scores["jn_v7x_xinst_cv"] = sc_x_cv
    ta_scores["jn_v7cp_cv"] = sc_cp_cv
    eval_track_a("jn_v7g_xinst_cv", ta_q, ta_t, sc_g_cv)
    eval_track_a("jn_v7x_xinst_cv", ta_q, ta_t, sc_x_cv)
    eval_track_a("jn_v7cp_cv", ta_q, ta_t, sc_cp_cv)

    for p in (
        str(ROOT / "research/public_assets/jn_v10"),
        str(ROOT / "research/public_assets/jn_v9"),
        str(ROOT / "research/public_assets/jn_v11"),
        str(ROOT / "research/public_assets/zjzdgrzh_full"),
        str(ROOT / "research/public_assets/rayk_full"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    import v6_phys_kit as kit6  # type: ignore
    import v10_fwdfrag_kit as kit10  # type: ignore
    import v9_fwdfrag_kit as kit9  # type: ignore
    import v11_isomer_crossphys_kit as kit11  # type: ignore
    import ms_edge_attn_dag_v14 as v14_mod  # type: ignore
    import train_v14_timsnp_dag as tv14  # type: ignore
    import physbreak_model as pm_mod  # type: ignore

    # 2. jn_v10_cv (run on CPU to prevent Apple MPS sparse-graph PageFault)
    cpu_dev = torch.device("cpu")
    torch.set_num_threads(8)
    t0 = time.time()
    ck10 = torch.load(ROOT / "research/public_assets/jn_v10/best_validation_v10_fwdfrag.pt", map_location="cpu", weights_only=False)
    m10 = kit10.V10TimsFwdFragGPS(ck10["cfg"]).to(cpu_dev).eval()
    m10.load_state_dict(ck10["state_dict"], strict=True)
    sc10_c75, sc10_mix = {}, {}
    with torch.inference_mode():
        for q, cands in zip(ta_q, ta_c):
            mid, K = q["molecule_id"], len(cands)
            gs = [graphs_a.get(s) for s in cands]
            vgi = [i for i, g in enumerate(gs) if g is not None]
            if len(vgi) < 2:
                sc10_c75[mid] = np.zeros(K, np.float64); sc10_mix[mid] = np.zeros(K, np.float64); continue
            gb = kit6.collate_graphs([g if g is not None else graphs_a[cands[vgi[0]]] for g in gs], cpu_dev)
            H, av, gm, adj, ael = m10.encode_graphs(gb, edge_drop=0.0)
            Ag = H.shape[1]
            arrs = [kit10.build_frag_tensors_v10(v10_a.get(s), max_atoms=Ag, max_frags=256) for s in cands]
            vg = np.array([g is not None and a[3] > 0 for g, a in zip(gs, arrs)], dtype=bool)
            max_k = max(max(a[3] for a in arrs), 1)
            mr_t = torch.zeros((K, max_k, Ag), device=cpu_dev)
            ff_t = torch.zeros((K, max_k, 11), device=cpu_dev)
            fv_t = torch.zeros((K, max_k), dtype=torch.bool, device=cpu_dev)
            for ci, (mr, ff, _, fn) in enumerate(arrs):
                if fn > 0:
                    mr_t[ci, :fn] = torch.from_numpy(mr[:fn, :Ag]).to(cpu_dev)
                    ff_t[ci, :fn] = torch.from_numpy(ff[:fn]).to(cpu_dev)
                    fv_t[ci, :fn] = True
            cgroups = defaultdict(list)
            for sp in q["scans"][:16]:
                ad_s, aid, pol_i = str(sp["adduct"]), kit6.adduct_to_index(str(sp["adduct"])), int(sp["pol"])
                cer, ckn, _, _ = _parse_ce(sp.get("collision_energy_ev"))
                cer = round(cer / 5.0) * 5.0
                cgroups[(ad_s, aid, cer, ckn, pol_i, 1.0, round(float(sp["precursor_mz"]), 1))].append(sp)
            s75, smx, nsp = np.zeros(K), np.zeros(K), 0
            ael_np, mr_np = ael.cpu().numpy(), mr_t.cpu().numpy()
            for (ad_s, aid, cer, ckn, pol_i, is_t, prr), grp in cgroups.items():
                _, ch_act = kit10.get_ion_channel_offsets_v10(ad_s, pol_i)
                ch_t = torch.from_numpy(ch_act).to(cpu_dev).unsqueeze(0).expand(K, -1)
                cond = m10.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=cpu_dev), torch.full((K,), cer, device=cpu_dev),
                    torch.full((K,), ckn, device=cpu_dev), torch.full((K,), float(pol_i), device=cpu_dev),
                    torch.full((K,), is_t, device=cpu_dev), torch.full((K,), prr, device=cpu_dev),
                )
                pred_np = m10.predict_from_graph_tokens(H, av, gm, adj, ael, mr_t, ff_t, fv_t, cond, ch_t).float().cpu().numpy()
                fg_l = [kit10.compute_frag_channel_gate(mr_np[ci, :arrs[ci][3]], ael_np[ci], ch_act)[0] if vg[ci] else None for ci in range(K)]
                for sp in grp:
                    mz, it, prec = np.asarray(sp["mzs"], np.float64), np.asarray(sp["intensities"], np.float64), float(sp["precursor_mz"])
                    for ci in range(K):
                        if vg[ci]:
                            c05, c75, c10, ent = kit10.score_forward_v10_multi_metric(mz, it, prec, pol_i, ad_s, arrs[ci][2], fg_l[ci], pred_np[ci, :arrs[ci][3], :])
                            s75[ci] += c75; smx[ci] += 0.25 * c05 + 0.25 * c75 + 0.20 * c10 + 0.30 * ent
                    nsp += 1
            sc10_c75[mid] = np.where(vg, s75 / max(nsp, 1), -1e9)
            sc10_mix[mid] = np.where(vg, smx / max(nsp, 1), -1e9)
    del m10, ck10
    ta_scores["jn_v10_cv_c75"] = sc10_c75
    ta_scores["jn_v10_cv_mix"] = sc10_mix
    eval_track_a(f"jn_v10_cv_c75 ({time.time()-t0:.0f}s)", ta_q, ta_t, sc10_c75)
    eval_track_a("jn_v10_cv_mix", ta_q, ta_t, sc10_mix)

    # 3. jn_v9_cv
    t0 = time.time()
    ck9 = torch.load(ROOT / "research/public_assets/jn_v9/best_validation_v9_fwdfrag.pt", map_location="cpu", weights_only=False)
    m9 = kit9.V9TimsFwdFrag(ck9["cfg"]).to(cpu_dev).eval()
    m9.load_state_dict(ck9["state_dict"], strict=True)
    sc9 = {}
    with torch.inference_mode():
        for q, cands in zip(ta_q, ta_c):
            mid, K = q["molecule_id"], len(cands)
            gs = [graphs_a.get(s) for s in cands]
            vgi = [i for i, g in enumerate(gs) if g is not None]
            if len(vgi) < 2: sc9[mid] = np.zeros(K, np.float64); continue
            gb = kit6.collate_graphs([g if g is not None else graphs_a[cands[vgi[0]]] for g in gs], cpu_dev)
            H, av, gm, adj = m9.encode_graphs(gb, edge_drop=0.0)
            Ag = H.shape[1]
            arrs = [kit9.build_frag_tensors_from_finfo(v10_a.get(s), max_atoms=Ag, max_frags=256) for s in cands]
            vg = np.array([g is not None and a[3] > 0 for g, a in zip(gs, arrs)], dtype=bool)
            max_k = max(max(a[3] for a in arrs), 1)
            mr_t = torch.zeros((K, max_k, Ag), device=cpu_dev); ff_t = torch.zeros((K, max_k, 10), device=cpu_dev); fv_t = torch.zeros((K, max_k), dtype=torch.bool, device=cpu_dev)
            for ci, (mr, ff, _, fn) in enumerate(arrs):
                if fn > 0:
                    mr_t[ci, :fn] = torch.from_numpy(mr[:fn, :Ag]).to(cpu_dev); ff_t[ci, :fn] = torch.from_numpy(ff[:fn]).to(cpu_dev); fv_t[ci, :fn] = True
            cgroups = defaultdict(list)
            for sp in q["scans"][:16]:
                ad_s, aid, pol_i = str(sp["adduct"]), kit6.adduct_to_index(str(sp["adduct"])), int(sp["pol"])
                cer, ckn, _, _ = _parse_ce(sp.get("collision_energy_ev"))
                cgroups[(ad_s, aid, round(cer / 5.0) * 5.0, ckn, pol_i, 1.0, round(float(sp["precursor_mz"]), 1))].append(sp)
            s9, nsp = np.zeros(K), 0
            for (ad_s, aid, cer, ckn, pol_i, is_t, prr), grp in cgroups.items():
                _, ch_act = kit9.get_ion_channel_offsets(ad_s, pol_i)
                ch_t = torch.from_numpy(ch_act).to(cpu_dev).unsqueeze(0).expand(K, -1)
                cond = m9.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=cpu_dev), torch.full((K,), cer, device=cpu_dev),
                    torch.full((K,), ckn, device=cpu_dev), torch.full((K,), float(pol_i), device=cpu_dev),
                    torch.full((K,), is_t, device=cpu_dev), torch.full((K,), prr, device=cpu_dev),
                )
                pred_np = m9.predict_from_graph_tokens(H, av, gm, adj, mr_t, ff_t, fv_t, cond, ch_t).float().cpu().numpy()
                for sp in grp:
                    mz, it, prec = np.asarray(sp["mzs"], np.float64), np.asarray(sp["intensities"], np.float64), float(sp["precursor_mz"])
                    for ci in range(K):
                        if vg[ci]:
                            c75, _, _ = kit9.score_forward_merged_stein_scott(mz, it, prec, pol_i, ad_s, arrs[ci][2], pred_np[ci, :arrs[ci][3], :], mz_pow=0.75)
                            s9[ci] += c75
                    nsp += 1
            sc9[mid] = np.where(vg, s9 / max(nsp, 1), -1e9)
    del m9, ck9
    ta_scores["jn_v9_cv"] = sc9
    eval_track_a(f"jn_v9_cv ({time.time()-t0:.0f}s)", ta_q, ta_t, sc9)

    # 4. jn_v11_cv
    t0 = time.time()
    ck11 = torch.load(ROOT / "research/public_assets/jn_v11/best_validation_v11_isomercross.pt", map_location="cpu", weights_only=False)
    m11 = kit11.V11MultiSpecIsomerCrossPhys(ck11["cfg"]).to(cpu_dev).eval()
    m11.load_state_dict(ck11["state_dict"], strict=True)
    sc11 = {}
    with torch.inference_mode():
        for q, cands in zip(ta_q, ta_c):
            mid, K = q["molecule_id"], len(cands)
            gs = [graphs_a.get(s) for s in cands]
            vgi = [i for i, g in enumerate(gs) if g is not None]
            if len(vgi) < 2: sc11[mid] = np.zeros(K, np.float64); continue
            gb = kit6.collate_graphs([g if g is not None else graphs_a[cands[vgi[0]]] for g in gs], cpu_dev)
            A = int(gb["max_a"])
            arrs11 = [kit11.build_v11_frag_arrays(v10_a.get(s), max_atoms=A, max_frags=192) for s in cands]
            vg = np.array([g is not None and a[4] > 0 for g, a in zip(gs, arrs11)], dtype=bool)
            F_max = max(max(a[4] for a in arrs11), 1)
            mr_11 = torch.zeros((K, F_max, A), device=cpu_dev); fm_11 = torch.zeros((K, F_max), device=cpu_dev)
            fc_11 = torch.zeros((K, F_max), device=cpu_dev); fd_11 = torch.zeros((K, F_max), dtype=torch.uint8, device=cpu_dev)
            fv_11 = torch.zeros((K, F_max), dtype=torch.bool, device=cpu_dev)
            for ci, (mr, fm, fc, fd, fn) in enumerate(arrs11):
                if fn > 0:
                    mr_11[ci, :fn, :A] = torch.from_numpy(mr[:, :A]).to(cpu_dev); fm_11[ci, :fn] = torch.from_numpy(fm).to(cpu_dev)
                    fc_11[ci, :fn] = torch.from_numpy(fc).to(cpu_dev); fd_11[ci, :fn] = torch.from_numpy(fd).to(cpu_dev); fv_11[ci, :fn] = True
            sp_t = []
            for sp in q["scans"][:4]:
                cer, ckn, _, _ = _parse_ce(sp.get("collision_energy_ev"))
                sp_t.append((np.asarray(sp["mzs"]), np.asarray(sp["intensities"]), float(sp["precursor_mz"]), kit6.adduct_to_index(str(sp["adduct"])), int(sp["pol"]), cer, ckn, 1.0))
            s0 = kit11.pack_multi_spectra_peaks(sp_t, max_specs=4, peaks_per_spec=32)
            logits11, _, _ = m11.forward_slates({k: torch.from_numpy(v[None, ...]).to(cpu_dev) for k, v in s0.items()}, gb, mr_11, fm_11, fc_11, fd_11, fv_11, K=K)
            sc11[mid] = np.where(vg, logits11[0].cpu().numpy().astype(np.float64), -1e9)
    del m11, ck11
    ta_scores["jn_v11_cv"] = sc11
    eval_track_a(f"jn_v11_cv ({time.time()-t0:.0f}s)", ta_q, ta_t, sc11)

    # 5. zjzdgrzh_v14_cv (best_cv_v14_timsnp_dag.pt)
    t0 = time.time()
    ck14 = torch.load(ROOT / "research/public_assets/zjzdgrzh_full/best_cv_v14_timsnp_dag.pt", map_location="cpu", weights_only=False)
    m14 = v14_mod.TimsNPEdgeAttnDAGV14(ck14["cfg"]).to(cpu_dev).eval()
    m14.load_state_dict(ck14["state_dict"], strict=True)
    sc14 = {}
    with torch.inference_mode():
        for q, cands in zip(ta_q, ta_c):
            mid, K = q["molecule_id"], len(cands)
            gs = [graphs_a.get(s) for s in cands]
            vgi = [i for i, g in enumerate(gs) if g is not None]
            if len(vgi) < 2: sc14[mid] = np.zeros(K, np.float64); continue
            gb = kit6.collate_graphs([g if g is not None else graphs_a[cands[vgi[0]]] for g in gs], cpu_dev)
            H, av, gm, adj, ael = m14.encode_graphs(gb, edge_drop=0.0)
            Ag, ael_np = H.shape[1], ael.cpu().numpy()
            unpacked = [tv14.unpack_compact_dag_rec(dags_a.get(s), max_atoms_cap=Ag) for s in cands]
            vg = np.array([g is not None and u[6] > 0 for g, u in zip(gs, unpacked)], dtype=bool)
            if vg.sum() < 2: sc14[mid] = np.zeros(K, np.float64); continue
            max_k = max(max(u[6] for u in unpacked), 1)
            mr_t = torch.zeros((K, max_k, Ag), device=cpu_dev); ff_t = torch.zeros((K, max_k, 13), device=cpu_dev); fv_t = torch.zeros((K, max_k), dtype=torch.bool, device=cpu_dev)
            db_l, ds_l, dd_l, mr_full_l = [], [], [], []
            for ci, (mr, ff13, _, _, ds, dd, fn, na) in enumerate(unpacked):
                if fn > 0:
                    mr_pad = np.zeros((fn, Ag), dtype=np.float32); mr_pad[:, : min(na, Ag)] = mr[:, : min(na, Ag)]
                    mr_full_l.append(mr_pad); mr_t[ci, :fn] = torch.from_numpy(mr_pad).to(cpu_dev); ff_t[ci, :fn] = torch.from_numpy(ff13).to(cpu_dev); fv_t[ci, :fn] = True
                    if len(ds) > 0:
                        db_l.append(torch.full((len(ds),), ci, dtype=torch.long, device=cpu_dev))
                        ds_l.append(torch.from_numpy(ds).to(cpu_dev)); dd_l.append(torch.from_numpy(dd).to(cpu_dev))
                else:
                    mr_full_l.append(None)
            z0 = torch.zeros(0, dtype=torch.long, device=cpu_dev)
            dag_b, dag_s, dag_d = (torch.cat(db_l) if db_l else z0), (torch.cat(ds_l) if ds_l else z0), (torch.cat(dd_l) if dd_l else z0)
            cgroups = defaultdict(list)
            for sp in q["scans"][:16]:
                ad_s, aid, pol_i = str(sp["adduct"]), kit6.adduct_to_index(str(sp["adduct"])), int(sp["pol"])
                cer, ckn, cst, csp = _parse_ce(sp.get("collision_energy_ev"))
                cgroups[(ad_s, aid, round(cer / 5.0) * 5.0, ckn, cst, round(csp / 5.0) * 5.0, pol_i, 1.0, round(float(sp["precursor_mz"]), 1))].append(sp)
            acc, wtot = np.zeros(K, np.float64), 0.0
            for (ad_s, aid, cer, ckn, cst, csp, pol_i, is_t, prr), grp in cgroups.items():
                _, ch_act = v14_mod.get_ion_channel_offsets_v14(ad_s, pol_i)
                ch_t = torch.from_numpy(ch_act).to(cpu_dev).unsqueeze(0).expand(K, -1)
                cond_t = m14.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=cpu_dev), torch.full((K,), cer, device=cpu_dev),
                    torch.full((K,), ckn, device=cpu_dev), torch.full((K,), cst, device=cpu_dev), torch.full((K,), csp, device=cpu_dev),
                    torch.full((K,), float(pol_i), device=cpu_dev), torch.full((K,), is_t, device=cpu_dev), torch.full((K,), prr, device=cpu_dev),
                )
                pred_np = m14.predict_from_graph_tokens(H, av, gm, adj, ael, mr_t, ff_t, fv_t, dag_b, dag_s, dag_d, cond_t, ch_t).float().cpu().numpy()
                fg_l = [v14_mod.compute_frag_channel_gate_v14(mr_full_l[ci], ael_np[ci], ch_act)[0] if vg[ci] else None for ci in range(K)]
                for sp in grp:
                    mz, it, prec = np.asarray(sp["mzs"], np.float64), np.asarray(sp["intensities"], np.float64), float(sp["precursor_mz"])
                    ws_sp = 1.0
                    for ci in range(K):
                        if vg[ci]:
                            cal_s, _, _, ws = v14_mod.score_forward_v14_tims_cal(mz, it, prec, pol_i, ad_s, unpacked[ci][2], fg_l[ci], pred_np[ci, :unpacked[ci][6], :], tims_offset_ppm=-1.5)
                            acc[ci] += ws * cal_s; ws_sp = ws
                    wtot += ws_sp
            sc14[mid] = np.where(vg, acc / max(wtot, 1e-8), -1e9)
    del m14, ck14
    ta_scores["zjzdgrzh_v14_cv"] = sc14
    eval_track_a(f"zjzdgrzh_v14_cv ({time.time()-t0:.0f}s)", ta_q, ta_t, sc14)

    # 6. PhysBreak CV folds (st_folds_cv, lgb_folds_cv, col0) + NPX
    pb_bundle = torch.load(ROOT / "research/public_assets/zjzdgrzh_full/physbreak_v1_bundle.pt", map_location="cpu", weights_only=False)
    X_npx_u = np.stack([npx_a[s] for s in uniq_ta])
    npx_raw = np.mean([predict_compiled_trees(t, X_npx_u) for t in pb_bundle["npx_trees"]], axis=0)
    npx_map = {s: float(v) for s, v in zip(uniq_ta, npx_raw)}
    ta_scores["npx_prior"] = {q["molecule_id"]: np.array([npx_map[s] for s in cs], np.float64) for q, cs in zip(ta_q, ta_c)}

    mol_batches = [(q["molecule_id"], q["scans"], cs) for q, cs in zip(ta_q, ta_c)]
    chunks = [mol_batches[i : i + 32] for i in range(0, len(mol_batches), 32)]
    phys_by_mid = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(8) as pool:
        for batch in pool.imap_unordered(_worker_phys64_tims, chunks):
            for mid, Xp, Vp in batch:
                phys_by_mid[mid] = (Xp, Vp)
    st_cv_models = []
    for sd in pb_bundle["st_folds_cv"]:
        m_st = pm_mod.PhysBreakSetTransformer(
            in_dim=pb_bundle["in_dim"], d_model=pb_bundle["d_model"],
            n_layers=pb_bundle["n_layers"], n_heads=pb_bundle["n_heads"], dropout=0.0,
        ).to(device).eval()
        m_st.load_state_dict(sd)
        st_cv_models.append(m_st)
    sc_st, sc_lgb, sc_c0 = {}, {}, {}
    with torch.inference_mode():
        for q, cs in zip(ta_q, ta_c):
            mid = q["molecule_id"]
            Xp, Vp = phys_by_mid[mid]
            Xt = torch.as_tensor(Xp, device=device, dtype=torch.float32)[None, :, :]
            Vt = torch.as_tensor(Vp, device=device, dtype=torch.bool)[None, :]
            sc_st[mid] = np.mean([m_st(Xt, Vt)[0].cpu().numpy() for m_st in st_cv_models], axis=0).astype(np.float64)
            sc_lgb[mid] = np.mean([predict_compiled_trees(t, Xp) for t in pb_bundle["lgb_folds_cv"]], axis=0).astype(np.float64)
            sc_c0[mid] = Xp[:, 0].astype(np.float64)
    ta_scores["physbreak_st_cv"] = sc_st
    ta_scores["physbreak_lgb_cv"] = sc_lgb
    ta_scores["physbreak_col0"] = sc_c0
    eval_track_a("physbreak_st_cv", ta_q, ta_t, sc_st)
    eval_track_a("physbreak_lgb_cv", ta_q, ta_t, sc_lgb)
    eval_track_a("physbreak_col0", ta_q, ta_t, sc_c0)

    with open(BENCH_DIR / "scores_track_a.pkl", "wb") as f:
        pickle.dump({"queries": ta_q, "shuffled_cands": ta_c, "truth_indices": ta_t, "scores": ta_scores}, f)
    print(f"\nSaved scores_track_a.pkl ({len(ta_scores)} models) cleanly!", flush=True)


if __name__ == "__main__":
    main()
