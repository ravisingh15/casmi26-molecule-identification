"""Benchmark Part 2A: Qingyu (SpecGraphX, GraphSpecFormer, IsoRankX) + MetFrag-lite + PhysBreak + NPX on Track B."""
from __future__ import annotations

import math
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors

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


def eval_table(name: str, queries: list[dict], truth_indices: list[int], score_map: dict[str, np.ndarray]) -> dict:
    groups = {"ALL": [], "B1_eval492": [], "B2_ext3": [], "POS_ONLY": [], "HAS_NEG": []}
    t1s, r5s = [], []
    for q, tidx in zip(queries, truth_indices):
        mid = q["molecule_id"]
        sc = np.asarray(score_map[mid], dtype=np.float64)
        sc = np.where(np.isfinite(sc), sc, -1e9)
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
            go_l = X64[act, ft_t[nd]] <= th_t[nd]
            node[act] = np.where(go_l, lc_t[nd], rc_t[nd])
        out += vl_t[node]
    return out


# ---- Multiprocess featurizers (clean top-level functions for macOS spawn) ----
def _worker_sgx(smis: list[str]) -> list[tuple[str, dict | None]]:
    sys.path.insert(0, str(ROOT / "research/public_assets/qingyu_full"))
    import specgraphx_model as sgx_mod  # type: ignore
    out = []
    for s in smis:
        try:
            out.append((s, sgx_mod.featurize_molecule(s)))
        except Exception:
            out.append((s, None))
    return out


def _worker_gsf(smis: list[str]) -> list[tuple[str, dict | None]]:
    sys.path.insert(0, str(ROOT / "research/public_assets/qingyu_full"))
    import graphspecformer_model as gsf_mod  # type: ignore
    out = []
    for s in smis:
        try:
            out.append((s, gsf_mod.featurize_molecule(s)))
        except Exception:
            out.append((s, None))
    return out


def _worker_irx(smis: list[str]) -> list[tuple[str, tuple | None]]:
    sys.path.insert(0, str(ROOT / "research/public_assets/qingyu_full"))
    import isorankx_model as irx_mod  # type: ignore
    out = []
    for s in smis:
        try:
            out.append((s, irx_mod.featurize_molecule(s)))
        except Exception:
            out.append((s, None))
    return out


def _worker_npx(smis: list[str]) -> list[tuple[str, tuple[np.ndarray, bool]]]:
    RDLogger.DisableLog("rdApp.*")
    morg512 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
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
    res = []
    for smiles in smis:
        out = np.zeros(552, dtype=np.float32)
        mol = Chem.MolFromSmiles(str(smiles)) if smiles else None
        if mol is None or mol.GetNumAtoms() <= 1:
            res.append((smiles, (out, False)))
            continue
        Chem.RemoveStereochemistry(mol)
        n_a = float(mol.GetNumAtoms())
        cnt = {6: 0, 7: 0, 8: 0, 9: 0, 15: 0, 16: 0, 17: 0, 35: 0, 53: 0}
        for a in mol.GetAtoms():
            z = a.GetAtomicNum()
            if z in cnt:
                cnt[z] += 1
        n_c, n_o, n_n = max(float(cnt[6]), 1.0), float(cnt[8]), float(cnt[7])
        n_hal = float(cnt[9] + cnt[17] + cnt[35] + cnt[53])
        ars = mol.GetRingInfo().AtomRings()
        r34 = sum(1 for r in ars if len(r) <= 4)
        r5 = sum(1 for r in ars if len(r) == 5)
        r6 = sum(1 for r in ars if len(r) == 6)
        r7p = sum(1 for r in ars if len(r) >= 7)
        try:
            n_ch = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=True))
        except Exception:
            n_ch = 0
        out[0:14] = [
            n_a / 50.0, cnt[6] / 35.0, n_o / 12.0, n_n / 6.0, cnt[16] / 3.0, cnt[15] / 2.0,
            cnt[9] / 3.0, cnt[17] / 3.0, (cnt[35] + cnt[53]) / 2.0, n_o / n_c, n_n / n_c,
            (n_o + n_n) / n_c, float(n_hal > 0), float(n_n == 0 and n_o >= 2),
        ]
        out[14:28] = [
            rdMolDescriptors.CalcNumRings(mol) / 6.0, rdMolDescriptors.CalcNumAromaticRings(mol) / 4.0,
            rdMolDescriptors.CalcNumAliphaticRings(mol) / 5.0, rdMolDescriptors.CalcNumHeterocycles(mol) / 4.0,
            rdMolDescriptors.CalcNumAromaticCarbocycles(mol) / 3.0, rdMolDescriptors.CalcNumAliphaticCarbocycles(mol) / 4.0,
            rdMolDescriptors.CalcNumAliphaticHeterocycles(mol) / 3.0, rdMolDescriptors.CalcNumAromaticHeterocycles(mol) / 3.0,
            rdMolDescriptors.CalcNumSpiroAtoms(mol) / 2.0, rdMolDescriptors.CalcNumBridgeheadAtoms(mol) / 4.0,
            r34 / 2.0, r5 / 3.0, r6 / 4.0, r7p / 2.0,
        ]
        out[28:40] = [
            rdMolDescriptors.CalcFractionCSP3(mol), n_ch / 8.0, n_ch / n_a,
            rdMolDescriptors.CalcNumRotatableBonds(mol) / 10.0, min(Descriptors.TPSA(mol), 250.0) / 250.0,
            Lipinski.NumHDonors(mol) / 6.0, Lipinski.NumHAcceptors(mol) / 10.0,
            len(mol.GetSubstructMatches(pats["amide"])) / 4.0, len(mol.GetSubstructMatches(pats["ester"])) / 4.0,
            (len(mol.GetSubstructMatches(pats["phenol"])) + len(mol.GetSubstructMatches(pats["aliph_oh"]))) / 6.0,
            sum(len(mol.GetSubstructMatches(pats[k])) for k in ("sulfonam", "urea", "cf3", "piperaz", "nitrile")) / 3.0,
            len(mol.GetSubstructMatches(pats["ether"])) / 5.0,
        ]
        out[40:] = morg512.GetFingerprintAsNumPy(mol).astype(np.float32)
        res.append((smiles, (out, True)))
    return res


def _worker_phys64(mol_batch: list[tuple[str, list[dict], list[str]]]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    sys.path.insert(0, str(ROOT / "research/public_assets/zjzdgrzh_full"))
    import physbreak_features as pf  # type: ignore
    cache = {}
    out = []
    for mid, specs, cands in mol_batch:
        X, V = pf.extract_slate_phys_features(specs, cands, cand_cache=cache, tims_ppm_offset=0.0)
        out.append((mid, X, V))
    return out


def _parallel_map(fn, items: list, chunk_size: int = 128, n_workers: int = 8) -> dict:
    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
    res = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_workers) as pool:
        for batch in pool.imap_unordered(fn, chunks):
            for k, v in batch:
                res[k] = v
    return res


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Bench Part 2A running on device={device}", flush=True)

    with open(BENCH_DIR / "scores_part1.pkl", "rb") as f:
        p1 = pickle.load(f)
    queries = p1["queries"]
    shuffled_cands = p1["shuffled_cands"]
    truth_indices = p1["truth_indices"]
    uniq_smis = sorted({s for cands in shuffled_cands for s in cands})

    sys.path.insert(0, str(ROOT / "research/public_assets/qingyu_full"))
    sys.path.insert(0, str(ROOT / "research/public_assets/zjzdgrzh_full"))
    import specgraphx_model as sgx_mod  # type: ignore
    import graphspecformer_model as gsf_mod  # type: ignore
    import isorankx_model as irx_mod  # type: ignore
    import physbreak_model as pm_mod  # type: ignore

    partial_p = BENCH_DIR / "scores_part2a_partial.pkl"
    if partial_p.is_file():
        with open(partial_p, "rb") as f:
            all_scores = pickle.load(f)
    else:
        all_scores: dict[str, dict[str, np.ndarray]] = {}

    def _save_partial():
        with open(partial_p, "wb") as f:
            pickle.dump(all_scores, f)

    # 1. SpecGraphX (w174 & w193c_s2)
    if "qingyu_sgx_w174" not in all_scores or "qingyu_sgx_w193c" not in all_scores:
        t0 = time.time()
        sgx_cache = _parallel_map(_worker_sgx, uniq_smis, chunk_size=128)
        print(f"SGX featurized {len(sgx_cache)} SMILES in {time.time()-t0:.1f}s", flush=True)
    else:
        sgx_cache = None

    # Pre-encode unique molecules batch helper for SpecGraphX
    def score_sgx_ckpt(ckpt_path: Path) -> dict[str, np.ndarray]:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = sgx_mod.SpecGraphXAllAdduct().to(device)
        model.load_state_dict(ck["model_state"])
        model.eval()

        # Precompute unique candidate molecule encodings on MPS
        u_mo: dict[str, dict[str, torch.Tensor]] = {}
        valid_smis = [s for s in uniq_smis if sgx_cache.get(s) is not None]
        with torch.inference_mode():
            for i in range(0, len(valid_smis), 128):
                bs = valid_smis[i : i + 128]
                ds = [sgx_cache[s] for s in bs]
                nc = torch.as_tensor(np.stack([d["node_cats"] for d in ds]), device=device, dtype=torch.long)
                no = torch.as_tensor(np.stack([d["node_cont"] for d in ds]), device=device, dtype=torch.float32)
                nm = torch.as_tensor(np.stack([d["node_mask"] for d in ds]), device=device, dtype=torch.bool)
                eu = torch.as_tensor(np.stack([d["edge_uv"] for d in ds]), device=device, dtype=torch.long)
                ef = torch.as_tensor(np.stack([d["edge_feats"] for d in ds]), device=device, dtype=torch.float32)
                em = torch.as_tensor(np.stack([d["edge_mask"] for d in ds]), device=device, dtype=torch.bool)
                fp = torch.as_tensor(
                    np.stack([np.unpackbits(d["fp_packed"])[:sgx_mod.FP_BITS].astype(np.float32) for d in ds]),
                    device=device, dtype=torch.float32,
                )
                cv = torch.as_tensor(np.stack([d["comp"] for d in ds]), device=device, dtype=torch.float32)
                mo = model.encode_molecules(nc, no, nm, eu, ef, em, fp, cv)
                for j, s in enumerate(bs):
                    u_mo[s] = {k: v[j].cpu() for k, v in mo.items()}

            out: dict[str, np.ndarray] = {}
            inv_temp = torch.exp(model.logit_scale.clamp(math.log(5.0), math.log(30.0))).to(device)
            for q, cands in zip(queries, shuffled_cands):
                mid = q["molecule_id"]
                K = len(cands)
                # Stack scans
                sp_list = [
                    sgx_mod.extract_spectrum_features(
                        s["mzs"], s["intensities"], s["precursor_mz"], s["adduct"],
                        s["ionization_mode"], s.get("collision_energy_ev"), instrument=s.get("instrument_type", "")
                    )
                    for s in q["scans"]
                ]
                B = len(sp_list)
                raw_p = torch.as_tensor(np.stack([x[0] for x in sp_list]), device=device, dtype=torch.float32)
                lens = torch.as_tensor([x[1] for x in sp_list], device=device, dtype=torch.long)
                meta = torch.as_tensor(np.stack([x[2] for x in sp_list]), device=device, dtype=torch.float32)
                add = torch.as_tensor([x[3] for x in sp_list], device=device, dtype=torch.long)
                ins = torch.as_tensor([x[4] for x in sp_list], device=device, dtype=torch.long)
                fwdt = torch.as_tensor(np.stack([x[5] for x in sp_list]), device=device, dtype=torch.float32)
                sp = model.encode_spectrum(raw_p, lens, meta, add, ins, augment=False)

                cmask = torch.as_tensor([s in u_mo for s in cands], device=device, dtype=torch.bool)
                if not cmask.any():
                    out[mid] = np.zeros(K, dtype=np.float64)
                    continue
                valid_cands = [s for s in cands if s in u_mo]
                v_c = max(int(u_mo[s]["atom_mask"].shape[0]) for s in valid_cands)
                mo_c = {}
                for k, t_ref in u_mo[valid_cands[0]].items():
                    if k in ("H_atom", "k_aug", "v_atom", "atom_mask"):
                        padded = torch.zeros((K, v_c, *t_ref.shape[1:]), dtype=t_ref.dtype)
                        for j_c, s_c in enumerate(cands):
                            if s_c in u_mo:
                                t_src = u_mo[s_c][k]
                                padded[j_c, : t_src.shape[0]] = t_src
                        mo_c[k] = padded.to(device)[None].expand(B, -1, v_c, *t_ref.shape[1:])
                    else:
                        padded = torch.stack([u_mo[s_c][k] if s_c in u_mo else torch.zeros_like(t_ref) for s_c in cands]).to(device)
                        mo_c[k] = padded[None].expand(B, -1, *t_ref.shape)
                s_bi = inv_temp * torch.einsum("bd,bkd->bk", sp["z_q"].float(), mo_c["z_m"].float())
                uq_e = sp["u_q"][:, None, :].expand_as(mo_c["u_m"])
                s_bil = model.bilin_mlp(torch.cat([uq_e * mo_c["u_m"], (uq_e - mo_c["u_m"]).abs()], dim=-1)).squeeze(-1).float()
                logits = torch.einsum("bphd,bkvhd->bkhpv", sp["q_aug"].float(), mo_c["k_aug"].float())
                lp2a = logits.masked_fill(~mo_c["atom_mask"][:, :, None, None, :], -1e4)
                Ap = torch.einsum("bkhpv,bkvhd->bkphd", torch.softmax(lp2a, dim=-1), mo_c["v_atom"].float()).reshape(B, K, sp["H_spec"].shape[1], model.cross_d)
                la2p = logits.masked_fill(~sp["spec_mask"][:, None, None, :, None], -1e4)
                Sv = torch.einsum("bkhpv,bphd->bkvhd", torch.softmax(la2p, dim=-2), sp["v_spec"].float()).reshape(B, K, mo_c["H_atom"].shape[2], model.cross_d)
                wp = sp["w_p"].float()[:, None, :, None]
                wv = (mo_c["atom_mask"].float() / mo_c["atom_mask"].float().sum(dim=-1, keepdim=True).clamp_min(1.0))[:, :, :, None]
                cf = torch.cat([
                    (wp * (Ap * sp["H_spec"].float()[:, None, :, :])).sum(dim=2),
                    (wp * Ap).sum(dim=2),
                    (wv * (Sv * mo_c["H_atom"].float())).sum(dim=2),
                    (wv * Sv).sum(dim=2),
                    (sp["w_p"].float()[:, None, :] * lp2a.max(dim=-1).values.mean(dim=2)).sum(dim=-1, keepdim=True) / 10.0,
                    (wv.squeeze(-1) * la2p.max(dim=-2).values.mean(dim=2)).sum(dim=-1, keepdim=True) / 10.0,
                ], dim=-1)
                s_cross = model.cross_mlp(cf.to(model.cross_mlp[0].weight.dtype)).squeeze(-1).float()
                s_fp = 0.30 * F.softplus(model.fp_scale).clamp_max(6.0) * torch.einsum("bd,bkd->bk", sp["z_fp_q"].float(), mo_c["z_fp_m"].float())
                s_comp = -F.softplus(model.comp_scale) * (sp["pred_comp"].float()[:, None, :] - mo_c["comp"].float()).square().mean(dim=-1)

                cond_e = sp["cond"][:, None, :].expand(B, K, -1)
                fh = model.fwd_cond_net(torch.cat([mo_c["h_m"], cond_e], dim=-1))
                pf_frag = F.softplus(model.fwd_frag_head(fh).float())
                pf_nl = F.softplus(model.fwd_nl_head(fh).float())
                pf_frag_n = pf_frag / pf_frag.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                pf_nl_n = pf_nl / pf_nl.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                tf = fwdt[:, None, :sgx_mod.FRAG_BINS]
                tn = fwdt[:, None, sgx_mod.FRAG_BINS:]
                cos_f = (pf_frag_n * tf).sum(dim=-1)
                cos_n = (pf_nl_n * tn).sum(dim=-1)
                pa = pf_frag / pf_frag.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                tb = tf / tf.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                m_ab = 0.5 * (pa + tb)
                js_f = 0.5 * ((pa * torch.log((pa + 1e-7) / (m_ab + 1e-7))).sum(dim=-1) + (tb * torch.log((tb + 1e-7) / (m_ab + 1e-7))).sum(dim=-1)) / math.log(2.0)
                s_fwd = F.softplus(model.fwd_scale) * (0.5 * cos_f + 0.3 * (1.0 - js_f.clamp(0.0, 1.0)) + 0.2 * cos_n)
                total = s_bi + s_bil + s_cross + s_fp + s_comp + s_fwd + model.adduct_bias(add.clamp(0, sgx_mod.NUM_ADDUCTS - 1)).float()
                total = total.masked_fill(~cmask[None, :], -1e4)
                out[mid] = total.mean(dim=0).cpu().numpy().astype(np.float64)
        del model, ck, u_mo
        return out

    for name, fn in [
        ("qingyu_sgx_w174", "best_sgx_w174.pt"),
        ("qingyu_sgx_w193c", "best_sgx_w193c_s2.pt"),
    ]:
        if name in all_scores:
            eval_table(f"{name} (cached)", queries, truth_indices, all_scores[name])
            continue
        t0 = time.time()
        sc = score_sgx_ckpt(ROOT / "research/public_assets/qingyu_full" / fn)
        all_scores[name] = sc
        _save_partial()
        eval_table(f"{name} ({time.time()-t0:.1f}s)", queries, truth_indices, sc)
    del sgx_cache

    # 2. GraphSpecFormer (w195b_s2026)
    if "qingyu_gsf_w195b" not in all_scores:
        t0 = time.time()
        gsf_cache = _parallel_map(_worker_gsf, uniq_smis, chunk_size=128)
        print(f"GSF featurized {len(gsf_cache)} SMILES in {time.time()-t0:.1f}s", flush=True)
        t0 = time.time()
        ck_g = torch.load(ROOT / "research/public_assets/qingyu_full/best_gsf_w195b_s2026.pt", map_location="cpu", weights_only=False)
        m_gsf = gsf_mod.GraphSpecFormer().to(device)
        m_gsf.load_state_dict(ck_g["model_state"])
        m_gsf.eval()
        valid_gsf = [s for s in uniq_smis if gsf_cache.get(s) is not None]
        u_gsf: dict[str, dict[str, torch.Tensor]] = {}
        with torch.inference_mode():
            for i in range(0, len(valid_gsf), 128):
                bs = valid_gsf[i : i + 128]
                ds = [gsf_cache[s] for s in bs]
                mol_d = {
                    k: torch.as_tensor(np.stack([d[k] for d in ds]), device=device)
                    for k in ds[0]
                }
                mo = m_gsf.encode_molecules(mol_d)
                for j, s in enumerate(bs):
                    u_gsf[s] = {k: v[j].cpu() for k, v in mo.items()}
            sc_gsf = {}
            ref = u_gsf[valid_gsf[0]]
            for q, cands in zip(queries, shuffled_cands):
                mid = q["molecule_id"]
                K = len(cands)
                sp_l = [
                    gsf_mod.extract_spectrum_features(
                        s["mzs"], s["intensities"], s["precursor_mz"], s["adduct"],
                        s["ionization_mode"], s.get("collision_energy_ev"), instrument=s.get("instrument_type", "")
                    )
                    for s in q["scans"]
                ]
                scans_d = {
                    "peaks": torch.as_tensor(np.stack([x[0] for x in sp_l]), device=device, dtype=torch.float32),
                    "meta": torch.as_tensor(np.stack([x[1] for x in sp_l]), device=device, dtype=torch.float32),
                    "adduct": torch.as_tensor([x[2] for x in sp_l], device=device, dtype=torch.long),
                    "instr": torch.as_tensor([x[3] for x in sp_l], device=device, dtype=torch.long),
                }
                sp = m_gsf.encode_spectrum(scans_d, augment=False)
                mo_c = {
                    k: torch.stack([u_gsf[s][k] if s in u_gsf else torch.zeros_like(ref[k]) for s in cands]).to(device)
                    for k in ref
                }
                idx = torch.arange(K, device=device, dtype=torch.long)[None, :].expand(len(sp_l), -1)
                res_g = m_gsf.score_encoded(sp, mo_c, idx)["total"]
                cmask = torch.as_tensor([s in u_gsf for s in cands], device=device, dtype=torch.bool)
                res_g = res_g.masked_fill(~cmask[None, :], -1e4)
                sc_gsf[mid] = res_g.mean(dim=0).cpu().numpy().astype(np.float64)
        all_scores["qingyu_gsf_w195b"] = sc_gsf
        _save_partial()
        eval_table(f"qingyu_gsf ({time.time()-t0:.1f}s)", queries, truth_indices, sc_gsf)
        del m_gsf, ck_g, u_gsf, gsf_cache
    else:
        eval_table("qingyu_gsf (cached)", queries, truth_indices, all_scores["qingyu_gsf_w195b"])

    # 3. IsoRankX (3 seeds: s1, s2, s3)
    t0 = time.time()
    irx_cache = _parallel_map(_worker_irx, uniq_smis, chunk_size=128)
    print(f"IsoRankX featurized {len(irx_cache)} SMILES in {time.time()-t0:.1f}s", flush=True)

    def pack_irx_scan(s: dict, P: int = 64):
        mz = np.asarray(s["mzs"], dtype=np.float32)
        it = np.asarray(s["intensities"], dtype=np.float32)
        ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
        mz, it = mz[ok], it[ok]
        n_orig = len(mz)
        pmz = np.zeros(P, dtype=np.float32)
        pit = np.zeros(P, dtype=np.float32)
        pmk = np.zeros(P, dtype=bool)
        if n_orig > 0:
            ix = np.argsort(-it)[:P]
            ix = ix[np.argsort(mz[ix])]
            n_k = len(ix)
            pmz[:n_k] = mz[ix]
            mx = float(it[ix].max())
            pit[:n_k] = it[ix] / max(mx, 1e-8)
            pmk[:n_k] = True
        aid = irx_mod.parse_adduct(s["adduct"])
        imd = irx_mod.parse_ion_mode(s["ionization_mode"], aid)
        iid = irx_mod.parse_instrument(s.get("instrument_type", ""))
        cev = irx_mod.ce_bspline_6(s.get("collision_energy_ev"))
        return pmz, pit, pmk, float(s["precursor_mz"]), aid, imd, iid, cev, n_orig, 0.0

    for name, fn in [
        ("qingyu_isorankx_1", "best_isorankx.pt"),
        ("qingyu_isorankx_2", "best_isorankx_s2.pt"),
        ("qingyu_isorankx_3", "best_isorankx_s3.pt"),
    ]:
        t0 = time.time()
        ck_i = torch.load(ROOT / "research/public_assets/qingyu_full" / fn, map_location="cpu", weights_only=False)
        cfg_i = ck_i.get("config") or {}
        m_irx = irx_mod.IsoRankXNet(**cfg_i).to(device)
        m_irx.load_state_dict(ck_i["model"])
        m_irx.eval()
        sc_set_d, sc_bi_d = {}, {}
        with torch.inference_mode():
            for q, cands in zip(queries, shuffled_cands):
                mid = q["molecule_id"]
                K = len(cands)
                ps = [pack_irx_scan(s) for s in q["scans"]]
                S = len(ps)
                pmz = torch.as_tensor(np.stack([p[0] for p in ps]), device=device)
                pit = torch.as_tensor(np.stack([p[1] for p in ps]), device=device)
                pmk = torch.as_tensor(np.stack([p[2] for p in ps]), device=device)
                prec = torch.as_tensor([p[3] for p in ps], device=device, dtype=torch.float32)
                aid = torch.as_tensor([p[4] for p in ps], device=device, dtype=torch.long)
                imd = torch.as_tensor([p[5] for p in ps], device=device, dtype=torch.long)
                iid = torch.as_tensor([p[6] for p in ps], device=device, dtype=torch.long)
                cev = torch.as_tensor(np.stack([p[7] for p in ps]), device=device)
                npo = torch.as_tensor([p[8] for p in ps], device=device, dtype=torch.float32)
                isp = torch.as_tensor([p[9] for p in ps], device=device, dtype=torch.float32)

                c_fp = np.zeros((K, 512), dtype=np.uint8)
                c_desc = np.zeros((K, 32), dtype=np.float32)
                c_frag = np.zeros((K, 48), dtype=np.float32)
                c_mass = np.zeros(K, dtype=np.float32)
                c_valid = np.zeros(K, dtype=bool)
                for j, s in enumerate(cands):
                    r = irx_cache.get(s)
                    if r is not None:
                        c_fp[j], c_desc[j], c_frag[j], c_mass[j] = r
                        c_valid[j] = True
                out_i = m_irx(
                    pmz, pit, pmk, prec, aid, imd, iid, cev, npo, isp,
                    torch.as_tensor(c_fp, device=device)[None].expand(S, -1, -1),
                    torch.as_tensor(c_desc, device=device)[None].expand(S, -1, -1),
                    torch.as_tensor(c_frag, device=device)[None].expand(S, -1, -1),
                    torch.as_tensor(c_mass, device=device)[None].expand(S, -1),
                    torch.as_tensor(c_valid, device=device)[None].expand(S, -1),
                )
                sc_set_d[mid] = out_i["set_logits"].mean(dim=0).cpu().numpy().astype(np.float64)
                sc_bi_d[mid] = out_i["bi_logits"].mean(dim=0).cpu().numpy().astype(np.float64)
        all_scores[name] = sc_set_d
        all_scores[f"{name}_bi"] = sc_bi_d
        _save_partial()
        eval_table(f"{name} ({time.time()-t0:.1f}s)", queries, truth_indices, sc_set_d)
        del m_irx, ck_i
    del irx_cache

    # 4. PhysBreak (SetTransformer + GBDT refit) + NPX + MetFrag-lite
    t0 = time.time()
    pb_bundle = torch.load(ROOT / "research/public_assets/zjzdgrzh_full/physbreak_v1_bundle.pt", map_location="cpu", weights_only=False)
    npx_res = _parallel_map(_worker_npx, uniq_smis, chunk_size=128)
    X_npx_u = np.stack([npx_res[s][0] for s in uniq_smis])
    npx_raw = np.mean([predict_compiled_trees(t, X_npx_u) for t in pb_bundle["npx_trees"]], axis=0)
    npx_map = {s: float(v) for s, v in zip(uniq_smis, npx_raw)}
    all_scores["npx_prior"] = {
        q["molecule_id"]: np.array([npx_map[s] for s in cands], dtype=np.float64)
        for q, cands in zip(queries, shuffled_cands)
    }

    # PhysBreak 64-dim features in parallel
    mol_batches = [(q["molecule_id"], q["scans"], cands) for q, cands in zip(queries, shuffled_cands)]
    chunks = [mol_batches[i : i + 32] for i in range(0, len(mol_batches), 32)]
    phys_by_mid = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(8) as pool:
        for batch_res in pool.imap_unordered(_worker_phys64, chunks):
            for mid, X_p, V_p in batch_res:
                phys_by_mid[mid] = (X_p, V_p)
    print(f"PhysBreak-64 extracted in {time.time()-t0:.1f}s", flush=True)

    # Evaluate PhysBreakSetTransformer (st_folds_refit) and PhysBreak-LGB (lgb_folds_refit)
    st_models = []
    for sd in pb_bundle["st_folds_refit"]:
        m_st = pm_mod.PhysBreakSetTransformer(
            in_dim=pb_bundle["in_dim"], d_model=pb_bundle["d_model"],
            n_layers=pb_bundle["n_layers"], n_heads=pb_bundle["n_heads"], dropout=0.0,
        ).to(device)
        m_st.load_state_dict(sd)
        m_st.eval()
        st_models.append(m_st)

    sc_pbst, sc_pblgb, sc_metfrag = {}, {}, {}
    with torch.inference_mode():
        for q, cands in zip(queries, shuffled_cands):
            mid = q["molecule_id"]
            X_p, V_p = phys_by_mid[mid]
            K = len(cands)
            X_t = torch.as_tensor(X_p, device=device, dtype=torch.float32)[None, :, :]
            V_t = torch.as_tensor(V_p, device=device, dtype=torch.bool)[None, :]
            preds_st = [m_st(X_t, V_t)[0].cpu().numpy() for m_st in st_models]
            sc_pbst[mid] = np.mean(preds_st, axis=0).astype(np.float64)
            preds_lgb = [predict_compiled_trees(t, X_p) for t in pb_bundle["lgb_folds_refit"]]
            sc_pblgb[mid] = np.mean(preds_lgb, axis=0).astype(np.float64)
            # Column 0 is cal_tight physical breakdown intensity score (exact MetFrag-style)!
            sc_metfrag[mid] = X_p[:, 0].astype(np.float64)

    all_scores["physbreak_st"] = sc_pbst
    all_scores["physbreak_lgb"] = sc_pblgb
    all_scores["physbreak_col0"] = sc_metfrag
    eval_table("physbreak_st (refit)", queries, truth_indices, sc_pbst)
    eval_table("physbreak_lgb (refit)", queries, truth_indices, sc_pblgb)
    eval_table("physbreak_col0 (phys)", queries, truth_indices, sc_metfrag)

    with open(BENCH_DIR / "scores_part2a.pkl", "wb") as f:
        pickle.dump(all_scores, f)
    print(f"Saved scores_part2a.pkl ({len(all_scores)} score dicts) cleanly!", flush=True)


if __name__ == "__main__":
    main()
