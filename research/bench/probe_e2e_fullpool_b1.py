"""End-to-End Full-Pool (+NPBank) Retrieval + Stage-2 Reranking Simulation on Strictly Unseen Track B1 (N=81).

Compares:
  A) v74-style: Stage-1 (0.5*v1 + 0.5*v80) keeps Top-25 -> Stage-2 Neon17 (Cos8 + JN4) reranks Ranks 2-25 (KEEP1) vs Unconstrained
  B) v75 Stage-1 Rescue: Keep Top-25 from Stage-1 + Top-20 from BiEnc-5 (total <= 45 unique ik14) -> Stage-2 Fam8 reranks -> Top-25!
  C) Pure BiEnc-5 Top-45 -> Stage-2 Fam8 reranks -> Top-25!
"""
from __future__ import annotations

import pathlib
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

pathlib.WindowsPath = pathlib.PosixPath
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
for p in (
    str(ROOT / "research/bench"),
    str(ROOT / "external/v4b_pkg"),
    str(ROOT / "research/public_assets/cosmorin_neon"),
    str(ROOT / "research/public_assets/dreamsfp_full"),
    str(ROOT / "research/public_assets/jn_v7xi"),
    str(ROOT / "research/public_assets/jn_v7cp"),
    str(ROOT / "research/public_assets/jn_v10"),
    str(ROOT / "research/public_assets/jn_v9"),
    str(ROOT / "research/public_assets/jn_v11"),
    str(ROOT / "research/public_assets/zjzdgrzh_full"),
    str(ROOT / "research/public_assets/rayk_full"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from casmi import chem as chem_mod, dreams_model as dreams_mod, fpnet6 as fpnet6_mod  # type: ignore
import neon_5neural_fusion as n5  # type: ignore
import neon4_isoset_fusion as n4  # type: ignore
import neon5_molgraph_fusion as n7  # type: ignore
import neon6_fragdiff_fusion as n8  # type: ignore
import probe_stage1_recall as p1r  # type: ignore
import optimize_ensemble as oe  # type: ignore


def score_mrr25_truth(cands: list[str], scores: np.ndarray, tik: str, ttik: str, cand_iks: list[str]) -> tuple[float, int, int]:
    """Return (mrr25, rank1_or_0, in_slate_pos_or_0)."""
    in_pos = 0
    for j, k in enumerate(cand_iks):
        if k == tik or k == ttik:
            in_pos = j + 1
            break
    ord_i = np.argsort(-scores, kind="stable")[:25]
    for pos, idx in enumerate(ord_i):
        k = cand_iks[int(idx)]
        if k == tik or k == ttik:
            rk = pos + 1
            return 1.0 / rk, rk, in_pos
    return 0.0, 0, in_pos


def main() -> None:
    mps_dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    cpu_dev = torch.device("cpu")
    torch.set_num_threads(8)

    with open(BENCH_DIR / "dual_track_cv.pkl", "rb") as f:
        cv = pickle.load(f)
    qs = cv["track_b1_eval492"]
    mids = [q["molecule_id"] for q in qs]
    N = len(qs)

    pm = pd.read_parquet(ROOT / "external/v2_pool/pool_meta.parquet", columns=["key", "smiles", "mass"])
    npb = pd.read_parquet(ROOT / "data/curated/natural_products_candidate_bank.parquet", columns=["inchikey14", "smiles", "monoisotopic_mass"])
    pm_keys, pm_smis = pm["key"].astype(str).to_numpy(), pm["smiles"].astype(str).to_numpy()
    pm_ord, pm_smass = p1r.build_mass_index(pm["mass"].to_numpy(dtype=np.float64))
    pm_key_set = set(pm_keys)
    np_ex = npb.loc[~npb["inchikey14"].astype(str).isin(pm_key_set)].reset_index(drop=True)
    ex_keys, ex_smis = np_ex["inchikey14"].astype(str).to_numpy(), np_ex["smiles"].astype(str).to_numpy()
    ex_ord, ex_smass = p1r.build_mass_index(np_ex["monoisotopic_mass"].to_numpy(dtype=np.float64))

    fp_bits = np.load(ROOT / "external/v2_pool/fp_bits.npy")
    pool_fp = np.load(ROOT / "external/v2_pool/pool_fp.npy", mmap_mode="r")
    pool_row_by_smi = {}
    for idx, s in enumerate(pm_smis):
        if s not in pool_row_by_smi:
            pool_row_by_smi[s] = idx
    with open(BENCH_DIR / "probe_np_extra_fps.pkl", "rb") as f:
        extra_fps = pickle.load(f)

    # Full +-10ppm candidates per B1 query
    full_cands, full_iks = {}, {}
    for q in qs:
        mid = q["molecule_id"]
        qm = p1r.query_neutral_mass(q["scans"])
        seen_k, smis, iks = set(), [], []
        for idx in p1r.range_ppm(pm_smass, pm_ord, qm, 10.0):
            k = pm_keys[idx]
            if k not in seen_k:
                seen_k.add(k); smis.append(pm_smis[idx]); iks.append(k)
        for idx in p1r.range_ppm(ex_smass, ex_ord, qm, 10.0):
            k = ex_keys[idx]
            if k not in seen_k:
                seen_k.add(k); smis.append(ex_smis[idx]); iks.append(k)
        full_cands[mid] = smis
        full_iks[mid] = iks

    # 1. Stage-1 scorers over ALL +-10ppm full pool
    rows_df = []
    for q in qs:
        for s in q["scans"]:
            rows_df.append({
                "molecule_id": q["molecule_id"], "precursor_mz": s["precursor_mz"], "adduct": s["adduct"],
                "ionization_mode": s["ionization_mode"], "collision_energy_ev": s.get("collision_energy_ev", np.nan),
                "ms2_mzs": s["mzs"], "ms2_normalized_intensities": s["intensities"],
            })
    spec_df = pd.DataFrame(rows_df)
    s_items, s_spans, m_items, m_spans = n5.build_items_for_molecules(mids, spec_df, chem_mod, fpnet6_mod)
    n_adduct = len(chem_mod.ADDUCT_LIST)
    nbits = len(fp_bits)

    def make_fp_by_mol(cands_map):
        out = {}
        for mid in mids:
            smis = cands_map[mid]
            K = len(smis)
            mat = np.zeros((K, nbits), dtype=np.float32)
            val = np.zeros(K, dtype=bool)
            pi = [j for j, s in enumerate(smis) if s in pool_row_by_smi]
            if pi:
                mat[pi] = np.unpackbits(np.asarray(pool_fp[[pool_row_by_smi[smis[j]] for j in pi]]), axis=1)[:, :nbits].astype(np.float32)
                val[pi] = True
            for j, s in enumerate(smis):
                if not val[j] and extra_fps.get(s) is not None:
                    mat[j] = extra_fps[s]; val[j] = True
            out[mid] = (mat, val)
        return out

    fp_full = make_fp_by_mol(full_cands)
    print("Scoring Stage-1 BiEnc-5 + v1/v80 on Track B1 full +-10ppm pool...", flush=True)
    s1_sc = {}
    for nm, ckpt in [
        ("fpnet_full1", ROOT / "external/v4g_full1/fpnet_full1.pt"),
        ("fe_D", ROOT / "external/v4b_models/fe_D.pt"),
        ("dreamsfp_d3", ROOT / "research/public_assets/dreamsfp_full/dreamsfp_d3_full_s1.pt"),
    ]:
        s1_sc[nm] = n5._score_public_fpnet(ckpt, mids, s_items, s_spans, m_items, m_spans, fp_full, fpnet6_mod, dreams_mod, device=mps_dev, bs=64)
    s1_sc["em_fp"] = n5._score_em_fpformer(ROOT / "research/public_assets/cosmorin_neon/em_fpformer_v1.pt", n_adduct, mids, s_items, s_spans, m_items, m_spans, fp_full, device=mps_dev)
    s1_sc["conv"] = n5._score_specconv(ROOT / "research/public_assets/cosmorin_neon/specconv_fp_v1.pt", n_adduct, mids, s_items, s_spans, m_items, m_spans, fp_full, device=mps_dev)

    # Also score sanpier_v1 + v80 on full pool
    for mname, bdir, idir in [
        ("v1", ROOT / "research/public_assets/sanpier_v1/casmi_spectrum_model_v1", ROOT / "research/public_assets/sanpier_v1/casmi_spectrum_model_v1"),
        ("v80", ROOT / "research/public_assets/v80_out/casmi_spectrum_model_ours_v80", ROOT / "research/public_assets/sanpier_v1/casmi_spectrum_model_v1"),
    ]:
        for mk in ("features", "model", "inference"):
            sys.modules.pop(mk, None)
        sys.path.insert(0, str(idir)); sys.path.insert(0, str(bdir))
        import inference as inf_mod  # type: ignore
        scorer = inf_mod.Scorer(str(bdir), checkpoint="final_model.pt", device=mps_dev)
        s1_sc[mname] = {
            q["molecule_id"]: oe.zvec(scorer.score_candidates(
                [dict(mzs=s["mzs"], intensities=s["intensities"], precursor_mz=s["precursor_mz"], adduct=s["adduct"], ionization_mode=s["ionization_mode"], collision_energy=s.get("collision_energy_ev")) for s in q["scans"]],
                full_cands[q["molecule_id"]],
            ))
            for q in qs
        }
        sys.path.remove(str(idir)); sys.path.remove(str(bdir))
        for mk in ("features", "model", "inference"):
            sys.modules.pop(mk, None)
        del scorer

    # 2. Construct slates: v74_top25 (v1+v80 Top-25) vs Rescue45 (v74_top25 U BiEnc5 Top-25 -> <=45 unique)
    v74_slate, v74_iks = {}, {}
    res45_slate, res45_iks = {}, {}
    bi5_only25, bi5_only25_iks = {}, {}
    s1_v1v80, s1_bi5 = {}, {}

    for q in qs:
        mid = q["molecule_id"]
        cs = full_cands[mid]
        iks = full_iks[mid]
        sc_v = 0.5 * s1_sc["v1"][mid] + 0.5 * s1_sc["v80"][mid]
        sc_b = (0.25 * s1_sc["em_fp"][mid] + 0.20 * s1_sc["conv"][mid]
                + 0.20 * s1_sc["fpnet_full1"][mid] + 0.20 * s1_sc["fe_D"][mid] + 0.15 * s1_sc["dreamsfp_d3"][mid])
        s1_v1v80[mid] = sc_v
        s1_bi5[mid] = sc_b
        ov = np.argsort(-sc_v, kind="stable")
        ob = np.argsort(-sc_b, kind="stable")
        v74_slate[mid] = [cs[int(i)] for i in ov[:25]]
        v74_iks[mid] = [iks[int(i)] for i in ov[:25]]
        bi5_only25[mid] = [cs[int(i)] for i in ob[:25]]
        bi5_only25_iks[mid] = [iks[int(i)] for i in ob[:25]]

        # Rescue45: keep all v74 Top-25 + top additions from BiEnc-5 up to 45 total!
        pick = list(ov[:25])
        have = set(pick)
        for j in ob:
            if int(j) not in have:
                pick.append(int(j))
                have.add(int(j))
                if len(pick) >= 45:
                    break
        res45_slate[mid] = [cs[i] for i in pick]
        res45_iks[mid] = [iks[i] for i in pick]

    # Build fast Stage-2 features for all unique SMILES across res45_slate
    uniq_u = sorted({s for mid in mids for s in res45_slate[mid]})
    print(f"Scoring Stage-2 Fam8 models on Rescue-45 ({len(uniq_u)} unique SMILES)...", flush=True)
    fp_res45 = make_fp_by_mol(res45_slate)
    _, el_map = n4._extract_formulas_and_elems(uniq_u, chem_mod)
    u_atoms, u_pair, u_gdesc, _ = n7._featurize_2d_graphs(uniq_u)
    smi_to_u = {s: i for i, s in enumerate(uniq_u)}
    u_fp = np.zeros((len(uniq_u), nbits), dtype=np.float32)
    for s, idx in smi_to_u.items():
        u_fp[idx] = extra_fps[s] if s in extra_fps and extra_fps[s] is not None else (
            np.unpackbits(np.asarray(pool_fp[[pool_row_by_smi[s]]]), axis=1)[0, :nbits].astype(np.float32) if s in pool_row_by_smi else np.zeros(nbits, np.float32)
        )

    # Fast Stage-2 models on res45_slate:
    # 1) FragDiff-EMFormer, CrossAttn-v3, IsoSet-v2
    s2_fd, s2_xa, s2_iso = {}, {}, {}
    # FragDiff-EMFormer
    ck_fd = torch.load(ROOT / "research/public_assets/cosmorin_neon/fragdiff_v2.pt", map_location="cpu", weights_only=False)
    cfg_fd = dict(ck_fd["cfg"]); cfg_fd["n_adduct"] = n_adduct
    m_fd = n8.FragDiffEMFormerInfer(**cfg_fd).to(mps_dev).eval()
    sd_fd = {k: v for k, v in ck_fd["state_dict"].items() if not k.startswith(("gdesc_head.", "log_fp_scale", "log_tan_scale", "log_emb_scale"))}
    m_fd.load_state_dict(sd_fd, strict=True)
    with torch.inference_mode():
        def _fd_spec(items):
            zs, embs = [], []
            for i in range(0, len(items), 128):
                z, emb = m_fd.encode_spectra(*n8._collate_items_fd(items[i : i + 128], mps_dev))
                zs.append(z.float().cpu().numpy()); embs.append(emb.float().cpu().numpy())
            return np.concatenate(zs, 0), np.concatenate(embs, 0)
        sz, se = _fd_spec(s_items); mz, me = _fd_spec(m_items)
        all_memb = np.zeros((len(uniq_u), m_fd.emb_dim), dtype=np.float32)
        for i in range(0, len(uniq_u), 256):
            all_memb[i : i + 256] = m_fd.encode_molecules(
                torch.as_tensor(u_fp[i : i + 256], device=mps_dev),
                torch.as_tensor(u_gdesc[i : i + 256], device=mps_dev),
            ).float().cpu().numpy()
        for i, mid in enumerate(mids):
            cfp, val = fp_res45[mid]
            uidx = np.array([smi_to_u[s] for s in res45_slate[mid]])
            a, b = s_spans[i]; ma, mb = m_spans[i]
            mol_z = np.mean([sz[a:b].mean(0), mz[ma:mb].mean(0)] if mb > ma else [sz[a:b].mean(0)], axis=0)
            em = np.mean([se[a:b].mean(0), me[ma:mb].mean(0)] if mb > ma else [se[a:b].mean(0)], axis=0)
            em /= max(float(np.linalg.norm(em)), 1e-8)
            fz = cfp @ mol_z
            pp = 1.0 / (1.0 + np.exp(-np.clip(mol_z, -20.0, 20.0)))
            inter = cfp @ pp
            tan = inter / (cfp.sum(1) + float(pp.sum()) - inter + 1e-4)
            s2_fd[mid] = oe.zvec(0.30 * oe.zvec(fz) + 0.20 * oe.zvec(tan) + 0.50 * oe.zvec(all_memb[uidx] @ em))
    del m_fd, ck_fd

    # CrossAttn-v2
    s2_xa = n5._score_cross_attn(ROOT / "research/public_assets/cosmorin_neon/cross_attn_v2.pt", n_adduct, mids, s_items, s_spans, fp_res45, device=mps_dev)

    # 2) Harrystalin-s9, Superallen-v10l, JN-v10 on CPU (with graphs + v10_fi for uniq_u)
    import v6_phys_kit as kit6  # type: ignore
    import v10_fwdfrag_kit as kit10  # type: ignore
    import magma_v2_kit as mk  # type: ignore
    t0 = time.time()
    graphs = {s: kit6.smiles_to_graph(s, max_atoms=96) for s in uniq_u}
    v10_fi = {s: mk.enumerate_cleavage_v2(s, max_frags_out=255, return_masks=True) for s in uniq_u}
    print(f"  Featurized {len(uniq_u)} rescue graphs/frags in {time.time()-t0:.1f}s", flush=True)

    def _parse_ce(v):
        if v is None: return 30.0, 0.0
        try:
            a = np.asarray(v, np.float64).ravel()
            a = a[np.isfinite(a)]
            return (float(a.mean()), 1.0) if len(a) else (30.0, 0.0)
        except Exception:
            return 30.0, 0.0

    def score_v10(ckpt_p: Path) -> dict[str, np.ndarray]:
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        mod = kit10.V10TimsFwdFragGPS(ck["cfg"]).to(cpu_dev).eval()
        mod.load_state_dict(ck["state_dict"], strict=True)
        out = {}
        with torch.inference_mode():
            for q in qs:
                mid = q["molecule_id"]
                cs = res45_slate[mid]
                K = len(cs)
                gs = [graphs.get(s) for s in cs]
                vgi = [i for i, g in enumerate(gs) if g is not None]
                gb = kit6.collate_graphs([g if g is not None else graphs[cs[vgi[0]]] for g in gs], cpu_dev)
                H, av, gm, adj, ael = mod.encode_graphs(gb, edge_drop=0.0)
                Ag = H.shape[1]
                arrs = [kit10.build_frag_tensors_v10(v10_fi.get(s), max_atoms=Ag, max_frags=256) for s in cs]
                vg = np.array([g is not None and a[3] > 0 for g, a in zip(gs, arrs)], dtype=bool)
                mk_ = max(max(a[3] for a in arrs), 1)
                mr_t = torch.zeros((K, mk_, Ag), device=cpu_dev)
                ff_t = torch.zeros((K, mk_, 11), device=cpu_dev)
                fv_t = torch.zeros((K, mk_), dtype=torch.bool, device=cpu_dev)
                for ci, (mr, ff, _, fn) in enumerate(arrs):
                    if fn > 0:
                        mr_t[ci, :fn] = torch.from_numpy(mr[:fn, :Ag])
                        ff_t[ci, :fn] = torch.from_numpy(ff[:fn])
                        fv_t[ci, :fn] = True
                cg = defaultdict(list)
                for sp in q["scans"][:16]:
                    ad = str(sp["adduct"]); aid = kit6.adduct_to_index(ad); pol = int(sp["pol"])
                    cer, ckn = _parse_ce(sp.get("collision_energy_ev"))
                    cg[(ad, aid, round(cer / 5.0) * 5.0, ckn, pol, round(float(sp["precursor_mz"]), 1))].append(sp)
                s75, nsp = np.zeros(K), 0
                ael_np, mr_np = ael.cpu().numpy(), mr_t.cpu().numpy()
                for (ad, aid, cer, ckn, pol, prr), grp in cg.items():
                    _, cha = kit10.get_ion_channel_offsets_v10(ad, pol)
                    cht = torch.from_numpy(cha).unsqueeze(0).expand(K, -1)
                    cond = mod.encode_condition(torch.full((K,), aid, dtype=torch.long), torch.full((K,), cer), torch.full((K,), ckn), torch.full((K,), float(pol)), torch.zeros(K), torch.full((K,), prr))
                    pred = mod.predict_from_graph_tokens(H, av, gm, adj, ael, mr_t, ff_t, fv_t, cond, cht).float().cpu().numpy()
                    fgl = [kit10.compute_frag_channel_gate(mr_np[ci, :arrs[ci][3]], ael_np[ci], cha)[0] if vg[ci] else None for ci in range(K)]
                    for sp in grp:
                        mz, it, prec = np.asarray(sp["mzs"], np.float64), np.asarray(sp["intensities"], np.float64), float(sp["precursor_mz"])
                        for ci in range(K):
                            if vg[ci]:
                                _, c75, _, _ = kit10.score_forward_v10_multi_metric(mz, it, prec, pol, ad, arrs[ci][2], fgl[ci], pred[ci, :arrs[ci][3], :])
                                s75[ci] += c75
                        nsp += 1
                out[mid] = oe.zvec(np.where(vg, s75 / max(nsp, 1), -1e9))
        del mod, ck
        return out

    s2_hs9 = score_v10(ROOT / "research/public_assets/harrystalin/v10ours_s9.pt")
    s2_sa = score_v10(ROOT / "research/public_assets/superallen/v10l_full_l1_final.pt")
    s2_jn10 = score_v10(ROOT / "research/public_assets/jn_v10/final_v10_fwdfrag.pt")

    # Assemble map {mid: {smiles: z}} for Stage-1 models sliced onto any slate
    s1_maps = {}
    for nm, mdict in s1_sc.items():
        s1_maps[nm] = {mid: {s: float(v) for s, v in zip(full_cands[mid], mdict[mid])} for mid in mids}

    def eval_pipeline(label: str, slate_map: dict, iks_map: dict, scorer_fn, keep1_base=False):
        mrrs, t1s, r5s, in_sl = [], [], [], []
        for q in qs:
            mid = q["molecule_id"]
            sc = scorer_fn(mid, slate_map[mid])
            if keep1_base:
                sc = sc.copy(); sc[0] = 1e9
            mrr, rk, inp = score_mrr25_truth(slate_map[mid], sc, str(q["truth_ik14"]), str(q["truth_taut_ik14"]), iks_map[mid])
            mrrs.append(mrr); t1s.append(1.0 if rk == 1 else 0.0); r5s.append(1.0 if 1 <= rk <= 5 else 0.0); in_sl.append(1.0 if inp > 0 else 0.0)
        print(f"{label:44s} | slate_cov={sum(in_sl):.0f}/{N} ({np.mean(in_sl):.3f}) | MRR@25={np.mean(mrrs):.4f} | T1={np.mean(t1s):.3f} | R5={np.mean(r5s):.3f}", flush=True)
        return np.array(mrrs)

    print("\n=== END-TO-END FULL +-10ppm POOL BENCHMARK ON UNSEEN B1 (N=81) ===", flush=True)
    eval_pipeline("Stage1: v74 (0.5*v1+0.5*v80) Top-25", v74_slate, v74_iks, lambda mid, cs: np.array([s1_maps["v1"][mid][s] * 0.5 + s1_maps["v80"][mid][s] * 0.5 for s in cs]))
    eval_pipeline("Stage1: BiEnc-5 Top-25", bi5_only25, bi5_only25_iks, lambda mid, cs: np.array([sum(w * s1_maps[k][mid][s] for k, w in [("em_fp", .25), ("conv", .20), ("fpnet_full1", .20), ("fe_D", .20), ("dreamsfp_d3", .15)]) for s in cs]))

    def s_v74_s2(mid, cs):
        cos3 = 0.25 * oe.zvec(np.array([s1_maps["em_fp"][mid][s] for s in cs])) + 0.15 * oe.zvec(np.array([s1_maps["conv"][mid][s] for s in cs])) + 0.35 * s2_fd[mid][:len(cs)] + 0.25 * s2_xa[mid][:len(cs)]
        return 0.55 * oe.zvec(cos3) + 0.45 * s2_jn10[mid][:len(cs)]

    def s_v75_s2(mid, cs):
        idx_map = {s: j for j, s in enumerate(res45_slate[mid])}
        ix = np.array([idx_map[s] for s in cs])
        bi4 = (0.35 * oe.zvec(np.array([s1_maps["fpnet_full1"][mid][s] for s in cs]))
               + 0.25 * oe.zvec(np.array([s1_maps["fe_D"][mid][s] for s in cs]))
               + 0.40 * oe.zvec(np.array([s1_maps["dreamsfp_d3"][mid][s] for s in cs])))
        cos3 = (0.25 * oe.zvec(np.array([s1_maps["em_fp"][mid][s] for s in cs]))
                + 0.15 * oe.zvec(np.array([s1_maps["conv"][mid][s] for s in cs]))
                + 0.35 * oe.zvec(s2_fd[mid][ix]) + 0.25 * oe.zvec(s2_xa[mid][ix]))
        v10e = 0.45 * oe.zvec(s2_hs9[mid][ix]) + 0.30 * oe.zvec(s2_sa[mid][ix]) + 0.25 * oe.zvec(s2_jn10[mid][ix])
        return 0.35 * oe.zvec(bi4) + 0.30 * oe.zvec(cos3) + 0.35 * oe.zvec(v10e)

    # First reorder v74_slate by Stage1 v74 so cs[0] is v74's Rank1!
    m_v74_s2_k1 = eval_pipeline("v74 Slate (25) -> Stage2 (KEEP1=True)", v74_slate, v74_iks, s_v74_s2, keep1_base=True)
    m_v74_s2_fr = eval_pipeline("v74 Slate (25) -> Stage2 (KEEP1=False)", v74_slate, v74_iks, s_v74_s2, keep1_base=False)
    m_res45_k1 = eval_pipeline("Rescue-45 (v74 U BiEnc5) -> Fam-v75 (KEEP1)", res45_slate, res45_iks, s_v75_s2, keep1_base=True)
    m_res45_fr = eval_pipeline("Rescue-45 (v74 U BiEnc5) -> Fam-v75 (Uncon)", res45_slate, res45_iks, s_v75_s2, keep1_base=False)

    d, p0, lo, hi = oe.paired_boot(m_res45_fr, m_v74_s2_k1)
    print(f"Boot (Rescue45 Uncon vs v74 KEEP1): d={d:+.4f}, P>0={p0:.4f}, 95%CI=[{lo:+.4f},{hi:+.4f}]")


if __name__ == "__main__":
    main()
