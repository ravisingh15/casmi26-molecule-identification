"""Benchmark Part 2B: Forward/Kinetic/Cross-Phys models (superallen V10-L, harrystalin, jnliang, rayk V12/RRKM, zjzdgrzh V14)."""
from __future__ import annotations

from collections import defaultdict
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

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


def _worker_v10_magma_and_graph(smis: list[str]) -> list[tuple[str, tuple | None, tuple | None]]:
    for p in (
        str(ROOT / "research/public_assets/jn_v10"),
        str(ROOT / "research/public_assets/zjzdgrzh_full"),
        str(ROOT / "research/public_assets/rayk_full"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)
    import magma_v2_kit as mk  # type: ignore
    import v6_phys_kit as kit6  # type: ignore
    import build_comb_dag_cache as bcdc  # type: ignore
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    out = []
    for s in smis:
        g = None
        fi = None
        dag = None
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
        out.append((s, g, (fi, dag)))
    return out


def _parallel_featurize_all(uniq_smis: list[str], n_workers: int = 8) -> tuple[dict, dict, dict]:
    cache_p = BENCH_DIR / "fwd_feats_cache.pkl"
    if cache_p.is_file():
        with open(cache_p, "rb") as f:
            d = pickle.load(f)
        if len(d["graphs"]) >= len(uniq_smis):
            return d["graphs"], d["v10_fi"], d["dags"]

    t0 = time.time()
    chunks = [uniq_smis[i : i + 128] for i in range(0, len(uniq_smis), 128)]
    graphs, v10_fi, dags = {}, {}, {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_workers) as pool:
        for res in pool.imap_unordered(_worker_v10_magma_and_graph, chunks):
            for s, g, pair in res:
                graphs[s] = g
                v10_fi[s] = pair[0]
                dags[s] = pair[1]
    with open(cache_p, "wb") as f:
        pickle.dump({"graphs": graphs, "v10_fi": v10_fi, "dags": dags}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Precomputed Graphs+MAGMa+CombDAG for {len(uniq_smis)} SMILES in {time.time()-t0:.1f}s", flush=True)
    return graphs, v10_fi, dags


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


def main() -> None:
    torch.set_num_threads(8)
    device_str = "cpu"
    device = torch.device(device_str)
    print(f"Bench Part 2B running on device={device_str}", flush=True)

    partial_p = BENCH_DIR / "scores_part2b_partial.pkl"
    if partial_p.is_file():
        with open(partial_p, "rb") as f:
            partial_scores = pickle.load(f)
    else:
        partial_scores = {}

    with open(BENCH_DIR / "scores_part1.pkl", "rb") as f:
        p1 = pickle.load(f)
    queries = p1["queries"]
    shuffled_cands = p1["shuffled_cands"]
    truth_indices = p1["truth_indices"]
    uniq_smis = sorted({s for cands in shuffled_cands for s in cands})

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
    import ms_gen_fwd_dag_v12 as v12_mod  # type: ignore
    import ms_neural_rrkm_v1 as rrkm_mod  # type: ignore
    import ms_edge_attn_dag_v14 as v14_mod  # type: ignore
    import train_v14_timsnp_dag as tv14  # type: ignore

    graphs, v10_fi, dags = _parallel_featurize_all(uniq_smis, n_workers=8)
    all_scores: dict[str, dict[str, np.ndarray]] = dict(partial_scores)

    def _save_partial():
        with open(partial_p, "wb") as f:
            pickle.dump(all_scores, f)

    # 1. V10TimsFwdFragGPS models (superallen 50.4M, harrystalin s9/s10, jn_v10)
    def score_v10_family(ckpt_path: Path, name: str) -> dict[str, np.ndarray]:
        t0 = time.time()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = kit10.V10TimsFwdFragGPS(ck["cfg"]).to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        out_c75, out_mix = {}, {}

        with torch.inference_mode():
            for q, cands in zip(queries, shuffled_cands):
                mid = q["molecule_id"]
                K = len(cands)
                gs = [graphs.get(s) for s in cands]
                vg_idx = [i for i, g in enumerate(gs) if g is not None]
                if len(vg_idx) < 2:
                    out_c75[mid] = np.zeros(K, dtype=np.float64)
                    out_mix[mid] = np.zeros(K, dtype=np.float64)
                    continue
                gb = kit6.collate_graphs([g if g is not None else graphs[vg_idx[0] if False else cands[vg_idx[0]]] for g in gs], device)
                H, av, gm, adj, ael = model.encode_graphs(gb, edge_drop=0.0)
                A_g = H.shape[1]

                arrs = [kit10.build_frag_tensors_v10(v10_fi.get(s), max_atoms=A_g, max_frags=256) for s in cands]
                vg = np.array([g is not None and a[3] > 0 for g, a in zip(gs, arrs)], dtype=bool)
                max_k = max(max(a[3] for a in arrs), 1)
                mr_t = torch.zeros((K, max_k, A_g), dtype=torch.float32, device=device)
                ff_t = torch.zeros((K, max_k, 11), dtype=torch.float32, device=device)
                fv_t = torch.zeros((K, max_k), dtype=torch.bool, device=device)
                for ci, (mr, ff, _, fn) in enumerate(arrs):
                    if fn > 0:
                        mr_t[ci, :fn] = torch.from_numpy(mr[:fn, :A_g]).to(device)
                        ff_t[ci, :fn] = torch.from_numpy(ff[:fn]).to(device)
                        fv_t[ci, :fn] = True

                cgroups = defaultdict(list)
                for sp in q["scans"][:16]:
                    ad_s = str(sp["adduct"])
                    aid = kit6.adduct_to_index(ad_s)
                    pol_i = int(sp["pol"])
                    cer, ckn, _, _ = _parse_ce(sp.get("collision_energy_ev"))
                    cer = round(cer / 5.0) * 5.0
                    is_tims = 1.0 if "tims" in str(sp.get("instrument_type", "")).lower() else 0.0
                    prr = round(float(sp["precursor_mz"]), 1)
                    cgroups[(ad_s, aid, cer, ckn, pol_i, is_tims, prr)].append(sp)

                sc75 = np.zeros(K, dtype=np.float64)
                scmx = np.zeros(K, dtype=np.float64)
                nsp = 0
                for (ad_s, aid, cer, ckn, pol_i, is_tims, prr), grp in cgroups.items():
                    _, ch_act = kit10.get_ion_channel_offsets_v10(ad_s, pol_i)
                    ch_t = torch.from_numpy(ch_act).to(device).unsqueeze(0).expand(K, -1)
                    cond = model.encode_condition(
                        torch.full((K,), aid, dtype=torch.long, device=device),
                        torch.full((K,), cer, device=device),
                        torch.full((K,), ckn, device=device),
                        torch.full((K,), float(pol_i), device=device),
                        torch.full((K,), is_tims, device=device),
                        torch.full((K,), prr, device=device),
                    )
                    pred_np = model.predict_from_graph_tokens(H, av, gm, adj, ael, mr_t, ff_t, fv_t, cond, ch_t).float().cpu().numpy()
                    ael_np = ael.cpu().numpy()
                    mr_np = mr_t.cpu().numpy()
                    fg_l = [kit10.compute_frag_channel_gate(mr_np[ci, :arrs[ci][3]], ael_np[ci], ch_act)[0] if vg[ci] else None for ci in range(K)]
                    for sp in grp:
                        mz = np.asarray(sp["mzs"], dtype=np.float64)
                        it = np.asarray(sp["intensities"], dtype=np.float64)
                        prec = float(sp["precursor_mz"])
                        for ci in range(K):
                            if vg[ci]:
                                c05, c75, c10, ent = kit10.score_forward_v10_multi_metric(
                                    mz, it, prec, pol_i, ad_s, arrs[ci][2], fg_l[ci], pred_np[ci, :arrs[ci][3], :]
                                )
                                sc75[ci] += c75
                                scmx[ci] += 0.25 * c05 + 0.25 * c75 + 0.20 * c10 + 0.30 * ent
                        nsp += 1
                out_c75[mid] = np.where(vg, sc75 / max(nsp, 1), -1e9)
                out_mix[mid] = np.where(vg, scmx / max(nsp, 1), -1e9)
        eval_table(f"{name}_c75 ({time.time()-t0:.1f}s)", queries, truth_indices, out_c75)
        eval_table(f"{name}_mix", queries, truth_indices, out_mix)
        del model, ck
        return out_c75, out_mix

    for nm, p in [
        ("superallen_v10l", ROOT / "research/public_assets/superallen/v10l_full_l1_final.pt"),
        ("harrystalin_s9", ROOT / "research/public_assets/harrystalin/v10ours_s9.pt"),
        ("harrystalin_s10", ROOT / "research/public_assets/harrystalin/v10ours_s10.pt"),
        ("jn_v10", ROOT / "research/public_assets/jn_v10/final_v10_fwdfrag.pt"),
    ]:
        if f"{nm}_c75" in all_scores and f"{nm}_mix" in all_scores:
            eval_table(f"{nm}_c75 (cached)", queries, truth_indices, all_scores[f"{nm}_c75"])
            continue
        c75, mix = score_v10_family(p, nm)
        all_scores[f"{nm}_c75"] = c75
        all_scores[f"{nm}_mix"] = mix
        _save_partial()

    # 2. V9TimsFwdFrag (jn_v9)
    if "jn_v9" not in all_scores:
        t0 = time.time()
        ck9 = torch.load(ROOT / "research/public_assets/jn_v9/final_v9_fwdfrag.pt", map_location="cpu", weights_only=False)
        m9 = kit9.V9TimsFwdFrag(ck9["cfg"]).to(device)
        m9.load_state_dict(ck9["state_dict"])
        m9.eval()
        sc_v9 = {}
        with torch.inference_mode():
            for q, cands in zip(queries, shuffled_cands):
                mid = q["molecule_id"]
                K = len(cands)
                gs = [graphs.get(s) for s in cands]
                vg_idx = [i for i, g in enumerate(gs) if g is not None]
                if len(vg_idx) < 2:
                    sc_v9[mid] = np.zeros(K, dtype=np.float64)
                    continue
                gb = kit6.collate_graphs([g if g is not None else graphs[cands[vg_idx[0]]] for g in gs], device)
                H, av, gm, adj = m9.encode_graphs(gb, edge_drop=0.0)
                A_g = H.shape[1]
                arrs = [kit9.build_frag_tensors_from_finfo(v10_fi.get(s), max_atoms=A_g, max_frags=256) for s in cands]
                vg = np.array([g is not None and a[3] > 0 for g, a in zip(gs, arrs)], dtype=bool)
                max_k = max(max(a[3] for a in arrs), 1)
                mr_t = torch.zeros((K, max_k, A_g), dtype=torch.float32, device=device)
                ff_t = torch.zeros((K, max_k, 10), dtype=torch.float32, device=device)
                fv_t = torch.zeros((K, max_k), dtype=torch.bool, device=device)
                for ci, (mr, ff, _, fn) in enumerate(arrs):
                    if fn > 0:
                        mr_t[ci, :fn] = torch.from_numpy(mr[:fn, :A_g]).to(device)
                        ff_t[ci, :fn] = torch.from_numpy(ff[:fn]).to(device)
                        fv_t[ci, :fn] = True
                cgroups = defaultdict(list)
                for sp in q["scans"][:16]:
                    ad_s = str(sp["adduct"])
                    aid = kit6.adduct_to_index(ad_s)
                    pol_i = int(sp["pol"])
                    cer, ckn, _, _ = _parse_ce(sp.get("collision_energy_ev"))
                    cer = round(cer / 5.0) * 5.0
                    is_tims = 1.0 if "tims" in str(sp.get("instrument_type", "")).lower() else 0.0
                    prr = round(float(sp["precursor_mz"]), 1)
                    cgroups[(ad_s, aid, cer, ckn, pol_i, is_tims, prr)].append(sp)
                sc9 = np.zeros(K, dtype=np.float64)
                nsp = 0
                for (ad_s, aid, cer, ckn, pol_i, is_tims, prr), grp in cgroups.items():
                    _, ch_act = kit9.get_ion_channel_offsets(ad_s, pol_i)
                    ch_t = torch.from_numpy(ch_act).to(device).unsqueeze(0).expand(K, -1)
                    cond = m9.encode_condition(
                        torch.full((K,), aid, dtype=torch.long, device=device),
                        torch.full((K,), cer, device=device),
                        torch.full((K,), ckn, device=device),
                        torch.full((K,), float(pol_i), device=device),
                        torch.full((K,), is_tims, device=device),
                        torch.full((K,), prr, device=device),
                    )
                    pred_np = m9.predict_from_graph_tokens(H, av, gm, adj, mr_t, ff_t, fv_t, cond, ch_t).float().cpu().numpy()
                    for sp in grp:
                        mz = np.asarray(sp["mzs"], dtype=np.float64)
                        it = np.asarray(sp["intensities"], dtype=np.float64)
                        prec = float(sp["precursor_mz"])
                        for ci in range(K):
                            if vg[ci]:
                                c75, _, _ = kit9.score_forward_merged_stein_scott(mz, it, prec, pol_i, ad_s, arrs[ci][2], pred_np[ci, :arrs[ci][3], :], mz_pow=0.75)
                                sc9[ci] += c75
                        nsp += 1
                sc_v9[mid] = np.where(vg, sc9 / max(nsp, 1), -1e9)
        all_scores["jn_v9"] = sc_v9
        _save_partial()
        eval_table(f"jn_v9 ({time.time()-t0:.1f}s)", queries, truth_indices, sc_v9)
        del m9, ck9
    else:
        eval_table("jn_v9 (cached)", queries, truth_indices, all_scores["jn_v9"])

    # 3. CombDAG models: rayk GenFwdDAGV12 (v12a/b/c), NeuralRRKMV1 (rrkm), zjzdgrzh TimsNPEdgeAttnDAGV14 (v14)
    def score_dag_model(ckpt_path: Path, arch: str, name: str) -> dict[str, np.ndarray]:
        t0 = time.time()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if arch == "v12":
            model = v12_mod.GenFwdDAGV12(ck["cfg"]).to(device)
        elif arch == "rrkm":
            model = rrkm_mod.NeuralRRKMV1(ck["cfg"]).to(device)
        else:
            model = v14_mod.TimsNPEdgeAttnDAGV14(ck["cfg"]).to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        out = {}

        with torch.inference_mode():
            for q, cands in zip(queries, shuffled_cands):
                mid = q["molecule_id"]
                K = len(cands)
                gs = [graphs.get(s) for s in cands]
                vg_idx = [i for i, g in enumerate(gs) if g is not None]
                if len(vg_idx) < 2:
                    out[mid] = np.zeros(K, dtype=np.float64)
                    continue
                gb = kit6.collate_graphs([g if g is not None else graphs[cands[vg_idx[0]]] for g in gs], device)
                H, av, gm, adj, ael = model.encode_graphs(gb, edge_drop=0.0)
                A_g = H.shape[1]
                ael_np = ael.cpu().numpy()

                unpacked = [tv14.unpack_compact_dag_rec(dags.get(s), max_atoms_cap=A_g) for s in cands]
                vg = np.array([g is not None and u[6] > 0 for g, u in zip(gs, unpacked)], dtype=bool)
                if vg.sum() < 2:
                    out[mid] = np.zeros(K, dtype=np.float64)
                    continue
                max_k = max(max(u[6] for u in unpacked), 1)
                mr_t = torch.zeros((K, max_k, A_g), dtype=torch.float32, device=device)
                ff_t = torch.zeros((K, max_k, 13), dtype=torch.float32, device=device)
                fv_t = torch.zeros((K, max_k), dtype=torch.bool, device=device)
                db_l, ds_l, dd_l, mr_full_l = [], [], [], []
                for ci, (mr, ff13, _, _, ds, dd, fn, na) in enumerate(unpacked):
                    if fn > 0:
                        mr_pad = np.zeros((fn, A_g), dtype=np.float32)
                        mr_pad[:, : min(na, A_g)] = mr[:, : min(na, A_g)]
                        mr_full_l.append(mr_pad)
                        mr_t[ci, :fn] = torch.from_numpy(mr_pad).to(device)
                        ff_t[ci, :fn] = torch.from_numpy(ff13).to(device)
                        fv_t[ci, :fn] = True
                        if len(ds) > 0:
                            db_l.append(torch.full((len(ds),), ci, dtype=torch.long, device=device))
                            ds_l.append(torch.from_numpy(ds).to(device))
                            dd_l.append(torch.from_numpy(dd).to(device))
                    else:
                        mr_full_l.append(None)
                z0 = torch.zeros(0, dtype=torch.long, device=device)
                dag_b = torch.cat(db_l) if db_l else z0
                dag_s = torch.cat(ds_l) if ds_l else z0
                dag_d = torch.cat(dd_l) if dd_l else z0

                cgroups = defaultdict(list)
                for sp in q["scans"][:16]:
                    ad_s = str(sp["adduct"])
                    aid = kit6.adduct_to_index(ad_s)
                    pol_i = int(sp["pol"])
                    cer, ckn, cst, csp = _parse_ce(sp.get("collision_energy_ev"))
                    cer = round(cer / 5.0) * 5.0
                    csp = round(csp / 5.0) * 5.0
                    is_tims = 1.0 if "tims" in str(sp.get("instrument_type", "")).lower() else 0.0
                    prr = round(float(sp["precursor_mz"]), 1)
                    cgroups[(ad_s, aid, cer, ckn, cst, csp, pol_i, is_tims, prr)].append(sp)

                acc = np.zeros(K, dtype=np.float64)
                wtot = 0.0
                for (ad_s, aid, cer, ckn, cst, csp, pol_i, is_tims, prr), grp in cgroups.items():
                    aid_t = torch.full((K,), aid, dtype=torch.long, device=device)
                    ce_t = torch.full((K,), cer, device=device)
                    ck_t = torch.full((K,), ckn, device=device)
                    st_t = torch.full((K,), cst, device=device)
                    sp_t = torch.full((K,), csp, device=device)
                    pol_t = torch.full((K,), float(pol_i), device=device)
                    it_t = torch.full((K,), is_tims, device=device)
                    pr_t = torch.full((K,), prr, device=device)

                    if arch == "v14":
                        _, ch_act = v14_mod.get_ion_channel_offsets_v14(ad_s, pol_i)
                        ch_t = torch.from_numpy(ch_act).to(device).unsqueeze(0).expand(K, -1)
                        cond_t = model.encode_condition(aid_t, ce_t, ck_t, st_t, sp_t, pol_t, it_t, pr_t)
                        pred_np = model.predict_from_graph_tokens(H, av, gm, adj, ael, mr_t, ff_t, fv_t, dag_b, dag_s, dag_d, cond_t, ch_t).float().cpu().numpy()
                        fg_l = [v14_mod.compute_frag_channel_gate_v14(mr_full_l[ci], ael_np[ci], ch_act)[0] if vg[ci] else None for ci in range(K)]
                    elif arch == "v12":
                        _, ch_act = v12_mod.get_ion_channel_offsets_v12(ad_s, pol_i)
                        ch_t = torch.from_numpy(ch_act).to(device).unsqueeze(0).expand(K, -1)
                        cond_t = model.encode_condition(aid_t, ce_t, ck_t, st_t, sp_t, pol_t, it_t, pr_t)
                        pred_np = model.predict_from_graph_tokens(H, av, gm, adj, ael, mr_t, ff_t, fv_t, dag_b, dag_s, dag_d, cond_t, ch_t).float().cpu().numpy()
                        fg_l = [v12_mod.compute_frag_channel_gate_v12(mr_full_l[ci], ael_np[ci], ch_act)[0] if vg[ci] else None for ci in range(K)]
                    else:  # rrkm
                        _, ch_act = v12_mod.get_ion_channel_offsets_v12(ad_s, pol_i)
                        ch_t = torch.from_numpy(ch_act).to(device).unsqueeze(0).expand(K, -1)
                        cond_chem = model.encode_chem_condition(aid_t, pol_t, it_t, pr_t)
                        cond_full = model.encode_full_condition(aid_t, ce_t, ck_t, st_t, sp_t, pol_t, it_t, pr_t)
                        pred_np = model.predict_from_graph_tokens(H, av, gm, adj, ael, mr_t, ff_t, fv_t, dag_b, dag_s, dag_d, cond_chem, cond_full, ce_t, st_t, sp_t, ch_t).float().cpu().numpy()
                        fg_l = [v12_mod.compute_frag_channel_gate_v12(mr_full_l[ci], ael_np[ci], ch_act)[0] if vg[ci] else None for ci in range(K)]

                    tims_off = -1.5 if is_tims > 0.5 else 0.0
                    for sp in grp:
                        mz = np.asarray(sp["mzs"], dtype=np.float64)
                        it = np.asarray(sp["intensities"], dtype=np.float64)
                        prec = float(sp["precursor_mz"])
                        ws_sp = 1.0
                        for ci in range(K):
                            if vg[ci]:
                                fn_c = unpacked[ci][6]
                                f_mass_c = unpacked[ci][2]
                                if arch == "v14":
                                    cal_s, _, _, ws = v14_mod.score_forward_v14_tims_cal(mz, it, prec, pol_i, ad_s, f_mass_c, fg_l[ci], pred_np[ci, :fn_c, :], tims_offset_ppm=tims_off)
                                    acc[ci] += ws * cal_s
                                    ws_sp = ws
                                else:
                                    c05, c75, c10, ent = v12_mod.score_forward_v12_multi_metric(mz, it, prec, pol_i, ad_s, f_mass_c, fg_l[ci], pred_np[ci, :fn_c, :])
                                    acc[ci] += 0.25 * c05 + 0.25 * c75 + 0.20 * c10 + 0.30 * ent
                        wtot += ws_sp
                out[mid] = np.where(vg, acc / max(wtot, 1e-8), -1e9)
        eval_table(f"{name} ({time.time()-t0:.1f}s)", queries, truth_indices, out)
        del model, ck
        return out

    for nm, ar, p in [
        ("rayk_v12a", "v12", ROOT / "research/public_assets/rayk_full/v12_ep18_best.pt"),
        ("rayk_v12b", "v12", ROOT / "research/public_assets/rayk_full/v12b_ep14_best.pt"),
        ("rayk_v12c", "v12", ROOT / "research/public_assets/rayk_full/v12c_ep24_final.pt"),
        ("rayk_rrkm", "rrkm", ROOT / "research/public_assets/rayk_full/rrkm_v1_ep20_best.pt"),
        ("zjzdgrzh_v14", "v14", ROOT / "research/public_assets/zjzdgrzh_full/final_v14_timsnp_dag.pt"),
    ]:
        if nm in all_scores:
            eval_table(f"{nm} (cached)", queries, truth_indices, all_scores[nm])
            continue
        all_scores[nm] = score_dag_model(p, ar, nm)
        _save_partial()

    # 4. V11MultiSpecIsomerCrossPhys (jn_v11)
    if "jn_v11" not in all_scores:
        t0 = time.time()
        ck11 = torch.load(ROOT / "research/public_assets/jn_v11/final_v11_isomercross.pt", map_location="cpu", weights_only=False)
        m11 = kit11.V11MultiSpecIsomerCrossPhys(ck11["cfg"]).to(device)
        m11.load_state_dict(ck11["state_dict"])
        m11.eval()
        sc_v11 = {}
        with torch.inference_mode():
            for q, cands in zip(queries, shuffled_cands):
                mid = q["molecule_id"]
                K = len(cands)
                gs = [graphs.get(s) for s in cands]
                vg_idx = [i for i, g in enumerate(gs) if g is not None]
                if len(vg_idx) < 2:
                    sc_v11[mid] = np.zeros(K, dtype=np.float64)
                    continue
                gb = kit6.collate_graphs([g if g is not None else graphs[cands[vg_idx[0]]] for g in gs], device)
                A = int(gb["max_a"])
                arrs11 = [kit11.build_v11_frag_arrays(v10_fi.get(s), max_atoms=A, max_frags=192) for s in cands]
                vg = np.array([g is not None and a[4] > 0 for g, a in zip(gs, arrs11)], dtype=bool)
                F_max = max(max(a[4] for a in arrs11), 1)
                mr_11 = torch.zeros((K, F_max, A), device=device)
                fm_11 = torch.zeros((K, F_max), device=device)
                fc_11 = torch.zeros((K, F_max), device=device)
                fd_11 = torch.zeros((K, F_max), dtype=torch.uint8, device=device)
                fv_11 = torch.zeros((K, F_max), dtype=torch.bool, device=device)
                for ci, (mr, fm, fc, fd, fn) in enumerate(arrs11):
                    if fn > 0:
                        mr_11[ci, :fn, :A] = torch.from_numpy(mr[:, :A]).to(device)
                        fm_11[ci, :fn] = torch.from_numpy(fm).to(device)
                        fc_11[ci, :fn] = torch.from_numpy(fc).to(device)
                        fd_11[ci, :fn] = torch.from_numpy(fd).to(device)
                        fv_11[ci, :fn] = True
                sp_tuples = []
                for sp in q["scans"][:4]:
                    ad_s = str(sp["adduct"])
                    aid = kit6.adduct_to_index(ad_s)
                    pol_i = int(sp["pol"])
                    cer, ckn, _, _ = _parse_ce(sp.get("collision_energy_ev"))
                    is_tims = 1.0 if "tims" in str(sp.get("instrument_type", "")).lower() else 0.0
                    sp_tuples.append((np.asarray(sp["mzs"]), np.asarray(sp["intensities"]), float(sp["precursor_mz"]), aid, pol_i, cer, ckn, is_tims))
                s0 = kit11.pack_multi_spectra_peaks(sp_tuples, max_specs=4, peaks_per_spec=32)
                sbatch = {k: torch.from_numpy(v[None, ...]).to(device) for k, v in s0.items()}
                logits11, _, _ = m11.forward_slates(sbatch, gb, mr_11, fm_11, fc_11, fd_11, fv_11, K=K)
                sc_v11[mid] = np.where(vg, logits11[0].cpu().numpy().astype(np.float64), -1e9)
        all_scores["jn_v11"] = sc_v11
        _save_partial()
        eval_table(f"jn_v11 ({time.time()-t0:.1f}s)", queries, truth_indices, sc_v11)
        del m11, ck11

    with open(BENCH_DIR / "scores_part2b.pkl", "wb") as f:
        pickle.dump(all_scores, f)
    print(f"Saved scores_part2b.pkl ({len(all_scores)} score dicts) cleanly!", flush=True)


if __name__ == "__main__":
    main()
