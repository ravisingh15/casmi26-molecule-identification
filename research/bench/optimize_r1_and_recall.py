"""Zero-Leakage OOF Optimization of Multi-Paradigm Fusion, Polarity Split, Family Ablations, and Rank-1 Adjudication."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))
import optimize_ensemble as oe  # type: ignore

FAMILIES = {
    "BiEnc": ["fpnet_full1", "fe_D_dreams", "dreamsfp_d3", "jn_v7x_xinst", "c0nn1e_np4", "cos_em_fpformer", "cos_fragdiff_emformer", "cos_specconv"],
    "GraphXAttn": ["cos_cross_attn", "cos_atompeak_bridge", "cos_molgraph_2d", "cos_fragdiff_bridge", "qingyu_sgx_w174", "qingyu_sgx_w193c", "jn_v7g_xinst", "jn_v7cp"],
    "FwdDAG": ["harrystalin_s9_c75", "harrystalin_s10_c75", "superallen_v10l_c75", "jn_v10_c75", "jn_v9", "rayk_v12a", "rayk_v12b", "rayk_v12c", "rayk_rrkm", "zjzdgrzh_v14"],
    "Listwise": ["qingyu_isorankx_1", "qingyu_isorankx_2", "qingyu_isorankx_3", "cos_isoset_crossattn", "jn_v11", "physbreak_st"],
    "PhysPrior": ["physbreak_col0", "physbreak_lgb", "npx_prior"],
}


def load_all_track_b() -> tuple[list[dict], list[int], dict[str, list[np.ndarray]], dict[str, dict[str, np.ndarray]]]:
    p1 = pickle.load(open(BENCH_DIR / "scores_part1.pkl", "rb"))
    p2a = pickle.load(open(BENCH_DIR / "scores_part2a.pkl", "rb"))
    p2b = pickle.load(open(BENCH_DIR / "scores_part2b.pkl", "rb"))
    p2c_p = BENCH_DIR / "scores_part2c.pkl"
    p2c = pickle.load(open(p2c_p, "rb")) if p2c_p.is_file() else {}
    queries = p1["queries"]
    truth = p1["truth_indices"]
    mids = [q["molecule_id"] for q in queries]
    raw = {**p1["scores"], **p2a, **p2b, **p2c}
    Z = {nm: [oe.zvec(raw[nm][mid]) for mid in mids] for nm in raw}
    return queries, truth, Z, raw


def oof_polarity_split(
    Z: dict[str, list[np.ndarray]],
    subset: list[str],
    truth: list[int],
    queries: list[dict],
    alpha_rrf: float = 0.10,
    l2_pos: float = 12.0,
    l2_neg: float = 8.0,
    temp: float = 1.5,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    N = len(queries)
    has_neg = np.array(["negative" in {s["ionization_mode"] for s in q["scans"]} for q in queries])
    F = oe.build_feature_matrix(Z, subset, queries, alpha_rrf=alpha_rrf)
    oof_out = [None] * N
    ws_pos, ws_neg = [], []

    for mask, reg, bucket in [(~has_neg, l2_pos, ws_pos), (has_neg, l2_neg, ws_neg)]:
        idxs = np.flatnonzero(mask)
        sub_F = [F[i] for i in idxs]
        sub_y = [truth[i] for i in idxs]
        sub_oof, mean_w = oe.fit_pl_weights_oof(sub_F, sub_y, np.arange(len(idxs)), n_folds=5, l2_reg=reg, temp=temp)
        bucket.append(mean_w)
        for loc_i, orig_i in enumerate(idxs):
            oof_out[orig_i] = sub_oof[loc_i]
    return oof_out, ws_pos[0], ws_neg[0]


def simulate_rank1_policy(
    base_scores: list[np.ndarray],
    ens_scores: list[np.ndarray],
    Z: dict[str, list[np.ndarray]],
    avail_names: set[str],
    queries: list[dict],
    mode: str,
    tau_pos: float = 0.0,
    tau_neg: float = 0.0,
    k_fam_req: int = 4,
    npx_w: float = 0.0,
) -> list[np.ndarray]:
    """Produce final candidate score vectors combining base leader Rank-1 vs Super-Ensemble."""
    out = []
    # Map each family to available representatives
    fam_reps = {f: [m for m in ms if m in avail_names] for f, ms in FAMILIES.items()}
    fam_list = [f for f, ms in fam_reps.items() if ms and f != "PhysPrior"]
    has_npx = "npx_prior" in Z

    for i, q in enumerate(queries):
        b = np.asarray(base_scores[i], dtype=np.float64)
        e = oe.zvec(np.asarray(ens_scores[i], dtype=np.float64))
        K = len(b)
        b0 = int(np.argmax(b))

        if mode == "unconstrained":
            out.append(e)
            continue

        if mode == "keep1":
            sc = e.copy()
            sc[b0] = 1e9
            out.append(sc)
            continue

        # Calibrated multi-family Rank-1 override
        best_c = int(np.argmax(e))
        if best_c == b0:
            sc = e.copy()
            sc[b0] = 1e9
            out.append(sc)
            continue

        is_neg = "negative" in {s["ionization_mode"] for s in q["scans"]}
        tau = tau_neg if is_neg else tau_pos
        margin = float(e[best_c] - e[b0])
        if has_npx and npx_w > 0.0:
            npx_z = oe.zvec(Z["npx_prior"][i])
            margin += npx_w * float(npx_z[best_c] - npx_z[b0])

        # Count orthogonal families where challenger > base leader on family mean z
        fam_agree = 0
        for f in fam_list:
            f_sc = np.mean([Z[m][i] for m in fam_reps[f]], axis=0)
            if f_sc[best_c] > f_sc[b0]:
                fam_agree += 1

        sc = e.copy()
        if margin >= tau and fam_agree >= k_fam_req:
            sc[best_c] = 1e9  # Promote challenger cleanly to Rank 1
        else:
            sc[b0] = 1e9      # Protect base leader
        out.append(sc)
    return out


def main() -> None:
    queries, truth, Z, raw = load_all_track_b()
    avail = set(Z.keys())
    print(f"Loaded {len(avail)} Track B models across {len(queries)} strictly unseen queries.", flush=True)

    # 1. Print top 25 single models sorted by MRR
    print("\n--- Top Single Models on Track B (408) ---")
    rows = []
    for nm in sorted(avail):
        r = oe.eval_slates(Z[nm], truth, queries, "B")
        rows.append((r["ALL"], r["B1"], r["B2"], r["POS"], r["HAS_NEG"], r["T1"], r["R5"], nm))
    rows.sort(reverse=True)
    for all_s, b1, b2, pos, neg, t1, r5, nm in rows[:28]:
        print(f"  {nm:24s} | ALL={all_s:.4f} (T1={t1:.3f}, R5={r5:.3f}) | B1={b1:.4f} | B2={b2:.4f} | POS={pos:.4f} | NEG={neg:.4f}")

    # 2. Reconstruct Baselines: Stage1 (0.5*v1+0.5*v80), JN4, Cos8, Neon17 (0.532)
    cos8_w = {"cos_em_fpformer": 0.19, "cos_specconv": 0.15, "cos_cross_attn": 0.10, "cos_isoset_crossattn": 0.07,
              "cos_molgraph_2d": 0.07, "cos_atompeak_bridge": 0.11, "cos_fragdiff_emformer": 0.21, "cos_fragdiff_bridge": 0.10}
    jn4_w = {"jn_v10_c75": 0.48, "jn_v9": 0.22, "jn_v7cp": 0.16, "jn_v11": 0.14}
    # If p2c isn't finished yet, degrade jn4 cleanly just in case
    jn4_w = {k: v for k, v in jn4_w.items() if k in avail}
    js = sum(jn4_w.values())
    jn4_w = {k: v / js for k, v in jn4_w.items()}
    neon17_w = {**{k: 0.55 * v for k, v in cos8_w.items()}, **{k: 0.45 * v for k, v in jn4_w.items()}}

    def eval_w(wmap, alpha=0.0):
        nms = list(wmap.keys())
        ws = np.array([wmap[k] for k in nms])
        return [f @ ws for f in oe.build_feature_matrix(Z, nms, queries, alpha_rrf=alpha)]

    sc_v1v80 = eval_w({"sanpier_v1": 0.5, "v80": 0.5}, 0.0)
    sc_jn4 = eval_w(jn4_w, 0.0)
    sc_cos8 = eval_w(cos8_w, 0.25)
    sc_neon17 = eval_w(neon17_w, 0.25)

    r_neon17 = oe.eval_slates(sc_neon17, truth, queries, "B")
    print(f"\nBaseline Neon17 (hyb)      | ALL={r_neon17['ALL']:.4f} (T1={r_neon17['T1']:.3f}, R5={r_neon17['R5']:.3f}) | B1={r_neon17['B1']:.4f} | B2={r_neon17['B2']:.4f} | POS={r_neon17['POS']:.4f} | NEG={r_neon17['HAS_NEG']:.4f}")

    # 3. Define candidate rosters
    curated_all = [
        k for k in sorted(avail)
        if k not in ("sanpier_v1", "v80", "qingyu_gsf_w195b", "qingyu_isorankx_3")
        and not k.endswith("_mix") and not k.endswith("_bi")
    ]
    t4_fast = [
        k for k in [
            "cos_em_fpformer", "cos_specconv", "cos_cross_attn", "cos_isoset_crossattn",
            "cos_molgraph_2d", "cos_atompeak_bridge", "cos_fragdiff_emformer", "cos_fragdiff_bridge",
            "fpnet_full1", "fe_D_dreams", "dreamsfp_d3", "c0nn1e_np4",
            "jn_v7g_xinst", "jn_v7x_xinst", "jn_v7cp", "jn_v10_c75", "jn_v9", "jn_v11",
            "harrystalin_s9_c75", "harrystalin_s10_c75", "superallen_v10l_c75",
            "qingyu_sgx_w174", "qingyu_isorankx_1",
            "rayk_v12a", "rayk_v12c", "rayk_rrkm", "zjzdgrzh_v14",
            "physbreak_st", "physbreak_col0",
        ] if k in avail
    ]
    t4_fast_plus_npx = [k for k in t4_fast + ["npx_prior"] if k in avail]

    print("\n--- Global vs Polarity-Split 5-Fold OOF Fusion Ablations (Track B 408) ---", flush=True)
    best_ens = None
    best_mrr = -1.0
    for name, subset, split, alpha, l2p, l2n in [
        ("T4-Fast PURE-MS2 (a=0.0)", t4_fast, False, 0.0, 12.0, 12.0),
        ("T4-Fast PURE-MS2 (a=0.15)", t4_fast, False, 0.15, 12.0, 12.0),
        ("T4-Fast PURE-MS2 (a=0.25)", t4_fast, False, 0.25, 12.0, 12.0),
        ("T4-Fast PolSplit MS2 (a=0.0)", t4_fast, True, 0.0, 14.0, 8.0),
        ("T4-Fast PolSplit MS2 (a=0.15)", t4_fast, True, 0.15, 14.0, 8.0),
        ("T4-Fast+NPX Global (a=0.15)", t4_fast_plus_npx, False, 0.15, 12.0, 12.0),
        ("Curated-MS2 Global (a=0.15)", [k for k in curated_all if k != "npx_prior"], False, 0.15, 14.0, 14.0),
        ("Curated-All+NPX (a=0.15)", curated_all, False, 0.15, 14.0, 14.0),
    ]:
        if split:
            oof, wp, wn = oof_polarity_split(Z, subset, truth, queries, alpha_rrf=alpha, l2_pos=l2p, l2_neg=l2n)
        else:
            F = oe.build_feature_matrix(Z, subset, queries, alpha_rrf=alpha)
            oof, wg = oe.fit_pl_weights_oof(F, truth, np.arange(len(queries)), n_folds=5, l2_reg=l2p, temp=1.5)
            wp, wn = wg, wg
        r = oe.eval_slates(oof, truth, queries, "B")
        d, p0, lo, hi = oe.paired_boot(r["mrrs"], r_neon17["mrrs"])
        print(
            f"  {name:30s} | ALL={r['ALL']:.4f} (T1={r['T1']:.3f}, R5={r['R5']:.3f}) | "
            f"B1={r['B1']:.4f} B2={r['B2']:.4f} | POS={r['POS']:.4f} NEG={r['HAS_NEG']:.4f} | "
            f"d={d:+.4f} P>0={p0:.4f} [{lo:+.4f},{hi:+.4f}]"
        )
        if name.startswith("T4-Fast PURE-MS2") and r["ALL"] > best_mrr:
            best_mrr = r["ALL"]
            best_ens = (name, oof, wp, wn, subset)

    # Print learned weights for best T4-Fast
    if best_ens is not None:
        bname, boof, wp, wn, bsub = best_ens
        print(f"\nBest T4-Fast: {bname}")
        print("  Top POS weights:", ", ".join(f"{nm}:{w:.3f}" for w, nm in sorted(zip(wp, bsub), reverse=True)[:12]))
        print("  Top NEG weights:", ", ".join(f"{nm}:{w:.3f}" for w, nm in sorted(zip(wn, bsub), reverse=True)[:12]))

        # 4. Simulate Rank-1 Policies on top of realistic Base Leaders!
        print("\n--- Rank-1 Policy & Ranks 2-25 Simulation on Track B (408) ---")
        for base_lbl, bsc in [("Base=Neon17(0.532)", sc_neon17), ("Base=JN4", sc_jn4), ("Base=v1+v80", sc_v1v80)]:
            r_b = oe.eval_slates(bsc, truth, queries, "B")
            print(f"\n[{base_lbl}]: ALL={r_b['ALL']:.4f} (T1={r_b['T1']:.3f}, R5={r_b['R5']:.3f}) | B1={r_b['B1']:.4f} POS={r_b['POS']:.4f} NEG={r_b['HAS_NEG']:.4f}")
            for m_lbl, m_args in [
                ("KEEP1=True (R2-25 only)", dict(mode="keep1")),
                ("Consensus K>=3 tau=0.60", dict(mode="gate", tau_pos=0.60, tau_neg=0.40, k_fam_req=3)),
                ("Consensus K>=3 tau=0.90", dict(mode="gate", tau_pos=0.90, tau_neg=0.50, k_fam_req=3)),
                ("Consensus K>=4 tau=0.50", dict(mode="gate", tau_pos=0.50, tau_neg=0.30, k_fam_req=4)),
                ("Consensus K>=4 tau=0.80", dict(mode="gate", tau_pos=0.80, tau_neg=0.40, k_fam_req=4)),
                ("Consensus K>=4 tau=0.50 +NPX0.2", dict(mode="gate", tau_pos=0.50, tau_neg=0.30, k_fam_req=4, npx_w=0.20)),
                ("Unconstrained KEEP1=False", dict(mode="unconstrained")),
            ]:
                pol = simulate_rank1_policy(bsc, boof, Z, avail, queries, **m_args)
                rp = oe.eval_slates(pol, truth, queries, "B")
                d, p0, _, _ = oe.paired_boot(rp["mrrs"], r_b["mrrs"])
                n_sw = sum(1 for bi, pi in zip(bsc, pol) if int(np.argmax(bi)) != int(np.argmax(pi)))
                print(
                    f"  {m_lbl:34s} (sw={n_sw:3d}/408) | ALL={rp['ALL']:.4f} (T1={rp['T1']:.3f}, R5={rp['R5']:.3f}) | "
                    f"B1={rp['B1']:.4f} POS={rp['POS']:.4f} NEG={rp['HAS_NEG']:.4f} | d={d:+.4f} P>0={p0:.4f}"
                )

    # 5. Also evaluate Zero-Leakage Track A if scores_track_a.pkl is available!
    ta_p = BENCH_DIR / "scores_track_a.pkl"
    if ta_p.is_file():
        ta = pickle.load(open(ta_p, "rb"))
        qa, tat, sca = ta["queries"], ta["truth_indices"], ta["scores"]
        mids_a = [q["molecule_id"] for q in qa]
        Za = {nm: [oe.zvec(sca[nm][mid]) for mid in mids_a] for nm in sca}
        print(f"\n--- Track A Zero-Leakage Stage-1 CV ({len(qa)} TimNP, {len(Za)} models) ---")
        for nm in sorted(Za):
            ra = oe.eval_slates(Za[nm], tat, qa, "A")
            print(f"  {nm:24s} | TIMNP={ra['ALL']:.4f} (T1={ra['T1']:.3f}, R5={ra['R5']:.3f}) | ENP206={ra['ENP206']:.4f} | POS={ra['POS']:.4f} | NEG={ra['HAS_NEG']:.4f}")


if __name__ == "__main__":
    main()
