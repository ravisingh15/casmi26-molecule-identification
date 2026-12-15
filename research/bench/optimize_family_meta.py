"""8-Family Balanced Meta-Ensemble + Reliability-Weighted RRF + Prior-Blended Rank-1 Adjudication."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))
import optimize_ensemble as oe  # type: ignore
import optimize_r1_and_recall as orr  # type: ignore


def weighted_rrf_cols(cols: list[np.ndarray], weights: list[float], k_rrf: float = 4.0) -> np.ndarray:
    K = len(cols[0])
    acc = np.zeros(K, dtype=np.float64)
    wsum = 0.0
    for c, w in zip(cols, weights):
        ok = np.isfinite(c) & (c > -1e8)
        if ok.sum() < 2 or w <= 0:
            continue
        ranks = np.full(K, (K + 1) / 2.0, dtype=np.float64)
        idx = np.flatnonzero(ok)
        ord_i = np.argsort(-c[ok], kind="stable")
        for pos, j in enumerate(ord_i):
            ranks[idx[j]] = float(pos)
        acc += w / (k_rrf + ranks)
        wsum += w
    return oe.zvec(acc / max(wsum, 1e-8))


def build_family_composites(
    Z: dict[str, list[np.ndarray]],
    queries: list[dict],
    specs: dict[str, dict[str, float]],
) -> dict[str, list[np.ndarray]]:
    out = {}
    for fname, cmap in specs.items():
        lst = []
        valid_items = [(m, w) for m, w in cmap.items() if m in Z]
        for i in range(len(queries)):
            acc = np.zeros_like(Z[valid_items[0][0]][i])
            wsum = 0.0
            for m, w in valid_items:
                acc += w * Z[m][i]
                wsum += w
            lst.append(oe.zvec(acc / max(wsum, 1e-8)))
        out[fname] = lst
    return out


def main() -> None:
    queries, truth, Z, raw = orr.load_all_track_b()
    N = len(queries)

    cos8_w = {"cos_em_fpformer": 0.19, "cos_specconv": 0.15, "cos_cross_attn": 0.10, "cos_isoset_crossattn": 0.07,
              "cos_molgraph_2d": 0.07, "cos_atompeak_bridge": 0.11, "cos_fragdiff_emformer": 0.21, "cos_fragdiff_bridge": 0.10}
    jn4_w = {"jn_v10_c75": 0.48, "jn_v9": 0.22, "jn_v7cp": 0.16, "jn_v11": 0.14}
    neon17_w = {**{k: 0.55 * v for k, v in cos8_w.items()}, **{k: 0.45 * v for k, v in jn4_w.items()}}

    def eval_w(wmap, alpha=0.25):
        nms = list(wmap.keys())
        ws = np.array([wmap[k] for k in nms])
        return [f @ ws for f in oe.build_feature_matrix(Z, nms, queries, alpha_rrf=alpha)]

    sc_neon17 = eval_w(neon17_w, 0.25)
    r_neon17 = oe.eval_slates(sc_neon17, truth, queries, "B")
    print(f"Neon17 (12-arch 0.532 LB) | ALL={r_neon17['ALL']:.4f} (T1={r_neon17['T1']:.3f}, R5={r_neon17['R5']:.3f}) | B1={r_neon17['B1']:.4f} B2={r_neon17['B2']:.4f} POS={r_neon17['POS']:.4f} NEG={r_neon17['HAS_NEG']:.4f}")

    # Build 7+1 strictly orthogonal paradigm composites
    fam_specs = {
        "F_Cos8": cos8_w,
        "F_BiEnc4": {"fpnet_full1": 0.30, "fe_D_dreams": 0.22, "dreamsfp_d3": 0.33, "c0nn1e_np4": 0.15},
        "F_V10Ens": {"harrystalin_s9_c75": 0.38, "harrystalin_s10_c75": 0.22, "superallen_v10l_c75": 0.25, "jn_v10_c75": 0.15},
        "F_CombDAG": {"rayk_v12a": 0.20, "rayk_v12b": 0.20, "rayk_v12c": 0.25, "rayk_rrkm": 0.25, "zjzdgrzh_v14": 0.10},
        "F_JNCross": {"jn_v7cp": 0.52, "jn_v11": 0.20, "jn_v7g_xinst": 0.16, "jn_v9": 0.12},
        "F_Qingyu": {"qingyu_sgx_w174": 0.50, "qingyu_isorankx_1": 0.50},
        "F_Phys": {"physbreak_st": 0.55, "physbreak_col0": 0.45},
    }
    F_dict = build_family_composites(Z, queries, fam_specs)
    fnames = list(fam_specs.keys())

    # Add Family-Balanced Reliability-Weighted RRF (WRRF)
    w_rrf_prior = [0.18, 0.18, 0.20, 0.16, 0.12, 0.06, 0.10]
    F_dict["F_WRRF"] = [
        weighted_rrf_cols([F_dict[fn][i] for fn in fnames], w_rrf_prior, k_rrf=4.0)
        for i in range(N)
    ]

    print("\n--- Standalone Orthogonal Family Scores (Track B 408) ---")
    for fn in list(F_dict.keys()):
        r = oe.eval_slates(F_dict[fn], truth, queries, "B")
        print(f"  {fn:12s} | ALL={r['ALL']:.4f} (T1={r['T1']:.3f}, R5={r['R5']:.3f}) | B1={r['B1']:.4f} B2={r['B2']:.4f} POS={r['POS']:.4f} NEG={r['HAS_NEG']:.4f}")

    # OOF 8-param Plackett-Luce (pure MS2) + Polarity Split + Capped NPX tests
    all_8 = fnames + ["F_WRRF"]
    feats_8 = [np.stack([F_dict[fn][i] for fn in all_8], axis=1) for i in range(N)]
    has_neg = np.array(["negative" in {s["ionization_mode"] for s in q["scans"]} for q in queries])

    print("\n--- 8-Family Meta-Ensemble 5-Fold OOF Ablations ---")
    best_sc = None
    best_lbl = ""
    for l2 in (3.0, 6.0, 12.0):
        oof_g, w_g = oe.fit_pl_weights_oof(feats_8, truth, np.arange(N), n_folds=5, l2_reg=l2, temp=1.5)
        rg = oe.eval_slates(oof_g, truth, queries, "B")
        d, p0, lo, hi = oe.paired_boot(rg["mrrs"], r_neon17["mrrs"])
        print(f"  Fam8 Global (l2={l2:4.1f})       | ALL={rg['ALL']:.4f} (T1={rg['T1']:.3f}, R5={rg['R5']:.3f}) | B1={rg['B1']:.4f} B2={rg['B2']:.4f} POS={rg['POS']:.4f} NEG={rg['HAS_NEG']:.4f} | d={d:+.4f} P>0={p0:.4f} [{lo:+.4f},{hi:+.4f}]")
        if l2 == 6.0:
            print("    Weights:", ", ".join(f"{fn}:{w:.3f}" for fn, w in sorted(zip(all_8, w_g), key=lambda x: -x[1])))
            best_sc, best_lbl = oof_g, "Fam8 Global (l2=6)"

    # Polarity-split on 8-param Meta (low overfitting risk because ONLY 8 dims!)
    oof_pol = [None] * N
    for mask, lbl, reg in [(~has_neg, "POS", 8.0), (has_neg, "NEG", 5.0)]:
        idxs = np.flatnonzero(mask)
        so, sw = oe.fit_pl_weights_oof([feats_8[i] for i in idxs], [truth[i] for i in idxs], np.arange(len(idxs)), n_folds=5, l2_reg=reg, temp=1.5)
        for li, oi in enumerate(idxs):
            oof_pol[oi] = so[li]
        print(f"  Fam8 Pol-{lbl} weights:", ", ".join(f"{fn}:{w:.3f}" for fn, w in sorted(zip(all_8, sw), key=lambda x: -x[1])))
    rp = oe.eval_slates(oof_pol, truth, queries, "B")
    dp, pp0, lop, hip = oe.paired_boot(rp["mrrs"], r_neon17["mrrs"])
    print(f"  Fam8 PolSplit             | ALL={rp['ALL']:.4f} (T1={rp['T1']:.3f}, R5={rp['R5']:.3f}) | B1={rp['B1']:.4f} B2={rp['B2']:.4f} POS={rp['POS']:.4f} NEG={rp['HAS_NEG']:.4f} | d={dp:+.4f} P>0={pp0:.4f} [{lop:+.4f},{hip:+.4f}]")

    # Add gentle NPX bonus (0.04 and 0.08)
    for npx_w in (0.03, 0.06, 0.10):
        sc_n = [oe.zvec(best_sc[i]) + npx_w * Z["npx_prior"][i] for i in range(N)]
        rn = oe.eval_slates(sc_n, truth, queries, "B")
        dn, pn0, lon, hin = oe.paired_boot(rn["mrrs"], r_neon17["mrrs"])
        print(f"  Fam8 + {npx_w:.2f}*NPX          | ALL={rn['ALL']:.4f} (T1={rn['T1']:.3f}, R5={rn['R5']:.3f}) | B1={rn['B1']:.4f} B2={rn['B2']:.4f} POS={rn['POS']:.4f} NEG={rn['HAS_NEG']:.4f} | d={dn:+.4f} P>0={pn0:.4f} [{lon:+.4f},{hin:+.4f}]")

    # Check Base-Rank-Prior -log(1+r_base) + w * z(Fam8) AND Consensus R1 vs KEEP1=False
    print("\n--- Blending Base=Neon17(0.532) -log(1+r) + w_ens * z(Fam8_OOF) (pure MS2, NO NPX!) ---")
    for wb in (0.0, 0.15, 0.25, 0.40, 0.60, 0.80):
        bl_sc = []
        sws = 0
        for i in range(N):
            ord_b = np.argsort(-sc_neon17[i], kind="stable")
            rk_prior = np.zeros(len(sc_neon17[i]), dtype=np.float64)
            for r_pos, j in enumerate(ord_b):
                rk_prior[j] = -np.log1p(float(r_pos))
            comb = wb * oe.zvec(rk_prior) + oe.zvec(best_sc[i])
            if int(np.argmax(comb)) != int(ord_b[0]):
                sws += 1
            bl_sc.append(comb)
        rb = oe.eval_slates(bl_sc, truth, queries, "B")
        db, pb0, lob, hib = oe.paired_boot(rb["mrrs"], r_neon17["mrrs"])
        print(f"  wb={wb:.2f} (R1 sw={sws:3d}/408) | ALL={rb['ALL']:.4f} (T1={rb['T1']:.3f}, R5={rb['R5']:.3f}) | B1={rb['B1']:.4f} B2={rb['B2']:.4f} POS={rb['POS']:.4f} NEG={rb['HAS_NEG']:.4f} | d={db:+.4f} P>0={pb0:.4f} [{lob:+.4f},{hib:+.4f}]")


if __name__ == "__main__":
    main()
