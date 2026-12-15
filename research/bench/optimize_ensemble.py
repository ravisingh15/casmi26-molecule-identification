"""Zero-Leakage Dual-Track Multi-Paradigm Ensemble & Rank-1 Adjudication Optimizer."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

BENCH_DIR = Path(__file__).resolve().parent


def zvec(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x) & (x > -1e8)
    if ok.sum() < 2:
        return np.zeros_like(x)
    mu = float(np.mean(x[ok]))
    sd = float(np.std(x[ok]))
    if sd < 1e-8:
        return np.zeros_like(x)
    out = np.zeros_like(x)
    out[ok] = (x[ok] - mu) / sd
    return out


def rrf_vec(z: np.ndarray, k_rrf: float = 4.0) -> np.ndarray:
    ok = np.isfinite(z) & (z > -1e8)
    out = np.zeros_like(z, dtype=np.float64)
    if ok.sum() < 2:
        return out
    idx = np.flatnonzero(ok)
    ord_i = np.argsort(-z[ok], kind="stable")
    for rk, p in enumerate(ord_i):
        out[idx[p]] = 1.0 / (k_rrf + float(rk))
    return out


def eval_slates(scores_list: list[np.ndarray], truth_indices: list[int], queries: list[dict], track: str) -> dict:
    mrrs, t1s, r5s = [], [], []
    for sc, tidx in zip(scores_list, truth_indices):
        ord_i = np.argsort(-sc, kind="stable")[:25]
        pos = np.flatnonzero(ord_i == tidx)
        rk = int(pos[0]) + 1 if len(pos) else 0
        mrrs.append(1.0 / rk if rk else 0.0)
        t1s.append(1.0 if rk == 1 else 0.0)
        r5s.append(1.0 if 1 <= rk <= 5 else 0.0)
    mrrs = np.asarray(mrrs, dtype=np.float64)
    t1s = np.asarray(t1s, dtype=np.float64)
    r5s = np.asarray(r5s, dtype=np.float64)
    has_neg = np.array(["negative" in {s["ionization_mode"] for s in q["scans"]} for q in queries])

    res = {"ALL": float(mrrs.mean()), "T1": float(t1s.mean()), "R5": float(r5s.mean()), "mrrs": mrrs}
    if track == "B":
        is_b1 = np.array([q["dataset"].startswith("eval492") for q in queries])
        res["B1"] = float(mrrs[is_b1].mean())
        res["B2"] = float(mrrs[~is_b1].mean())
        res["POS"] = float(mrrs[~has_neg].mean())
        res["HAS_NEG"] = float(mrrs[has_neg].mean())
    else:
        is_enp = np.array([q["dataset"] == "enp206" for q in queries])
        res["ENP206"] = float(mrrs[is_enp].mean())
        res["OTHER"] = float(mrrs[~is_enp].mean())
        res["POS"] = float(mrrs[~has_neg].mean())
        res["HAS_NEG"] = float(mrrs[has_neg].mean())
    return res


def paired_boot(cand_mrr: np.ndarray, base_mrr: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float, float]:
    diff = cand_mrr - base_mrr
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(n_boot)])
    return float(diff.mean()), float((boots > 0).mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def build_feature_matrix(Z_models: dict[str, list[np.ndarray]], names: list[str], queries: list[dict], alpha_rrf: float = 0.25) -> np.ndarray:
    """For each query i, return matrix [K_i, len(names)] of hybrid (1-alpha)*z + alpha*z(rrf)."""
    feats = []
    for i in range(len(queries)):
        cols = []
        for nm in names:
            zv = Z_models[nm][i]
            if alpha_rrf > 0.0:
                fv = (1.0 - alpha_rrf) * zv + alpha_rrf * zvec(rrf_vec(zv, k_rrf=4.0))
            else:
                fv = zv
            cols.append(fv)
        feats.append(np.stack(cols, axis=1))
    return feats


def fit_pl_weights_oof(
    feats_list: list[np.ndarray],
    truth_indices: list[int],
    groups: np.ndarray,
    n_folds: int = 5,
    l2_reg: float = 8.0,
    temp: float = 1.0,
    nonneg: bool = True,
) -> tuple[list[np.ndarray], np.ndarray]:
    """5-fold OOF softmax cross-entropy / Plackett-Luce optimization with L2 shrinkage toward uniform."""
    N = len(feats_list)
    D = feats_list[0].shape[1]
    oof_scores = [None] * N
    fold_ws = []
    # Stratify deterministic fold ids
    rng = np.random.default_rng(2026)
    perm = rng.permutation(N)
    fold_id = np.empty(N, dtype=int)
    for idx, p in enumerate(perm):
        fold_id[p] = idx % n_folds

    for f in range(n_folds):
        tr = np.flatnonzero(fold_id != f)
        va = np.flatnonzero(fold_id == f)

        def loss_and_grad(w):
            val = 0.5 * l2_reg * float(np.sum((w - 1.0 / D) ** 2))
            grad = l2_reg * (w - 1.0 / D)
            for idx in tr:
                X = feats_list[idx]
                y = truth_indices[idx]
                logits = (X @ w) * temp
                logits -= logits.max()
                p = np.exp(logits)
                p /= max(p.sum(), 1e-12)
                val -= float(np.log(max(p[y], 1e-12)))
                diff_p = p.copy()
                diff_p[y] -= 1.0
                grad += temp * (X.T @ diff_p)
            return val / len(tr), grad / len(tr)

        bounds = [(0.0, None)] * D if nonneg else [(None, None)] * D
        w0 = np.full(D, 1.0 / D, dtype=np.float64)
        res = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B", bounds=bounds)
        w_hat = res.x
        if nonneg and w_hat.sum() > 1e-8:
            w_hat = w_hat / w_hat.sum()
        fold_ws.append(w_hat)
        for idx in va:
            oof_scores[idx] = feats_list[idx] @ w_hat
    return oof_scores, np.mean(fold_ws, axis=0)


def main() -> None:
    p1 = pickle.load(open(BENCH_DIR / "scores_part1.pkl", "rb"))
    p2a = pickle.load(open(BENCH_DIR / "scores_part2a.pkl", "rb"))
    p2b = pickle.load(open(BENCH_DIR / "scores_part2b.pkl", "rb"))
    p2c = pickle.load(open(BENCH_DIR / "scores_part2c.pkl", "rb"))

    queries_b, truth_b = p1["queries"], p1["truth_indices"]
    mids_b = [q["molecule_id"] for q in queries_b]
    scores_b = {**p1["scores"], **p2a, **p2b, **p2c}
    Z_b = {nm: [zvec(scores_b[nm][mid]) for mid in mids_b] for nm in scores_b}

    print("=" * 100)
    print(f"TRACK B SUMMARY ({len(queries_b)} strictly non-train queries across {len(scores_b)} models)")
    print("=" * 100)
    rows_b = []
    for nm in sorted(Z_b):
        r = eval_slates(Z_b[nm], truth_b, queries_b, "B")
        rows_b.append((r["ALL"], r["B1"], r["B2"], r["POS"], r["HAS_NEG"], r["T1"], r["R5"], nm))
    rows_b.sort(reverse=True)
    for all_s, b1, b2, pos, neg, t1, r5, nm in rows_b:
        print(f"{nm:24s} | ALL={all_s:.4f} (T1={t1:.3f}, R5={r5:.3f}) | B1={b1:.4f} | B2={b2:.4f} | POS={pos:.4f} | NEG+D={neg:.4f}")

    # Reconstruct 0.532 Neon17 (Cosmorin-8 55% + jn4 45%, weighted) vs pure Cosmorin-8
    cos8_w = {"cos_em_fpformer": 0.19, "cos_specconv": 0.15, "cos_cross_attn": 0.10, "cos_isoset_crossattn": 0.07,
              "cos_molgraph_2d": 0.07, "cos_atompeak_bridge": 0.11, "cos_fragdiff_emformer": 0.21, "cos_fragdiff_bridge": 0.10}
    jn4_w = {"jn_v10_c75": 0.48, "jn_v9": 0.22, "jn_v7cp": 0.16, "jn_v11": 0.14}
    neon17_w = {**{k: 0.55 * v for k, v in cos8_w.items()}, **{k: 0.45 * v for k, v in jn4_w.items()}}

    def eval_w(wmap, alpha=0.0):
        nms = list(wmap.keys())
        ws = np.array([wmap[k] for k in nms])
        F = build_feature_matrix(Z_b, nms, queries_b, alpha_rrf=alpha)
        return [f @ ws for f in F]

    r_cos8 = eval_slates(eval_w(cos8_w, 0.25), truth_b, queries_b, "B")
    r_jn4 = eval_slates(eval_w(jn4_w, 0.0), truth_b, queries_b, "B")
    r_neon17_h = eval_slates(eval_w(neon17_w, 0.25), truth_b, queries_b, "B")
    r_neon17_z = eval_slates(eval_w(neon17_w, 0.0), truth_b, queries_b, "B")

    print("\n" + "=" * 100)
    print("ENSEMBLE ABLATIONS ON TRACK B (408 UNSEEN) — 5-FOLD OOF CROSS-VALIDATED")
    print("=" * 100)
    for label, r in [
        ("Cosmorin-8 (hyb 0.25 RRF)", r_cos8),
        ("JN4 (v10+v9+v7cp+v11)", r_jn4),
        ("Public 0.532 Neon17 (hyb)", r_neon17_h),
        ("Public 0.532 Neon17 (pure Z)", r_neon17_z),
    ]:
        print(f"{label:34s} | ALL={r['ALL']:.4f} (T1={r['T1']:.3f}, R5={r['R5']:.3f}) | B1={r['B1']:.4f} | B2={r['B2']:.4f} | POS={r['POS']:.4f} | NEG+D={r['HAS_NEG']:.4f}")

    # Curated All-Family Pool (zero redundant weak noise; orthogonal strong winners from all 5 paradigms)
    # 1. Contrastive FP: fpnet_full1, fe_D_dreams, dreamsfp_d3, jn_v7x_xinst, c0nn1e_np4, cos_em_fpformer, cos_fragdiff_emformer, cos_specconv
    # 2. Cross-Attn / 2D Graph: qingyu_sgx_w174, qingyu_sgx_w193c, cos_cross_attn, cos_atompeak_bridge, cos_molgraph_2d, jn_v7g_xinst, jn_v7cp
    # 3. Forward Cleavage / Kinetic DAG: harrystalin_s9_c75, harrystalin_s10_c75, superallen_v10l_c75, jn_v10_c75, jn_v9, rayk_v12a, rayk_v12b, rayk_v12c, rayk_rrkm, zjzdgrzh_v14
    # 4. Set-Listwise / Isomer Cross: qingyu_isorankx_1, qingyu_isorankx_2, qingyu_isorankx_3, cos_isoset_crossattn, jn_v11, physbreak_st
    # 5. Physics / Priors: physbreak_col0, physbreak_lgb, npx_prior
    all_strong = [k for k in sorted(Z_b) if k not in ("sanpier_v1", "qingyu_gsf_w195b") and not k.endswith("_mix") and not k.endswith("_bi")]
    t4_fast = [
        "cos_em_fpformer", "cos_specconv", "cos_cross_attn", "cos_isoset_crossattn",
        "cos_molgraph_2d", "cos_atompeak_bridge", "cos_fragdiff_emformer", "cos_fragdiff_bridge",
        "fpnet_full1", "fe_D_dreams", "dreamsfp_d3", "c0nn1e_np4",
        "jn_v7g_xinst", "jn_v7x_xinst", "jn_v7cp", "jn_v10_c75", "jn_v9", "jn_v11",
        "harrystalin_s9_c75", "superallen_v10l_c75",
        "qingyu_sgx_w174", "qingyu_isorankx_1",
        "rayk_v12a", "rayk_rrkm", "zjzdgrzh_v14", "physbreak_st", "physbreak_col0",
    ]
    t4_fast = [k for k in t4_fast if k in Z_b]

    for label, subset, alpha, reg in [
        ("T4-Fast-27 OOF (pure Z)", t4_fast, 0.0, 12.0),
        ("T4-Fast-27 OOF (0.15 RRF)", t4_fast, 0.15, 12.0),
        ("All-Strong OOF (pure Z)", all_strong, 0.0, 15.0),
        ("All-Strong OOF (0.15 RRF)", all_strong, 0.15, 15.0),
    ]:
        F = build_feature_matrix(Z_b, subset, queries_b, alpha_rrf=alpha)
        oof_sc, mean_w = fit_pl_weights_oof(F, truth_b, np.arange(len(queries_b)), n_folds=5, l2_reg=reg, temp=1.5)
        r = eval_slates(oof_sc, truth_b, queries_b, "B")
        d, p0, lo, hi = paired_boot(r["mrrs"], r_neon17_h["mrrs"])
        print(f"{label:34s} | ALL={r['ALL']:.4f} (T1={r['T1']:.3f}, R5={r['R5']:.3f}) | B1={r['B1']:.4f} | B2={r['B2']:.4f} | POS={r['POS']:.4f} | NEG+D={r['HAS_NEG']:.4f} | d={d:+.4f} P>0={p0:.4f} [{lo:+.4f},{hi:+.4f}]")
        top_w = sorted(zip(mean_w, subset), reverse=True)[:12]
        print("   Top weights:", ", ".join(f"{nm}:{w:.3f}" for w, nm in top_w))

    # Track A Zero-Leakage Check
    ta_p = BENCH_DIR / "scores_track_a.pkl"
    if ta_p.is_file():
        ta = pickle.load(open(ta_p, "rb"))
        qa, ta_t, sc_a = ta["queries"], ta["truth_indices"], ta["scores"]
        mids_a = [q["molecule_id"] for q in qa]
        Z_a = {nm: [zvec(sc_a[nm][mid]) for mid in mids_a] for nm in sc_a}
        print("\n" + "=" * 100)
        print(f"TRACK A ZERO-LEAKAGE STAGE-1 CV ({len(qa)} TimNP-CV-500, 206 ENP)")
        print("=" * 100)
        for nm in sorted(Z_a):
            r = eval_slates(Z_a[nm], ta_t, qa, "A")
            print(f"{nm:24s} | TIMNP={r['ALL']:.4f} (T1={r['T1']:.3f}, R5={r['R5']:.3f}) | ENP206={r['ENP206']:.4f} | POS={r['POS']:.4f} | NEG+D={r['HAS_NEG']:.4f}")
        jn4_cv = ["jn_v10_cv_c75", "jn_v9_cv", "jn_v7cp_cv", "jn_v11_cv"]
        Fa_base = build_feature_matrix(Z_a, jn4_cv, qa, 0.0)
        w_b = np.array([0.48, 0.22, 0.16, 0.14])
        r_a_base = eval_slates([f @ w_b for f in Fa_base], ta_t, qa, "A")
        print(f"{'JN4-CV Baseline':24s} | TIMNP={r_a_base['ALL']:.4f} (T1={r_a_base['T1']:.3f}, R5={r_a_base['R5']:.3f}) | ENP206={r_a_base['ENP206']:.4f}")

        all_a = [k for k in sorted(Z_a) if k not in ("jn_v10_cv_mix", "physbreak_col0", "npx_prior")]
        Fa_all = build_feature_matrix(Z_a, all_a, qa, 0.0)
        oof_a, w_a = fit_pl_weights_oof(Fa_all, ta_t, np.arange(len(qa)), n_folds=5, l2_reg=10.0, temp=1.5)
        r_a_new = eval_slates(oof_a, ta_t, qa, "A")
        d, p0, lo, hi = paired_boot(r_a_new["mrrs"], r_a_base["mrrs"])
        print(f"{'Stage1-CV All-Family OOF':24s} | TIMNP={r_a_new['ALL']:.4f} (T1={r_a_new['T1']:.3f}, R5={r_a_new['R5']:.3f}) | ENP206={r_a_new['ENP206']:.4f} | d={d:+.4f} P>0={p0:.4f} [{lo:+.4f},{hi:+.4f}]")
        print("   Track A weights:", ", ".join(f"{nm}:{w:.3f}" for w, nm in sorted(zip(w_a, all_a), reverse=True)))


if __name__ == "__main__":
    main()
