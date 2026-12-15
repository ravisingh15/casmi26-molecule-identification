"""Probe Stage-1 Full-Pool (+NP-Bank) Retrieval Recall & Timing on Track B1 (81), Track A (496), and test.parquet (400)."""
from __future__ import annotations

import multiprocessing as mp
import pathlib
import pickle
import sys
import time
from pathlib import Path

pathlib.WindowsPath = pathlib.PosixPath

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "external/v4b_pkg"))
sys.path.insert(0, str(ROOT / "research/public_assets/cosmorin_neon"))
sys.path.insert(0, str(ROOT / "research/public_assets/dreamsfp_full"))

from casmi import chem as chem_mod, dreams_model as dreams_mod, fpnet6 as fpnet6_mod  # type: ignore
import neon_5neural_fusion as n5  # type: ignore


def query_neutral_mass(scans: list[dict]) -> float:
    precs = np.array([float(s["precursor_mz"]) for s in scans], dtype=np.float64)
    adds = [str(s["adduct"]) for s in scans]
    nm = chem_mod.neutral_mass(precs, adds)
    nm = nm[np.isfinite(nm)]
    if len(nm) == 0:
        return float("nan")
    return float(np.median(nm))


def build_mass_index(masses: np.ndarray):
    order = np.argsort(masses, kind="mergesort")
    return order, masses[order]


def range_ppm(sorted_masses: np.ndarray, order: np.ndarray, target: float, ppm: float) -> np.ndarray:
    if not np.isfinite(target) or target <= 0.0:
        return np.empty(0, dtype=np.int64)
    tol = max(0.005, target * ppm * 1e-6)
    lo = int(np.searchsorted(sorted_masses, target - tol, side="left"))
    hi = int(np.searchsorted(sorted_masses, target + tol, side="right"))
    return order[lo:hi]


def eval_retrieval(label: str, scores_by_mid: dict[str, np.ndarray],truth_pos: dict[str, int], valid_mask: dict[str, bool], n_total: int) -> None:
    r1 = r5 = r25 = r35 = r50 = r100 = 0
    mrr25 = 0.0
    covered = 0
    for mid, v in valid_mask.items():
        if not v:
            continue
        covered += 1
        tpos = truth_pos[mid]
        sc = scores_by_mid[mid]
        ord_i = np.argsort(-sc, kind="stable")
        rk = int(np.flatnonzero(ord_i == tpos)[0]) + 1
        if rk <= 1:
            r1 += 1
        if rk <= 5:
            r5 += 1
        if rk <= 25:
            r25 += 1
            mrr25 += 1.0 / rk
        if rk <= 35:
            r35 += 1
        if rk <= 50:
            r50 += 1
        if rk <= 100:
            r100 += 1
    print(
        f"{label:28s} | cov={covered:3d}/{n_total} | "
        f"R@1={r1/n_total:.3f} R@5={r5/n_total:.3f} R@25={r25/n_total:.3f} "
        f"R@35={r35/n_total:.3f} R@50={r50/n_total:.3f} R@100={r100/n_total:.3f} | "
        f"MRR@25={mrr25/n_total:.4f}",
        flush=True,
    )


def score_biencoders_on_queries(
    label: str,
    queries: list[dict],
    cands_by_mid: dict[str, list[str]],
    pool_row_by_smi: dict[str, int],
    pool_fp: np.ndarray,
    fp_bits: np.ndarray,
    extra_fps: dict[str, np.ndarray | None],
    device: str,
) -> dict[str, dict[str, np.ndarray]]:
    t0 = time.time()
    mids = [q["molecule_id"] for q in queries]
    rows_df = []
    for q in queries:
        mid = q["molecule_id"]
        for s in q["scans"]:
            rows_df.append({
                "molecule_id": mid,
                "precursor_mz": s["precursor_mz"],
                "adduct": s["adduct"],
                "ionization_mode": s["ionization_mode"],
                "collision_energy_ev": s.get("collision_energy_ev", np.nan),
                "ms2_mzs": s["mzs"],
                "ms2_normalized_intensities": s["intensities"],
            })
    spec_df = pd.DataFrame(rows_df)
    s_items, s_spans, m_items, m_spans = n5.build_items_for_molecules(mids, spec_df, chem_mod, fpnet6_mod)

    nbits = len(fp_bits)
    fp_by_mol: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mid in mids:
        smis = cands_by_mid[mid]
        K = len(smis)
        mat = np.zeros((K, nbits), dtype=np.float32)
        val = np.zeros(K, dtype=bool)
        pool_i = [j for j, s in enumerate(smis) if s in pool_row_by_smi]
        if pool_i:
            p_rows = [pool_row_by_smi[smis[j]] for j in pool_i]
            unp = np.unpackbits(np.asarray(pool_fp[p_rows]), axis=1)[:, :nbits].astype(np.float32)
            mat[pool_i] = unp
            val[pool_i] = True
        for j, s in enumerate(smis):
            if not val[j] and s in extra_fps and extra_fps[s] is not None:
                mat[j] = extra_fps[s]
                val[j] = True
        fp_by_mol[mid] = (mat, val)
    print(f"[{label}] Prepared FPs for {len(mids)} mols in {time.time()-t0:.2f}s", flush=True)

    scores: dict[str, dict[str, np.ndarray]] = {}
    for name, ckpt in [
        ("fpnet_full1", ROOT / "external/v4g_full1/fpnet_full1.pt"),
        ("fe_D_dreams", ROOT / "external/v4b_models/fe_D.pt"),
        ("dreamsfp_d3", ROOT / "research/public_assets/dreamsfp_full/dreamsfp_d3_full_s1.pt"),
    ]:
        t1 = time.time()
        scores[name] = n5._score_public_fpnet(
            ckpt, mids, s_items, s_spans, m_items, m_spans,
            fp_by_mol, fpnet6_mod, dreams_mod, device=device, bs=64,
        )
        print(f"  [{label}] {name}: {time.time()-t1:.2f}s", flush=True)
    return scores


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"probe_stage1_recall running on device={device}", flush=True)

    t0 = time.time()
    pm = pd.read_parquet(
        ROOT / "external/v2_pool/pool_meta.parquet",
        columns=["key", "smiles", "mass", "src", "np_likeness"],
    )
    npb = pd.read_parquet(
        ROOT / "data/curated/natural_products_candidate_bank.parquet",
        columns=["inchikey14", "smiles", "monoisotopic_mass", "is_literature_confirmed", "source_count", "pubmed_articles"],
    )
    pm_keys = pm["key"].astype(str).to_numpy()
    pm_smis = pm["smiles"].astype(str).to_numpy()
    pm_mass = pm["mass"].to_numpy(dtype=np.float64)
    pm_npl = pm["np_likeness"].to_numpy(dtype=np.float64)
    pm_ord, pm_smass = build_mass_index(pm_mass)

    pm_key_set = set(pm_keys)
    npb_key_set = set(npb["inchikey14"].astype(str).tolist())
    npb_lit_set = set(npb.loc[npb["is_literature_confirmed"].to_numpy(dtype=bool), "inchikey14"].astype(str).tolist())
    extra_mask = ~npb["inchikey14"].astype(str).isin(pm_key_set).to_numpy()
    np_ex = npb.loc[extra_mask].reset_index(drop=True)
    ex_keys = np_ex["inchikey14"].astype(str).to_numpy()
    ex_smis = np_ex["smiles"].astype(str).to_numpy()
    ex_mass = np_ex["monoisotopic_mass"].to_numpy(dtype=np.float64)
    ex_ord, ex_smass = build_mass_index(ex_mass)
    print(f"Loaded v2_pool={len(pm):,}, np_bank={len(npb):,} (extra keys not in pool={len(np_ex):,}) in {time.time()-t0:.2f}s", flush=True)

    with open(BENCH_DIR / "dual_track_cv.pkl", "rb") as f:
        cv = pickle.load(f)

    fp_bits = np.load(ROOT / "external/v2_pool/fp_bits.npy")
    pool_fp = np.load(ROOT / "external/v2_pool/pool_fp.npy", mmap_mode="r")
    pool_row_by_smi = {}
    for idx, s in enumerate(pm_smis):
        if s not in pool_row_by_smi:
            pool_row_by_smi[s] = idx

    # 1. Neutral-mass ppm error & coverage across +-5, +-10, +-15 ppm
    for tname in ["track_b1_eval492", "track_a_timnp"]:
        qs = cv[tname]
        errs_ppm = []
        cov = {w: [0, 0] for w in (5.0, 10.0, 15.0, 20.0)}  # [pool_only, pool+np_extra]
        counts10 = []
        for q in qs:
            qm = query_neutral_mass(q["scans"])
            mol = Chem.MolFromSmiles(q["truth_smiles"])
            tm = float(Descriptors.ExactMolWt(mol))
            ppm = abs(qm - tm) / max(tm, 1.0) * 1e6
            errs_ppm.append(ppm)
            tik = str(q["truth_ik14"])
            ttik = str(q["truth_taut_ik14"])
            for w in (5.0, 10.0, 15.0, 20.0):
                ih_p = range_ppm(pm_smass, pm_ord, qm, w)
                p_keys = set(pm_keys[ih_p])
                ih_e = range_ppm(ex_smass, ex_ord, qm, w)
                e_keys = set(ex_keys[ih_e])
                if tik in p_keys or ttik in p_keys:
                    cov[w][0] += 1
                    cov[w][1] += 1
                elif tik in e_keys or ttik in e_keys:
                    cov[w][1] += 1
                if w == 10.0:
                    counts10.append((len(ih_p), len(ih_e)))
        errs_arr = np.array(errs_ppm)
        print(
            f"\n[{tname} N={len(qs)}] neutral-mass ppm err: med={np.median(errs_arr):.2f} p95={np.percentile(errs_arr,95):.2f} max={errs_arr.max():.2f} | "
            f"+-10ppm med cands={np.median([a+b for a,b in counts10]):.0f} (pool={np.median([a for a,_ in counts10]):.0f}, extra={np.median([b for _,b in counts10]):.0f})"
        )
        for w in (5.0, 10.0, 15.0, 20.0):
            po, pe = cov[w]
            print(f"  +-{w:2.0f} ppm: v2_pool={po}/{len(qs)} ({po/len(qs):.3f}) | v2_pool+np_bank={pe}/{len(qs)} ({pe/len(qs):.3f})")

    # 2. Build +-10 ppm candidates for Track B1 (81) and Track A (496) + compute FPs ONLY for np_extra hits
    extra_needed_smis = set()
    prep = {}
    for tname in ["track_b1_eval492", "track_a_timnp"]:
        qs = cv[tname]
        cands_by_mid = {}
        truth_pos = {}
        valid_mask = {}
        np_flags_by_mid = {}
        npl_by_mid = {}
        for q in qs:
            mid = q["molecule_id"]
            qm = query_neutral_mass(q["scans"])
            ih_p = range_ppm(pm_smass, pm_ord, qm, 10.0)
            ih_e = range_ppm(ex_smass, ex_ord, qm, 10.0)
            seen_k = set()
            smis, is_np, is_lit, npls = [], [], [], []
            tik, ttik = str(q["truth_ik14"]), str(q["truth_taut_ik14"])
            tpos = -1
            for idx in ih_p:
                k = pm_keys[idx]
                if k in seen_k:
                    continue
                seen_k.add(k)
                sm = pm_smis[idx]
                if k == tik or k == ttik:
                    tpos = len(smis)
                smis.append(sm)
                is_np.append(1.0 if k in npb_key_set else 0.0)
                is_lit.append(1.0 if k in npb_lit_set else 0.0)
                npls.append(float(pm_npl[idx]) if np.isfinite(pm_npl[idx]) else 0.0)
            for idx in ih_e:
                k = ex_keys[idx]
                if k in seen_k:
                    continue
                seen_k.add(k)
                sm = ex_smis[idx]
                extra_needed_smis.add(sm)
                if k == tik or k == ttik:
                    tpos = len(smis)
                smis.append(sm)
                is_np.append(1.0)
                is_lit.append(1.0 if k in npb_lit_set else 0.0)
                npls.append(0.5)
            cands_by_mid[mid] = smis
            truth_pos[mid] = tpos
            valid_mask[mid] = tpos >= 0
            np_flags_by_mid[mid] = (np.array(is_np), np.array(is_lit))
            npl_by_mid[mid] = np.array(npls)
        prep[tname] = (qs, cands_by_mid, truth_pos, valid_mask, np_flags_by_mid, npl_by_mid)

    cache_fp_p = BENCH_DIR / "probe_np_extra_fps.pkl"
    if cache_fp_p.is_file():
        with open(cache_fp_p, "rb") as f:
            extra_fps = pickle.load(f)
        missing_ex = [s for s in sorted(extra_needed_smis) if s not in extra_fps]
    else:
        extra_fps = {}
        missing_ex = sorted(extra_needed_smis)
    if missing_ex:
        t_fp = time.time()
        for s in missing_ex:
            raw = chem_mod.raw_fingerprint(s)
            extra_fps[s] = raw[fp_bits].astype(np.float32) if raw is not None else None
        with open(cache_fp_p, "wb") as f:
            pickle.dump(extra_fps, f)
        print(f"\nComputed RDKit 10226-bit FPs for {len(missing_ex)} np_extra hits in {time.time()-t_fp:.2f}s (total cached={len(extra_fps)})", flush=True)
    else:
        print(f"\nLoaded cached np_extra FPs ({len(extra_fps)})", flush=True)

    # 3. Score Track B1 (81) and Track A (496) with 3 fast bi-encoders
    for tname in ["track_b1_eval492", "track_a_timnp"]:
        qs, cands_by_mid, truth_pos, valid_mask, np_flags, npl_map = prep[tname]
        print(f"\n=== Stage-1 +-10ppm Full Pool+NPBank Retrieval on {tname} (N={len(qs)}) ===", flush=True)
        sc = score_biencoders_on_queries(tname, qs, cands_by_mid, pool_row_by_smi, pool_fp, fp_bits, extra_fps, device)
        for nm in ["fpnet_full1", "fe_D_dreams", "dreamsfp_d3"]:
            eval_retrieval(nm, sc[nm], truth_pos, valid_mask, len(qs))
        ens = {
            q["molecule_id"]: (
                0.35 * sc["fpnet_full1"][q["molecule_id"]]
                + 0.35 * sc["fe_D_dreams"][q["molecule_id"]]
                + 0.30 * sc["dreamsfp_d3"][q["molecule_id"]]
            )
            for q in qs
        }
        eval_retrieval("BiEnc-3 (0.35+0.35+0.30)", ens, truth_pos, valid_mask, len(qs))
        ens_np = {
            q["molecule_id"]: ens[q["molecule_id"]] + 0.30 * np_flags[q["molecule_id"]][0] + 0.25 * np_flags[q["molecule_id"]][1]
            for q in qs
        }
        eval_retrieval("BiEnc-3 + NP/Lit Prior", ens_np, truth_pos, valid_mask, len(qs))

        # Compare sanpier_v1 + v80 on Track B1 full pool!
        if tname == "track_b1_eval492":
            for mname, bdir, idir in [
                ("sanpier_v1", ROOT / "research/public_assets/sanpier_v1/casmi_spectrum_model_v1", ROOT / "research/public_assets/sanpier_v1/casmi_spectrum_model_v1"),
                ("v80", ROOT / "research/public_assets/v80_out/casmi_spectrum_model_ours_v80", ROOT / "research/public_assets/sanpier_v1/casmi_spectrum_model_v1"),
            ]:
                for mk in ("features", "model", "inference"):
                    sys.modules.pop(mk, None)
                sys.path.insert(0, str(idir))
                sys.path.insert(0, str(bdir))
                import inference as inf_mod  # type: ignore
                scorer = inf_mod.Scorer(str(bdir), checkpoint="final_model.pt", device=device)
                t_s = time.time()
                out_s = {}
                for q in qs:
                    specs = [
                        dict(
                            mzs=s["mzs"], intensities=s["intensities"], precursor_mz=s["precursor_mz"],
                            adduct=s["adduct"], ionization_mode=s["ionization_mode"],
                            collision_energy=s.get("collision_energy_ev"),
                        )
                        for s in q["scans"]
                    ]
                    out_s[q["molecule_id"]] = n5._zscore(scorer.score_candidates(specs, cands_by_mid[q["molecule_id"]]))
                print(f"  [track_b1] {mname} scored full pool in {time.time()-t_s:.2f}s", flush=True)
                eval_retrieval(f"{mname} (full pool)", out_s, truth_pos, valid_mask, len(qs))
                if mname == "sanpier_v1":
                    v1_sc = out_s
                else:
                    v80_sc = out_s
                sys.path.remove(str(idir))
                sys.path.remove(str(bdir))
                for mk in ("features", "model", "inference"):
                    sys.modules.pop(mk, None)
                del scorer
            v74_s1 = {q["molecule_id"]: 0.5 * v1_sc[q["molecule_id"]] + 0.5 * v80_sc[q["molecule_id"]] for q in qs}
            eval_retrieval("v74 Stage1 (0.5*v1+0.5*v80)", v74_s1, truth_pos, valid_mask, len(qs))

    # 4. Inspect visible test.parquet (400 mols) +-10ppm candidate set sizes & runtime!
    test_df = pd.read_parquet(ROOT / "data/raw/test.parquet")
    test_qs = []
    extra_test = set()
    test_cands = {}
    t_sz = []
    for mid, grp in test_df.groupby("molecule_id", sort=False):
        scans = []
        for r in grp.itertuples(index=False):
            scans.append({
                "mzs": r.ms2_mzs, "intensities": r.ms2_normalized_intensities,
                "precursor_mz": float(r.precursor_mz), "adduct": str(r.adduct),
                "ionization_mode": str(r.ionization_mode), "collision_energy_ev": r.collision_energy_ev,
            })
        test_qs.append({"molecule_id": str(mid), "scans": scans})
        qm = query_neutral_mass(scans)
        ih_p = range_ppm(pm_smass, pm_ord, qm, 10.0)
        ih_e = range_ppm(ex_smass, ex_ord, qm, 10.0)
        seen_k = set()
        smis = []
        for idx in ih_p:
            k = pm_keys[idx]
            if k not in seen_k:
                seen_k.add(k)
                smis.append(pm_smis[idx])
        for idx in ih_e:
            k = ex_keys[idx]
            if k not in seen_k:
                seen_k.add(k)
                s = ex_smis[idx]
                smis.append(s)
                if s not in extra_fps:
                    extra_test.add(s)
        test_cands[str(mid)] = smis
        t_sz.append(len(smis))
    print(f"\n[test.parquet N={len(test_qs)}] +-10ppm unique ik14 cands: med={np.median(t_sz):.0f} p90={np.percentile(t_sz,90):.0f} max={max(t_sz)} total_np_extra={len(extra_test)}", flush=True)


if __name__ == "__main__":
    main()
