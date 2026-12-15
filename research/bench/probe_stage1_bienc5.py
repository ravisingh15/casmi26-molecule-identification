"""Fast BiEnc-5 Stage-1 Full-Pool (+NPBank) Retrieval Benchmark using cached extra_fps."""
from __future__ import annotations

import pathlib
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

pathlib.WindowsPath = pathlib.PosixPath

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "research/bench"))
sys.path.insert(0, str(ROOT / "external/v4b_pkg"))
sys.path.insert(0, str(ROOT / "research/public_assets/cosmorin_neon"))
sys.path.insert(0, str(ROOT / "research/public_assets/dreamsfp_full"))

from casmi import chem as chem_mod, dreams_model as dreams_mod, fpnet6 as fpnet6_mod  # type: ignore
import neon_5neural_fusion as n5  # type: ignore
import probe_stage1_recall as p1r  # type: ignore


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    pm = pd.read_parquet(ROOT / "external/v2_pool/pool_meta.parquet", columns=["key", "smiles", "mass", "np_likeness"])
    npb = pd.read_parquet(ROOT / "data/curated/natural_products_candidate_bank.parquet",
                          columns=["inchikey14", "smiles", "monoisotopic_mass", "is_literature_confirmed"])
    pm_keys, pm_smis = pm["key"].astype(str).to_numpy(), pm["smiles"].astype(str).to_numpy()
    pm_ord, pm_smass = p1r.build_mass_index(pm["mass"].to_numpy(dtype=np.float64))
    pm_key_set = set(pm_keys)
    npb_key_set = set(npb["inchikey14"].astype(str).tolist())
    npb_lit_set = set(npb.loc[npb["is_literature_confirmed"].to_numpy(dtype=bool), "inchikey14"].astype(str).tolist())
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
    with open(BENCH_DIR / "dual_track_cv.pkl", "rb") as f:
        cv = pickle.load(f)

    n_adduct = len(chem_mod.ADDUCT_LIST)
    nbits = len(fp_bits)

    for tname in ["track_b1_eval492", "track_a_timnp"]:
        qs = cv[tname]
        mids = [q["molecule_id"] for q in qs]
        cands_by_mid, truth_pos, valid_mask, np_flags = {}, {}, {}, {}
        for q in qs:
            mid = q["molecule_id"]
            qm = p1r.query_neutral_mass(q["scans"])
            seen_k, smis, is_np, is_lit = set(), [], [], []
            tik, ttik = str(q["truth_ik14"]), str(q["truth_taut_ik14"])
            tpos = -1
            for idx in p1r.range_ppm(pm_smass, pm_ord, qm, 10.0):
                k = pm_keys[idx]
                if k in seen_k:
                    continue
                seen_k.add(k)
                if k == tik or k == ttik:
                    tpos = len(smis)
                smis.append(pm_smis[idx])
                is_np.append(1.0 if k in npb_key_set else 0.0)
                is_lit.append(1.0 if k in npb_lit_set else 0.0)
            for idx in p1r.range_ppm(ex_smass, ex_ord, qm, 10.0):
                k = ex_keys[idx]
                if k in seen_k:
                    continue
                seen_k.add(k)
                if k == tik or k == ttik:
                    tpos = len(smis)
                smis.append(ex_smis[idx])
                is_np.append(1.0)
                is_lit.append(1.0 if k in npb_lit_set else 0.0)
            cands_by_mid[mid] = smis
            truth_pos[mid] = tpos
            valid_mask[mid] = tpos >= 0
            np_flags[mid] = (np.array(is_np), np.array(is_lit))

        rows_df = []
        for q in qs:
            mid = q["molecule_id"]
            for s in q["scans"]:
                rows_df.append({
                    "molecule_id": mid, "precursor_mz": s["precursor_mz"], "adduct": s["adduct"],
                    "ionization_mode": s["ionization_mode"], "collision_energy_ev": s.get("collision_energy_ev", np.nan),
                    "ms2_mzs": s["mzs"], "ms2_normalized_intensities": s["intensities"],
                })
        spec_df = pd.DataFrame(rows_df)
        s_items, s_spans, m_items, m_spans = n5.build_items_for_molecules(mids, spec_df, chem_mod, fpnet6_mod)

        fp_by_mol = {}
        for mid in mids:
            smis = cands_by_mid[mid]
            K = len(smis)
            mat = np.zeros((K, nbits), dtype=np.float32)
            val = np.zeros(K, dtype=bool)
            pi = [j for j, s in enumerate(smis) if s in pool_row_by_smi]
            if pi:
                pr = [pool_row_by_smi[smis[j]] for j in pi]
                mat[pi] = np.unpackbits(np.asarray(pool_fp[pr]), axis=1)[:, :nbits].astype(np.float32)
                val[pi] = True
            for j, s in enumerate(smis):
                if not val[j] and extra_fps.get(s) is not None:
                    mat[j] = extra_fps[s]
                    val[j] = True
            fp_by_mol[mid] = (mat, val)

        print(f"\n=== BiEnc-5 Full-Pool +-10ppm on {tname} (N={len(qs)}) ===", flush=True)
        sc = {}
        for name, ckpt in [
            ("fpnet_full1", ROOT / "external/v4g_full1/fpnet_full1.pt"),
            ("fe_D_dreams", ROOT / "external/v4b_models/fe_D.pt"),
            ("dreamsfp_d3", ROOT / "research/public_assets/dreamsfp_full/dreamsfp_d3_full_s1.pt"),
        ]:
            t1 = time.time()
            sc[name] = n5._score_public_fpnet(ckpt, mids, s_items, s_spans, m_items, m_spans, fp_by_mol, fpnet6_mod, dreams_mod, device=device, bs=64)
            print(f"  {name}: {time.time()-t1:.2f}s", flush=True)
        t1 = time.time()
        sc["cos_em_fpformer"] = n5._score_em_fpformer(ROOT / "research/public_assets/cosmorin_neon/em_fpformer_v1.pt", n_adduct, mids, s_items, s_spans, m_items, m_spans, fp_by_mol, device=device)
        print(f"  cos_em_fpformer: {time.time()-t1:.2f}s", flush=True)
        t1 = time.time()
        sc["cos_specconv"] = n5._score_specconv(ROOT / "research/public_assets/cosmorin_neon/specconv_fp_v1.pt", n_adduct, mids, s_items, s_spans, m_items, m_spans, fp_by_mol, device=device)
        print(f"  cos_specconv: {time.time()-t1:.2f}s", flush=True)

        for nm in sc:
            p1r.eval_retrieval(nm, sc[nm], truth_pos, valid_mask, len(qs))
        bi5 = {
            mid: 0.25 * sc["cos_em_fpformer"][mid] + 0.20 * sc["cos_specconv"][mid]
                 + 0.20 * sc["fpnet_full1"][mid] + 0.20 * sc["fe_D_dreams"][mid] + 0.15 * sc["dreamsfp_d3"][mid]
            for mid in mids
        }
        p1r.eval_retrieval("BiEnc-5", bi5, truth_pos, valid_mask, len(qs))
        bi5_np = {
            mid: bi5[mid] + 0.25 * np_flags[mid][0] + 0.20 * np_flags[mid][1]
            for mid in mids
        }
        p1r.eval_retrieval("BiEnc-5 + NP/Lit Prior", bi5_np, truth_pos, valid_mask, len(qs))


if __name__ == "__main__":
    main()
