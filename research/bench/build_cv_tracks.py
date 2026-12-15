"""Build zero-leakage dual-track local validation benchmarks (Track A + Track B1 + Track B2)."""
from __future__ import annotations

import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTautomers(32)
_TAUT_ENUM.SetMaxTransforms(32)


def canon_taut_ik14(smiles: str, _cache: dict[str, str] = {}) -> str:
    if smiles in _cache:
        return _cache[smiles]
    m = Chem.MolFromSmiles(str(smiles))
    if m is None:
        _cache[smiles] = ""
        return ""
    try:
        m = _TAUT_ENUM.Canonicalize(m)
    except Exception:
        pass
    out = Chem.MolToInchiKey(m)[:14]
    _cache[smiles] = out
    return out


def mol_scaffold(smiles: str) -> str:
    m = Chem.MolFromSmiles(str(smiles))
    if m is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=m)
    except Exception:
        return ""


def _infer_pol(mode: str, adduct: str) -> tuple[str, int]:
    ms = str(mode or "").strip().lower()
    ad = str(adduct or "").strip()
    if ms.startswith("neg") or ms in ("-1", "-"):
        return "negative", -1
    if ms.startswith("pos") or ms in ("1", "+1", "+"):
        return "positive", 1
    if ad.endswith("-"):
        return "negative", -1
    return "positive", 1


def _build_formula_index() -> tuple[dict[str, list[tuple[str, str]]], np.ndarray, list[tuple[str, str]]]:
    """Index unique (taut/ik14, smiles) by formula & mass from NP bank + class3 pool."""
    np_df = pd.read_parquet(
        ROOT / "data/curated/natural_products_candidate_bank.parquet",
        columns=["inchikey14", "smiles", "formula", "monoisotopic_mass"],
    )
    c3_df = pd.read_parquet(
        ROOT / "data/curated/class3_candidate_pool.parquet",
        columns=["inchikey14", "smiles", "formula", "monoisotopic_mass"],
    )
    by_formula: dict[str, list[tuple[str, str]]] = defaultdict(list)
    seen_f: dict[str, set[str]] = defaultdict(set)
    all_rows: list[tuple[float, str, str]] = []
    seen_global: set[str] = set()

    for df in (np_df, c3_df):
        iks = df["inchikey14"].astype(str).tolist()
        smis = df["smiles"].astype(str).tolist()
        fms = df["formula"].astype(str).tolist()
        ms = df["monoisotopic_mass"].to_numpy()
        for ik, smi, fm, mass in zip(iks, smis, fms, ms):
            if not smi or not fm or ik in seen_global:
                continue
            seen_global.add(ik)
            by_formula[fm].append((ik, smi))
            if mass is not None and np.isfinite(mass):
                all_rows.append((float(mass), ik, smi))
    all_rows.sort(key=lambda x: x[0])
    masses = np.array([r[0] for r in all_rows], dtype=np.float64)
    pairs = [(r[1], r[2]) for r in all_rows]
    return by_formula, masses, pairs


def sample_decoys(
    truth_ik: str,
    truth_smi: str,
    truth_fm: str,
    truth_mass: float,
    by_formula: dict[str, list[tuple[str, str]]],
    masses: np.ndarray,
    mass_pairs: list[tuple[str, str]],
    rng: np.random.Generator,
    k_cands: int = 25,
) -> list[str]:
    picked_ik = {truth_ik}
    truth_tik = canon_taut_ik14(truth_smi)
    if truth_tik:
        picked_ik.add(truth_tik)
    cands = [truth_smi]

    pool_f = by_formula.get(truth_fm, [])
    if pool_f:
        idx = np.arange(len(pool_f))
        rng.shuffle(idx)
        for j in idx:
            ik, smi = pool_f[int(j)]
            if ik in picked_ik:
                continue
            picked_ik.add(ik)
            cands.append(smi)
            if len(cands) >= k_cands:
                return cands

    # Fallback within +-15 ppm neutral mass
    tol = max(0.01, truth_mass * 15e-6)
    lo = int(np.searchsorted(masses, truth_mass - tol, side="left"))
    hi = int(np.searchsorted(masses, truth_mass + tol, side="right"))
    if hi > lo:
        span = np.arange(lo, hi)
        rng.shuffle(span)
        for j in span:
            ik, smi = mass_pairs[int(j)]
            if ik in picked_ik:
                continue
            picked_ik.add(ik)
            cands.append(smi)
            if len(cands) >= k_cands:
                return cands
    return cands


def main() -> None:
    rng = np.random.default_rng(20261214)
    print("Loading train index (lightweight ik14 only)...", flush=True)
    tr_ik_df = pd.read_parquet(ROOT / "data/raw/train.parquet", columns=["inchikey14"])
    tr_ik = set(tr_ik_df["inchikey14"].dropna().astype(str).unique())
    del tr_ik_df

    print("Building candidate decoy index...", flush=True)
    by_formula, masses, mass_pairs = _build_formula_index()

    # 1. Track B1: eval492 non-train
    b492 = json.load(open(ROOT / "research/public_assets/eval492/eval492_bundle.json"))
    b1_queries = []
    for q in b492["queries"]:
        if q["truth_ik14"] in tr_ik:
            continue
        truth_smi = q["candidates"][0]
        truth_tik = canon_taut_ik14(truth_smi)
        scans = []
        for s in q["scans"]:
            ad = str(s.get("adduct") or "[M+H]+")
            pol_str, pol_int = _infer_pol(s.get("ionization_mode", ""), ad)
            ce = s.get("collision_energy_ev")
            ce_val = float(np.nanmean(ce)) if isinstance(ce, (list, np.ndarray)) and len(ce) else (float(ce) if ce is not None else np.nan)
            scans.append({
                "mzs": np.asarray(s["mzs"], dtype=np.float32),
                "intensities": np.asarray(s["intensities"], dtype=np.float32),
                "precursor_mz": float(s["precursor_mz"]),
                "adduct": ad,
                "ionization_mode": pol_str,
                "pol": pol_int,
                "collision_energy_ev": ce_val,
                "instrument_type": str(s.get("instrument_type") or "timsTOF"),
            })
        b1_queries.append({
            "molecule_id": q["uid"],
            "dataset": f"eval492:{q['dataset']}",
            "truth_ik14": q["truth_ik14"],
            "truth_taut_ik14": truth_tik,
            "truth_smiles": truth_smi,
            "candidates": list(q["candidates"]),
            "scans": scans,
        })

    # 2. Track B2: extlib_v3 strictly non-train Natural Products (excluding MSnLib so FIORA is also clean or flagged)
    print("Building Track B2 from extlib_v3 non-train NPs...", flush=True)
    np_ik = set(
        pd.read_parquet(ROOT / "data/curated/natural_products_candidate_bank.parquet", columns=["inchikey14"])[
            "inchikey14"
        ].astype(str)
    )
    df3 = pd.read_parquet(ROOT / "research/public_assets/extlib3_full/extlib_v3.parquet")
    df3 = df3[
        (~df3["inchikey14"].astype(str).isin(tr_ik))
        & (df3["inchikey14"].astype(str).isin(np_ik))
        & (df3["bron"].astype(str) != "MSnLib")
        & (df3["num_peaks"] >= 5)
        & (df3["adduct"].isin(["[M+H]+", "[M-H]-", "[M+NH4]+", "[M+Na]+", "[M-H2O+H]+", "[M+K]+", "[M+Cl]-"]))
    ].copy()

    pos_iks = set(df3[df3["ion_mode"] == "POS"]["inchikey14"].astype(str))
    neg_iks = set(df3[df3["ion_mode"] == "NEG"]["inchikey14"].astype(str))
    dual_iks = sorted(pos_iks & neg_iks)
    neg_only_iks = sorted(neg_iks - pos_iks)
    qtof_pos_iks = sorted(
        set(df3[(df3["ion_mode"] == "POS") & (df3["instrument"].astype(str).str.contains("TOF", case=False))]["inchikey14"].astype(str))
        - neg_iks
    )
    other_pos_iks = sorted((pos_iks - neg_iks) - set(qtof_pos_iks))

    rng.shuffle(dual_iks)
    rng.shuffle(neg_only_iks)
    rng.shuffle(qtof_pos_iks)
    rng.shuffle(other_pos_iks)

    chosen_iks = (
        dual_iks[:80]
        + neg_only_iks[:35]
        + qtof_pos_iks[:45]
        + other_pos_iks[:190]
    )
    df3_sub = df3[df3["inchikey14"].astype(str).isin(set(chosen_iks))]
    b2_queries = []
    for ik, g in df3_sub.groupby("inchikey14", sort=False):
        row0 = g.iloc[0]
        smi0 = str(row0["smiles"])
        m = Chem.MolFromSmiles(smi0)
        if m is None:
            continue
        fm = rdMolDescriptors.CalcMolFormula(m)
        mass = float(rdMolDescriptors.CalcExactMolWt(m))
        cands = sample_decoys(str(ik), smi0, fm, mass, by_formula, masses, mass_pairs, rng, k_cands=25)
        if len(cands) < 10:
            continue
        scans = []
        # Cap at 6 diverse spectra per molecule (favor high peaks & both polarities)
        g_pos = g[g["ion_mode"] == "POS"].sort_values("num_peaks", ascending=False).head(4)
        g_neg = g[g["ion_mode"] == "NEG"].sort_values("num_peaks", ascending=False).head(4)
        for r in pd.concat([g_pos, g_neg]).itertuples(index=False):
            ad = str(r.adduct)
            pol_str, pol_int = _infer_pol(r.ion_mode, ad)
            scans.append({
                "mzs": np.asarray(r.mzs, dtype=np.float32),
                "intensities": np.asarray(r.ints, dtype=np.float32),
                "precursor_mz": float(r.precursor_mz),
                "adduct": ad,
                "ionization_mode": pol_str,
                "pol": pol_int,
                "collision_energy_ev": np.nan,
                "instrument_type": str(r.instrument),
            })
        b2_queries.append({
            "molecule_id": f"ext3_{ik}",
            "dataset": f"extlib_v3:{row0['bron']}",
            "truth_ik14": str(ik),
            "truth_taut_ik14": canon_taut_ik14(smi0),
            "truth_smiles": smi0,
            "candidates": cands,
            "scans": scans,
        })

    # 3. Track A: TimNP-CV-500 (real Bruker timsTOF NPs)
    print("Building Track A (TimNP-CV-500 real timsTOF)...", flush=True)
    cv5 = pd.read_csv(ROOT / "research/public_assets/jnliang_train/timnp_cv500_inchikey14.csv")
    enp_map = dict(zip(cv5["inchikey14"].astype(str), cv5["is_enveda_np_examples"].astype(int)))
    cv5_iks = set(cv5["inchikey14"].astype(str))
    import pyarrow.parquet as pq
    tbl = pq.read_table(
        ROOT / "data/raw/train.parquet",
        columns=[
            "inchikey14", "normalized_smiles", "instrument_type", "ionization_mode",
            "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev",
        ],
        filters=[("inchikey14", "in", list(cv5_iks)), ("instrument_type", "==", "timsTOF")],
    )
    tr_cv = tbl.to_pandas()
    a_queries = []
    for ik, g in tr_cv.groupby("inchikey14", sort=False):
        smi0 = str(g["normalized_smiles"].iloc[0])
        m = Chem.MolFromSmiles(smi0)
        if m is None:
            continue
        fm = rdMolDescriptors.CalcMolFormula(m)
        mass = float(rdMolDescriptors.CalcExactMolWt(m))
        cands = sample_decoys(str(ik), smi0, fm, mass, by_formula, masses, mass_pairs, rng, k_cands=25)
        if len(cands) < 10:
            continue
        scans = []
        for r in g.head(8).itertuples(index=False):
            ad = str(r.adduct)
            pol_str, pol_int = _infer_pol(r.ionization_mode, ad)
            ce = r.collision_energy_ev
            ce_val = float(np.nanmean(ce)) if isinstance(ce, (list, np.ndarray)) and len(ce) else (float(ce) if ce is not None else np.nan)
            scans.append({
                "mzs": np.asarray(r.ms2_mzs, dtype=np.float32),
                "intensities": np.asarray(r.ms2_normalized_intensities, dtype=np.float32),
                "precursor_mz": float(r.precursor_mz),
                "adduct": ad,
                "ionization_mode": pol_str,
                "pol": pol_int,
                "collision_energy_ev": ce_val,
                "instrument_type": "timsTOF",
            })
        a_queries.append({
            "molecule_id": f"timnp_{ik}",
            "dataset": "enp206" if enp_map.get(str(ik), 0) == 1 else "timnp_other",
            "truth_ik14": str(ik),
            "truth_taut_ik14": canon_taut_ik14(smi0),
            "truth_smiles": smi0,
            "candidates": cands,
            "scans": scans,
        })

    out = {"track_b1_eval492": b1_queries, "track_b2_ext3": b2_queries, "track_a_timnp": a_queries}
    with open(OUT_DIR / "dual_track_cv.pkl", "wb") as f:
        pickle.dump(out, f)

    for name, qs in out.items():
        pols = defaultdict(int)
        for q in qs:
            ps = tuple(sorted({s["ionization_mode"] for s in q["scans"]}))
            pols[ps] += 1
        print(f"{name}: {len(qs)} molecules, mean cands={np.mean([len(q['candidates']) for q in qs]):.1f}, pols={dict(pols)}")


if __name__ == "__main__":
    main()
