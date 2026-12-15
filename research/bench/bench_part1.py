"""Benchmark Part 1: Spectrum-to-FP, Contrastive, and Cosmorin-8 models on Track B (408 strictly non-train mols)."""
from __future__ import annotations

import importlib.util
import multiprocessing as mp
import pathlib
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
pathlib.WindowsPath = pathlib.PosixPath


def _worker_struct_fps(smiles_chunk: list[str]) -> list[tuple[str, np.ndarray | None]]:
    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(64)
    te.SetMaxTransforms(64)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smiles_chunk:
        try:
            mol = Chem.MolFromSmiles(str(s))
            if mol is None:
                out.append((s, None))
                continue
            Chem.RemoveStereochemistry(mol)
            mol = te.Canonicalize(mol)
            key = Chem.MolToInchiKey(mol)[:14]
            if not key:
                out.append((s, None))
                continue
            out.append((s, gen.GetFingerprintAsNumPy(mol)))
        except Exception:
            out.append((s, None))
    return out


def build_shared_morgan_cache(uniq_smis: list[str], n_workers: int = 8) -> dict[str, np.ndarray | None]:
    cp = BENCH_DIR / "shared_morgan_2048.pkl"
    if cp.is_file():
        with open(cp, "rb") as f:
            c = pickle.load(f)
        if len(c) >= len(uniq_smis):
            return c
    t0 = time.time()
    chunks = [uniq_smis[i : i + 64] for i in range(0, len(uniq_smis), 64)]
    cache: dict[str, np.ndarray | None] = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_workers) as pool:
        for res in pool.imap_unordered(_worker_struct_fps, chunks):
            for k, v in res:
                cache[k] = v
    with open(cp, "wb") as f:
        pickle.dump(cache, f)
    print(f"Precomputed 2048-bit tautomer-canonical Morgan FPs for {len(cache)} SMILES in {time.time()-t0:.1f}s", flush=True)
    return cache

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent


def mrr_at_25(scores: np.ndarray, truth_idx: int) -> tuple[float, int]:
    """Compute exact MRR@25 and 1-based rank (0 if outside top 25)."""
    order = np.argsort(-scores, kind="stable")[:25]
    pos = np.flatnonzero(order == truth_idx)
    if len(pos) == 0:
        return 0.0, 0
    rk = int(pos[0]) + 1
    return 1.0 / rk, rk


def eval_table(name: str, queries: list[dict], truth_indices: list[int], score_map: dict[str, np.ndarray]) -> dict:
    groups = {"ALL": [], "B1_eval492": [], "B2_ext3": [], "POS_ONLY": [], "HAS_NEG": []}
    t1s = []
    r5s = []
    for q, tidx in zip(queries, truth_indices):
        mid = q["molecule_id"]
        sc = np.asarray(score_map[mid], dtype=np.float64)
        # Penalize non-finite to -1e9
        bad = ~np.isfinite(sc)
        if bad.any():
            sc = np.where(bad, -1e9, sc)
        mrr, rk = mrr_at_25(sc, tidx)
        t1 = 1.0 if rk == 1 else 0.0
        r5 = 1.0 if 1 <= rk <= 5 else 0.0
        t1s.append(t1)
        r5s.append(r5)
        groups["ALL"].append(mrr)
        if q["dataset"].startswith("eval492"):
            groups["B1_eval492"].append(mrr)
        else:
            groups["B2_ext3"].append(mrr)
        pols = {s["ionization_mode"] for s in q["scans"]}
        if "negative" in pols:
            groups["HAS_NEG"].append(mrr)
        else:
            groups["POS_ONLY"].append(mrr)
    res = {k: (float(np.mean(v)) if v else 0.0) for k, v in groups.items()}
    res["TOP1"] = float(np.mean(t1s))
    res["R5"] = float(np.mean(r5s))
    print(
        f"{name:22s} | ALL={res['ALL']:.4f} (T1={res['TOP1']:.3f}, R5={res['R5']:.3f}) | "
        f"B1={res['B1_eval492']:.4f} | B2={res['B2_ext3']:.4f} | "
        f"POS={res['POS_ONLY']:.4f} | NEG+DUAL={res['HAS_NEG']:.4f}",
        flush=True,
    )
    return res


def run_sanpier_style_scorer(
    bundle_dir: Path, inf_dir: Path, queries: list[dict], shuffled_cands: list[list[str]], device: str,
    shared_fp_cache: dict[str, np.ndarray | None] | None = None,
) -> dict[str, np.ndarray]:
    for mk in ("features", "model", "inference"):
        sys.modules.pop(mk, None)
    for p in (str(inf_dir), str(bundle_dir)):
        if p in sys.path:
            sys.path.remove(p)
    # Bundle features/model must take priority over inf_dir
    sys.path.insert(0, str(inf_dir))
    sys.path.insert(0, str(bundle_dir))
    import inference as inf_mod  # type: ignore

    scorer = inf_mod.Scorer(str(bundle_dir), checkpoint="final_model.pt", device=device)
    if shared_fp_cache is not None:
        scorer.cache = shared_fp_cache
    out = {}
    for q, cands in zip(queries, shuffled_cands):
        specs = [
            dict(
                mzs=s["mzs"],
                intensities=s["intensities"],
                precursor_mz=s["precursor_mz"],
                adduct=s["adduct"],
                ionization_mode=s["ionization_mode"],
                collision_energy=s.get("collision_energy_ev"),
            )
            for s in q["scans"]
        ]
        out[q["molecule_id"]] = scorer.score_candidates(specs, cands)
    for p in (str(inf_dir), str(bundle_dir)):
        if p in sys.path:
            sys.path.remove(p)
    for mk in ("features", "model", "inference"):
        sys.modules.pop(mk, None)
    del scorer
    return out


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Bench Part 1 running on device={device}", flush=True)

    with open(BENCH_DIR / "dual_track_cv.pkl", "rb") as f:
        tracks = pickle.load(f)

    queries = tracks["track_b1_eval492"] + tracks["track_b2_ext3"]
    N = len(queries)
    print(f"Loaded Track B: {len(tracks['track_b1_eval492'])} (B1) + {len(tracks['track_b2_ext3'])} (B2) = {N} strictly non-train queries", flush=True)

    rng = np.random.default_rng(20261214)
    shuffled_cands: list[list[str]] = []
    truth_indices: list[int] = []
    for q in queries:
        raw_cands = list(q["candidates"])
        if len(raw_cands) > 25:
            decoys = raw_cands[1:]
            rng.shuffle(decoys)
            raw_cands = [raw_cands[0]] + decoys[:24]
        perm = rng.permutation(len(raw_cands))
        scands = [raw_cands[int(i)] for i in perm]
        tidx = int(np.flatnonzero(perm == 0)[0])
        shuffled_cands.append(scands)
        truth_indices.append(tidx)

    all_scores: dict[str, dict[str, np.ndarray]] = {}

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
    mol_ids = [q["molecule_id"] for q in queries]
    v2_dir = ROOT / "external/v2_pool"

    base_ckpt = BENCH_DIR / "scores_part1_base.pkl"
    if base_ckpt.is_file():
        with open(base_ckpt, "rb") as f:
            all_scores = pickle.load(f)
        print(f"Loaded cached {len(all_scores)} Step 1+2 models", flush=True)
        for nm, sc in all_scores.items():
            eval_table(nm, queries, truth_indices, sc)
    else:
        uniq_smis = sorted({s for cands in shuffled_cands for s in cands})
        shared_morgan = build_shared_morgan_cache(uniq_smis, n_workers=8)

        # 1. Sanpier-v1, v80, c0nn1e-np4ens
        for name, bdir, idir in [
            ("sanpier_v1", ROOT / "research/public_assets/sanpier_v1/casmi_spectrum_model_v1", ROOT / "research/public_assets/sanpier_v1/casmi_spectrum_model_v1"),
            ("v80", ROOT / "research/public_assets/v80_out/casmi_spectrum_model_ours_v80", ROOT / "research/public_assets/sanpier_v1/casmi_spectrum_model_v1"),
            ("c0nn1e_np4", ROOT / "research/public_assets/c0nn1e", ROOT / "research/public_assets/c0nn1e"),
        ]:
            t0 = time.time()
            sc = run_sanpier_style_scorer(bdir, idir, queries, shuffled_cands, device=device, shared_fp_cache=shared_morgan)
            all_scores[name] = sc
            eval_table(f"{name} ({time.time()-t0:.1f}s)", queries, truth_indices, sc)

        # 2. DreamsFP-D3, fe_D, fpnet_full1 via casmi.fpnet6
        if str(ROOT / "external/v4b_pkg") not in sys.path:
            sys.path.insert(0, str(ROOT / "external/v4b_pkg"))
        if str(ROOT / "research/public_assets/cosmorin_neon") not in sys.path:
            sys.path.insert(0, str(ROOT / "research/public_assets/cosmorin_neon"))
        from casmi import chem as chem_mod, fpnet6 as fpnet6_mod  # type: ignore
        import neon_5neural_fusion as n5  # type: ignore
        if str(ROOT / "research/public_assets/dreamsfp_full") not in sys.path:
            sys.path.insert(0, str(ROOT / "research/public_assets/dreamsfp_full"))
        import dreams_model  # type: ignore

        fp_bits = np.load(ROOT / "external/v2_pool/fp_bits.npy")
        v2_dir = ROOT / "external/v2_pool"
        fp_map, fp_stats = n5._extract_shortlist_fps(uniq_smis, fp_bits, v2_dir / "pool_meta.parquet", v2_dir / "pool_fp.npy", chem_mod)
        print(f"FP extracted: {fp_stats}", flush=True)

        fp_by_mol = {}
        for q, cands in zip(queries, shuffled_cands):
            K = len(cands)
            mat = np.zeros((K, len(fp_bits)), dtype=np.float32)
            valid = np.zeros(K, dtype=bool)
            for j, s in enumerate(cands):
                v = fp_map.get(s)
                if v is not None:
                    mat[j] = v
                    valid[j] = True
            fp_by_mol[q["molecule_id"]] = (mat, valid)

        s_items, s_spans, m_items, m_spans = n5.build_items_for_molecules(mol_ids, spec_df, chem_mod, fpnet6_mod)

        for name, ckpt in [
            ("dreamsfp_d3", ROOT / "research/public_assets/dreamsfp_full/dreamsfp_d3_full_s1.pt"),
            ("fe_D_dreams", ROOT / "external/v4b_models/fe_D.pt"),
            ("fpnet_full1", ROOT / "external/v4g_full1/fpnet_full1.pt"),
        ]:
            t0 = time.time()
            sc = n5._score_public_fpnet(ckpt, mol_ids, s_items, s_spans, m_items, m_spans, fp_by_mol, fpnet6_mod, dreams_model, device=device, bs=64)
            all_scores[name] = sc
            eval_table(f"{name} ({time.time()-t0:.1f}s)", queries, truth_indices, sc)

        with open(base_ckpt, "wb") as f:
            pickle.dump(all_scores, f)

    # 3. Cosmorin 8 architectures via patched neon17 (MPS for fast models; CPU for molgraph/fragdiff MPSGraph dynamic-shape ops)
    t0 = time.time()
    neon17_src = (ROOT / "research/public_assets/cosmorin_neon/neon17_e160_12arch_fdb_fusion.py").read_text()
    inject = '    if isinstance(globals().get("_CAPTURED_MODEL_SCORES"), dict):\n        globals()["_CAPTURED_MODEL_SCORES"].update(model_scores)\n'
    neon17_src = neon17_src.replace('    w_sum = sum(used_weights.values())', inject + '    w_sum = sum(used_weights.values())')
    # Switch device to 'cpu' right before molgraph+atompeak to avoid Apple MPSGraph dynamic shape crash while keeping fast MPS for first 4 models
    neon17_src = neon17_src.replace(
        '    # Run MolGraph-2D v2 + AtomPeak-Bridge jointly',
        '    device = "cpu"\n    # Run MolGraph-2D v2 + AtomPeak-Bridge jointly',
    )
    ns = {"_CAPTURED_MODEL_SCORES": {}}
    exec(compile(neon17_src, "neon17_captured.py", "exec"), ns)

    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        sub_df = pd.DataFrame({
            "molecule_id": mol_ids,
            "smiles": [";".join(c[:25]) for c in shuffled_cands],
        })
        sub_p = td / "sub.csv"
        sub_df.to_csv(sub_p, index=False)
        test_p = td / "test.parquet"
        spec_df.to_parquet(test_p, index=False)
        audit = ns["run_neon17_e160_12arch_fdb_fusion"](
            work_dir=td,
            sub_path=sub_p,
            jn4_cache={},
            test_parquet=test_p,
            assets_root=ROOT / "research/public_assets/cosmorin_neon",
            lib_shield_tau=10.0,
            lib_shield_override={},
            models_dir_override=ROOT / "research/public_assets/cosmorin_neon",
            fp_bits_override=v2_dir / "fp_bits.npy",
            v2_pool_override=v2_dir,
            casmi_code_override=ROOT / "external/v4b_pkg",
            device=device,
        )
        print("neon17 run audit:", {k: audit.get(k) for k in ("status", "all_eight_self_ok", "model_seconds")}, flush=True)
        captured = ns["_CAPTURED_MODEL_SCORES"]

    # Map neon17 scores back cleanly to full cand lengths (note B2<=25, B1<=40: keep exact aligned vector)
    for k, mdict in captured.items():
        fixed = {}
        for mid, cands in zip(mol_ids, shuffled_cands):
            arr = np.full(len(cands), -1e9, dtype=np.float64)
            v = mdict.get(mid)
            if v is not None:
                arr[:len(v)] = v
            fixed[mid] = arr
        cname = f"cos_{k}"
        all_scores[cname] = fixed
        # Only B1 can have >25 cands; evaluate truth_indices directly (note if truth happened to be >=25 in shuffled B1, B1 cands <=40)
        eval_table(cname, queries, truth_indices, fixed)

    out_bundle = {
        "queries": queries,
        "shuffled_cands": shuffled_cands,
        "truth_indices": truth_indices,
        "scores": all_scores,
    }
    with open(BENCH_DIR / "scores_part1.pkl", "wb") as f:
        pickle.dump(out_bundle, f)
    print(f"Saved scores_part1.pkl with {len(all_scores)} models cleanly!", flush=True)


if __name__ == "__main__":
    main()
