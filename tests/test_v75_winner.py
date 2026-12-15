"""Comprehensive Unit + Real End-to-End Tests for CASMI26 v75 Grandmaster Winner."""
from __future__ import annotations

import base64
import importlib.util
import json
import lzma
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

V75_PATH = SRC_DIR / "casmi26" / "v75_ensemble.py"
OUT_NB = ROOT / "notebooks" / "casmi26-v75-grandmaster-ensemble" / "casmi26-v75-grandmaster-ensemble.ipynb"
OUT_META = ROOT / "notebooks" / "casmi26-v75-grandmaster-ensemble" / "kernel-metadata.json"


def _load_v75():
    spec = importlib.util.spec_from_file_location("v75_ensemble_testmod", str(V75_PATH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v75_ensemble_testmod"] = mod
    spec.loader.exec_module(mod)
    return mod


def _assert_valid_submission_df(df: pd.DataFrame, sample_path: Path, canon_ik14) -> None:
    sample = pd.read_csv(sample_path, dtype=str, keep_default_na=False)
    assert list(df.columns) == ["molecule_id", "smiles"]
    assert len(df) == len(sample)
    assert (df["molecule_id"].values == sample["molecule_id"].values).all()
    for mid, ans in zip(df["molecule_id"], df["smiles"]):
        toks = [t.strip() for t in str(ans).split(";") if t.strip()]
        assert 1 <= len(toks) <= 25, f"{mid}: {len(toks)} cands"
        assert len(toks) == len(str(ans).split(";")), f"{mid}: empty token"
        seen_k = set()
        for s in toks:
            m = Chem.MolFromSmiles(s)
            assert m is not None, f"{mid}: invalid SMILES {s}"
            k = canon_ik14(s)
            assert k and k not in seen_k, f"{mid}: duplicate ik14 {k} for {s}"
            seen_k.add(k)


class TestV75Packaging:
    def test_builder_check_deterministic(self):
        res = subprocess.run(
            [sys.executable, str(ROOT / "pipelines" / "build_v75_winner.py"), "--check"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr or res.stdout

    def test_metadata_offline_gpu_and_datasets(self):
        assert OUT_META.is_file()
        meta = json.loads(OUT_META.read_text(encoding="utf-8"))
        for req in ("id", "kernel_type", "language", "enable_gpu", "enable_internet", "code_file"):
            assert req in meta
        assert str(meta["enable_gpu"]).lower() == "true"
        assert str(meta["enable_internet"]).lower() == "false"
        assert (OUT_META.parent / meta["code_file"]).is_file()
        ds = meta["dataset_sources"]
        assert len(ds) == 32 and len(set(ds)) == 32
        for req in (
            "ravisinghiitbhu/casmi26-curated-np-bank",
            "saiprakashnayak/casmi26-dreamsfp-d3-full",
            "qingyu1232/enveda-075-phase3-weights-v4",
            "zjzdgrzh/casmi26-physbreak-isomer-v1",
            "superallen001/casmi26-dual-l1-32e0cb9e",
            "harrystalin/casmi26-v10ours",
            "c0nn1e/casmi26-spectrum-scorer-np4ens",
            "raykkretzschmar/casmi26-gen-v12-rrkm",
            "cosmorin/casmi26-neon-3neural-scorers",
            "ahmedberatozer/casmi26-iceberg",
        ):
            assert req in ds, f"Missing dataset source: {req}"

    def test_embedded_cells_decompress_byte_exact_and_under_1mb(self):
        assert OUT_NB.stat().st_size < 1_000_000, f"Notebook too large for Kaggle SaveKernel: {OUT_NB.stat().st_size}"
        v74_nb = json.loads((ROOT / "notebooks" / "casmi26-v74-silver0532" / "casmi26-v74-silver0532.ipynb").read_text(encoding="utf-8"))
        nb = json.loads(OUT_NB.read_text(encoding="utf-8"))
        cells = nb["cells"]
        assert len(cells) == 44
        c41 = "".join(cells[41]["source"])
        c41b = "".join(cells[-2]["source"])
        c42 = "".join(cells[-1]["source"])
        assert "000-v66ag-proof.json" in c42
        assert "run_v75_grandmaster_pipeline" in c41b
        assert "submission_pre_v75.csv" in c41b

        # Verify compacted Cell 41 decompresses byte-identically to upstream v74 Cell 41
        m41 = c41.split("_W41_Z = '", 1)[1].split("'", 1)[0]
        assert lzma.decompress(base64.b64decode(m41)).decode("utf-8") == "".join(v74_nb["cells"][41]["source"])

        # Verify compressed embedded payload in Cell 41b decodes byte-identically to src/casmi26/v75_ensemble.py
        b64_str = c41b.split("_V75_ENGINE_Z = '", 1)[1].split("'", 1)[0]
        decoded = lzma.decompress(base64.b64decode(b64_str)).decode("utf-8")
        assert decoded == V75_PATH.read_text(encoding="utf-8")


class TestV75MathAndAdjudication:
    def test_zvec_edge_cases(self):
        v75 = _load_v75()
        assert np.allclose(v75.zvec([5.0, 5.0, 5.0]), [0.0, 0.0, 0.0])
        assert np.allclose(v75.zvec([1.0, -1e9, np.nan]), [0.0, 0.0, 0.0])
        z = v75.zvec([1.0, 2.0, 3.0, -1e9], valid=np.array([True, True, True, False]))
        assert abs(float(np.mean(z[:3]))) < 1e-12
        assert z[3] == 0.0

    def test_weighted_rrf_ordering(self):
        v75 = _load_v75()
        c1 = np.array([10.0, 5.0, 1.0])
        c2 = np.array([9.0, 8.0, 1.0])
        out = v75.weighted_rrf_cols([c1, c2], [0.6, 0.4], k_rrf=4.0)
        assert out[0] > out[1] > out[2]

    def test_meta_and_library_shield_and_consensus_adjudication(self):
        v75 = _load_v75()
        canon_ik14 = v75.build_canon_ik14_fn()
        # Use valid chemically distinct SMILES + one tautomer pair
        cands = [
            "CCO",
            "CC=O",
            "CC(=O)O",
            "CC(=O)N",
            "c1ccccc1",
            "C1=CC=CC=C1",  # exact duplicate Kekule SMILES of benzene
        ]
        # Partial model scores: Challenger idx=1 wins strongly across >= 4 core families
        scores = {
            "fpnet_full1": {"m1": np.array([0.0, 3.0, 1.0, -1.0, -2.0, -2.0])},
            "cos_em_fpformer": {"m1": np.array([0.0, 3.0, 1.0, -1.0, -2.0, -2.0])},
            "harrystalin_s9": {"m1": np.array([0.0, 3.0, 1.0, -1.0, -2.0, -2.0])},
            "jn_v7cp": {"m1": np.array([0.0, 3.0, 1.0, -1.0, -2.0, -2.0])},
            "physbreak_st": {"m1": np.array([0.0, 3.0, 1.0, -1.0, -2.0, -2.0])},
        }
        meta, fvecs = v75.compute_family_meta_scores("m1", cands, scores, base_rank_weight=0.12)
        assert np.all(np.isfinite(meta))

        # 1. Strong library hit (lib_max >= 0.85): preserves incoming base order, dedups benzene
        out_85 = v75.adjudicate_order(cands, meta, fvecs, has_neg=False, lib_max=0.90, canon_ik14=canon_ik14)
        assert out_85 == ["CCO", "CC=O", "CC(=O)O", "CC(=O)N", "c1ccccc1"]

        # 2. Borderline hit (0.80 <= lib_max < 0.85): locks Rank 1 ("CCO"), reranks rest ("CC=O" -> "CC(=O)O" ...)
        out_82 = v75.adjudicate_order(cands, meta, fvecs, has_neg=False, lib_max=0.82, canon_ik14=canon_ik14)
        assert out_82[0] == "CCO"
        assert len(out_82) == 5

        # 3. Non-library hit (lib_max < 0.80): promotes consensus challenger idx=1 ("CC=O") to Rank 1
        out_00 = v75.adjudicate_order(cands, meta, fvecs, has_neg=False, lib_max=0.20, canon_ik14=canon_ik14)
        assert out_00[0] == "CC=O"
        assert len(out_00) == 5

        # 4. Only 1 core family prefers challenger (fails k_req=3): keeps Rank 1 ("CCO")
        single_fam_scores = {
            "fpnet_full1": {"m1": np.array([0.0, 5.0, -1.0, -1.0, -2.0, -2.0])},
            "cos_em_fpformer": {"m1": np.array([2.0, 0.0, -1.0, -1.0, -2.0, -2.0])},
            "harrystalin_s9": {"m1": np.array([2.0, 0.0, -1.0, -1.0, -2.0, -2.0])},
            "jn_v7cp": {"m1": np.array([2.0, 0.0, -1.0, -1.0, -2.0, -2.0])},
        }
        m2, fv2 = v75.compute_family_meta_scores("m1", cands, single_fam_scores, base_rank_weight=0.10)
        out_fail_cons = v75.adjudicate_order(
            cands, m2, fv2, has_neg=False, lib_max=0.20, canon_ik14=canon_ik14, consensus_k_req=3
        )
        assert out_fail_cons[0] == "CCO"


class TestV75RealEndToEndSmoke:
    def test_all_models_real_visible_molecules_e2e(self, tmp_path):
        """Run ALL ~33 models end-to-end (raise_on_error=True) on real visible test.parquet molecules."""
        req_paths = [
            ROOT / "data" / "raw" / "test.parquet",
            ROOT / "external" / "v2_pool" / "fp_bits.npy",
            ROOT / "data" / "curated" / "natural_products_candidate_bank.parquet",
            Path("/tmp/kout_cosmorin/baseline_submission.csv"),
        ]
        if not all(p.is_file() for p in req_paths):
            pytest.skip("Local datasets or /tmp/kout_cosmorin baseline missing")

        # Filter test.parquet down to 4 diverse visible molecules so CPU test completes fast while testing ALL models
        sub_src = Path("/tmp/kout_cosmorin/baseline_submission.csv")
        sub_df = pd.read_csv(sub_src, dtype=str, keep_default_na=False)
        test_df = pd.read_parquet(ROOT / "data" / "raw" / "test.parquet")
        mids_neg = test_df.loc[test_df["ionization_mode"].astype(str).str.lower().str.startswith("neg"), "molecule_id"].astype(str).unique().tolist()
        neg_set = set(mids_neg)
        mids_pos = [m for m in test_df["molecule_id"].astype(str).unique().tolist() if m not in neg_set]
        smoke_mids = (mids_pos[:2] + mids_neg[:2])[:4]

        work_dir = tmp_path / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        sub_dst = work_dir / "submission.csv"
        shutil.copyfile(sub_src, sub_dst)
        e004_p = Path("/tmp/kout_cosmorin/e004_candidate_inputs.json")
        if e004_p.is_file():
            shutil.copyfile(e004_p, work_dir / "e004_candidate_inputs.json")

        mini_pq = tmp_path / "test_mini.parquet"
        test_df[test_df["molecule_id"].astype(str).isin(smoke_mids)].to_parquet(mini_pq, index=False)

        v75 = _load_v75()
        roots = [
            ROOT / "external" / "v2_pool",
            ROOT / "external" / "v4b_pkg",
            ROOT / "external" / "v4g_full1",
            ROOT / "external" / "v4b_models",
            ROOT / "data" / "curated",
            ROOT / "research" / "public_assets",
        ]
        # Force is_rerun=False so score_stage2_models runs with raise_on_error=True (zero silent exceptions!)
        audit = v75.run_v75_grandmaster_pipeline(
            work_dir=work_dir,
            sub_path=sub_dst,
            search_roots=roots,
            test_parquet=mini_pq,
            is_rerun=False,
            max_slate=35,
            max_smoke_mols=len(smoke_mids),
            device="cpu",
        )
        assert audit["status"] == "applied"
        assert audit["n_active_mols"] == len(smoke_mids)
        assert audit["smoke_dry_selftest"] is False
        assert (work_dir / "submission_pre_v75.csv").is_file()
        assert (work_dir / "v75_grandmaster_audit.json").is_file()

        expected_models = {
            "fpnet_full1", "fe_D_dreams", "dreamsfp_d3", "c0nn1e_np4",
            "cos_em_fpformer", "cos_specconv", "cos_cross_attn", "cos_isoset_crossattn",
            "cos_molgraph_2d", "cos_atompeak_bridge", "cos_fragdiff_emformer", "cos_fragdiff_bridge",
            "physbreak_st", "physbreak_lgb", "physbreak_col0",
            "harrystalin_s9", "harrystalin_s10", "superallen_v10l", "jn_v10",
            "jn_v7g_xinst", "jn_v7cp", "jn_v7x_xinst", "jn_v9", "jn_v11",
            "qingyu_sgx_w174", "qingyu_sgx_w193c", "qingyu_isorankx_1", "qingyu_isorankx_2",
            "rayk_v12c", "rayk_rrkm", "rayk_v12a", "rayk_v12b", "zjzdgrzh_v14",
        }
        scored = set(audit["models_scored"])
        missing = sorted(expected_models - scored)
        assert not missing, f"Models failed to score: {missing}"

        # Validate rewritten 400-row submission CSV strictly against sample_submission invariants
        out_df = pd.read_csv(sub_dst, dtype=str, keep_default_na=False)
        assert len(out_df) == len(sub_df)
        _assert_valid_submission_df(out_df, ROOT / "data" / "raw" / "sample_submission.csv", v75.build_canon_ik14_fn())
