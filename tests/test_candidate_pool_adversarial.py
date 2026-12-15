"""Adversarial stress-testing suite for Candidate Pool Physical Purging (Milestone 1).

Executed by Milestone 1 Challenger 1 (Holdout Purge Adversarial Testing).
Asserts zero-database-prior holdout integrity, boundary tolerances, isobaric isomer
elimination, floating point edge cases, and high-throughput scaling.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import List, Set

import numpy as np
import polars as pl
import pytest

from casmi26.class3_harness import purge_candidate_pool
from casmi26.paths import REPO_ROOT

CURATED_DIR = REPO_ROOT / "data/curated"
POOL_PATH = CURATED_DIR / "class3_candidate_pool.parquet"
QUERIES_PATH = CURATED_DIR / "class3_scaffold_queries.parquet"
RAW_POOL_PATH = REPO_ROOT / "work_replay/pool_meta.parquet"


# ==============================================================================
# Suite 1: Synthetic Boundary and Tolerance Stress-Testing
# ==============================================================================

class TestCandidatePoolAdversarialBoundaries:
    """Stress-test boundary conditions, tolerances, and floating point representations."""

    def test_adversarial_exact_inchikey14_purging(self):
        """Verify exact key purging on duplicates, singletons, and disjoint keys."""
        pool = pl.DataFrame({
            "inchikey14": ["TARGETKEY14A", "TARGETKEY14A", "TARGETKEY14B", "KEEPKEY14C", "KEEPKEY14D"],
            "monoisotopic_mass": [150.0, 150.0, 160.0, 170.0, 180.0],
            "smiles": ["C", "CC", "CCC", "CCCC", "CCCCC"],
        })

        purged = purge_candidate_pool(
            pool,
            holdout_keys=["TARGETKEY14A", "TARGETKEY14B"],
            holdout_masses=[],
        )

        remaining_keys = set(purged["inchikey14"])
        assert remaining_keys == {"KEEPKEY14C", "KEEPKEY14D"}, f"Unexpected remaining keys: {remaining_keys}"
        assert len(purged) == 2, f"Expected exactly 2 rows, got {len(purged)}"

    def test_adversarial_mass_boundary_da(self):
        """Stress-test exact mass boundary behavior at +/- mass_tol_da (0.0001 Da)."""
        qm = 200.0
        tol = 0.0001

        # Elements exactly on, just inside, and just outside boundary
        masses = [
            qm - tol - 0.00005,  # 199.99985 -> KEEP
            qm - tol,            # 199.99990 -> PURGE
            qm - tol / 2,        # 199.99995 -> PURGE
            qm,                  # 200.00000 -> PURGE
            qm + tol / 2,        # 200.00005 -> PURGE
            qm + tol,            # 200.00010 -> PURGE
            qm + tol + 0.00005,  # 200.00015 -> KEEP
        ]

        pool = pl.DataFrame({
            "key": [f"K_{i}" for i in range(len(masses))],
            "mass": masses,
        })

        purged = purge_candidate_pool(
            pool,
            holdout_keys=[],
            holdout_masses=[qm],
            mass_tol_da=tol,
            mass_tol_ppm=0.0,  # Isolate Da tolerance
        )

        remaining_keys = set(purged["key"])
        assert remaining_keys == {"K_0", "K_6"}, f"Boundary violation! Kept: {remaining_keys}"
        assert len(purged) == 2

    def test_adversarial_mass_boundary_ppm(self):
        """Stress-test ppm boundary at high mass where ppm dominates da tolerance."""
        qm = 500.0  # 1 ppm = 0.0005 Da (>> 0.0001 Da)
        ppm_tol = 1.0
        tol = qm * ppm_tol * 1e-6  # 0.0005 Da

        masses = [
            qm - 0.00055,  # Outside ppm -> KEEP
            qm - 0.00050,  # Exact ppm boundary -> PURGE
            qm - 0.00025,  # Inside ppm -> PURGE
            qm,            # Exact match -> PURGE
            qm + 0.00025,  # Inside ppm -> PURGE
            qm + 0.00050,  # Exact ppm boundary -> PURGE
            qm + 0.00055,  # Outside ppm -> KEEP
        ]

        pool = pl.DataFrame({
            "key": [f"K_{i}" for i in range(len(masses))],
            "mass": masses,
        })

        purged = purge_candidate_pool(
            pool,
            holdout_keys=[],
            holdout_masses=[qm],
            mass_tol_da=0.0001,
            mass_tol_ppm=ppm_tol,
        )

        remaining_keys = set(purged["key"])
        assert remaining_keys == {"K_0", "K_6"}, f"PPM boundary violation! Kept: {remaining_keys}"
        assert len(purged) == 2

    def test_adversarial_isobaric_isomers_purge(self):
        """Verify that 100% of distinct isobaric isomers sharing query mass are purged."""
        qm = 342.1162  # e.g., disaccharide isomer mass
        n_isobars = 25

        # 25 different isobaric isomers with different keys but identical mass
        keys = [f"ISOBAR_{i:02d}" for i in range(n_isobars)] + ["BACKGROUND_1", "BACKGROUND_2"]
        masses = [qm] * n_isobars + [qm - 0.5, qm + 0.5]

        pool = pl.DataFrame({
            "key": keys,
            "mass": masses,
        })

        purged = purge_candidate_pool(
            pool,
            holdout_keys=["NON_EXISTENT_KEY"],
            holdout_masses=[qm],
            mass_tol_da=0.0001,
            mass_tol_ppm=1.0,
        )

        assert len(purged) == 2, f"Failed to purge all {n_isobars} isobaric isomers. Remaining: {len(purged)}"
        assert set(purged["key"]) == {"BACKGROUND_1", "BACKGROUND_2"}

    def test_adversarial_floating_point_pathologies(self):
        """Verify resilience to NaN, Inf, None, zero, and negative values in holdouts."""
        pool = pl.DataFrame({
            "inchikey14": ["K1", "K2", "K3"],
            "monoisotopic_mass": [100.0, 200.0, 300.0],
        })

        # Pathological holdout values should be ignored without crashing or corrupting
        pathological_masses = [
            float("nan"),
            float("inf"),
            float("-inf"),
            None,
            -50.0,
            0.0,
            200.0,  # Only this should trigger a purge
        ]

        purged = purge_candidate_pool(
            pool,
            holdout_keys=[],
            holdout_masses=pathological_masses,
            mass_tol_da=0.0001,
            mass_tol_ppm=1.0,
        )

        assert len(purged) == 2, f"Expected 2 rows after ignoring pathologies, got {len(purged)}"
        assert set(purged["inchikey14"]) == {"K1", "K3"}

    def test_adversarial_near_match_discrimination(self):
        """Verify that near-isobars slightly beyond tolerance are strictly preserved."""
        qm = 180.0634
        # At 180 Da, 1 ppm = 0.00018 Da > 0.0001 Da
        tol = qm * 1e-6

        pool = pl.DataFrame({
            "inchikey14": ["INSIDE_LEFT", "INSIDE_RIGHT", "OUTSIDE_LEFT", "OUTSIDE_RIGHT"],
            "monoisotopic_mass": [
                qm - 0.00015,  # Inside tol -> PURGE
                qm + 0.00015,  # Inside tol -> PURGE
                qm - 0.00025,  # Outside tol -> KEEP
                qm + 0.00025,  # Outside tol -> KEEP
            ],
        })

        purged = purge_candidate_pool(
            pool,
            holdout_keys=[],
            holdout_masses=[qm],
            mass_tol_da=0.0001,
            mass_tol_ppm=1.0,
        )

        assert set(purged["inchikey14"]) == {"OUTSIDE_LEFT", "OUTSIDE_RIGHT"}


# ==============================================================================
# Suite 2: Contract, Aliasing, Idempotence & Monotonicity
# ==============================================================================

class TestCandidatePoolContractAndIdempotence:
    """Verify structural invariants, schema aliases, idempotence, and monotonicity."""

    def test_adversarial_idempotence(self):
        """Applying purge_candidate_pool twice sequentially must be strictly idempotent."""
        pool = pl.DataFrame({
            "inchikey14": ["TARGET1", "TARGET2", "KEEP1", "KEEP2", "KEEP3"],
            "monoisotopic_mass": [100.0, 200.0, 150.0, 250.0, 350.0],
        })

        pass1 = purge_candidate_pool(
            pool,
            holdout_keys=["TARGET1"],
            holdout_masses=[200.0],
        )

        pass2 = purge_candidate_pool(
            pass1,
            holdout_keys=["TARGET1"],
            holdout_masses=[200.0],
        )

        assert pass1.equals(pass2), "purge_candidate_pool is not idempotent!"
        assert len(pass2) == 3
        assert set(pass2["inchikey14"]) == {"KEEP1", "KEEP2", "KEEP3"}

    def test_adversarial_column_aliasing_and_pid(self):
        """Verify automatic bi-directional aliasing between (key, mass) and (inchikey14, monoisotopic_mass)."""
        pool_legacy = pl.DataFrame({
            "key": ["K1", "K2", "K3"],
            "mass": [300.0, 100.0, 200.0],
        })

        purged = purge_candidate_pool(pool_legacy, holdout_masses=[100.0])

        # Mandatory columns must all be present
        for col in ["key", "mass", "inchikey14", "monoisotopic_mass", "pid_purged"]:
            assert col in purged.columns, f"Missing aliased column: {col}"

        # pid_purged must be contiguous 0..len-1
        pids = purged["pid_purged"].to_list()
        assert pids == list(range(len(purged))), f"Non-contiguous pid_purged: {pids}"

        # Output must be sorted ascending by mass
        masses = purged["mass"].to_list()
        assert masses == [200.0, 300.0], f"Output masses not sorted ascending: {masses}"

    def test_adversarial_empty_inputs(self):
        """Verify graceful handling of 0-row pools and empty holdout sets."""
        empty_pool = pl.DataFrame(schema={"inchikey14": pl.String, "monoisotopic_mass": pl.Float64})

        res_empty = purge_candidate_pool(empty_pool, holdout_keys=["K1"], holdout_masses=[100.0])
        assert len(res_empty) == 0

        non_empty_pool = pl.DataFrame({
            "inchikey14": ["K1", "K2"],
            "monoisotopic_mass": [200.0, 100.0],
        })

        res_no_holdouts = purge_candidate_pool(non_empty_pool, holdout_keys=[], holdout_masses=[])
        assert len(res_no_holdouts) == 2


# ==============================================================================
# Suite 3: Performance, Memory, and High-Throughput Scaling
# ==============================================================================

class TestCandidatePoolAdversarialScaling:
    """Stress-test runtime and memory under high-throughput adversarial loads."""

    def test_adversarial_scaling_half_million_pool(self):
        """Purge 2,000 holdout targets from 500,000 pool candidates in < 1.0 second."""
        N = 500_000
        M = 2_000

        np.random.seed(2026)
        masses = np.sort(np.random.uniform(50.0, 1200.0, size=N))
        keys = [f"MOL_{i:06d}" for i in range(N)]

        pool = pl.DataFrame({
            "inchikey14": keys,
            "monoisotopic_mass": masses,
        })

        holdout_keys = set(np.random.choice(keys, size=M, replace=False))
        holdout_masses = np.random.choice(masses, size=M, replace=False)

        t0 = time.perf_counter()
        purged = purge_candidate_pool(
            pool,
            holdout_keys=holdout_keys,
            holdout_masses=holdout_masses,
            mass_tol_ppm=1.0,
            mass_tol_da=0.0001,
        )
        elapsed = time.perf_counter() - t0

        print(f"\nStress scaling: purged {M} queries from {N} candidates in {elapsed:.4f} s")
        assert elapsed < 1.0, f"Purging too slow: {elapsed:.3f} s (expected < 1.0 s)"
        assert len(purged) < N
        assert len(purged) >= N - (M * 5)  # Expected plausible reduction


# ==============================================================================
# Suite 4: Empirical Real Curated Dataset Invariants Census
# ==============================================================================

class TestCandidatePoolRealDataEmpiricalCensus:
    """Independent empirical audit of data/curated/class3_candidate_pool.parquet."""

    @pytest.mark.skipif(not POOL_PATH.is_file(), reason="Curated pool not built")
    def test_real_pool_zero_query_key_leakage_exhaustion(self):
        """Assert 100% absence of all 180 query InChIKey14s in the 701,022-row pool."""
        pool = pl.read_parquet(POOL_PATH)
        queries = pl.read_parquet(QUERIES_PATH)

        q_keys = set(queries["inchikey14"])
        pool_keys = set(pool["inchikey14"])

        overlap = q_keys.intersection(pool_keys)
        assert len(overlap) == 0, f"CRITICAL LEAKAGE: Query structures found in pool: {overlap}"

    @pytest.mark.skipif(not POOL_PATH.is_file(), reason="Curated pool not built")
    def test_real_pool_zero_query_exact_mass_leakage_exhaustion(self):
        """Exhaustively verify that NO candidate in the 701,022-row pool matches any query within 1 ppm or 0.0001 Da."""
        pool = pl.read_parquet(POOL_PATH)
        queries = pl.read_parquet(QUERIES_PATH)

        pool_masses = pool["monoisotopic_mass"].to_numpy()
        query_masses = queries["neutral_mass"].to_numpy()

        assert np.all(np.diff(pool_masses) >= 0), "Candidate pool masses are not monotonically sorted!"

        collisions = []
        min_distance_da = float("inf")
        min_distance_ppm = float("inf")

        for qm in query_masses:
            tol = max(0.0001, qm * 1e-6)
            idx_l = np.searchsorted(pool_masses, qm - tol, side="left")
            idx_r = np.searchsorted(pool_masses, qm + tol, side="right")

            if idx_r > idx_l:
                violating = pool_masses[idx_l:idx_r]
                collisions.append((qm, violating))

            # Track global closest neighbor for audit reporting
            idx_close = np.searchsorted(pool_masses, qm)
            for cand_idx in (max(0, idx_close - 1), min(len(pool_masses) - 1, idx_close)):
                cm = pool_masses[cand_idx]
                delta = abs(cm - qm)
                ppm = (delta / qm) * 1e6
                if delta < min_distance_da:
                    min_distance_da = delta
                if ppm < min_distance_ppm:
                    min_distance_ppm = ppm

        print(f"\nEmpirical closest candidate to any query mass: {min_distance_da:.6f} Da ({min_distance_ppm:.2f} ppm)")
        assert len(collisions) == 0, f"CRITICAL LEAKAGE: Exact mass collisions detected in pool: {collisions[:5]}"
        assert min_distance_da > 0.0001, f"Minimum distance {min_distance_da:.6f} Da <= 0.0001 Da!"
        assert min_distance_ppm > 1.0, f"Minimum distance {min_distance_ppm:.2f} ppm <= 1.00 ppm!"

    @pytest.mark.skipif(not POOL_PATH.is_file(), reason="Curated pool not built")
    def test_real_pool_test_fold_complete_isolation(self):
        """Verify that Fold 4 test queries and scaffolds have strictly zero representation in the candidate pool."""
        pool = pl.read_parquet(POOL_PATH)
        queries = pl.read_parquet(QUERIES_PATH)

        test_queries = queries.filter(pl.col("split") == "test")
        test_keys = set(test_queries["inchikey14"])
        pool_keys = set(pool["inchikey14"])

        overlap = test_keys.intersection(pool_keys)
        assert len(overlap) == 0, f"CRITICAL LEAKAGE: Fold 4 test query keys present in candidate pool: {overlap}"
