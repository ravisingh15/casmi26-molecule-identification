"""Automated Holdout Integrity & Dataset Specification Test Suite (Milestone 1).

Asserts:
1. 100% absence of Class 3 query structures (canonical InChIKey14) and exact monoisotopic
   masses (<= 1 ppm or <= 0.0001 Da) in data/curated/class3_candidate_pool.parquet.
2. Indexed Parquet format, 18-column schema, row ordering (query_id asc, is_truth desc),
   and rich positive truth / combinatorial decoy distribution in data/curated/class3_training_triples.parquet.
3. Zero data leakage across Murcko scaffold partitions (ScaffoldSplit.assert_disjoint) and zero
   test query leakage into training triples.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import polars as pl
import pytest
from rdkit import Chem

from casmi26.class3_harness import ScaffoldSplit, purge_candidate_pool
from casmi26.paths import REPO_ROOT

# File Paths
DATA_CURATED = REPO_ROOT / "data/curated"
CANDIDATE_POOL_PATH = DATA_CURATED / "class3_candidate_pool.parquet"
TRAINING_TRIPLES_PATH = DATA_CURATED / "class3_training_triples.parquet"
SCAFFOLD_QUERIES_PATH = DATA_CURATED / "class3_scaffold_queries.parquet"
STRUCTURES_PATH = REPO_ROOT / "benchmarks/structures.parquet"

MANDATORY_TRIPLES_COLUMNS = [
    "query_id",
    "candidate_inchikey14",
    "candidate_smiles",
    "is_truth",
    "parent_sid",
    "parent_similarity",
    "parent_rank",
    "n_parents_generating",
    "tanimoto_to_parent",
    "mass_delta",
    "n_steps",
    "mw",
    "clogp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "ring_count",
]


# ============================================================================
# Helper Functions
# ============================================================================

def _resolve_pool_cols(df: pl.DataFrame) -> Tuple[str, str]:
    """Resolve key and mass column names for candidate pool."""
    key_col = "inchikey14" if "inchikey14" in df.columns else ("key" if "key" in df.columns else None)
    mass_col = "monoisotopic_mass" if "monoisotopic_mass" in df.columns else ("mass" if "mass" in df.columns else None)
    if not key_col or not mass_col:
        raise ValueError(f"Pool missing key or mass column. Found columns: {df.columns}")
    return key_col, mass_col


# ============================================================================
# Tier 1: Candidate Pool Zero-Database-Prior Holdout Integrity
# ============================================================================

class TestCandidatePoolHoldoutIntegrity:
    """Assert 100% absence of truth structure and exact mass in candidate pool."""

    @pytest.mark.skipif(not CANDIDATE_POOL_PATH.is_file(), reason="Curated candidate pool not yet built")
    def test_candidate_pool_file_exists_and_valid(self):
        assert CANDIDATE_POOL_PATH.is_file(), f"Candidate pool not found at {CANDIDATE_POOL_PATH}"
        assert CANDIDATE_POOL_PATH.stat().st_size > 1024 * 1024, "Candidate pool suspiciously small (<1MB)"

        df = pl.read_parquet(CANDIDATE_POOL_PATH)
        assert len(df) >= 100000, f"Expected at least 100k candidates in pool, got {len(df)}"
        key_col, mass_col = _resolve_pool_cols(df)
        assert df[key_col].null_count() == 0, "Null keys found in candidate pool"
        assert df[mass_col].null_count() == 0, "Null masses found in candidate pool"

    @pytest.mark.skipif(not CANDIDATE_POOL_PATH.is_file(), reason="Curated candidate pool not yet built")
    def test_candidate_pool_zero_structure_leakage(self):
        """Verify 100% of curated Class 3 query InChIKey14s are absent from candidate pool."""
        queries = pl.read_parquet(SCAFFOLD_QUERIES_PATH)
        pool = pl.read_parquet(CANDIDATE_POOL_PATH)
        key_col, _ = _resolve_pool_cols(pool)

        query_keys = set(queries["inchikey14"])
        pool_keys = set(pool[key_col])

        leaked_keys = query_keys.intersection(pool_keys)
        assert len(leaked_keys) == 0, (
            f"Holdout integrity violated! {len(leaked_keys)} query structures found in candidate pool: "
            f"{list(leaked_keys)[:5]}"
        )

    @pytest.mark.skipif(not CANDIDATE_POOL_PATH.is_file(), reason="Curated candidate pool not yet built")
    def test_candidate_pool_zero_exact_mass_leakage(self):
        """Verify 100% of curated Class 3 query exact masses are absent from candidate pool."""
        queries = pl.read_parquet(SCAFFOLD_QUERIES_PATH)
        pool = pl.read_parquet(CANDIDATE_POOL_PATH)
        _, mass_col = _resolve_pool_cols(pool)

        query_masses = queries["neutral_mass"].to_numpy()
        pool_masses = pool[mass_col].to_numpy()

        sorted_pool_masses = np.sort(pool_masses)
        mass_violations = 0
        violating_queries = []

        for qm in query_masses:
            idx = np.searchsorted(sorted_pool_masses, qm)
            # Check adjacent pool masses
            min_idx = max(0, idx - 5)
            max_idx = min(len(sorted_pool_masses), idx + 5)
            adjacent = sorted_pool_masses[min_idx:max_idx]

            diffs = np.abs(adjacent - qm)
            ppms = (diffs / qm) * 1e6

            is_violation = (diffs <= 0.0001) | (ppms <= 1.0)
            if np.any(is_violation):
                mass_violations += 1
                violating_queries.append((qm, float(adjacent[np.argmin(diffs)])))

        assert mass_violations == 0, (
            f"Exact mass holdout integrity violated! {mass_violations} queries have exact mass matches in pool. "
            f"Sample collisions: {violating_queries[:5]}"
        )

    @pytest.mark.skipif(not CANDIDATE_POOL_PATH.is_file(), reason="Curated candidate pool not yet built")
    def test_candidate_pool_mass_sorted_and_monotonic(self):
        """Verify candidate pool is monotonically sorted by mass for O(log N) binary search."""
        pool = pl.read_parquet(CANDIDATE_POOL_PATH)
        _, mass_col = _resolve_pool_cols(pool)
        masses = pool[mass_col].to_numpy()
        assert np.all(np.diff(masses) >= 0), "Candidate pool masses are not monotonically sorted!"

    def test_purge_candidate_pool_logic_synthetic(self):
        """Synthetic unit test verifying purging logic on known edge cases."""
        synth_pool = pl.DataFrame({
            "key": ["KEY_KEEP_1", "KEY_PURGE_STR", "KEY_PURGE_MASS", "KEY_PURGE_PPM", "KEY_KEEP_2"],
            "mass": [150.0, 200.0, 300.0, 400.0001, 500.0],
            "smiles": ["C", "CC", "CCC", "CCCC", "CCCCC"],
        })
        holdout_keys = {"KEY_PURGE_STR"}
        holdout_masses = np.array([300.0, 400.0])  # 300.0 exact, 400.0 within 1 ppm

        purged = purge_candidate_pool(
            synth_pool,
            holdout_keys=holdout_keys,
            holdout_masses=holdout_masses,
            mass_tol_da=0.0001,
            mass_tol_ppm=1.0,
            key_col="key",
            mass_col="mass",
        )

        remaining_keys = purged["key"].to_list()
        assert "KEY_KEEP_1" in remaining_keys
        assert "KEY_KEEP_2" in remaining_keys
        assert "KEY_PURGE_STR" not in remaining_keys
        assert "KEY_PURGE_MASS" not in remaining_keys
        assert "KEY_PURGE_PPM" not in remaining_keys
        assert len(purged) == 2


# ============================================================================
# Tier 2: Curated Triples Schema, Row Ordering & Distribution Integrity
# ============================================================================

class TestClass3TrainingTriplesIntegrity:
    """Assert schema, sorting, and content distribution of curated training triples."""

    @pytest.mark.skipif(not TRAINING_TRIPLES_PATH.is_file(), reason="Training triples not yet built")
    def test_training_triples_file_exists(self):
        assert TRAINING_TRIPLES_PATH.is_file(), f"Training triples missing at {TRAINING_TRIPLES_PATH}"
        assert TRAINING_TRIPLES_PATH.stat().st_size > 10 * 1024, "Triples file suspiciously small (<10KB)"

    @pytest.mark.skipif(not TRAINING_TRIPLES_PATH.is_file(), reason="Training triples not yet built")
    def test_training_triples_schema_and_types(self):
        df = pl.read_parquet(TRAINING_TRIPLES_PATH)
        assert len(df) > 0, "Training triples parquet is empty"

        for col in MANDATORY_TRIPLES_COLUMNS:
            assert col in df.columns, f"Missing mandatory column '{col}' in triples parquet"
            assert df[col].null_count() == 0, f"Column '{col}' contains {df[col].null_count()} null values"

        assert df["is_truth"].dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64), "is_truth must be integer"
        unique_truth_vals = set(df["is_truth"].unique().to_list())
        assert unique_truth_vals.issubset({0, 1}), f"is_truth contains invalid values: {unique_truth_vals}"

    @pytest.mark.skipif(not TRAINING_TRIPLES_PATH.is_file(), reason="Training triples not yet built")
    def test_training_triples_row_ordering_and_indexing(self):
        """Assert triples are sorted by query_id ascending, is_truth descending."""
        df = pl.read_parquet(TRAINING_TRIPLES_PATH, columns=["query_id", "is_truth"])
        qids = df["query_id"].to_list()
        is_truths = df["is_truth"].to_list()

        # 1. Check query_id contiguous / ascending
        for i in range(len(qids) - 1):
            assert qids[i] <= qids[i + 1], (
                f"Triples not sorted by query_id ascending at row {i}: {qids[i]} > {qids[i+1]}"
            )

        # 2. Check is_truth descending within query_id
        for i in range(len(qids) - 1):
            if qids[i] == qids[i + 1]:
                assert is_truths[i] >= is_truths[i + 1], (
                    f"Triples not sorted by is_truth descending within query '{qids[i]}' at row {i}: "
                    f"truth={is_truths[i]} followed by truth={is_truths[i+1]}"
                )

    @pytest.mark.skipif(not TRAINING_TRIPLES_PATH.is_file(), reason="Training triples not yet built")
    def test_training_triples_truth_and_decoy_distribution(self):
        """Assert triples contain positive truths and decoys with high yield."""
        df = pl.read_parquet(TRAINING_TRIPLES_PATH, columns=["query_id", "is_truth"])
        n_truths = int((df["is_truth"] == 1).sum())
        n_decoys = int((df["is_truth"] == 0).sum())

        assert n_truths > 0, "Triples dataset contains zero positive truth examples (is_truth == 1)"
        assert n_decoys > 0, "Triples dataset contains zero combinatorial decoys (is_truth == 0)"

        # Check queries representation
        total_queries = df["query_id"].n_unique()
        truth_queries = df.filter(pl.col("is_truth") == 1)["query_id"].n_unique()
        yield_fraction = truth_queries / total_queries if total_queries > 0 else 0.0

        assert total_queries >= 50, f"Expected at least 50 distinct queries in triples, got {total_queries}"
        assert yield_fraction >= 0.70, (
            f"Derivable truth yield ({yield_fraction:.1%}) below 70% threshold. "
            f"Only {truth_queries}/{total_queries} queries have positive examples."
        )

        mean_decoys = n_decoys / total_queries
        assert mean_decoys >= 5.0, f"Expected at least 5 decoys per query on average, got {mean_decoys:.1f}"

    @pytest.mark.skipif(not TRAINING_TRIPLES_PATH.is_file(), reason="Training triples not yet built")
    def test_training_triples_no_duplicate_candidates_per_query(self):
        """Assert within each query, candidate InChIKey14s are unique."""
        df = pl.read_parquet(TRAINING_TRIPLES_PATH, columns=["query_id", "candidate_inchikey14"])
        dups = df.group_by(["query_id", "candidate_inchikey14"]).len().filter(pl.col("len") > 1)
        assert len(dups) == 0, f"Found {len(dups)} duplicate candidate keys within queries in triples"

    @pytest.mark.skipif(not TRAINING_TRIPLES_PATH.is_file(), reason="Training triples not yet built")
    def test_training_triples_feature_ranges_and_chemical_validity(self):
        """Assert feature domains and chemical validity of candidates."""
        df = pl.read_parquet(TRAINING_TRIPLES_PATH)
        ik14_pattern = re.compile(r"^[A-Z]{14}$")

        # Validate InChIKey14 format on sample
        sample_keys = df["candidate_inchikey14"].head(200).to_list()
        for k in sample_keys:
            assert ik14_pattern.match(k), f"Malformed InChIKey14: {k}"

        # Numerical bounds
        assert (df["parent_similarity"] >= 0.0).all() and (df["parent_similarity"] <= 1.0).all()
        assert (df["tanimoto_to_parent"] >= 0.0).all() and (df["tanimoto_to_parent"] <= 1.0).all()
        assert (df["mw"] > 0.0).all()
        assert (df["tpsa"] >= 0.0).all()
        assert (df["hbd"] >= 0).all()
        assert (df["hba"] >= 0).all()
        assert (df["rotatable_bonds"] >= 0).all()
        assert (df["ring_count"] >= 0).all()
        assert (df["parent_rank"] >= 1).all()
        assert (df["n_parents_generating"] >= 1).all()

        # Validate RDKit SMILES parsability on sample
        sample_smiles = df["candidate_smiles"].head(100).to_list()
        for s in sample_smiles:
            mol = Chem.MolFromSmiles(s)
            assert mol is not None, f"Unparseable candidate SMILES: {s}"


# ============================================================================
# Tier 3: Scaffold Partitioning & Zero Leakage Integrity
# ============================================================================

class TestScaffoldDisjointIntegrity:
    """Assert zero Murcko scaffold leakage between train and test partitions."""

    def test_scaffold_split_cohorts_disjoint(self):
        """Verify train and test query cohorts share zero scaffolds or scaffold groups."""
        queries = pl.read_parquet(SCAFFOLD_QUERIES_PATH)
        train_keys = queries.filter(pl.col("split") == "train")["inchikey14"].to_list()
        test_keys = queries.filter(pl.col("split") == "test")["inchikey14"].to_list()

        assert len(train_keys) > 0, "No train queries found"
        assert len(test_keys) > 0, "No test queries found"

        splitter = ScaffoldSplit(STRUCTURES_PATH)
        splitter.assert_disjoint(train_keys, test_keys)

    @pytest.mark.skipif(not TRAINING_TRIPLES_PATH.is_file(), reason="Training triples not yet built")
    def test_training_triples_zero_test_scaffold_leakage(self):
        """Verify queries in training triples have zero overlap with holdout test queries."""
        queries = pl.read_parquet(SCAFFOLD_QUERIES_PATH)
        triples = pl.read_parquet(TRAINING_TRIPLES_PATH, columns=["query_id"])

        test_qids = set(queries.filter(pl.col("split") == "test")["inchikey14"])
        triple_qids = set(triples["query_id"])

        leakage = triple_qids.intersection(test_qids)
        assert len(leakage) == 0, (
            f"Test leakage detected in training triples! {len(leakage)} holdout test queries found in "
            f"training triples: {list(leakage)[:5]}"
        )

        # Assert Murcko scaffold disjointness between triples queries and test queries
        splitter = ScaffoldSplit(STRUCTURES_PATH)
        splitter.assert_disjoint(list(triple_qids), list(test_qids))

    def test_scaffold_split_adversarial_leakage_detection(self):
        """Adversarial check: ScaffoldSplit.assert_disjoint must raise AssertionError on leakage."""
        splitter = ScaffoldSplit(STRUCTURES_PATH)
        caffeine_key = "RYYVLZVUVIJVGH"

        # 1. Identical key leakage
        with pytest.raises(AssertionError, match="Scaffold leakage detected"):
            splitter.assert_disjoint([caffeine_key], [caffeine_key])

        # 2. Distinct keys sharing same Murcko scaffold / group
        # Look up two distinct keys with same scaffold group from structures
        df = pl.read_parquet(
            STRUCTURES_PATH,
            columns=["inchikey14", "scaffold_group"]
        ).filter(pl.col("scaffold_group") == 1608)

        if len(df) >= 2:
            k1, k2 = df["inchikey14"][0], df["inchikey14"][1]
            with pytest.raises(AssertionError, match="Scaffold leakage detected|Scaffold group leakage detected"):
                splitter.assert_disjoint([k1], [k2])
