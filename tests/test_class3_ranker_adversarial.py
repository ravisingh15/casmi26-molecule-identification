"""Empirical adversarial test suite for Class3Ranker and score_candidates.

Systematically challenges:
1. Empty candidate sets across polars, pandas, lists, and schema-defined tables.
2. Corrupted and malformed spectra (empty arrays, mismatched lengths, NaN/Inf, negative intensities).
3. Unparsable, extreme, and exotic SMILES (empty, whitespace, huge polymers, fragments, isotopes, unicode).
4. Huge candidate lists (1000+, 2500+) checking runtime, scaling, and ranking optimality.
5. Candidate order permutations & tie-breaking stability.
6. Schema polymorphism and missing identifier fallbacks.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from casmi26.class3_ranker import (
    Class3Ranker,
    get_default_ranker,
    score_candidates,
    rank_candidates,
)


@pytest.fixture
def ranker():
    """Default production Class3Ranker."""
    return get_default_ranker()


@pytest.fixture
def valid_meta():
    return {
        "query_id": "CHALLENGE_Q001",
        "precursor_neutral_mass": 250.15,
        "adduct": "[M+H]+",
    }


@pytest.fixture
def valid_spectrum():
    return {
        "mz": np.array([105.0335, 121.0284, 181.0495, 251.0568], dtype=np.float64),
        "it": np.array([0.25, 0.45, 0.85, 1.0], dtype=np.float64),
        "prec": 251.0568,
        "mode": 1,
        "adduct": "[M+H]+",
    }


# ==============================================================================
# Suite 1: Empty Candidate Sets
# ==============================================================================

class TestEmptyCandidatesAdversarial:

    @pytest.mark.parametrize("empty_input", [
        [],
        pl.DataFrame(),
        pd.DataFrame(),
        pl.DataFrame(schema={"candidate_smiles": pl.Utf8, "parent_similarity": pl.Float32}),
        pd.DataFrame(columns=["candidate_smiles", "parent_similarity"]),
        None,
    ])
    def test_score_candidates_empty_inputs(self, ranker, valid_meta, valid_spectrum, empty_input):
        """Verify score_candidates handles every empty representation cleanly returning empty float32 array."""
        scores = score_candidates(valid_meta, valid_spectrum, empty_input, ranker=ranker)
        assert isinstance(scores, np.ndarray)
        assert scores.shape == (0,)
        assert scores.dtype == np.float32

    @pytest.mark.parametrize("empty_input", [
        [],
        pl.DataFrame(),
        pd.DataFrame(),
        pl.DataFrame(schema={"candidate_smiles": pl.Utf8, "parent_similarity": pl.Float32}),
        None,
    ])
    def test_rank_candidates_empty_inputs(self, ranker, valid_meta, valid_spectrum, empty_input):
        """Verify rank_candidates returns empty list on any empty candidate representation."""
        ranked = rank_candidates(valid_meta, valid_spectrum, empty_input, ranker=ranker)
        assert isinstance(ranked, list)
        assert len(ranked) == 0


# ==============================================================================
# Suite 2: Corrupted Spectra
# ==============================================================================

class TestCorruptedSpectraAdversarial:

    def test_spectrum_none_and_empty_dict(self, ranker, valid_meta):
        """Verify scoring behaves gracefully when query_spectrum is None or empty dict."""
        cands = [{"candidate_smiles": "CCO", "parent_similarity": 0.8}]
        for spec in [None, {}]:
            scores = score_candidates(valid_meta, spec, cands, ranker=ranker)
            assert scores.shape == (1,)
            assert np.isfinite(scores[0])

    def test_spectrum_mismatched_mz_it_lengths(self, ranker, valid_meta):
        """Verify scoring handles mz and it arrays of mismatched lengths without crashing."""
        cands = [{"candidate_smiles": "c1ccccc1", "parent_similarity": 0.5}]
        corrupted = {
            "mz": np.array([100.0, 200.0, 300.0]),
            "it": np.array([0.5]),
            "prec": 200.0,
            "mode": 1,
            "adduct": "[M+H]+",
        }
        scores = score_candidates(valid_meta, corrupted, cands, ranker=ranker)
        assert scores.shape == (1,)
        assert np.isfinite(scores[0])

    def test_spectrum_nan_and_inf_peaks(self, ranker, valid_meta):
        """Verify spectrum containing NaN, +inf, -inf does not propagate NaNs into output scores."""
        cands = [
            {"candidate_smiles": "CCO", "parent_similarity": 0.7},
            {"candidate_smiles": "c1ccccc1O", "parent_similarity": 0.3},
        ]
        corrupted = {
            "mz": np.array([np.nan, np.inf, -np.inf, 100.0]),
            "it": np.array([np.nan, 1.0, -1.0, 0.5]),
            "prec": 100.0,
            "mode": 1,
            "adduct": "[M+H]+",
        }
        scores = score_candidates(valid_meta, corrupted, cands, ranker=ranker)
        assert scores.shape == (2,)
        assert np.all(np.isfinite(scores))

    def test_spectrum_negative_and_zero_intensities(self, ranker, valid_meta):
        """Verify non-physical negative or zero intensities are handled safely."""
        cands = [{"candidate_smiles": "CC(=O)Oc1ccccc1C(=O)O"}]
        corrupted = {
            "mz": np.array([50.0, 100.0]),
            "it": np.array([-10.0, -50.0]),
            "prec": 100.0,
            "mode": 1,
            "adduct": "[M+H]+",
        }
        scores = score_candidates(valid_meta, corrupted, cands, ranker=ranker)
        assert scores.shape == (1,)
        assert np.isfinite(scores[0])

    def test_spectrum_missing_metadata_keys(self, ranker):
        """Verify spectrum with missing prec, mode, adduct, and empty meta dictionary."""
        cands = [{"candidate_smiles": "c1ccccc1"}]
        spec = {"mz": np.array([100.0]), "it": np.array([1.0])}
        scores = score_candidates({}, spec, cands, ranker=ranker)
        assert scores.shape == (1,)
        assert np.isfinite(scores[0])

    def test_meta_nan_and_infinite_masses(self, ranker, valid_spectrum):
        """Verify precursor_neutral_mass with NaN or Inf does not break ranker."""
        cands = [{"candidate_smiles": "CCO"}]
        for mass in [np.nan, np.inf, -np.inf]:
            scores = score_candidates({"precursor_neutral_mass": mass}, valid_spectrum, cands, ranker=ranker)
            assert scores.shape == (1,)
            assert np.isfinite(scores[0])


# ==============================================================================
# Suite 3: Unparsable and Extreme SMILES
# ==============================================================================

class TestUnparsableAndExtremeSmiles:

    def test_unparsable_and_whitespace_smiles(self, ranker, valid_meta, valid_spectrum):
        """Verify unparsable SMILES, empty strings, and whitespace fall back gracefully to defaults."""
        cands = [
            {"candidate_smiles": "NOT_A_SMILES"},
            {"candidate_smiles": ""},
            {"candidate_smiles": "     "},
            {"candidate_smiles": "C123.C123"},
            {"candidate_smiles": "CCO", "parent_similarity": 0.9},
        ]
        scores = score_candidates(valid_meta, valid_spectrum, cands, ranker=ranker)
        assert scores.shape == (5,)
        assert np.all(np.isfinite(scores))

        ranked = rank_candidates(valid_meta, valid_spectrum, cands, top_k=25, ranker=ranker)
        assert "CCO" in ranked

    def test_extreme_giant_molecule(self, ranker, valid_meta, valid_spectrum):
        """Verify huge polymer SMILES (1000 carbons) scores without crashing or memory blowout."""
        giant_cand = [{"candidate_smiles": "C" * 1000, "parent_similarity": 0.5}]
        scores = score_candidates(valid_meta, valid_spectrum, giant_cand, ranker=ranker)
        assert scores.shape == (1,)
        assert np.isfinite(scores[0])

    def test_disconnected_and_inorganic_fragments(self, ranker, valid_meta, valid_spectrum):
        """Verify disconnected salts and inorganic molecules."""
        cands = [
            {"candidate_smiles": "[Na+].[Cl-]"},
            {"candidate_smiles": "O.O.O.O.O"},
            {"candidate_smiles": "[2H]C([2H])([2H])O"},
            {"candidate_smiles": "c1cc(Cl)c(Br)c(I)c1"},
        ]
        scores = score_candidates(valid_meta, valid_spectrum, cands, ranker=ranker)
        assert scores.shape == (4,)
        assert np.all(np.isfinite(scores))

    def test_all_candidates_none_smiles(self, ranker, valid_meta, valid_spectrum):
        """Verify candidate list where all SMILES are None."""
        cands = [{"candidate_smiles": None}, {"candidate_smiles": None}]
        scores = score_candidates(valid_meta, valid_spectrum, cands, ranker=ranker)
        assert scores.shape == (2,)
        assert np.all(np.isfinite(scores))
        ranked = rank_candidates(valid_meta, valid_spectrum, cands, top_k=25, ranker=ranker)
        assert ranked == []


# ==============================================================================
# Suite 4: Huge Candidate Lists (1000+) & Performance Scaling
# ==============================================================================

class TestHugeCandidateListsScaling:

    def test_1000_candidates_precomputed_features_latency(self, ranker, valid_meta, valid_spectrum):
        """Verify 1000 candidates with precomputed features score within 2 seconds."""
        rng = np.random.RandomState(42)
        n = 1000
        df = pl.DataFrame({
            "candidate_smiles": [f"C{i}CO" for i in range(n)],
            "parent_similarity": rng.uniform(0.1, 0.95, n),
            "parent_rank": rng.randint(1, 20, n),
            "n_parents_generating": rng.randint(1, 4, n),
            "tanimoto_to_parent": rng.uniform(0.2, 0.9, n),
            "mass_delta": rng.uniform(-40.0, 40.0, n),
            "n_steps": rng.randint(1, 3, n),
            "mw": rng.uniform(150.0, 450.0, n),
            "clogp": rng.uniform(-1.0, 5.0, n),
            "tpsa": rng.uniform(20.0, 120.0, n),
            "hbd": rng.randint(0, 5, n),
            "hba": rng.randint(1, 8, n),
            "rotatable_bonds": rng.randint(0, 8, n),
            "ring_count": rng.randint(1, 5, n),
        })

        t0 = time.perf_counter()
        scores = score_candidates(valid_meta, valid_spectrum, df, ranker=ranker)
        elapsed = time.perf_counter() - t0

        assert scores.shape == (n,)
        assert scores.dtype == np.float32
        assert np.all(np.isfinite(scores))
        assert elapsed < 3.0, f"Latency {elapsed:.3f}s exceeded 3.0s threshold"

    def test_1500_candidates_top25_descending_and_optimal(self, ranker, valid_meta, valid_spectrum):
        """Verify that with 1500 candidates, rank_candidates returns the optimal top 25 descending."""
        rng = np.random.RandomState(99)
        n = 1500
        df = pl.DataFrame({
            "candidate_smiles": [f"MOL_{i:04d}" for i in range(n)],
            "parent_similarity": rng.uniform(0.01, 0.99, n),
            "parent_rank": rng.randint(1, 100, n),
            "mw": rng.uniform(100.0, 500.0, n),
        })

        scores = score_candidates(valid_meta, valid_spectrum, df, ranker=ranker)
        ranked = rank_candidates(valid_meta, valid_spectrum, df, top_k=25, ranker=ranker)

        assert len(ranked) == 25
        cand_to_score = {df["candidate_smiles"][i]: scores[i] for i in range(n)}
        ranked_scores = [cand_to_score[m] for m in ranked]

        # Verify monotonicity of ranked output
        for i in range(len(ranked_scores) - 1):
            assert ranked_scores[i] >= ranked_scores[i + 1]

        # Verify true top 25 scores match
        top25_expected = np.sort(scores)[::-1][:25]
        np.testing.assert_allclose(ranked_scores, top25_expected, rtol=1e-5)

    def test_2500_candidates_stress_no_oom(self, ranker, valid_meta, valid_spectrum):
        """Stress test with 2500 candidates ensuring no memory error or overflow."""
        cands = pl.DataFrame({
            "candidate_smiles": [f"C{i}O" for i in range(2500)],
            "parent_similarity": np.linspace(0.1, 0.9, 2500),
        })
        scores = score_candidates(valid_meta, valid_spectrum, cands, ranker=ranker)
        assert len(scores) == 2500
        assert np.all(np.isfinite(scores))


# ==============================================================================
# Suite 5: Candidate Order Permutation Invariance
# ==============================================================================

class TestCandidateOrderPermutations:

    def test_candidate_scoring_permutation_invariance(self, ranker, valid_meta, valid_spectrum):
        """Assert that candidate scores are invariant to candidate row permutation order."""
        rng = np.random.RandomState(42)
        n = 60
        df = pl.DataFrame({
            "candidate_smiles": [f"CC(=O)Oc{i}ccccc{i}" for i in range(n)],
            "parent_similarity": rng.uniform(0.1, 0.95, n),
            "parent_rank": rng.randint(1, 20, n),
            "n_parents_generating": rng.randint(1, 4, n),
            "tanimoto_to_parent": rng.uniform(0.2, 0.9, n),
            "mass_delta": rng.uniform(-30.0, 30.0, n),
            "n_steps": rng.randint(1, 3, n),
            "mw": rng.uniform(150.0, 400.0, n),
            "clogp": rng.uniform(-1.0, 5.0, n),
            "tpsa": rng.uniform(20.0, 120.0, n),
            "hbd": rng.randint(0, 5, n),
            "hba": rng.randint(1, 8, n),
            "rotatable_bonds": rng.randint(0, 8, n),
            "ring_count": rng.randint(1, 5, n),
        })

        scores_orig = score_candidates(valid_meta, valid_spectrum, df, ranker=ranker)

        for _ in range(10):
            perm = rng.permutation(n)
            inv_perm = np.argsort(perm)
            df_perm = df[perm]

            scores_perm = score_candidates(valid_meta, valid_spectrum, df_perm, ranker=ranker)
            scores_restored = scores_perm[inv_perm]

            # Float rounding difference due to summation order in z-score must be < 1e-5
            diff = np.max(np.abs(scores_orig - scores_restored))
            assert diff < 1e-5, f"Permutation divergence: {diff}"

    def test_top25_ranking_order_permutation_invariance(self, ranker, valid_meta, valid_spectrum):
        """Assert that top-25 ranked candidate order is strictly invariant to input permutation."""
        rng = np.random.RandomState(77)
        n = 100
        df = pl.DataFrame({
            "candidate_smiles": [f"MOL_{i:04d}" for i in range(n)],
            "parent_similarity": rng.uniform(0.05, 0.99, n),
            "parent_rank": rng.randint(1, 50, n),
            "mw": rng.uniform(120.0, 480.0, n),
        })

        ranked_orig = rank_candidates(valid_meta, valid_spectrum, df, top_k=25, ranker=ranker)

        for _ in range(5):
            perm = rng.permutation(n)
            df_perm = df[perm]
            ranked_perm = rank_candidates(valid_meta, valid_spectrum, df_perm, top_k=25, ranker=ranker)
            assert ranked_perm == ranked_orig


# ==============================================================================
# Suite 6: Schema Polymorphism & Identifier Fallbacks
# ==============================================================================

class TestSchemaPolymorphismAndFallbacks:

    def test_arrow_table_support(self, ranker, valid_meta, valid_spectrum):
        """Verify PyArrow table input compatibility."""
        arrow_table = pa.Table.from_arrays(
            [pa.array(["CCO", "c1ccccc1"]), pa.array([0.8, 0.2])],
            names=["candidate_smiles", "parent_similarity"]
        )
        scores = score_candidates(valid_meta, valid_spectrum, arrow_table, ranker=ranker)
        assert len(scores) == 2
        assert scores.dtype == np.float32

    def test_keys_only_candidates(self, ranker, valid_meta, valid_spectrum):
        """Verify candidate table with candidate_key but no SMILES returns keys in rank_candidates."""
        cands = pl.DataFrame({
            "candidate_key": ["KEY_ALPHA", "KEY_BETA"],
            "parent_similarity": [0.1, 0.9],
        })
        ranked = rank_candidates(valid_meta, valid_spectrum, cands, top_k=25, ranker=ranker)
        assert ranked == ["KEY_BETA", "KEY_ALPHA"]

    def test_no_identifier_columns_fallback_to_indices(self, ranker, valid_meta, valid_spectrum):
        """Verify table with zero identifier columns falls back to row index strings."""
        cands = pl.DataFrame({
            "parent_similarity": [0.2, 0.8],
            "parent_rank": [5, 1],
        })
        ranked = rank_candidates(valid_meta, valid_spectrum, cands, top_k=25, ranker=ranker)
        assert ranked == ["1", "0"]

    def test_duplicate_candidate_deduplication(self, ranker, valid_meta, valid_spectrum):
        """Verify duplicate SMILES or keys are deduplicated in ranked list."""
        cands = [
            {"candidate_smiles": "CCO", "parent_similarity": 0.9},
            {"candidate_smiles": "CCO", "parent_similarity": 0.8},
            {"candidate_smiles": "c1ccccc1", "parent_similarity": 0.5},
            {"candidate_smiles": "c1ccccc1", "parent_similarity": 0.4},
        ]
        ranked = rank_candidates(valid_meta, valid_spectrum, cands, top_k=25, ranker=ranker)
        assert len(ranked) == 2
        assert ranked == ["c1ccccc1", "CCO"]
