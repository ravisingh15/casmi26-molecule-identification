"""Unit test suite for Class 3 Ranker and Inference Interface Contract.

Tests:
1. Interface Contract conformance for score_candidates (exact signature, return types, shapes).
2. Input type polymorphism (pl.DataFrame, pd.DataFrame, list[dict]).
3. Boundary & Corner Cases (empty candidate sets, single candidate, empty spectrum, single peak).
4. Candidate Schema Compatibility (curated triples, main_candidates, pubchem_candidates, raw SMILES).
5. NaN Resilience & Graceful Default Imputation.
6. Deterministic Prediction & Monotonic Ranking.
7. Artifact Packaging & Metadata Conformance.
8. Round-trip serialization & Default artifact integration.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor

from casmi26.class3_ranker import (
    Class3Ranker,
    compute_neural_scores,
    compute_physics_scores,
    extract_candidate_features,
    get_default_ranker,
    normalize_candidates_table,
    rank_candidates,
    score_candidates,
)
from casmi26.paths import ARTIFACTS_DIR, BENCHMARKS_DIR, DATA_DIR


# ==============================================================================
# Fixtures
# ==============================================================================

@pytest.fixture
def mock_ranker():
    """Create a trained lightweight HistGradientBoostingRegressor ranker."""
    X = np.array([
        [0.9, 1.0, 3.0, 0.8, 0.0, 1.0, 180.0, 1.5, 60.0, 1.0, 3.0, 2.0, 1.0, 0.9, 5.0],
        [0.5, 3.0, 1.0, 0.5, 0.0, 1.0, 200.0, 2.0, 70.0, 2.0, 4.0, 3.0, 2.0, 0.4, 2.0],
        [0.2, 8.0, 1.0, 0.2, 14.0, 2.0, 220.0, 2.5, 80.0, 3.0, 5.0, 4.0, 2.0, 0.1, 0.0],
        [0.0, 20.0, 1.0, 0.1, 28.0, 2.0, 250.0, 3.0, 90.0, 4.0, 6.0, 5.0, 3.0, 0.0, 0.0],
    ], dtype=np.float32)
    y = np.array([1.0, 0.5, 0.1, 0.0], dtype=np.float32)
    model = HistGradientBoostingRegressor(max_iter=20, min_samples_leaf=1, random_state=42)
    model.fit(X, y)
    return Class3Ranker(model_or_dir=model)


@pytest.fixture
def standard_spectrum():
    return {
        "mz": np.array([121.0284, 137.0233, 163.0390, 181.0495], dtype=np.float64),
        "it": np.array([0.45, 0.20, 0.85, 1.0], dtype=np.float64),
        "prec": 181.0495,
        "mode": 1,
        "adduct": "[M+H]+",
    }


@pytest.fixture
def standard_meta():
    return {
        "query_id": "test_query_001",
        "precursor_neutral_mass": 180.0422,
        "adduct": "[M+H]+",
    }


# ==============================================================================
# Suite 1: Interface Contract Conformance & Polymorphism
# ==============================================================================

class TestContractConformance:

    def test_score_candidates_signature(self):
        """Asserts score_candidates signature exactly matches PROJECT.md."""
        sig = inspect.signature(score_candidates)
        params = list(sig.parameters.keys())
        assert params[0] == "query_meta"
        assert params[1] == "query_spectrum"
        assert params[2] == "candidates_df"

    def test_score_candidates_polars_df_input(self, mock_ranker, standard_meta, standard_spectrum):
        candidates = pl.DataFrame([
            {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "similarity": 0.85, "rank": 1},
            {"smiles": "c1ccccc1", "similarity": 0.40, "rank": 3},
        ])
        scores = score_candidates(standard_meta, standard_spectrum, candidates, ranker=mock_ranker)
        assert isinstance(scores, np.ndarray)
        assert scores.ndim == 1
        assert scores.shape == (2,)
        assert scores.dtype == np.float32

    def test_score_candidates_pandas_df_input(self, mock_ranker, standard_meta, standard_spectrum):
        candidates = pd.DataFrame([
            {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "similarity": 0.85, "rank": 1},
            {"smiles": "c1ccccc1", "similarity": 0.40, "rank": 3},
        ])
        scores = score_candidates(standard_meta, standard_spectrum, candidates, ranker=mock_ranker)
        assert isinstance(scores, np.ndarray)
        assert scores.shape == (2,)

    def test_score_candidates_list_of_dicts_input(self, mock_ranker, standard_meta, standard_spectrum):
        candidates = [
            {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "similarity": 0.85, "rank": 1},
            {"smiles": "c1ccccc1", "similarity": 0.40, "rank": 3},
        ]
        scores = score_candidates(standard_meta, standard_spectrum, candidates, ranker=mock_ranker)
        assert isinstance(scores, np.ndarray)
        assert scores.shape == (2,)

    def test_score_candidates_empty_candidates(self, mock_ranker, standard_meta, standard_spectrum):
        scores = score_candidates(standard_meta, standard_spectrum, [], ranker=mock_ranker)
        assert isinstance(scores, np.ndarray)
        assert scores.shape == (0,)
        assert scores.dtype == np.float32

        # Empty polars dataframe
        scores_pl = score_candidates(standard_meta, standard_spectrum, pl.DataFrame(), ranker=mock_ranker)
        assert scores_pl.shape == (0,)

    def test_score_candidates_single_candidate(self, mock_ranker, standard_meta, standard_spectrum):
        candidates = [{"smiles": "CC(=O)Oc1ccccc1C(=O)O"}]
        scores = score_candidates(standard_meta, standard_spectrum, candidates, ranker=mock_ranker)
        assert scores.shape == (1,)
        assert np.isfinite(scores[0])

    def test_score_candidates_order_preservation(self, mock_ranker, standard_meta, standard_spectrum):
        candidates = [
            {"smiles": "CCO", "similarity": 0.1, "rank": 10},
            {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "similarity": 0.9, "rank": 1},
        ]
        scores = score_candidates(standard_meta, standard_spectrum, candidates, ranker=mock_ranker)
        assert scores[1] > scores[0]


# ==============================================================================
# Suite 2: Query Spectrum Robustness
# ==============================================================================

class TestQuerySpectrumHandling:

    def test_empty_peaks_spectrum(self, mock_ranker, standard_meta):
        empty_spec = {
            "mz": np.array([], dtype=np.float64),
            "it": np.array([], dtype=np.float64),
            "prec": 200.0,
            "mode": 1,
            "adduct": "[M+H]+",
        }
        candidates = [{"smiles": "c1ccccc1"}]
        scores = score_candidates(standard_meta, empty_spec, candidates, ranker=mock_ranker)
        assert scores.shape == (1,)
        assert np.isfinite(scores[0])

    def test_single_peak_spectrum(self, mock_ranker, standard_meta):
        single_spec = {
            "mz": np.array([100.0]),
            "it": np.array([1.0]),
            "prec": 100.0,
            "mode": 1,
            "adduct": "[M+H]+",
        }
        candidates = [{"smiles": "CCO"}]
        scores = score_candidates(standard_meta, single_spec, candidates, ranker=mock_ranker)
        assert scores.shape == (1,)
        assert np.isfinite(scores[0])

    def test_string_ionization_mode(self, mock_ranker, standard_meta):
        spec = {
            "mz": np.array([100.0]),
            "it": np.array([1.0]),
            "prec": 100.0,
            "mode": "positive",
            "adduct": "[M+H]+",
        }
        scores = score_candidates(standard_meta, spec, [{"smiles": "CCO"}], ranker=mock_ranker)
        assert len(scores) == 1

    def test_unsupported_adduct_graceful_fallback(self, mock_ranker, standard_meta):
        spec = {
            "mz": np.array([100.0]),
            "it": np.array([1.0]),
            "prec": 100.0,
            "mode": 1,
            "adduct": "[UNKNOWN_ADDUCT]+",
        }
        scores = score_candidates(standard_meta, spec, [{"smiles": "CCO"}], ranker=mock_ranker)
        assert len(scores) == 1
        assert np.isfinite(scores[0])


# ==============================================================================
# Suite 3: Candidate Schema Compatibility
# ==============================================================================

class TestCandidateSchemaCompatibility:

    def test_triples_parquet_schema_compatibility(self, mock_ranker, standard_meta, standard_spectrum):
        triples_path = DATA_DIR / "curated" / "class3_training_triples.parquet"
        if triples_path.is_file():
            df_triples = pl.read_parquet(triples_path).head(10)
            scores = score_candidates(standard_meta, standard_spectrum, df_triples, ranker=mock_ranker)
            assert scores.shape == (10,)
            assert np.all(np.isfinite(scores))

    def test_main_candidates_parquet_schema_compatibility(self, mock_ranker, standard_meta, standard_spectrum):
        main_path = BENCHMARKS_DIR / "main_candidates.parquet"
        if main_path.is_file():
            df_main = pl.read_parquet(main_path).filter(
                pl.col("scenario") == "structure_removed_from_pool"
            ).head(15)
            scores = score_candidates(standard_meta, standard_spectrum, df_main, ranker=mock_ranker)
            assert scores.shape == (15,)
            assert np.all(np.isfinite(scores))

    def test_pubchem_candidates_parquet_schema_compatibility(self, mock_ranker, standard_meta, standard_spectrum):
        pc_path = BENCHMARKS_DIR / "pubchem_candidates.parquet"
        if pc_path.is_file():
            df_pc = pl.read_parquet(pc_path).head(10)
            scores = score_candidates(standard_meta, standard_spectrum, df_pc, ranker=mock_ranker)
            assert scores.shape == (10,)
            assert np.all(np.isfinite(scores))

    def test_raw_smiles_without_precomputed_features(self, mock_ranker, standard_meta, standard_spectrum):
        candidates = [
            {"smiles": "CC(=O)Oc1ccccc1C(=O)O"},
            {"smiles": "c1ccccc1O"},
            {"smiles": "CCO"},
        ]
        scores = score_candidates(standard_meta, standard_spectrum, candidates, ranker=mock_ranker)
        assert scores.shape == (3,)
        assert np.all(np.isfinite(scores))

    def test_invalid_smiles_handling(self, mock_ranker, standard_meta, standard_spectrum):
        candidates = [
            {"smiles": "CC(=O)Oc1ccccc1C(=O)O"},
            {"smiles": "NOT_A_VALID_SMILES_STRING"},
        ]
        scores = score_candidates(standard_meta, standard_spectrum, candidates, ranker=mock_ranker)
        assert scores.shape == (2,)
        assert np.all(np.isfinite(scores))


# ==============================================================================
# Suite 4: NaN Handling & Ranking Determinism
# ==============================================================================

class TestModelPredictionAndNaNResilience:

    def test_all_features_missing(self, mock_ranker, standard_meta, standard_spectrum):
        candidates = [{"arbitrary_column": 123}]
        scores = score_candidates(standard_meta, standard_spectrum, candidates, ranker=mock_ranker)
        assert scores.shape == (1,)
        assert np.isfinite(scores[0])

    def test_partial_features_nan(self, mock_ranker, standard_meta, standard_spectrum):
        candidates = pl.DataFrame([
            {"similarity": None, "rank": 1, "smiles": "CCO"},
            {"similarity": 0.8, "rank": None, "smiles": "CCO"},
        ])
        scores = score_candidates(standard_meta, standard_spectrum, candidates, ranker=mock_ranker)
        assert scores.shape == (2,)
        assert np.all(np.isfinite(scores))

    def test_deterministic_scoring(self, mock_ranker, standard_meta, standard_spectrum):
        candidates = [
            {"smiles": "CC(=O)Oc1ccccc1C(=O)O", "similarity": 0.8},
            {"smiles": "c1ccccc1", "similarity": 0.4},
        ]
        s1 = score_candidates(standard_meta, standard_spectrum, candidates, ranker=mock_ranker)
        s2 = score_candidates(standard_meta, standard_spectrum, candidates, ranker=mock_ranker)
        np.testing.assert_array_equal(s1, s2)

    def test_rank_candidates_top25_cap(self, mock_ranker, standard_meta, standard_spectrum):
        # 40 candidates
        candidates = [{"smiles": f"C{'C' * i}O", "similarity": float(i) / 40.0} for i in range(40)]
        ranked = rank_candidates(standard_meta, standard_spectrum, candidates, top_k=25, ranker=mock_ranker)
        assert len(ranked) == 25
        assert len(set(ranked)) == 25  # deduplicated

    def test_rank_candidates_fewer_than_25(self, mock_ranker, standard_meta, standard_spectrum):
        candidates = [{"smiles": "CC(=O)Oc1ccccc1C(=O)O"}, {"smiles": "c1ccccc1"}]
        ranked = rank_candidates(standard_meta, standard_spectrum, candidates, top_k=25, ranker=mock_ranker)
        assert len(ranked) == 2

    def test_unresolvable_candidate_keys_sparse(self, mock_ranker, standard_meta, standard_spectrum):
        candidates = pl.DataFrame([
            {"candidate_key": "UNKNOWNKEY0001", "ranker_score": 0.8, "rank": 1},
            {"candidate_key": "UNKNOWNKEY0002", "ranker_score": 0.2, "rank": 5},
        ])
        scores = score_candidates(standard_meta, standard_spectrum, candidates, ranker=mock_ranker)
        assert len(scores) == 2
        assert np.all(np.isfinite(scores))

    def test_random_nan_injection_in_features(self, mock_ranker, standard_meta, standard_spectrum):
        candidates = pl.DataFrame([
            {"smiles": "CCO", "similarity": np.nan, "rank": 1},
            {"smiles": None, "similarity": 0.5, "rank": np.nan},
            {"smiles": "c1ccccc1", "similarity": np.nan, "rank": np.nan},
        ])
        scores = score_candidates(standard_meta, standard_spectrum, candidates, ranker=mock_ranker)
        assert len(scores) == 3
        assert np.all(np.isfinite(scores))

    def test_rank_candidates_deduplication(self, mock_ranker, standard_meta, standard_spectrum):
        candidates = [
            {"smiles": "c1ccccc1", "similarity": 0.9},
            {"smiles": "c1ccccc1", "similarity": 0.8},
            {"smiles": "CCO", "similarity": 0.5},
        ]
        ranked = rank_candidates(standard_meta, standard_spectrum, candidates, top_k=25, ranker=mock_ranker)
        assert len(ranked) == 2
        assert ranked == ["c1ccccc1", "CCO"]


# ==============================================================================
# Suite 5: Artifact Packaging & Round-Trip Tests
# ==============================================================================

class TestArtifactPackaging:

    def test_artifact_specification_format(self, tmp_path):
        """Asserts artifact directory format matches required specifications."""
        import joblib
        model = HistGradientBoostingRegressor(max_iter=5, random_state=42)
        model.fit(np.zeros((5, 15)), np.zeros(5))
        joblib.dump(model, tmp_path / "model.joblib")

        features = ["f1", "f2", "f3"]
        (tmp_path / "feature_names.json").write_text(json.dumps(features))

        metadata = {
            "model_type": "HistGradientBoostingRegressor",
            "version": "1.0.0",
            "features": features,
            "feature_defaults": {"f1": 0.0, "f2": 1.0, "f3": 0.0},
            "validation_metrics": {"mrr_25": 0.45, "top_1": 0.35},
        }
        (tmp_path / "metadata.json").write_text(json.dumps(metadata))

        # Verify ranker loads artifact directory cleanly
        ranker = Class3Ranker(model_or_dir=tmp_path)
        assert ranker.feature_names == features
        assert ranker.metadata["version"] == "1.0.0"

    def test_default_ranker_artifact_load(self):
        """Verify that default artifacts in artifacts/class3_ranker load and predict."""
        ranker = get_default_ranker()
        assert ranker.model is not None
        assert isinstance(ranker.feature_names, list)
        assert len(ranker.feature_names) > 0
        assert "feature_defaults" in ranker.metadata

    def test_ranker_save_and_load_roundtrip(self, mock_ranker, tmp_path):
        """Verify save_model and load_model roundtrip."""
        save_dir = tmp_path / "saved_ranker"
        mock_ranker.save_model(save_dir)

        assert (save_dir / "model.joblib").is_file()
        assert (save_dir / "feature_names.json").is_file()
        assert (save_dir / "metadata.json").is_file()

        reloaded = Class3Ranker.load_model(save_dir)
        assert reloaded.feature_names == mock_ranker.feature_names

    def test_ranker_instance_methods(self, mock_ranker, standard_meta, standard_spectrum):
        """Verify ranker.score_candidates and ranker.rank_candidates methods."""
        candidates = [{"smiles": "c1ccccc1", "similarity": 0.5}]
        scores = mock_ranker.score_candidates(standard_meta, standard_spectrum, candidates)
        assert scores.shape == (1,)
        ranked = mock_ranker.rank_candidates(standard_meta, standard_spectrum, candidates)
        assert ranked == ["c1ccccc1"]

    def test_neural_and_physics_fallbacks(self):
        """Verify fallback behavior for neural and physics scorers on empty spectrum."""
        empty_spec = {"mz": np.array([]), "it": np.array([])}
        phys = compute_physics_scores(empty_spec, ["CCO"], default_val=0.0)
        assert len(phys) == 1 and phys[0] == 0.0

        neural = compute_neural_scores(empty_spec, ["CCO"], default_val=-10.0)
        assert len(neural) == 1 and neural[0] == -10.0
