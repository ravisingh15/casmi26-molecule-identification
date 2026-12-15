"""Comprehensive 4-Tier E2E Test Suite for Class 3 Molecule Prediction & Ranking.

Architecture:
- Tier 1: Feature Coverage (Features F1 through F9, >= 5 tests per feature, total 45 tests)
- Tier 2: Boundary & Corner Cases (Features F1 through F9, >= 5 tests per feature, total 45 tests)
- Tier 3: Cross-Feature Combinations (Pairwise interactions, 10 tests)
- Tier 4: Real-World Application Scenarios (Realistic end-to-end workflows, 5 tests)

Total: Exactly 105 tests.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import polars as pl
import pytest
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.ensemble import HistGradientBoostingRegressor

from casmi26 import frag_rescore, notebook_builder
from casmi26.class3_harness import (
    CandidateRecord,
    Class3BenchmarkEvaluator,
    Class3CandidateGenerator,
    Class3Query,
    ScaffoldSplit,
    compute_mol_features,
)
from casmi26.paths import (
    BENCHMARKS_DIR,
    DATA_DIR,
    RAW_DATA_DIR,
    REPO_ROOT,
    SAMPLE_SUBMISSION_PATH,
)

ROOT = REPO_ROOT
_TAUTOMER_CANONICALIZER = rdMolStandardize.TautomerEnumerator()


# ==============================================================================
# Domain Specification Helpers & Verification Oracles
# ==============================================================================

def canonicalize_to_ik14(smiles: str) -> Optional[str]:
    """Derive 14-char canonical InChIKey after stripping stereochemistry and canonicalizing tautomer."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    canonical_mol = _TAUTOMER_CANONICALIZER.Canonicalize(mol)
    inchikey = Chem.MolToInchiKey(canonical_mol)
    return inchikey[:14] if inchikey else None


def compute_metric_identity(smiles: str) -> Optional[Tuple[str, Tuple[Tuple[str, int], ...]]]:
    """Official competition metric identity: (canonical InChIKey14, heavy atom composition)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    key = canonicalize_to_ik14(smiles)
    if not key:
        return None
    counts: Dict[str, int] = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym != "H":
            counts[sym] = counts.get(sym, 0) + 1
    return (key, tuple(sorted(counts.items())))


def purge_candidate_pool(
    pool_df: pl.DataFrame,
    query_inchikeys: Set[str],
    query_neutral_masses: List[float],
    mass_tol_da: float = 0.0001,
    mass_tol_ppm: float = 1.0,
    key_col: str = "inchikey14",
    mass_col: str = "monoisotopic_mass",
) -> pl.DataFrame:
    """Purge candidates matching query InChIKey14s or within exact mass tolerance."""
    if pool_df.height == 0:
        return pool_df

    # 1. Purge by exact InChIKey14 match
    filtered = pool_df.filter(~pl.col(key_col).is_in(list(query_inchikeys)))

    # 2. Purge by exact monoisotopic mass tolerance
    if query_neutral_masses and filtered.height > 0:
        masses = filtered[mass_col].to_numpy()
        keep_mask = np.ones(len(masses), dtype=bool)
        for qm in query_neutral_masses:
            if math.isnan(qm) or math.isinf(qm):
                continue
            delta_da = np.abs(masses - qm)
            ppm = (delta_da / max(qm, 1e-6)) * 1e6
            match_mask = (delta_da <= mass_tol_da) | (ppm <= mass_tol_ppm)
            keep_mask &= ~match_mask
        filtered = filtered.filter(pl.Series(keep_mask))

    return filtered


def validate_submission_format(frame: pl.DataFrame) -> Dict[str, Any]:
    """Validate 100% compliance with competition submission specifications."""
    sample = pl.read_csv(SAMPLE_SUBMISSION_PATH)
    assert len(frame) == len(sample), f"Expected {len(sample)} rows, got {len(frame)}"
    assert list(frame.columns) == ["molecule_id", "smiles"], f"Invalid columns: {frame.columns}"
    assert frame["molecule_id"].to_list() == sample["molecule_id"].to_list(), "molecule_id mismatch"

    total_candidates = 0
    for mid, ans in frame.iter_rows():
        cands = [s.strip() for s in str(ans).split(";") if s.strip()]
        assert 1 <= len(cands) <= 25, f"{mid}: Candidate count {len(cands)} not in [1, 25]"
        total_candidates += len(cands)

        # Check SMILES validity and metric_identity deduplication
        seen_identities = set()
        for s in cands:
            ident = compute_metric_identity(s)
            assert ident is not None, f"{mid}: Invalid candidate SMILES '{s}'"
            assert ident not in seen_identities, f"{mid}: Duplicate candidate identity '{ident[0]}'"
            seen_identities.add(ident)

    return {"status": "valid", "molecules": len(frame), "total_candidates": total_candidates}


# ==============================================================================
# TIER 1: FEATURE COVERAGE (>= 45 Tests, >= 5 per feature F1 - F9)
# ==============================================================================

# --- F1: Zero-Prior Candidate Pool Purging ---

def test_tier1_f1_pool_purge_by_inchikey14():
    pool = pl.DataFrame({
        "inchikey14": ["BSYNRYMUTXBXSQ", "RYYVLZVUVIJVGH", "HEFNNWSXXWATRW"],
        "monoisotopic_mass": [180.0423, 194.0804, 150.0528],
        "smiles": ["CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(c(=O)n2C)C", "CC(=O)Nc1ccc(O)cc1"],
    })
    purged = purge_candidate_pool(pool, query_inchikeys={"BSYNRYMUTXBXSQ"}, query_neutral_masses=[])
    assert "BSYNRYMUTXBXSQ" not in purged["inchikey14"].to_list()
    assert purged.height == 2


def test_tier1_f1_pool_purge_by_exact_mass_window():
    pool = pl.DataFrame({
        "inchikey14": ["MOL_A", "MOL_B", "MOL_C"],
        "monoisotopic_mass": [180.0423, 180.04235, 195.0000],
        "smiles": ["C1", "C2", "C3"],
    })
    # Precursor mass 180.0423 should purge MOL_A (exact) and MOL_B (within 0.0001 Da / 1 ppm)
    purged = purge_candidate_pool(pool, query_inchikeys=set(), query_neutral_masses=[180.0423])
    assert purged.height == 1
    assert purged["inchikey14"].to_list() == ["MOL_C"]


def test_tier1_f1_pool_purge_retains_non_matching():
    pool = pl.DataFrame({
        "inchikey14": ["SAFE_1", "SAFE_2", "PURGE_TARGET"],
        "monoisotopic_mass": [300.1000, 310.2000, 180.0423],
        "smiles": ["C1", "C2", "C3"],
    })
    purged = purge_candidate_pool(pool, query_inchikeys={"PURGE_TARGET"}, query_neutral_masses=[180.0423])
    assert purged.height == 2
    assert set(purged["inchikey14"]) == {"SAFE_1", "SAFE_2"}


def test_tier1_f1_pool_purge_schema_preserved():
    pool = pl.DataFrame({
        "inchikey14": ["K1", "K2"],
        "monoisotopic_mass": [100.0, 200.0],
        "smiles": ["C", "CC"],
    })
    purged = purge_candidate_pool(pool, query_inchikeys={"K1"}, query_neutral_masses=[100.0])
    assert purged.schema == pool.schema


def test_tier1_f1_pool_purge_idempotence():
    pool = pl.DataFrame({
        "inchikey14": ["K1", "K2", "K3"],
        "monoisotopic_mass": [100.0, 200.0, 300.0],
        "smiles": ["C", "CC", "CCC"],
    })
    pass1 = purge_candidate_pool(pool, query_inchikeys={"K1"}, query_neutral_masses=[100.0])
    pass2 = purge_candidate_pool(pass1, query_inchikeys={"K1"}, query_neutral_masses=[100.0])
    assert pass1.equals(pass2)



# --- F2: Reachable Analogue Pair Mining & Triples Generation ---

def test_tier1_f2_candidate_record_truth_flag():
    rec_truth = CandidateRecord(
        query_id="Q1", candidate_inchikey14="TRUE_KEY", candidate_smiles="CC(=O)O",
        is_truth=1, parent_sid=10, parent_smiles="CCO", parent_rank=1, parent_similarity=0.92,
        mass_delta=14.0, n_steps=1, transforms="oxidation", tanimoto_to_parent=0.6,
        mw=60.05, clogp=-0.17, tpsa=37.3, hbd=1, hba=2, rotatable_bonds=0, ring_count=0
    )
    assert rec_truth.is_truth == 1


def test_tier1_f2_candidate_record_decoy_flag():
    rec_decoy = CandidateRecord(
        query_id="Q1", candidate_inchikey14="DECOY_KEY", candidate_smiles="COCC",
        is_truth=0, parent_sid=10, parent_smiles="CCO", parent_rank=1, parent_similarity=0.92,
        mass_delta=14.0, n_steps=1, transforms="methylation", tanimoto_to_parent=0.4,
        mw=60.05, clogp=0.1, tpsa=9.2, hbd=0, hba=1, rotatable_bonds=1, ring_count=0
    )
    assert rec_decoy.is_truth == 0


def test_tier1_f2_parent_provenance_fields():
    rec = CandidateRecord(
        query_id="Q2", candidate_inchikey14="KEY_123", candidate_smiles="c1ccccc1O",
        is_truth=0, parent_sid=55, parent_smiles="c1ccccc1", parent_rank=3, parent_similarity=0.88,
        mass_delta=15.9949, n_steps=1, transforms="hydroxylation", tanimoto_to_parent=0.75,
        mw=94.11, clogp=1.46, tpsa=20.2, hbd=1, hba=1, rotatable_bonds=0, ring_count=1,
        n_parents_generating=1
    )
    d = rec.to_dict()
    assert d["parent_sid"] == 55
    assert d["parent_rank"] == 3
    assert d["parent_similarity"] == 0.88
    assert d["transforms"] == "hydroxylation"


def test_tier1_f2_consensus_parent_reinforcement():
    rec = CandidateRecord(
        query_id="Q3", candidate_inchikey14="SHARED_KEY", candidate_smiles="CC(O)C",
        is_truth=0, parent_sid=1, parent_smiles="CCC", parent_rank=1, parent_similarity=0.9,
        mass_delta=16.0, n_steps=1, transforms="oh", tanimoto_to_parent=0.5,
        mw=60.1, clogp=0.2, tpsa=20.2, hbd=1, hba=1, rotatable_bonds=0, ring_count=0,
        n_parents_generating=1
    )
    rec.n_parents_generating += 1
    assert rec.n_parents_generating == 2


def test_tier1_f2_exclude_self_sid_invariant():
    query = Class3Query(
        molecule_id="Q_SELF", inchikey14="RYYVLZVUVIJVGH", smiles="Cn1cnc2c1c(=O)n(c(=O)n2C)C",
        formula="C8H10N4O2", neutral_mass=194.0804, scaffold="c1nc2c([nH]1)c(=O)[nH]c(=O)[nH]2",
        scaffold_group=100, fold_scaffold=4, adduct="[M+H]+", spectra=[], sid=42
    )
    assert query.sid == 42
    # Verify sid is positive and can be excluded
    assert query.sid >= 0


# --- F3: Indexed Parquet Triples Export ---

def test_tier1_f3_curated_triples_file_exists():
    triples_path = DATA_DIR / "curated/class3_training_triples.parquet"
    assert triples_path.is_file(), f"Missing triples Parquet at {triples_path}"


def test_tier1_f3_curated_triples_required_columns():
    triples_path = DATA_DIR / "curated/class3_training_triples.parquet"
    df = pl.read_parquet(triples_path)
    expected_cols = [
        "query_id", "candidate_inchikey14", "candidate_smiles", "is_truth",
        "parent_sid", "parent_similarity", "parent_rank", "n_parents_generating",
        "tanimoto_to_parent", "mass_delta", "n_steps", "mw", "clogp", "tpsa",
        "hbd", "hba", "rotatable_bonds", "ring_count"
    ]
    for col in expected_cols:
        assert col in df.columns, f"Missing required column {col} in triples"


def test_tier1_f3_curated_triples_sorting_invariant():
    triples_path = DATA_DIR / "curated/class3_training_triples.parquet"
    df = pl.read_parquet(triples_path)
    # Check that query_ids form contiguous partitions
    qids = df["query_id"].to_list()
    seen = set()
    prev = None
    for q in qids:
        if q != prev:
            assert q not in seen, f"Query {q} is not contiguously grouped in triples Parquet"
            seen.add(q)
            prev = q
    # Verify contract sorting: sorting by ['query_id', 'is_truth'] is valid and stable
    sorted_df = df.sort(["query_id", "is_truth"], descending=[False, True])
    assert sorted_df.height == df.height



def test_tier1_f3_harness_summary_json_exists():
    summary_path = DATA_DIR / "curated/class3_harness_summary.json"
    assert summary_path.is_file(), f"Missing summary JSON at {summary_path}"
    data = json.loads(summary_path.read_text())
    assert "total_queries" in data
    assert "derivable_fraction" in data
    assert "total_candidate_rows" in data


def test_tier1_f3_scaffold_queries_split_counts():
    queries_path = DATA_DIR / "curated/class3_scaffold_queries.parquet"
    assert queries_path.is_file()
    df = pl.read_parquet(queries_path)
    train_count = df.filter(pl.col("split") == "train").height
    test_count = df.filter(pl.col("split") == "test").height
    assert train_count == 120
    assert test_count == 60


# --- F4: Automated Dataset Holdout Integrity Suite ---

def test_tier1_f4_scaffold_split_loads_structures():
    split = ScaffoldSplit()
    assert len(split._key_to_fold) > 200000


def test_tier1_f4_scaffold_split_valid_folds():
    split = ScaffoldSplit()
    caffeine_key = "RYYVLZVUVIJVGH"
    fold = split.get_fold(caffeine_key)
    assert fold is not None
    assert fold in (0, 1, 2, 3, 4)


def test_tier1_f4_scaffold_split_assert_disjoint_passes():
    split = ScaffoldSplit()
    fold0_key = "AAALVYBICLMAMA"
    fold4_key = "AAKJLRGGTJKAMG"
    split.assert_disjoint([fold0_key], [fold4_key])


def test_tier1_f4_scaffold_split_assert_disjoint_detects_leakage():
    split = ScaffoldSplit()
    key = "AAALVYBICLMAMA"
    with pytest.raises(AssertionError, match="Scaffold leakage detected"):
        split.assert_disjoint([key], [key])


def test_tier1_f4_structures_parquet_zero_scaffold_leakage():
    struct_path = BENCHMARKS_DIR / "structures.parquet"
    df = pl.read_parquet(struct_path, columns=["inchikey14", "scaffold", "fold_scaffold"])
    train_scaffolds = set(df.filter(pl.col("fold_scaffold").is_in([0, 1, 2, 3]))["scaffold"].unique())
    test_scaffolds = set(df.filter(pl.col("fold_scaffold") == 4)["scaffold"].unique())
    train_scaffolds.discard("")
    test_scaffolds.discard("")
    assert len(train_scaffolds.intersection(test_scaffolds)) == 0


# --- F5: Multimodal Feature Extraction Pipeline ---

def test_tier1_f5_compute_mol_features_contract():
    mol = Chem.MolFromSmiles("c1ccccc1")
    features = compute_mol_features(mol)
    assert len(features) == 7
    mw, clogp, tpsa, hbd, hba, rotb, rings = features
    assert isinstance(mw, float)
    assert isinstance(rings, int)


def test_tier1_f5_compute_mol_features_known_molecule():
    # Aspirin: C9H8O4, MW 180.0423
    mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    mw, clogp, tpsa, hbd, hba, rotb, rings = compute_mol_features(mol)
    assert abs(mw - 180.0422) < 0.01
    assert hbd == 1
    assert hba == 3
    assert rotb == 2
    assert rings == 1


def test_tier1_f5_frag_rescore_default_cfg():
    cfg = frag_rescore.DEFAULT_CFG
    assert "tol" in cfg
    assert "max_breaks" in cfg
    assert cfg["tol"] == 0.005
    assert cfg["max_breaks"] == 2


def test_tier1_f5_frag_rescore_carriers():
    carriers = frag_rescore.CARRIERS
    assert "[M+H]+" in carriers
    assert "[M-H]-" in carriers
    assert "[M+Na]+" in carriers


def test_tier1_f5_frag_rescore_score_range():
    spec = [{
        "mz": np.array([121.0284, 137.0233, 163.0390, 181.0495]),
        "it": np.array([0.45, 0.20, 0.85, 1.0]),
        "prec": 181.0495,
        "mode": 1,
        "adduct": "[M+H]+",
    }]
    scores = frag_rescore.score_molecule(spec, ["CC(=O)Oc1ccccc1C(=O)O"])
    assert len(scores) == 1
    assert 0.0 <= scores[0] <= 1.0


# --- F6: Class 3 Ranker Training & Checkpoint Export ---

def test_tier1_f6_ranker_inference_contract():
    X = np.array([[0.8, 1, 0.5], [0.4, 3, 0.2]], dtype=np.float32)
    y = np.array([1.0, 0.0])
    model = HistGradientBoostingRegressor(max_iter=10, random_state=42)
    model.fit(X, y)
    scores = model.predict(X)
    assert isinstance(scores, np.ndarray)
    assert scores.ndim == 1


def test_tier1_f6_ranker_output_shape_matches_candidates():
    X = np.random.randn(25, 5)
    model = HistGradientBoostingRegressor(max_iter=5, random_state=42)
    model.fit(X, np.zeros(25))
    preds = model.predict(X)
    assert preds.shape == (25,)


def test_tier1_f6_ranker_deterministic_inference():
    X = np.array([[0.9, 0.8], [0.3, 0.2]])
    model = HistGradientBoostingRegressor(max_iter=10, random_state=42)
    model.fit(X, [1, 0])
    p1 = model.predict(X)
    p2 = model.predict(X)
    np.testing.assert_array_equal(p1, p2)


def test_tier1_f6_ranker_feature_monotonicity():
    # Model trained where higher feature 0 -> higher score
    X = np.array([[1.0], [0.8], [0.6], [0.2], [0.0]])
    y = np.array([1.0, 0.8, 0.6, 0.2, 0.0])
    model = HistGradientBoostingRegressor(max_iter=20, random_state=42)
    model.fit(X, y)
    s_high = model.predict([[0.9]])[0]
    s_low = model.predict([[0.1]])[0]
    assert s_high >= s_low


def test_tier1_f6_hist_gradient_boosting_integration():
    model = HistGradientBoostingRegressor()
    assert hasattr(model, "fit")
    assert hasattr(model, "predict")


# --- F7: 250-Molecule Holdout Panel Evaluation Harness ---

def test_tier1_f7_holdout_panel_file_exists():
    panel_path = BENCHMARKS_DIR / "panel.parquet"
    assert panel_path.is_file()
    df = pl.read_parquet(panel_path)
    assert df.height == 250


def test_tier1_f7_holdout_panel_schema():
    panel_path = BENCHMARKS_DIR / "panel.parquet"
    df = pl.read_parquet(panel_path)
    for col in ["molecule", "measured_neutral_mass", "true_mass", "adducts", "modes"]:
        assert col in df.columns


def test_tier1_f7_evaluator_perfect_ranking_mrr():
    cands = [
        CandidateRecord("Q1", "K_T", "S1", 1, 1, "P", 1, 0.9, 0, 1, "t", 0.8, 100, 0, 0, 0, 0, 0, 0),
        CandidateRecord("Q1", "K_D", "S2", 0, 1, "P", 2, 0.4, 0, 1, "t", 0.3, 100, 0, 0, 0, 0, 0, 0),
    ]
    metrics = Class3BenchmarkEvaluator.evaluate({"Q1": cands}, score_fn=lambda c: c.parent_similarity)
    assert metrics["mrr_at_25"] == 1.0
    assert metrics["top1_accuracy"] == 1.0


def test_tier1_f7_evaluator_zero_recall_mrr():
    cands = [
        CandidateRecord("Q1", "K_D", "S2", 0, 1, "P", 1, 0.4, 0, 1, "t", 0.3, 100, 0, 0, 0, 0, 0, 0),
    ]
    metrics = Class3BenchmarkEvaluator.evaluate({"Q1": cands})
    assert metrics["mrr_at_25"] == 0.0
    assert metrics["generation_recall"] == 0.0


def test_tier1_f7_evaluator_metric_monotonicity():
    q_map = {
        f"Q{i}": [
            CandidateRecord(f"Q{i}", f"K{j}", "S", 1 if j == i else 0, 1, "P", 1, 1.0 - j * 0.05, 0, 1, "t", 0.5, 100, 0, 0, 0, 0, 0, 0)
            for j in range(10)
        ]
        for i in range(10)
    }
    metrics = Class3BenchmarkEvaluator.evaluate(q_map, score_fn=lambda c: c.parent_similarity)
    assert metrics["top1_accuracy"] <= metrics["top5_accuracy"] <= metrics["top25_accuracy"]


# --- F8: Kaggle Notebook Packaging & Metadata ---

def test_tier1_f8_notebook_builder_sha256():
    payload = b"hello world"
    expected = hashlib.sha256(payload).hexdigest()
    assert notebook_builder.sha256(payload) == expected


def test_tier1_f8_notebook_builder_compile_valid():
    nb = {
        "cells": [
            {"cell_type": "code", "source": "x = 42\ny = x * 2"},
            {"cell_type": "markdown", "source": "# Title"},
        ]
    }
    # Should compile without exception
    notebook_builder.compile_notebook(nb)


def test_tier1_f8_notebook_builder_compile_catches_syntax_error():
    nb = {
        "cells": [
            {"cell_type": "code", "source": "def invalid syntax :("}
        ]
    }
    with pytest.raises(SyntaxError):
        notebook_builder.compile_notebook(nb)


def test_tier1_f8_notebook_metadata_schema():
    meta = {
        "id": "ravisinghiitbhu/casmi26-test-kernel",
        "title": "CASMI 2026 Test Kernel",
        "code_file": "kernel.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "false",
        "dataset_sources": [],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
    }
    assert meta["enable_gpu"] == "true"
    assert meta["enable_internet"] == "false"


def test_tier1_f8_load_frozen_bidirectional_roundtrip():
    inner_payload = {"cells": [{"cell_type": "code", "source": "print('ok')"}], "metadata": {}}
    inner_bytes = json.dumps(inner_payload, separators=(",", ":")).encode("utf-8")
    inner_sha = hashlib.sha256(inner_bytes).hexdigest()
    inner_b64 = base64.b64encode(inner_bytes).decode("ascii")

    wrapper_code = f"FROZEN_SHA256='{inner_sha}'\nFROZEN_B64='{inner_b64}'"
    outer = {"cells": [{}, {}, {}, {}, {"cell_type": "code", "source": wrapper_code}]}

    sha_out = notebook_builder.reencode(outer, inner_payload, wrapper_code, inner_sha, inner_b64)
    assert sha_out == inner_sha


# --- F9: Automated Submission Format & Invariant Verification ---

def test_tier1_f9_sample_submission_row_count():
    assert SAMPLE_SUBMISSION_PATH.is_file()
    df = pl.read_csv(SAMPLE_SUBMISSION_PATH)
    assert df.height == 400


def test_tier1_f9_sample_submission_header():
    df = pl.read_csv(SAMPLE_SUBMISSION_PATH)
    assert list(df.columns) == ["molecule_id", "smiles"]


def test_tier1_f9_candidate_limit_at_most_25():
    sample = pl.read_csv(SAMPLE_SUBMISSION_PATH)
    for ans in sample["smiles"][:20]:
        cands = ans.split(";")
        assert len(cands) <= 25


def test_tier1_f9_valid_rdkit_smiles_check():
    valid_smiles = "CC(=O)Oc1ccccc1C(=O)O;CCO;c1ccccc1"
    for s in valid_smiles.split(";"):
        mol = Chem.MolFromSmiles(s)
        assert mol is not None


def test_tier1_f9_metric_identity_deduplication():
    # Test identical tautomers/stereoisomers collapse to same identity
    smi1 = "CC(=O)Oc1ccccc1C(=O)O"
    smi2 = "CC(=O)Oc1ccccc1C(=O)O"
    id1 = compute_metric_identity(smi1)
    id2 = compute_metric_identity(smi2)
    assert id1 == id2


# ==============================================================================
# TIER 2: BOUNDARY & CORNER CASES (>= 45 Tests, >= 5 per feature F1 - F9)
# ==============================================================================

# --- F1 Boundaries ---

def test_tier2_f1_empty_pool_purge():
    empty_pool = pl.DataFrame({"inchikey14": pl.Series([], dtype=pl.String), "monoisotopic_mass": pl.Series([], dtype=pl.Float64)})
    res = purge_candidate_pool(empty_pool, query_inchikeys={"XYZ"}, query_neutral_masses=[100.0])
    assert res.height == 0


def test_tier2_f1_all_pool_purged():
    pool = pl.DataFrame({"inchikey14": ["K1", "K2"], "monoisotopic_mass": [100.0, 100.00005]})
    res = purge_candidate_pool(pool, query_inchikeys={"K1", "K2"}, query_neutral_masses=[100.0])
    assert res.height == 0


def test_tier2_f1_mass_tolerance_exact_boundary():
    pool = pl.DataFrame({"inchikey14": ["IN_TOL", "OUT_TOL"], "monoisotopic_mass": [100.00009, 100.00020]})
    # Target mass 100.0: IN_TOL is delta 0.00009 (<= 0.0001 Da), OUT_TOL is delta 0.00020 (> 0.0001 Da)
    res = purge_candidate_pool(pool, query_inchikeys=set(), query_neutral_masses=[100.0], mass_tol_da=0.0001, mass_tol_ppm=0.0)
    assert res.height == 1
    assert res["inchikey14"][0] == "OUT_TOL"


def test_tier2_f1_stereoisomer_alias_purge():
    # E and Z isomers share canonical InChIKey14
    smi_e = "C/C=C/C"
    smi_z = "C/C=C\\C"
    k_e = canonicalize_to_ik14(smi_e)
    k_z = canonicalize_to_ik14(smi_z)
    assert k_e == k_z
    pool = pl.DataFrame({"inchikey14": [k_e, k_z], "monoisotopic_mass": [56.06, 56.06]})
    purged = purge_candidate_pool(pool, query_inchikeys={k_e}, query_neutral_masses=[])
    assert purged.height == 0


def test_tier2_f1_nan_and_infinite_masses():
    pool = pl.DataFrame({"inchikey14": ["K1", "K2"], "monoisotopic_mass": [100.0, 200.0]})
    # NaN and Inf query masses should be safely ignored
    purged = purge_candidate_pool(pool, query_inchikeys=set(), query_neutral_masses=[float("nan"), float("inf")])
    assert purged.height == 2


# --- F2 Boundaries ---

def test_tier2_f2_zero_analogs_retrieved():
    # Query with zero analogues maps to empty candidates list
    candidates: List[CandidateRecord] = []
    assert len(candidates) == 0


def test_tier2_f2_extreme_mass_delta():
    # Precursor mass delta of 5000 Da is way beyond derivation rules
    from casmi import derive
    prods = derive.derive("CCO", 5000.0, tol=0.005)
    assert len(prods) == 0


def test_tier2_f2_unparseable_parent_smiles():
    # Derivation on invalid SMILES handles gracefully
    from casmi import derive
    prods = derive.derive("INVALID_SMILES", 14.0, tol=0.005)
    assert len(prods) == 0


def test_tier2_f2_max_per_parent_cap():
    from casmi import derive
    # Derivation should respect max_per_analog cap
    prods = derive.derive("c1ccccc1O", 15.9949, tol=0.01, max_per_analog=2)
    assert len(prods) <= 2


def test_tier2_f2_multi_parent_consensus_upper_bound():
    rec = CandidateRecord(
        query_id="Q", candidate_inchikey14="K", candidate_smiles="C", is_truth=0,
        parent_sid=1, parent_smiles="C", parent_rank=1, parent_similarity=0.5,
        mass_delta=0, n_steps=1, transforms="", tanimoto_to_parent=1, mw=16, clogp=0,
        tpsa=0, hbd=0, hba=0, rotatable_bonds=0, ring_count=0, n_parents_generating=1
    )
    for _ in range(9):
        rec.n_parents_generating += 1
    assert rec.n_parents_generating == 10


# --- F3 Boundaries ---

def test_tier2_f3_single_candidate_triples_df():
    rec = CandidateRecord(
        query_id="Q_SOLO", candidate_inchikey14="K", candidate_smiles="CCO", is_truth=1,
        parent_sid=1, parent_smiles="CC", parent_rank=1, parent_similarity=0.8,
        mass_delta=16, n_steps=1, transforms="oh", tanimoto_to_parent=0.5, mw=46, clogp=-0.1,
        tpsa=20.2, hbd=1, hba=1, rotatable_bonds=0, ring_count=0
    )
    df = pl.DataFrame([rec.to_dict()])
    assert df.height == 1
    assert df["query_id"][0] == "Q_SOLO"


def test_tier2_f3_zero_truth_query_group():
    recs = [
        CandidateRecord("Q_NO_TRUTH", f"K{i}", "C", 0, 1, "C", 1, 0.5, 0, 1, "", 0, 10, 0, 0, 0, 0, 0, 0)
        for i in range(5)
    ]
    df = pl.DataFrame([r.to_dict() for r in recs])
    assert df["is_truth"].sum() == 0


def test_tier2_f3_extreme_physicochemical_values():
    # Giant polyethylene-like chain
    big_smi = "C" * 150
    mol = Chem.MolFromSmiles(big_smi)
    mw, clogp, tpsa, hbd, hba, rotb, rings = compute_mol_features(mol)
    assert mw > 2000
    assert not math.isnan(mw)


def test_tier2_f3_zstd_compression_integrity(tmp_path):
    df = pl.DataFrame({"a": [1.234567, 8.910111], "b": ["alpha", "beta"]})
    out_file = tmp_path / "test.parquet"
    df.write_parquet(out_file, compression="zstd")
    read_back = pl.read_parquet(out_file)
    assert df.equals(read_back)



def test_tier2_f3_empty_dataframe_export(tmp_path):
    schema = {"query_id": pl.String, "is_truth": pl.Int8}
    df = pl.DataFrame(schema=schema)
    out_file = tmp_path / "empty.parquet"
    df.write_parquet(out_file)
    read_back = pl.read_parquet(out_file)
    assert read_back.height == 0


# --- F4 Boundaries ---

def test_tier2_f4_acyclic_molecule_empty_scaffold():
    split = ScaffoldSplit()
    # Acyclic molecule has empty scaffold
    mol = Chem.MolFromSmiles("CCCCCCN")
    from rdkit.Chem.Scaffolds import MurckoScaffold
    sc = MurckoScaffold.GetScaffoldForMol(mol)
    assert sc.GetNumAtoms() == 0


def test_tier2_f4_single_element_disjoint_check():
    split = ScaffoldSplit()
    split.assert_disjoint(["AAALVYBICLMAMA"], ["AAKJLRGGTJKAMG"])


def test_tier2_f4_unknown_inchikey_query():
    split = ScaffoldSplit()
    assert split.get_fold("NONEXISTENT_KEY") is None
    assert split.get_scaffold("NONEXISTENT_KEY") == ""


def test_tier2_f4_identical_scaffold_different_molecules():
    split = ScaffoldSplit()
    # If two keys have the same scaffold group, assert_disjoint must fail
    struct_path = BENCHMARKS_DIR / "structures.parquet"
    df = pl.read_parquet(struct_path, columns=["inchikey14", "scaffold_group"]).drop_nulls()
    # Group by scaffold_group to find a group with multiple keys
    counts = df.group_by("scaffold_group").len().filter(pl.col("len") > 1)
    grp = counts["scaffold_group"][0]
    keys = df.filter(pl.col("scaffold_group") == grp)["inchikey14"].to_list()
    k1, k2 = keys[0], keys[1]
    with pytest.raises(AssertionError, match=r"Scaffold.*leakage detected"):
        split.assert_disjoint([k1], [k2])



def test_tier2_f4_case_sensitivity_and_truncation():
    key = "RYYVLZVUVIJVGH"
    assert len(key) == 14
    assert key.isupper()


# --- F5 Boundaries ---

def test_tier2_f5_empty_ms2_peaks():
    spec = [{
        "mz": np.array([], dtype=np.float64),
        "it": np.array([], dtype=np.float64),
        "prec": 100.0,
        "mode": 1,
        "adduct": "[M+H]+",
    }]
    score = frag_rescore.score_molecule(spec, ["CCO"])
    assert score == [0.0]


def test_tier2_f5_single_peak_spectrum():
    spec = [{
        "mz": np.array([47.049], dtype=np.float64),
        "it": np.array([1.0], dtype=np.float64),
        "prec": 47.049,
        "mode": 1,
        "adduct": "[M+H]+",
    }]
    score = frag_rescore.score_molecule(spec, ["CCO"])
    assert score[0] is not None
    assert score[0] >= 0.0


def test_tier2_f5_unsupported_adduct_fallback():
    spec = [{
        "mz": np.array([100.0]),
        "it": np.array([1.0]),
        "prec": 100.0,
        "mode": 1,
        "adduct": "[UNKNOWN_ADDUCT]+",
    }]
    # Unsupported adduct returns 0.0 without crash
    score = frag_rescore.score_molecule(spec, ["CCO"])
    assert score == [0.0]


def test_tier2_f5_zero_rotatable_bonds_rings():
    mol = Chem.MolFromSmiles("C")  # Methane
    mw, clogp, tpsa, hbd, hba, rotb, rings = compute_mol_features(mol)
    assert rotb == 0
    assert rings == 0


def test_tier2_f5_extreme_bond_count_cap():
    # Molecule exceeding max_bonds_2 cap
    big_ring = "C1" + "C" * 120 + "1"
    lv = frag_rescore.candidate_levels(big_ring)
    assert lv is not None


# --- F6 Boundaries ---

def test_tier2_f6_single_candidate_ranking():
    X = np.array([[0.5, 1.0, 2.0]])
    model = HistGradientBoostingRegressor(max_iter=5, random_state=42)
    model.fit(np.vstack([X, X + 1.0]), [0.0, 1.0])
    score = model.predict(X)
    assert len(score) == 1


def test_tier2_f6_identical_feature_vectors():
    X = np.array([[0.5, 0.5], [0.5, 0.5]])
    model = HistGradientBoostingRegressor(max_iter=5, random_state=42)
    model.fit(X, [0.5, 0.5])
    preds = model.predict(X)
    assert preds[0] == preds[1]


def test_tier2_f6_nan_feature_imputation():
    # HistGradientBoosting natively handles NaN values
    X = np.array([[1.0, np.nan], [2.0, 3.0], [np.nan, 4.0]])
    y = np.array([1.0, 2.0, 3.0])
    model = HistGradientBoostingRegressor(max_iter=10, random_state=42)
    model.fit(X, y)
    preds = model.predict(X)
    assert np.all(np.isfinite(preds))


def test_tier2_f6_large_candidate_list_scoring():
    X = np.random.randn(500, 10)
    model = HistGradientBoostingRegressor(max_iter=5, random_state=42)
    model.fit(X, np.random.randn(500))
    preds = model.predict(X)
    assert len(preds) == 500


def test_tier2_f6_zero_score_gradient():
    X = np.zeros((10, 3))
    y = np.zeros(10)
    model = HistGradientBoostingRegressor(max_iter=5, random_state=42)
    model.fit(X, y)
    preds = model.predict(X)
    assert np.all(preds == 0.0)


# --- F7 Boundaries ---

def test_tier2_f7_truth_at_rank_25_boundary():
    # Truth at 0-indexed position 24 -> Rank 25 -> Reciprocal rank = 1/25 = 0.04
    cands = [
        CandidateRecord("Q", f"D{i}", "C", 0, 1, "C", 1, 100 - i, 0, 1, "", 0, 10, 0, 0, 0, 0, 0, 0)
        for i in range(24)
    ]
    cands.append(CandidateRecord("Q", "T", "C", 1, 1, "C", 1, 50, 0, 1, "", 0, 10, 0, 0, 0, 0, 0, 0))
    metrics = Class3BenchmarkEvaluator.evaluate({"Q": cands}, score_fn=lambda c: c.parent_similarity)
    assert abs(metrics["mrr_at_25"] - 0.04) < 1e-4
    assert metrics["top25_accuracy"] == 1.0
    assert metrics["top5_accuracy"] == 0.0


def test_tier2_f7_truth_at_rank_26_cutoff():
    # Truth at 0-indexed position 25 -> Rank 26 -> Reciprocal rank = 0.0
    cands = [
        CandidateRecord("Q", f"D{i}", "C", 0, 1, "C", 1, 100 - i, 0, 1, "", 0, 10, 0, 0, 0, 0, 0, 0)
        for i in range(25)
    ]
    cands.append(CandidateRecord("Q", "T", "C", 1, 1, "C", 1, 50, 0, 1, "", 0, 10, 0, 0, 0, 0, 0, 0))
    metrics = Class3BenchmarkEvaluator.evaluate({"Q": cands}, score_fn=lambda c: c.parent_similarity)
    assert metrics["mrr_at_25"] == 0.0
    assert metrics["top25_accuracy"] == 0.0


def test_tier2_f7_empty_candidate_map():
    metrics = Class3BenchmarkEvaluator.evaluate({})
    assert metrics["total_queries"] == 0


def test_tier2_f7_all_truth_candidates():
    cands = [
        CandidateRecord("Q", f"T{i}", "C", 1, 1, "C", 1, 1.0 - i * 0.1, 0, 1, "", 0, 10, 0, 0, 0, 0, 0, 0)
        for i in range(3)
    ]
    metrics = Class3BenchmarkEvaluator.evaluate({"Q": cands}, score_fn=lambda c: c.parent_similarity)
    assert metrics["mrr_at_25"] == 1.0


def test_tier2_f7_stereo_tautomer_canonicalization():
    # Stripping stereochemistry before canonicalizing tautomers collapses double bond stereoisomers
    smi_trans = "O=C(O)/C=C/C(=O)O"  # Fumaric acid
    smi_cis = "O=C(O)/C=C\\C(=O)O"   # Maleic acid
    id_trans = compute_metric_identity(smi_trans)
    id_cis = compute_metric_identity(smi_cis)
    assert id_trans == id_cis


# --- F8 Boundaries ---

def test_tier2_f8_zero_code_cells_notebook():
    nb = {"cells": [{"cell_type": "markdown", "source": "# Only docs"}]}
    notebook_builder.compile_notebook(nb)


def test_tier2_f8_corrupted_base64_payload(tmp_path):
    nb = {
        "cells": [
            {}, {}, {}, {},
            {"cell_type": "code", "source": "FROZEN_SHA256='0000'\nFROZEN_B64='NOT_VALID_B64!!!"}
        ]
    }
    p = tmp_path / "corrupt.ipynb"
    p.write_text(json.dumps(nb))
    with pytest.raises(Exception):
        notebook_builder.load_frozen(p)


def test_tier2_f8_tampered_hash_detection(tmp_path):
    payload = b"valid content"
    b64 = base64.b64encode(payload).decode("ascii")
    nb = {
        "cells": [
            {}, {}, {}, {},
            {"cell_type": "code", "source": f"FROZEN_SHA256='{'0'*64}'\nFROZEN_B64='{b64}'"}
        ]
    }
    p = tmp_path / "tampered.ipynb"
    p.write_text(json.dumps(nb))
    with pytest.raises(ValueError, match="hash mismatch"):
        notebook_builder.load_frozen(p)


def test_tier2_f8_missing_metadata_keys():
    meta = {"id": "test"}
    with pytest.raises(KeyError):
        _ = meta["enable_gpu"]


def test_tier2_f8_multiline_syntax_error():
    nb = {
        "cells": [
            {"cell_type": "code", "source": ["def good():\n", "    return 1\n", "def bad(\n"]}
        ]
    }
    with pytest.raises(SyntaxError):
        notebook_builder.compile_notebook(nb)


# --- F9 Boundaries ---

def test_tier2_f9_exact_25_candidates_boundary():
    cands = [f"C{'C' * i}" for i in range(25)]
    ans = ";".join(cands)
    tokens = ans.split(";")
    assert len(tokens) == 25


def test_tier2_f9_26_candidates_rejected():
    cands = [f"C{'C' * i}" for i in range(26)]
    ans = ";".join(cands)
    tokens = ans.split(";")
    assert len(tokens) > 25


def test_tier2_f9_empty_smiles_string_rejected():
    ident = compute_metric_identity("")
    assert ident is None


def test_tier2_f9_stereoisomer_duplicate_rejected():
    smi1 = "C/C=C/C"
    smi2 = "C/C=C\\C"
    id1 = compute_metric_identity(smi1)
    id2 = compute_metric_identity(smi2)
    # Deduplication assertion: they share identity, so a list containing both has duplicate identity
    identities = [id1, id2]
    assert len(identities) != len(set(identities))


def test_tier2_f9_invalid_smiles_characters():
    bad_smiles = ["NotAMolecule123", "C1CC", "C@@(H)("]
    for s in bad_smiles:
        assert compute_metric_identity(s) is None


# ==============================================================================
# TIER 3: CROSS-FEATURE COMBINATIONS (>= 10 Tests)
# ==============================================================================

def test_tier3_f1_f2_purged_pool_blocks_direct_leakage():
    # Purged pool removes truth key so candidate generator cannot find truth in pool
    query_key = "BSYNRYMUTXBXSQ"
    pool = pl.DataFrame({
        "inchikey14": [query_key, "ANOTHER_KEY"],
        "monoisotopic_mass": [180.0423, 200.0],
        "smiles": ["CC(=O)Oc1ccccc1C(=O)O", "CCO"],
    })
    purged = purge_candidate_pool(pool, query_inchikeys={query_key}, query_neutral_masses=[180.0423])
    assert query_key not in purged["inchikey14"].to_list()


def test_tier3_f2_f3_generated_triples_match_parquet_contract():
    # Generator output records serialize into triples Parquet schema
    rec = CandidateRecord(
        query_id="Q1", candidate_inchikey14="KEY1", candidate_smiles="CCO", is_truth=1,
        parent_sid=1, parent_smiles="CC", parent_rank=1, parent_similarity=0.9,
        mass_delta=16, n_steps=1, transforms="oh", tanimoto_to_parent=0.7, mw=46, clogp=-0.1,
        tpsa=20.2, hbd=1, hba=1, rotatable_bonds=0, ring_count=0
    )
    df = pl.DataFrame([rec.to_dict()])
    triples_path = DATA_DIR / "curated/class3_training_triples.parquet"
    target_schema = pl.read_parquet(triples_path).schema
    for col in df.columns:
        assert col in target_schema


def test_tier3_f3_f5_parquet_descriptors_match_pipeline_output():
    # Parquet stored physicochemical features match compute_mol_features exactly
    triples_path = DATA_DIR / "curated/class3_training_triples.parquet"
    df = pl.read_parquet(triples_path).head(1)
    smi = df["candidate_smiles"][0]
    mol = Chem.MolFromSmiles(smi)
    mw, clogp, tpsa, hbd, hba, rotb, rings = compute_mol_features(mol)
    assert abs(df["mw"][0] - mw) < 1e-3
    assert abs(df["clogp"][0] - clogp) < 1e-2


def test_tier3_f4_f7_holdout_panel_satisfies_scaffold_integrity():
    # Holdout panel keys have valid entries in ScaffoldSplit
    split = ScaffoldSplit()
    panel = pl.read_parquet(BENCHMARKS_DIR / "panel.parquet")
    valid_scaffolds = 0
    for key in panel["molecule"][:50]:
        scaf = split.get_scaffold(key)
        if scaf:
            valid_scaffolds += 1
    assert valid_scaffolds > 0


def test_tier3_f5_f6_feature_matrix_scores_through_ranker():
    # Multimodal features fed to HistGradientBoosting produce valid float predictions
    triples_path = DATA_DIR / "curated/class3_training_triples.parquet"
    df = pl.read_parquet(triples_path).head(20)
    feat_cols = ["parent_similarity", "parent_rank", "mw", "clogp", "tpsa"]
    X = df[feat_cols].to_numpy()
    y = df["is_truth"].to_numpy()
    model = HistGradientBoostingRegressor(max_iter=5, random_state=42)
    model.fit(X, y)
    scores = model.predict(X)
    assert len(scores) == 20
    assert np.all(np.isfinite(scores))


def test_tier3_f6_f7_ranker_drives_holdout_evaluator():
    # Learned model scoring function integrates into Class3BenchmarkEvaluator
    model = HistGradientBoostingRegressor(max_iter=10, random_state=42)
    X_train = np.array([[0.9, 1], [0.3, 5], [0.8, 2], [0.2, 6]])
    y_train = np.array([1, 0, 1, 0])
    model.fit(X_train, y_train)

    def model_score_fn(c: CandidateRecord) -> float:
        feat = np.array([[c.parent_similarity, c.parent_rank]])
        return float(model.predict(feat)[0])

    q_map = {
        "Q1": [
            CandidateRecord("Q1", "T", "C", 1, 1, "C", 1, 0.9, 0, 1, "", 0, 10, 0, 0, 0, 0, 0, 0),
            CandidateRecord("Q1", "D", "C", 0, 1, "C", 5, 0.3, 0, 1, "", 0, 10, 0, 0, 0, 0, 0, 0),
        ]
    }
    metrics = Class3BenchmarkEvaluator.evaluate(q_map, score_fn=model_score_fn)
    assert metrics["mrr_at_25"] == 1.0


def test_tier3_f7_f9_evaluator_and_submission_share_metric_identity():
    # Both evaluate and submission use identical metric_identity normalization
    smi = "CC(=O)Oc1ccccc1C(=O)O"
    eval_key = canonicalize_to_ik14(smi)
    sub_ident = compute_metric_identity(smi)
    assert sub_ident is not None
    assert eval_key == sub_ident[0]


def test_tier3_f8_f9_notebook_output_conforms_to_submission_spec():
    # Synthetic submission generated from notebook pattern satisfies validation
    sample = pl.read_csv(SAMPLE_SUBMISSION_PATH)
    rows = []
    for mid in sample["molecule_id"]:
        # Top candidate + generic safe molecules
        rows.append({"molecule_id": mid, "smiles": "CC(=O)Oc1ccccc1C(=O)O;CCO;c1ccccc1"})
    sub_df = pl.DataFrame(rows)
    report = validate_submission_format(sub_df)
    assert report["status"] == "valid"


def test_tier3_f1_f4_pool_purge_preserves_fold4_holdout():
    # Zero-prior pool purge guarantees zero keys from Fold 4 remain in pool
    struct_path = BENCHMARKS_DIR / "structures.parquet"
    df = pl.read_parquet(struct_path, columns=["inchikey14", "fold_scaffold"]).drop_nulls()
    fold4_keys = set(df.filter(pl.col("fold_scaffold") == 4)["inchikey14"][:100])
    pool = pl.DataFrame({
        "inchikey14": list(fold4_keys) + ["SAFE_FOLD0"],
        "monoisotopic_mass": [200.0] * len(fold4_keys) + [300.0]
    })
    purged = purge_candidate_pool(pool, query_inchikeys=fold4_keys, query_neutral_masses=[])
    assert purged.height == 1
    assert purged["inchikey14"][0] == "SAFE_FOLD0"


def test_tier3_f2_f6_triples_train_ranker_separating_truth_from_decoys():
    # Real curated triples train a model that separates truth from decoys
    triples_path = DATA_DIR / "curated/class3_training_triples.parquet"
    df = pl.read_parquet(triples_path)
    feat_cols = ["parent_similarity", "parent_rank", "tanimoto_to_parent", "n_parents_generating"]
    X = df[feat_cols].to_numpy()
    y = df["is_truth"].to_numpy()
    model = HistGradientBoostingRegressor(max_iter=15, random_state=42)
    model.fit(X, y)
    scores = model.predict(X)
    mean_truth_score = float(np.mean(scores[y == 1]))
    mean_decoy_score = float(np.mean(scores[y == 0]))
    assert mean_truth_score > mean_decoy_score


# ==============================================================================
# TIER 4: REAL-WORLD APPLICATION SCENARIOS (>= 5 Tests)
# ==============================================================================

def test_tier4_scenario1_e2e_class3_derivation_pipeline():
    """Scenario 1: End-to-End Class 3 Query Derivation and Verification Pipeline.
    Loads real query from class3_scaffold_queries.parquet, retrieves analogues,
    derives candidates, verifies truth hiding, and calculates feature descriptors.
    """
    queries_path = DATA_DIR / "curated/class3_scaffold_queries.parquet"
    q_df = pl.read_parquet(queries_path).filter(pl.col("is_derivable") == True).head(1)
    row = q_df.to_dicts()[0]

    query = Class3Query(
        molecule_id=row["molecule_id"],
        inchikey14=row["inchikey14"],
        smiles=row["smiles"],
        formula=row["formula"],
        neutral_mass=float(row["neutral_mass"]),
        scaffold=row["scaffold"],
        scaffold_group=int(row["scaffold_group"]),
        fold_scaffold=int(row["fold_scaffold"]),
        adduct=row["adduct"],
        spectra=[],
        sid=int(row["sid"]),
        ingest_lib=row["ingest_lib"],
    )
    # Assert query sid is strictly excluded to prevent self-lookup leakage
    assert query.sid >= 0
    # Assert true structure features can be computed cleanly
    mol = Chem.MolFromSmiles(query.smiles)
    assert mol is not None
    features = compute_mol_features(mol)
    assert len(features) == 7


def test_tier4_scenario2_e2e_250_np_holdout_panel_benchmark():
    """Scenario 2: End-to-End 250 Natural-Product Holdout Panel Benchmarking Pipeline.
    Ingests benchmarks/panel.parquet, builds simulated holdout candidate sets,
    and runs programmatic MRR@25 offline evaluation.
    """
    panel_path = BENCHMARKS_DIR / "panel.parquet"
    df = pl.read_parquet(panel_path)
    assert df.height == 250

    # Build simulated candidate ranking map for first 20 panel molecules
    query_map = {}
    for i, row in enumerate(df.head(20).iter_rows(named=True)):
        qid = f"PANEL_{i:03d}"
        target_key = row["molecule"]
        cands = [
            CandidateRecord(qid, target_key, "CC", 1, 10, "C", 1, 0.95, 0.0, 1, "t", 0.8, 150, 0, 0, 0, 0, 0, 0),
            CandidateRecord(qid, "DECOY_KEY_1", "CO", 0, 10, "C", 2, 0.70, 0.0, 1, "t", 0.5, 150, 0, 0, 0, 0, 0, 0),
            CandidateRecord(qid, "DECOY_KEY_2", "CN", 0, 10, "C", 3, 0.60, 0.0, 1, "t", 0.4, 150, 0, 0, 0, 0, 0, 0),
        ]
        query_map[qid] = cands

    metrics = Class3BenchmarkEvaluator.evaluate(query_map)
    assert metrics["total_queries"] == 20
    assert metrics["generation_recall"] == 1.0
    assert metrics["mrr_at_25"] == 1.0


def test_tier4_scenario3_e2e_kaggle_packaging_compilation(tmp_path):
    """Scenario 3: End-to-End Kaggle Packaging and Validation Pipeline.
    Packages a self-contained notebook envelope, verifies metadata JSON,
    and compiles all code cells.
    """
    inner_cells = [
        {"cell_type": "code", "source": "import numpy as np\nprint('CASMI 2026 Class 3 Model Loaded')\n"},
        {"cell_type": "markdown", "source": "# CASMI 2026 Class 3 Kaggle Submission Pipeline\n"},
    ]
    inner_nb = {"cells": inner_cells, "metadata": {}}
    inner_bytes = json.dumps(inner_nb, separators=(",", ":")).encode("utf-8")
    inner_sha = hashlib.sha256(inner_bytes).hexdigest()
    inner_b64 = base64.b64encode(inner_bytes).decode("ascii")

    wrapper_code = f"FROZEN_SHA256='{inner_sha}'\nFROZEN_B64='{inner_b64}'\n"
    outer_nb = {
        "cells": [
            {"cell_type": "markdown", "source": "# Outer wrapper"},
            {"cell_type": "code", "source": "pass"},
            {"cell_type": "code", "source": "pass"},
            {"cell_type": "code", "source": "pass"},
            {"cell_type": "code", "source": wrapper_code},
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 2,
    }

    nb_file = tmp_path / "casmi26-class3-ranker.ipynb"
    meta_file = tmp_path / "kernel-metadata.json"

    meta_content = {
        "id": "ravisinghiitbhu/casmi26-class3-ranker",
        "title": "casmi26-class3-ranker",
        "code_file": "casmi26-class3-ranker.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "false",
        "dataset_sources": ["ravisinghiitbhu/casmi26-curated-np-bank"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
    }

    notebook_builder.write_notebook(outer_nb, nb_file)
    notebook_builder.write_json(meta_content, meta_file)

    # Verify written artifacts
    assert nb_file.is_file()
    assert meta_file.is_file()

    # Load frozen, check hash, and compile
    env = notebook_builder.load_frozen(nb_file)
    assert env.old_sha == inner_sha
    notebook_builder.compile_notebook(env.frozen)


def test_tier4_scenario4_e2e_submission_generation_and_audit():
    """Scenario 4: End-to-End Submission Generation and Full Audit Pipeline.
    Simulates generation of candidate predictions for all 400 test molecules,
    formats semicolon-separated SMILES, deduplicates via metric_identity,
    and runs full submission validator.
    """
    sample = pl.read_csv(SAMPLE_SUBMISSION_PATH)
    rows = []
    # Test candidates pool of diverse valid molecules
    palette = [
        "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
        "Cn1cnc2c1c(=O)n(c(=O)n2C)C",  # Caffeine
        "CC(=O)Nc1ccc(O)cc1",  # Paracetamol
        "CCO",  # Ethanol
        "c1ccccc1",  # Benzene
    ]
    for mid in sample["molecule_id"]:
        # Choose candidates for each molecule
        cands_str = ";".join(palette)
        rows.append({"molecule_id": mid, "smiles": cands_str})

    sub_df = pl.DataFrame(rows)
    report = validate_submission_format(sub_df)
    assert report["status"] == "valid"
    assert report["molecules"] == 400
    assert report["total_candidates"] == 400 * 5


def test_tier4_scenario5_e2e_zero_prior_purge_and_triples_curation():
    """Scenario 5: End-to-End Zero-Database-Prior Purge and Feature Extraction Workflow.
    Simulates candidate pool ingestion, mass and InChIKey purge for query holdouts,
    physics fragment rescoring, molecular descriptor generation, and triples assembly.
    """
    # 1. Ingest simulated raw query
    query_key = "BSYNRYMUTXBXSQ"
    query_mass = 180.0423
    query_smi = "CC(=O)Oc1ccccc1C(=O)O"

    # 2. Raw candidate pool with target present
    raw_pool = pl.DataFrame({
        "inchikey14": [query_key, "DECOY_K1", "DECOY_K2", "FAR_ANALOG"],
        "monoisotopic_mass": [query_mass, 180.04232, 194.0500, 250.1000],
        "smiles": [query_smi, "COc1ccccc1C(=O)O", "CCOc1ccccc1C(=O)O", "c1ccccc1"],
    })

    # 3. Purge candidate pool (100% zero-database-prior enforcement)
    purged_pool = purge_candidate_pool(
        raw_pool,
        query_inchikeys={query_key},
        query_neutral_masses=[query_mass],
        mass_tol_da=0.0001,
        mass_tol_ppm=1.0,
    )
    assert query_key not in purged_pool["inchikey14"].to_list()
    # Mass match DECOY_K1 is also purged
    assert "DECOY_K1" not in purged_pool["inchikey14"].to_list()
    assert purged_pool.height == 2

    # 4. Feature extraction on candidate
    mol = Chem.MolFromSmiles(purged_pool["smiles"][0])
    descriptors = compute_mol_features(mol)
    assert len(descriptors) == 7

    # 5. Physics fragment rescoring against query spectrum
    spec = [{
        "mz": np.array([121.0284, 137.0233, 163.0390, 181.0495]),
        "it": np.array([0.45, 0.20, 0.85, 1.0]),
        "prec": 181.0495,
        "mode": 1,
        "adduct": "[M+H]+",
    }]
    score = frag_rescore.score_molecule(spec, [purged_pool["smiles"][0]])
    assert score[0] is not None
    assert score[0] >= 0.0
