"""Tests for Scaffold-Holdout Class 3 Training Harness (Pillar 2)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from rdkit import Chem

from casmi26.class3_harness import (
    CandidateRecord,
    Class3BenchmarkEvaluator,
    Class3CandidateGenerator,
    Class3Query,
    ScaffoldSplit,
    compute_mol_features,
    export_indexed_triples,
)

ROOT = Path(__file__).resolve().parents[1]


def test_scaffold_split_integrity():
    split = ScaffoldSplit()
    # Check caffeine key
    caffeine_key = "RYYVLZVUVIJVGH"
    f = split.get_fold(caffeine_key)
    assert f is not None
    assert f in (0, 1, 2, 3, 4)

    scaf = split.get_scaffold(caffeine_key)
    assert scaf != ""
    grp = split.get_scaffold_group(caffeine_key)
    assert grp is not None

    # Test disjoint assertion passes on disjoint keys
    fold0_key = "AAALVYBICLMAMA"  # fold 3
    fold4_key = "AAKJLRGGTJKAMG"  # fold 4
    split.assert_disjoint([fold0_key], [fold4_key])

    # Test disjoint assertion raises ValueError/AssertionError if same scaffold is in both sets
    with pytest.raises(AssertionError, match="Scaffold leakage detected"):
        split.assert_disjoint([fold0_key], [fold0_key])


def test_class3_query_and_candidate_dataclasses():
    q = Class3Query(
        molecule_id="TEST_MOL_001",
        inchikey14="BSYNRYMUTXBXSQ",
        smiles="CC(=O)Oc1ccccc1C(=O)O",
        formula="C9H8O4",
        neutral_mass=180.0423,
        scaffold="c1ccccc1",
        scaffold_group=42,
        fold_scaffold=4,
        adduct="[M+H]+",
        spectra=[],
        sid=99,
    )
    d = q.to_dict()
    assert d["molecule_id"] == "TEST_MOL_001"
    assert d["inchikey14"] == "BSYNRYMUTXBXSQ"
    assert d["neutral_mass"] == 180.0423
    assert d["sid"] == 99

    rec = CandidateRecord(
        query_id="TEST_MOL_001",
        candidate_inchikey14="BSYNRYMUTXBXSQ",
        candidate_smiles="CC(=O)Oc1ccccc1C(=O)O",
        is_truth=1,
        parent_sid=10,
        parent_smiles="Oc1ccccc1C(=O)O",
        parent_rank=1,
        parent_similarity=0.85,
        mass_delta=42.0105,
        n_steps=1,
        transforms="acetyl_O",
        tanimoto_to_parent=0.45,
        mw=180.0423,
        clogp=1.31,
        tpsa=63.6,
        hbd=1,
        hba=4,
        rotatable_bonds=2,
        ring_count=1,
        n_parents_generating=2,
    )
    rd = rec.to_dict()
    assert rd["is_truth"] == 1
    assert rd["parent_rank"] == 1
    assert rd["n_parents_generating"] == 2


def test_compute_mol_features():
    mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    mw, clogp, tpsa, hbd, hba, rotb, rings = compute_mol_features(mol)
    assert abs(mw - 180.0422) < 0.01
    assert hbd == 1
    assert hba == 3
    assert rotb == 2
    assert rings == 1


def test_class3_benchmark_evaluator_metrics():
    # Construct mock results:
    # Query 1: Truth at Rank 1 (MRR = 1.0)
    # Query 2: Truth at Rank 2 (MRR = 0.5)
    # Query 3: Truth not generated (MRR = 0.0)

    q1_cands = [
        CandidateRecord("Q1", "KEY_TRUE_1", "SMI1", 1, 10, "P1", 1, 0.9, 14.0, 1, "t", 0.8, 200.0, 1.0, 40.0, 1, 2, 1, 1),
        CandidateRecord("Q1", "KEY_DECOY_1", "SMI2", 0, 10, "P1", 1, 0.7, 14.0, 1, "t", 0.5, 200.0, 1.0, 40.0, 1, 2, 1, 1),
    ]

    q2_cands = [
        CandidateRecord("Q2", "KEY_DECOY_2", "SMI3", 0, 20, "P2", 1, 0.95, 14.0, 1, "t", 0.6, 250.0, 1.5, 50.0, 2, 3, 2, 1),
        CandidateRecord("Q2", "KEY_TRUE_2", "SMI4", 1, 20, "P2", 2, 0.85, 14.0, 1, "t", 0.7, 250.0, 1.5, 50.0, 2, 3, 2, 1),
    ]

    q3_cands = [
        CandidateRecord("Q3", "KEY_DECOY_3", "SMI5", 0, 30, "P3", 1, 0.6, 14.0, 1, "t", 0.4, 300.0, 2.0, 60.0, 1, 4, 3, 1),
    ]

    query_map = {
        "Q1": q1_cands,
        "Q2": q2_cands,
        "Q3": q3_cands,
    }

    # Custom scoring function: score = parent_similarity
    score_fn = lambda c: c.parent_similarity

    metrics = Class3BenchmarkEvaluator.evaluate(query_map, score_fn=score_fn)

    assert metrics["total_queries"] == 3
    assert metrics["truths_generated"] == 2
    assert abs(metrics["generation_recall"] - 2 / 3) < 1e-4

    # MRR: Q1 rank 1 (1.0), Q2 rank 2 (0.5), Q3 not generated (0.0) -> mean = (1.0 + 0.5 + 0.0) / 3 = 0.5
    assert abs(metrics["mrr_at_25"] - 0.5) < 1e-4

    # Top-1: 1 / 3 = 0.3333
    assert abs(metrics["top1_accuracy"] - 1 / 3) < 1e-3

    # Top-5: 2 / 3 = 0.6667
    assert abs(metrics["top5_accuracy"] - 2 / 3) < 1e-3

    # Top-25: 2 / 3 = 0.6667
    assert abs(metrics["top25_accuracy"] - 2 / 3) < 1e-3


def test_export_indexed_triples_supervision_filter(tmp_path):
    """Verify export_indexed_triples filters out query blocks with < 1 truth or < 5 decoys."""
    records = [
        # Query A: 1 truth + 6 decoys -> VALID (kept)
        {"query_id": "QA", "is_truth": 1, "candidate_inchikey14": "K1", "candidate_smiles": "CC"},
        *[{"query_id": "QA", "is_truth": 0, "candidate_inchikey14": f"KD{i}", "candidate_smiles": "CO"} for i in range(6)],
        # Query B: 1 truth + 0 decoys -> INVALID (excluded)
        {"query_id": "QB", "is_truth": 1, "candidate_inchikey14": "K2", "candidate_smiles": "CC"},
        # Query C: 0 truths + 10 decoys -> INVALID (excluded)
        *[{"query_id": "QC", "is_truth": 0, "candidate_inchikey14": f"KD{i}", "candidate_smiles": "CN"} for i in range(10)],
        # Query D: 1 truth + 3 decoys -> INVALID (excluded, < 5 decoys)
        {"query_id": "QD", "is_truth": 1, "candidate_inchikey14": "K3", "candidate_smiles": "CC"},
        *[{"query_id": "QD", "is_truth": 0, "candidate_inchikey14": f"KD{i}", "candidate_smiles": "CS"} for i in range(3)],
        # Query E: 1 truth + 5 decoys -> VALID (kept)
        {"query_id": "QE", "is_truth": 1, "candidate_inchikey14": "K4", "candidate_smiles": "CC"},
        *[{"query_id": "QE", "is_truth": 0, "candidate_inchikey14": f"KD{i}", "candidate_smiles": "CP"} for i in range(5)],
    ]

    out_file = tmp_path / "triples.parquet"
    exported = export_indexed_triples(records, out_file, min_truths_per_query=1, min_decoys_per_query=5)

    remaining_qids = set(exported["query_id"])
    assert remaining_qids == {"QA", "QE"}, f"Expected only QA and QE, got {remaining_qids}"
    assert exported.height == (1 + 6) + (1 + 5)

