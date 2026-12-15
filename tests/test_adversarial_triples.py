"""Adversarial stress-testing suite for Milestone 1 Class 3 Triples & Scaffold Isolation.

Executed by Milestone 1 Challenger 2.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path
import numpy as np
import polars as pl
import pytest
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import Descriptors

from casmi26.paths import REPO_ROOT

# Import chem from external pkg for tautomer scoring
sys.path.insert(0, str(REPO_ROOT / "external/v4b_pkg"))
sys.path.insert(0, str(REPO_ROOT / "external/v4b_models/code"))
from casmi import chem

CURATED_DIR = REPO_ROOT / "data/curated"
TRIPLES_PATH = CURATED_DIR / "class3_training_triples.parquet"
QUERIES_PATH = CURATED_DIR / "class3_scaffold_queries.parquet"
POOL_PATH = CURATED_DIR / "class3_candidate_pool.parquet"
STRUCTURES_PATH = REPO_ROOT / "benchmarks/structures.parquet"


def test_adversarial_leakage_query_ids_and_scaffolds():
    """Verify zero overlap between training triples query IDs, scaffold groups, and test partition."""
    triples = pl.read_parquet(TRIPLES_PATH)
    queries = pl.read_parquet(QUERIES_PATH)

    test_queries = queries.filter(pl.col("split") == "test")
    train_queries = queries.filter(pl.col("split") == "train")

    test_qids = set(test_queries["molecule_id"])
    test_keys = set(test_queries["inchikey14"])
    test_scaffold_groups = set(test_queries["scaffold_group"])
    test_scaffolds = set(test_queries["scaffold"])

    triples_qids = set(triples["query_id"])
    triples_keys = set(triples["candidate_inchikey14"])
    triples_scaffold_groups = set(triples["scaffold_group"])

    # 1. Triples query_id overlap with test
    overlap_qid = triples_qids.intersection(test_qids).union(triples_qids.intersection(test_keys))
    assert len(overlap_qid) == 0, f"LEAKAGE: Test query IDs present in triples: {overlap_qid}"

    # 2. Triples scaffold_group overlap with test scaffold_groups
    overlap_sg = triples_scaffold_groups.intersection(test_scaffold_groups)
    assert len(overlap_sg) == 0, f"LEAKAGE: Scaffold groups shared between triples and test: {overlap_sg}"

    # 3. Direct Murcko scaffold string comparison
    train_query_map = dict(zip(train_queries["inchikey14"], train_queries["scaffold"]))
    triple_query_scaffolds = {train_query_map[qid] for qid in triples_qids if qid in train_query_map}
    overlap_scaff = triple_query_scaffolds.intersection(test_scaffolds)
    assert len(overlap_scaff) == 0, f"LEAKAGE: Direct Murcko scaffold shared between triples queries and test queries: {overlap_scaff}"

    # 4. Check if candidate_inchikey14 in triples ever equals test query ground truth
    candidate_test_key_overlap = triples_keys.intersection(test_keys)
    assert len(candidate_test_key_overlap) == 0, (
        f"CRITICAL LEAKAGE: Training candidate pool contains ground truth structures of test queries! {candidate_test_key_overlap}"
    )


def test_adversarial_leakage_parent_spectra_from_test_partition():
    """Adversarial check: Are test query spectra (sids) used as precursor parents in training triples?
    
    FINDING: Fails if any training triple used an analogue parent spectrum that belongs to the held-out test cohort.
    """
    triples = pl.read_parquet(TRIPLES_PATH)
    queries = pl.read_parquet(QUERIES_PATH)

    test_queries = queries.filter(pl.col("split") == "test")
    test_sids = set(str(s) for s in test_queries["sid"].drop_nulls())
    triple_parent_sids = set(triples["parent_sid"])

    leaked_sids = triple_parent_sids.intersection(test_sids)
    if leaked_sids:
        sample_leak = triples.filter(pl.col("parent_sid").is_in(list(leaked_sids)))
        pytest.fail(
            f"LEAKAGE DETECTED: {len(leaked_sids)} test query spectra used as parent_sid in training triples! "
            f"Leaked SIDs: {leaked_sids}. "
            f"Affects queries: {sample_leak['query_id'].unique().to_list()} "
            f"with {len(sample_leak)} candidate rows."
        )


def test_adversarial_row_ordering_and_truth_position():
    """Verify contiguity and exact truth positioning within query blocks."""
    triples = pl.read_parquet(TRIPLES_PATH)
    qids = triples["query_id"].to_list()
    is_truths = triples["is_truth"].to_list()

    # Contiguity check: each query_id must appear as a single contiguous slice
    seen_qids = set()
    current_qid = None
    transitions = 0
    query_blocks: dict[str, list[int]] = {}

    for i, qid in enumerate(qids):
        if qid != current_qid:
            transitions += 1
            assert qid not in seen_qids, f"NON-CONTIGUOUS QUERY: {qid} reappears at index {i}"
            seen_qids.add(qid)
            current_qid = qid
            query_blocks[qid] = []
        query_blocks[qid].append(is_truths[i])

    assert transitions == len(seen_qids), f"Transitions {transitions} != unique queries {len(seen_qids)}"

    # Invariant: within each block, is_truth must be non-increasing (all 1s before 0s)
    queries_with_truth = 0
    queries_without_truth = 0
    queries_multiple_truths = 0

    for qid, truths in query_blocks.items():
        for j in range(len(truths) - 1):
            assert truths[j] >= truths[j + 1], (
                f"ORDERING VIOLATION in query {qid}: index {j} is {truths[j]} followed by {truths[j+1]}"
            )

        n_pos = sum(truths)
        if n_pos == 1:
            queries_with_truth += 1
            assert truths[0] == 1, f"Truth is not at index 0 in query {qid}: {truths[:5]}"
        elif n_pos == 0:
            queries_without_truth += 1
            assert truths[0] == 0, f"Expected 0 at index 0 for non-derivable query {qid}"
        else:
            queries_multiple_truths += 1
            assert truths[0] == 1, f"First element not truth for query {qid}"

    assert queries_with_truth >= 50, f"Expected at least 50 queries with positive truth, got {queries_with_truth}"
    assert queries_with_truth == len(seen_qids), (
        f"All queries in training triples must have positive truth: {queries_with_truth} vs {len(seen_qids)}"
    )
    assert queries_without_truth == 0, (
        f"Training triples must contain 0 non-derivable queries (0 truths), got {queries_without_truth}"
    )
    assert queries_multiple_truths == 0, f"Expected 0 queries with multiple truths, got {queries_multiple_truths}"


def test_adversarial_candidate_smiles_and_tautomer_inchikey14():
    """Validate 100% census of candidate SMILES parsability and official metric_identity tautomer InChIKey14."""
    triples = pl.read_parquet(TRIPLES_PATH)

    smiles_list = triples["candidate_smiles"].to_list()
    key_list = triples["candidate_inchikey14"].to_list()
    parent_smiles_list = triples["parent_smiles"].to_list()

    total = len(smiles_list)
    assert total >= 3000, f"Expected at least 3000 candidate rows, got {total}"

    invalid_candidate_smiles = []
    key_mismatches = []
    invalid_parent_smiles = []

    for i in range(total):
        # Candidate SMILES
        s = smiles_list[i]
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            invalid_candidate_smiles.append((i, s))
            continue

        # Check tautomer score_key
        sk = chem.score_key(s)
        if sk != key_list[i]:
            key_mismatches.append((i, key_list[i], sk, s))

        # Parent SMILES
        ps = parent_smiles_list[i]
        pmol = Chem.MolFromSmiles(ps)
        if pmol is None:
            invalid_parent_smiles.append((i, ps))

    assert len(invalid_candidate_smiles) == 0, f"Found {len(invalid_candidate_smiles)} invalid candidate SMILES!"
    assert len(key_mismatches) == 0, f"Found {len(key_mismatches)} candidate InChIKey14 tautomer mismatches!"
    assert len(invalid_parent_smiles) == 0, f"Found {len(invalid_parent_smiles)} invalid parent SMILES!"


def test_adversarial_chemical_truth_fidelity():
    """Verify that is_truth == 1 strictly matches query ground truth, and is_truth == 0 never matches."""
    triples = pl.read_parquet(TRIPLES_PATH)
    queries = pl.read_parquet(QUERIES_PATH)

    query_truth_map = dict(zip(queries["inchikey14"], queries["inchikey14"]))

    false_positives = []
    false_negatives = []

    for row in triples.iter_rows(named=True):
        qid = row["query_id"]
        cid = row["candidate_inchikey14"]
        is_truth = row["is_truth"]
        expected_truth_key = query_truth_map.get(qid)

        if is_truth == 1:
            if cid != expected_truth_key:
                false_positives.append((qid, cid, expected_truth_key))
        elif is_truth == 0:
            if cid == expected_truth_key:
                false_negatives.append((qid, cid, expected_truth_key))

    assert len(false_positives) == 0, f"Found {len(false_positives)} false positive truth labels!"
    assert len(false_negatives) == 0, f"Found {len(false_negatives)} false negative truth labels!"


def test_adversarial_candidate_mass_window_and_leaving_groups():
    """Adversarial check: Are candidate decoys realistic mass matches or small leaving groups?
    
    FINDING: Fails if candidate pool contains degenerate leaving groups (e.g. water H2O, MW=18)
    or decoys deviating by > 50 Da from query precursor mass.
    """
    triples = pl.read_parquet(TRIPLES_PATH)

    water_candidates = triples.filter(pl.col("candidate_smiles") == "O")
    large_mass_devs = triples.filter(
        (pl.col("is_truth") == 0) & ((pl.col("mw") - pl.col("query_neutral_mass")).abs() > 50.0)
    )

    if len(water_candidates) > 0 or len(large_mass_devs) > 0:
        pytest.fail(
            f"DEGENERATE CANDIDATES: Found {len(water_candidates)} water (H2O, MW 18) candidate records and "
            f"{len(large_mass_devs)} decoys deviating by > 50 Da from query neutral mass."
        )


def test_adversarial_query_supervision_degeneracy():
    """Adversarial check: Does every query in training triples provide valid ranking supervision?
    
    FINDING: Fails if queries have 0 decoys (only 1 truth) or 0 truths (only decoys),
    which causes division by zero in within-query z-scoring and breaks InfoNCE/pairwise ranking.
    """
    triples = pl.read_parquet(TRIPLES_PATH)

    counts = triples.group_by("query_id").agg([
        pl.len().alias("n_total"),
        (pl.col("is_truth") == 1).sum().alias("n_truth"),
        (pl.col("is_truth") == 0).sum().alias("n_decoy"),
    ])

    insufficient_decoys = counts.filter(pl.col("n_decoy") < 5)
    zero_truth = counts.filter(pl.col("n_truth") == 0)

    assert len(counts) >= 50, f"Expected at least 50 valid query blocks in training triples, got {len(counts)}"
    if len(insufficient_decoys) > 0:
        pytest.fail(
            f"SUPERVISION DEGENERACY: {len(insufficient_decoys)} queries have < 5 decoys! "
            f"Sample: {insufficient_decoys['query_id'].head(5).to_list()}. "
            f"Every query block in class3_training_triples.parquet must have >= 5 decoys."
        )
    if len(zero_truth) > 0:
        pytest.fail(
            f"SUPERVISION DEGENERACY: {len(zero_truth)} queries have 0 truths! "
            f"Sample: {zero_truth['query_id'].head(5).to_list()}. "
            f"Every query block in class3_training_triples.parquet must have >= 1 truth."
        )
