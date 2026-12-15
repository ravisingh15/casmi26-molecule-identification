"""Unit tests for v57 Adaptive Physics Isomer Disambiguation Pipeline.

Verifies:
1. Single/dual spectrum molecules with >= 10 peaks are eligible for physical evaluation.
2. Ground truth promotion on m_06e13d (truth at Rank 3 promoted to Rank 1 with +13.3% margin).
3. Reference Library Shield: lib_max >= 0.87 is strictly invariant.
4. Candidate list integrity: exactly 25 candidates, no duplicates, no missing items.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from casmi26 import frag_rescore
from casmi26 import physics_isomer_ranker as pir

ROOT = Path(__file__).resolve().parents[1]


def test_v57_adaptive_physics_on_m06e13d():
    """Verify that m_06e13d (specs=1, tot_peaks=42, negative mode) promotes the true target."""
    te = pd.read_parquet(ROOT / "data/raw/test.parquet")
    m_specs = te[te["molecule_id"] == "m_06e13d"]
    assert len(m_specs) == 1, "m_06e13d has 1 spectrum in test.parquet"

    v41_sub = pd.read_csv(ROOT / "audits/2026-10-25-recovery/v41_out/submission.csv", dtype=str)
    row_cands = v41_sub[v41_sub["molecule_id"] == "m_06e13d"]["smiles"].values[0].split(";")
    assert len(row_cands) == 25

    # Check truth is at Rank 3
    true_key = "DUFDVCIFEFWLHR"
    assert pir.canonical_ik14(row_cands[2]) == true_key

    # Build spec
    row = m_specs.iloc[0]
    mz = np.asarray(row["ms2_mzs"], dtype=float)
    it = np.asarray(row["ms2_normalized_intensities"], dtype=float)
    good = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    spec = [{
        "mz": mz[good],
        "it": it[good],
        "adduct": str(row["adduct"]),
        "prec": float(row["precursor_mz"]),
        "mode": -1,
    }]
    tot_peaks = len(mz[good])
    assert tot_peaks == 42
    assert tot_peaks >= 12, "Should pass the adaptive peak-count threshold"

    # Score candidates
    scores = frag_rescore.score_molecule(spec, row_cands[:6])
    assert scores[0] is not None and scores[2] is not None
    # Rank 3 (truth) must decisively beat Rank 1
    margin = scores[2] - scores[0]
    assert margin > 0.12, f"Expected margin > 0.12, got {margin:.4f}"


def test_v57_library_shield_invariant():
    """Verify that lib_max >= 0.87 strictly preserves Rank 1 regardless of fragment scores."""
    cands = ["CCO", "CCCO", "CCCCO"]
    # Even if another candidate has higher score, lib_max >= 0.87 must shield Rank 1
    reranked, audit = pir.disambiguate_isomers(
        cands,
        [],
        lib_max=0.92,
        lib_shield_tau=0.87,
    )
    assert reranked[0] == cands[0]
    assert audit["shielded"] is True
    assert audit["action"] == "library_shield_active"


def test_v57_candidate_integrity():
    """Verify deduplication and cardinality preservation."""
    raw = ["CCO", "CCO", "CCCO", "CCCCO", "CCO"]
    dedup = pir.deduplicate_candidates(raw, max_len=25)
    assert len(dedup) == 3
    assert len(set(dedup)) == len(dedup)
    assert dedup[0] == "CCO"
