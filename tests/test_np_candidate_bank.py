"""Tests for Curated Natural Product Candidate Bank."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import polars as pl
import pytest

BANK_PATH = Path(__file__).resolve().parents[1] / "data/curated/natural_products_candidate_bank.parquet"


def test_bank_file_exists():
    assert BANK_PATH.is_file(), f"Candidate bank not found at {BANK_PATH}"
    assert BANK_PATH.stat().st_size > 5 * 1024 * 1024, "File size suspiciously small (<5MB)"


def test_bank_schema_and_integrity():
    df = pl.read_parquet(BANK_PATH)
    expected_cols = [
        "inchikey14",
        "smiles",
        "formula",
        "monoisotopic_mass",
        "source_count",
        "in_coconut",
        "in_lotus",
        "in_chebi",
        "in_lmsd",
        "in_npatlas",
        "in_foodb",
        "in_hmdb",
        "in_pubchem_lit",
        "in_pubchemlite",
        "is_literature_confirmed",
        "literature_references",
        "pubmed_articles",
        "sources",
        "raw_mentions",
    ]
    assert df.columns == expected_cols
    assert len(df) >= 500000, f"Expected at least 500k molecules, got {len(df)}"

    # Check nulls
    assert df["inchikey14"].null_count() == 0
    assert df["smiles"].null_count() == 0
    assert df["monoisotopic_mass"].null_count() == 0

    # Check InChIKey14 uniqueness
    assert df["inchikey14"].n_unique() == len(df), "Duplicate InChIKey14 detected in curated bank!"


def test_bank_sorted_by_mass():
    df = pl.read_parquet(BANK_PATH, columns=["monoisotopic_mass"])
    masses = df["monoisotopic_mass"].to_numpy()
    assert np.all(np.diff(masses) >= 0), "Monoisotopic mass is not monotonically sorted!"


def test_bank_fast_binary_search():
    df = pl.read_parquet(BANK_PATH, columns=["inchikey14", "monoisotopic_mass"])
    masses = df["monoisotopic_mass"].to_numpy()

    # Search for caffeine mass: 194.080376
    target_mass = 194.080376
    tol_da = target_mass * 10e-6  # 10 ppm
    left = np.searchsorted(masses, target_mass - tol_da, side="left")
    right = np.searchsorted(masses, target_mass + tol_da, side="right")

    assert right > left, f"Should find candidates near mass {target_mass}"
    subset = df[left:right]
    assert len(subset) > 0
    # Caffeine InChIKey14 is RYYVLZVUVIJVGH
    caffeine_found = "RYYVLZVUVIJVGH" in subset["inchikey14"].to_list()
    assert caffeine_found, "Caffeine skeleton should be retrieved within 10 ppm"
