"""Tests for v65-np-sota pipeline and notebook."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks/casmi26-v65-np-sota/casmi26-v65-np-sota.ipynb"
META_PATH = ROOT / "notebooks/casmi26-v65-np-sota/kernel-metadata.json"
MANIFEST_PATH = ROOT / "notebooks/casmi26-v65-np-sota/build_manifest.json"


def test_v65_artifacts_exist():
    assert NB_PATH.is_file(), f"Notebook not found: {NB_PATH}"
    assert META_PATH.is_file(), f"Metadata not found: {META_PATH}"
    assert MANIFEST_PATH.is_file(), f"Manifest not found: {MANIFEST_PATH}"


def test_v65_metadata_and_datasets():
    meta = json.loads(META_PATH.read_text())
    assert meta["id"] == "ravisinghiitbhu/casmi26-v65-np-sota"
    assert meta["enable_gpu"] == "true"
    assert meta["enable_internet"] == "false"
    assert "ravisinghiitbhu/casmi26-curated-np-bank" in meta["dataset_sources"]
    assert "metric/rdkit-2026-3-3-wheel" in meta["dataset_sources"]


def test_v65_cell8_outsiders_integrity():
    nb = json.loads(NB_PATH.read_text())
    c8 = "".join(nb["cells"][8]["source"])
    ns = {}
    exec(c8, ns)
    assert "outsiders.py" in ns["MODULES"]
    assert "outsiders.py" in ns["MODULE_SHA256"]
    computed_hash = hashlib.sha256(ns["MODULES"]["outsiders.py"].encode("utf-8")).hexdigest()
    assert ns["MODULE_SHA256"]["outsiders.py"] == computed_hash, "Hash mismatch in cell 8 MODULE_SHA256"
    assert "natural_products_candidate_bank.parquet" in ns["MODULES"]["outsiders.py"]
    assert "curated_np_bank" in ns["MODULES"]["outsiders.py"]


def test_v65_invariants_preserved():
    nb = json.loads(NB_PATH.read_text())
    # Cell 1: Rank 1 is NOT promoted
    c1 = "".join(nb["cells"][1]["source"])
    assert "PROMOTE_RANK1_ISOMER" not in c1
    # Cell 15: Strict deduplication & strictly locked Rank 1
    c15 = "".join(nb["cells"][15]["source"])
    assert "STRICT INCHIKEY14 DEDUPLICATION ASSERTION PASSED" in c15
    assert "PROMOTE_RANK1_ISOMER" not in c15
