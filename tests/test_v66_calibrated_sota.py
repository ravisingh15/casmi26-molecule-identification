"""Unit tests for CASMI 2026 v66 Calibrated SOTA Pipeline."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
V66_DIR = ROOT / "notebooks/casmi26-v66-calibrated-sota"
V66_NB = V66_DIR / "casmi26-v66-calibrated-sota.ipynb"
V66_META = V66_DIR / "kernel-metadata.json"
V66_MANIFEST = V66_DIR / "build_manifest.json"


@pytest.fixture
def v66_notebook_dict():
    assert V66_NB.is_file(), f"Notebook missing: {V66_NB}"
    return json.loads(V66_NB.read_text(encoding="utf-8"))


def test_v66_cell1_calibrated_weights(v66_notebook_dict):
    c1 = "".join(v66_notebook_dict["cells"][1]["source"])
    assert "POP_W, SPEC_W, NP_W = 0.10, 0.08, 0.06" in c1, "Calibrated weights missing in Cell 1"
    assert "LIB_HIT_GATE = 0.82" in c1, "Calibrated LIB_HIT_GATE missing in Cell 1"
    assert "PIN_OLD_LEADER = True" in c1, "PIN_OLD_LEADER missing in Cell 1"
    assert "OUTSIDER_FILL = True" in c1, "OUTSIDER_FILL missing in Cell 1"


def test_v66_cell8_np_candidate_bank(v66_notebook_dict):
    c8 = "".join(v66_notebook_dict["cells"][8]["source"])
    assert "natural_products_candidate_bank.parquet" in c8, "Curated NP Bank missing in Cell 8"
    assert "MODULES['outsiders.py']" in c8, "outsiders.py module definition missing in Cell 8"
    assert "curated_np_bank" in c8, "curated_np_bank source tag missing in Cell 8"


def test_v66_cell15_strict_locked_rank1(v66_notebook_dict):
    c15 = "".join(v66_notebook_dict["cells"][15]["source"])
    assert "STRICT INCHIKEY14 DEDUPLICATION ASSERTION PASSED" in c15
    assert "PROMOTE_RANK1_ISOMER" not in c15, "Rank 1 promotion bug must NOT exist in v66"
    assert "leader = p[0]" in c15, "Physical cleavage leader preservation missing"


def test_v66_metadata_and_manifest():
    assert V66_META.is_file(), "Metadata file missing"
    assert V66_MANIFEST.is_file(), "Manifest file missing"
    
    meta = json.loads(V66_META.read_text(encoding="utf-8"))
    assert meta["id"] == "ravisinghiitbhu/casmi26-v66-calibrated-sota"
    assert "ravisinghiitbhu/casmi26-curated-np-bank" in meta["dataset_sources"]
    assert "enveda-CASMI26-molecule-id-mass-spectra" in meta["competition_sources"]

    manifest = json.loads(V66_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["pop_w"] == 0.10
    assert manifest["spec_w"] == 0.08
    assert manifest["np_w"] == 0.06
    assert manifest["lib_hit_gate"] == 0.82
