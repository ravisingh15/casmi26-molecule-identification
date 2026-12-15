"""Unit tests for v63 Rank 1 Intra-Formula Promoter pipeline."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks/casmi26-v63-r1-promoter/casmi26-v63-r1-promoter.ipynb"
META_PATH = ROOT / "notebooks/casmi26-v63-r1-promoter/kernel-metadata.json"
MANIFEST_PATH = ROOT / "notebooks/casmi26-v63-r1-promoter/build_manifest.json"


def test_v63_files_exist():
    assert NB_PATH.is_file(), f"{NB_PATH} missing"
    assert META_PATH.is_file(), f"{META_PATH} missing"
    assert MANIFEST_PATH.is_file(), f"{MANIFEST_PATH} missing"


def test_v63_configuration_and_r1_promoter():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))

    # Cell 1: Configuration
    c1 = "".join(nb["cells"][1]["source"])
    assert "PROMOTE_RANK1_ISOMER = True" in c1
    assert "R1_PROMOTION_MARGIN = 0.04" in c1

    # Cell 15: Merge & Promotion
    c15 = "".join(nb["cells"][15]["source"])
    assert "_to_formula" in c15
    assert "CalcMolFormula" in c15
    assert "counts['r1_promotions']" in c15
    assert "STRICT INCHIKEY14 DEDUPLICATION ASSERTION PASSED" in c15


def test_v63_syntax_compilation():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            src = "".join(cell["source"])
            try:
                compile(src, f"cell_{i}", "exec")
            except SyntaxError as e:
                pytest.fail(f"Cell {i} failed syntax compilation: {e}")
