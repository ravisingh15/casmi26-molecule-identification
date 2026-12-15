"""Unit tests for v62 MIDX Dedup pipeline."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks/casmi26-v62-midx-dedup/casmi26-v62-midx-dedup.ipynb"
META_PATH = ROOT / "notebooks/casmi26-v62-midx-dedup/kernel-metadata.json"
MANIFEST_PATH = ROOT / "notebooks/casmi26-v62-midx-dedup/build_manifest.json"


def test_v62_files_exist():
    assert NB_PATH.is_file(), f"{NB_PATH} missing"
    assert META_PATH.is_file(), f"{META_PATH} missing"
    assert MANIFEST_PATH.is_file(), f"{MANIFEST_PATH} missing"


def test_v62_configuration_and_dedup():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))

    # Cell 1: 0.479 base configuration
    c1 = "".join(nb["cells"][1]["source"])
    assert "VARIANT = 'CUSTOM'" in c1
    assert "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)" in c1
    assert "ENABLE_K14_DEDUP = True" in c1
    assert "POP_W, SPEC_W, NP_W = 0.10, 0.05, 0.02" in c1

    # Cell 15: Merge & Strict Deduplication
    c15 = "".join(nb["cells"][15]["source"])
    assert "def pxm_merge" in c15
    assert "_to_k14" in c15
    assert "STRICT INCHIKEY14 DEDUPLICATION ASSERTION PASSED" in c15
    assert "Duplicate InChIKey14 skeleton detected" in c15


def test_v62_syntax_compilation():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            src = "".join(cell["source"])
            try:
                compile(src, f"cell_{i}", "exec")
            except SyntaxError as e:
                pytest.fail(f"Cell {i} failed syntax compilation: {e}")
