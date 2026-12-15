"""Unit tests for CASMI 2026 v70 Dual-Model Neural Ensemble Pipeline."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks/casmi26-v70-dual-neural-sota/casmi26-v70-dual-neural-sota.ipynb"
META_PATH = ROOT / "notebooks/casmi26-v70-dual-neural-sota/kernel-metadata.json"
MANIFEST_PATH = ROOT / "notebooks/casmi26-v70-dual-neural-sota/build_manifest.json"


@pytest.fixture
def v70_notebook():
    assert NB_PATH.is_file(), f"{NB_PATH} missing"
    return json.loads(NB_PATH.read_text(encoding="utf-8"))


def test_v70_metadata_and_manifest():
    assert META_PATH.is_file(), "Metadata file missing"
    assert MANIFEST_PATH.is_file(), "Manifest file missing"

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    assert meta["id"] == "ravisinghiitbhu/casmi26-v70-dual-neural-sota"
    assert "bgunshui/casmi26-scorer-train-public" in meta["kernel_sources"]
    assert "sanpier/casmi-spectrum-model-v1" in meta["dataset_sources"]
    assert meta["enable_gpu"] is True

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["w_public"] == 0.35
    assert manifest["w_ours"] == 0.65


def test_v70_cell11_neural_ensemble(v70_notebook):
    c11 = "".join(v70_notebook["cells"][11]["source"])
    assert "_swap_to_ours" in c11
    assert "PUB_BUNDLE = BUNDLE" in c11
    assert "neural_public.parquet" in c11
    assert "neural_ours.parquet" in c11
    assert "0.35 * _z" in c11
    assert "0.65 * _z" in c11


def test_v70_cell15_strict_dedup_and_rank1_shield(v70_notebook):
    c15 = "".join(v70_notebook["cells"][15]["source"])
    assert "STRICT INCHIKEY14 DEDUPLICATION ASSERTION PASSED" in c15
    assert "Duplicate InChIKey14 skeleton detected" in c15
    assert "if p[0] != v[0]:" in c15
    assert "leader = p[0]" in c15
    assert "leader = c[0]" in c15


def test_v70_syntax_compilation(v70_notebook):
    for i, cell in enumerate(v70_notebook["cells"]):
        if cell.get("cell_type") == "code":
            src = "".join(cell["source"])
            try:
                compile(src, f"v70_cell_{i}", "exec")
            except SyntaxError as e:
                pytest.fail(f"Cell {i} failed syntax compilation: {e}")
