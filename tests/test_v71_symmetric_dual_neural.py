"""Unit tests for CASMI 2026 v71 Symmetric Dual-Space Neural Ensemble Pipeline."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks/casmi26-v71-symmetric-dual-neural/casmi26-v71-symmetric-dual-neural.ipynb"
META_PATH = ROOT / "notebooks/casmi26-v71-symmetric-dual-neural/kernel-metadata.json"
MANIFEST_PATH = ROOT / "notebooks/casmi26-v71-symmetric-dual-neural/build_manifest.json"


@pytest.fixture
def v71_notebook():
    assert NB_PATH.is_file(), f"{NB_PATH} missing"
    return json.loads(NB_PATH.read_text(encoding="utf-8"))


def test_v71_metadata_and_manifest():
    assert META_PATH.is_file(), "Metadata file missing"
    assert MANIFEST_PATH.is_file(), "Manifest file missing"

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    assert meta["id"] == "ravisinghiitbhu/casmi26-v71-symmetric-dual-neural"
    assert "bgunshui/casmi26-scorer-train-public" in meta["kernel_sources"]
    assert "sanpier/casmi-spectrum-model-v1" in meta["dataset_sources"]
    assert meta["enable_gpu"] is True

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["w_public"] == 0.35
    assert manifest["w_ours"] == 0.65
    assert manifest["lib_hit_gate"] == 0.80


def test_v71_cell1_configuration(v71_notebook):
    c1 = "".join(v71_notebook["cells"][1]["source"])
    assert "LIB_HIT_GATE = 0.80" in c1
    assert "VARIANT = 'CUSTOM'" in c1
    assert "ENABLE_K14_DEDUP = True" in c1


def test_v71_cell11_symmetric_neural_ensemble(v71_notebook):
    c11 = "".join(v71_notebook["cells"][11]["source"])
    assert "_swap_to_ours" in c11
    assert "PUB_BUNDLE = BUNDLE" in c11
    assert "neural_public.parquet" in c11
    assert "neural_ours.parquet" in c11
    assert "outsider_public.parquet" in c11
    assert "outsider_ours.parquet" in c11
    assert "ENSEMBLE primary neural = 0.35*z(public) + 0.65*z(ours)" in c11
    assert "ENSEMBLE outsider neural = 0.35*z(public) + 0.65*z(ours)" in c11


def test_v71_cell15_strict_dedup_and_rank1_shield(v71_notebook):
    c15 = "".join(v71_notebook["cells"][15]["source"])
    assert "STRICT INCHIKEY14 DEDUPLICATION ASSERTION PASSED" in c15
    assert "Duplicate InChIKey14 skeleton detected" in c15
    assert "if p[0] != v[0]:" in c15
    assert "leader = p[0]" in c15
    assert "leader = c[0]" in c15


def test_v71_syntax_compilation(v71_notebook):
    for i, cell in enumerate(v71_notebook["cells"]):
        if cell.get("cell_type") == "code":
            src = "".join(cell["source"])
            try:
                compile(src, f"v71_cell_{i}", "exec")
            except SyntaxError as e:
                pytest.fail(f"Cell {i} failed syntax compilation: {e}")
