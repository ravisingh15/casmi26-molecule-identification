"""Unit tests for CASMI 2026 v72 Polarity-Aware Physical Rescoring Pipeline."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks/casmi26-v72-polarity-aware-physics/casmi26-v72-polarity-aware-physics.ipynb"
META_PATH = ROOT / "notebooks/casmi26-v72-polarity-aware-physics/kernel-metadata.json"
MANIFEST_PATH = ROOT / "notebooks/casmi26-v72-polarity-aware-physics/build_manifest.json"


@pytest.fixture
def v72_notebook():
    assert NB_PATH.is_file(), f"{NB_PATH} missing"
    return json.loads(NB_PATH.read_text(encoding="utf-8"))


def test_v72_metadata_and_manifest():
    assert META_PATH.is_file(), "Metadata file missing"
    assert MANIFEST_PATH.is_file(), "Manifest file missing"

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    assert meta["id"] == "ravisinghiitbhu/casmi26-v72-polarity-aware-physics"
    assert "bgunshui/casmi26-scorer-train-public" in meta["kernel_sources"]
    assert "sanpier/casmi-spectrum-model-v1" in meta["dataset_sources"]
    assert meta["enable_gpu"] is True

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["w_public"] == 0.35
    assert manifest["w_ours"] == 0.65
    assert manifest["lib_hit_gate"] == 0.80
    assert "post_hash" in manifest


def test_v72_cell10_polarity_aware_physics(v72_notebook):
    c10 = "".join(v72_notebook["cells"][10]["source"])
    assert "is_neg=any(s.get('mode')==-1 for s in spec)" in c10
    assert "('[M+H]+' if mode==1 else '[M-H]-')" in c10
    assert "if supports<1 and margin<.12:continue" in c10
    assert "assert __import__('hashlib').sha256(_post.encode()).hexdigest() ==" in c10

    # Execute Cell 10 in a clean namespace to verify the hash assertion actually passes!
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ns = {"ROOT": Path(td), "CODE": Path(td)}
        exec(c10, ns)
        assert (Path(td) / "frag_rescore.py").is_file()
        assert (Path(td) / "parallax_physical.py").is_file()


def test_v72_cell11_symmetric_neural_ensemble(v72_notebook):
    c11 = "".join(v72_notebook["cells"][11]["source"])
    assert "_swap_to_ours" in c11
    assert "ENSEMBLE primary neural = 0.35*z(public) + 0.65*z(ours)" in c11
    assert "ENSEMBLE outsider neural = 0.35*z(public) + 0.65*z(ours)" in c11


def test_v72_cell15_strict_dedup_and_rank1_shield(v72_notebook):
    c15 = "".join(v72_notebook["cells"][15]["source"])
    assert "STRICT INCHIKEY14 DEDUPLICATION ASSERTION PASSED" in c15
    assert "Duplicate InChIKey14 skeleton detected" in c15


def test_v72_syntax_compilation(v72_notebook):
    for i, cell in enumerate(v72_notebook["cells"]):
        if cell.get("cell_type") == "code":
            src = "".join(cell["source"])
            try:
                compile(src, f"v72_cell_{i}", "exec")
            except SyntaxError as e:
                pytest.fail(f"Cell {i} failed syntax compilation: {e}")
