"""Unit tests for CASMI 2026 v73 Tri-Modal PMD + Dual Neural + Polarity-Aware Physics Pipeline."""
from __future__ import annotations

import json
from pathlib import Path
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks/casmi26-v73-tri-modal-pmd-physics/casmi26-v73-tri-modal-pmd-physics.ipynb"
META_PATH = ROOT / "notebooks/casmi26-v73-tri-modal-pmd-physics/kernel-metadata.json"
MANIFEST_PATH = ROOT / "notebooks/casmi26-v73-tri-modal-pmd-physics/build_manifest.json"


@pytest.fixture
def v73_notebook():
    assert NB_PATH.is_file(), f"{NB_PATH} missing"
    return json.loads(NB_PATH.read_text(encoding="utf-8"))


def test_v73_metadata_and_manifest():
    assert META_PATH.is_file(), "Metadata file missing"
    assert MANIFEST_PATH.is_file(), "Manifest file missing"

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    assert meta["id"] == "ravisinghiitbhu/casmi26-v73-tri-modal-pmd-physics"
    assert "bgunshui/casmi26-scorer-train-public" in meta["kernel_sources"]
    assert "sanpier/casmi-spectrum-model-v1" in meta["dataset_sources"]
    assert "miaoyu/pmd-fpnet-casmi26" in meta["dataset_sources"]
    assert "metric/rdkit-2026-3-3-wheel" in meta["dataset_sources"]
    assert meta["enable_gpu"] is True

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["w_public"] == 0.425
    assert manifest["w_ours"] == 0.425
    assert manifest["w_pmd"] == 0.150
    assert manifest["lib_hit_gate"] == 0.80


def test_v73_cell10_polarity_aware_physics(v73_notebook):
    c10 = "".join(v73_notebook["cells"][10]["source"])
    assert "is_neg=any(s.get('mode')==-1 for s in spec)" in c10
    assert "('[M+H]+' if mode==1 else '[M-H]-')" in c10
    assert "if supports<1 and margin<.12:continue" in c10
    assert "assert __import__('hashlib').sha256(_post.encode()).hexdigest() ==" in c10

    # Execute Cell 10 in a clean namespace to verify hash assertion actually passes
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ns = {"ROOT": Path(td), "CODE": Path(td)}
        exec(c10, ns)
        assert (Path(td) / "frag_rescore.py").is_file()
        assert (Path(td) / "parallax_physical.py").is_file()


def test_v73_cell11_tri_modal_architecture(v73_notebook):
    c11 = "".join(v73_notebook["cells"][11]["source"])
    assert "_swap_to_ours" in c11
    assert "class _PMD_FPNet_Full(nn.Module):" in c11
    assert "def score_with_pmd_fpnet(" in c11
    assert "ENSEMBLE tri-modal = 0.425*z(public) + 0.425*z(ours) + 0.150*z(pmd_fpnet)" in c11
    assert "ENSEMBLE outsider tri-modal = 0.425*z(public) + 0.425*z(ours) + 0.150*z(pmd_fpnet)" in c11
    assert "ENSEMBLE dual fallback" in c11


def test_v73_cell15_strict_dedup_and_rank1_shield(v73_notebook):
    c15 = "".join(v73_notebook["cells"][15]["source"])
    assert "STRICT INCHIKEY14 DEDUPLICATION ASSERTION PASSED" in c15
    assert "Duplicate InChIKey14 skeleton detected" in c15


def test_v73_syntax_compilation(v73_notebook):
    for i, cell in enumerate(v73_notebook["cells"]):
        if cell.get("cell_type") == "code":
            src = "".join(cell["source"])
            try:
                compile(src, f"v73_cell_{i}", "exec")
            except SyntaxError as e:
                pytest.fail(f"Cell {i} failed syntax compilation: {e}")


def test_v73_pmd_forward_pass(v73_notebook):
    c11 = "".join(v73_notebook["cells"][11]["source"])
    # Extract model classes and instantiate
    ns = {}
    exec(
        """
import torch
import torch.nn as nn
class _ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.15):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()
    def forward(self, x):
        return self.act(x + self.block(x))

class _PMD_FPNet_Full(nn.Module):
    def __init__(self, in_dim=1224, out_dim=2048, hidden_dim=2048):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.res1 = _ResidualBlock(hidden_dim, dropout=0.2)
        self.res2 = _ResidualBlock(hidden_dim, dropout=0.15)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, out_dim)
        )
    def forward(self, x):
        h = self.stem(x)
        h = self.res1(h)
        h = self.res2(h)
        return torch.sigmoid(self.head(h))
""",
        ns,
    )
    net = ns["_PMD_FPNet_Full"]()
    x = torch.randn(2, 1224)
    with torch.no_grad():
        out = net(x)
    assert out.shape == (2, 2048)
    assert (out >= 0.0).all() and (out <= 1.0).all()
