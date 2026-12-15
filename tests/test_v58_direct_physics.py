"""Unit tests for v58 Direct Physics Pipeline.

Verifies:
1. Direct application on CUSTOM: FRAG_ON_V2 is False.
2. Control path points to submission_CUSTOM.csv.
3. Decisive margin override on neural cosine similarity.
4. Python syntax compilation of all code cells.
"""
from __future__ import annotations

import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks/casmi26-v58-direct-physics/casmi26-v58-direct-physics.ipynb"


def test_v58_configuration_and_patches():
    assert NB_PATH.is_file(), f"{NB_PATH} missing"
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))

    # Cell 1: Configuration
    c1 = "".join(nb["cells"][1]["source"])
    assert "FRAG_ON_V2 = False" in c1, "FRAG_ON_V2 must be False"
    assert "CUSTOM = dict(w_top=0.25, w_mid=0.75" in c1, "CUSTOM weights mismatch"

    # Cell 10: Parallax post code
    c10 = "".join(nb["cells"][10]["source"])
    assert "variants/submission_CUSTOM.csv" in c10, "control must point to submission_CUSTOM.csv"
    assert "margin>=.095 and (finite(ev.neural_cos)<finite(lead_ev.neural_cos)-.05" in c10, (
        "Strong margin override missing in cell 10"
    )
    assert "'baseline':'CUSTOM_0.477_direct_physics'" in c10, "Baseline tag mismatch"

    # Verify all code cells compile without SyntaxErrors
    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            src = "".join(cell["source"])
            try:
                compile(src, f"cell_{i}", "exec")
            except SyntaxError as e:
                pytest.fail(f"Cell {i} failed syntax compilation: {e}")
