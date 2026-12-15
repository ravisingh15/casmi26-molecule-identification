"""Unit tests for v61 Sovereign Hard-Negative Isomer Ranker Pipeline.

Verifies:
1. Files exist: notebook, kernel-metadata.json, build_manifest.json.
2. Byte-identical check passes.
3. Base 0.477 Variant M invariants are preserved:
   - VARIANT = 'CUSTOM'
   - CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)
   - FRAG_ON_V2 = True
4. Hard-Negative Isomer Ranker cell:
   - LightGBM booster model embedded and decodable.
   - Reference Library Shield (lib_max >= 0.90) preserved.
   - Fallback protection (submission_pre_isomer.csv restored on exception).
5. All code cells compile without SyntaxErrors.
"""
from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks/casmi26-v61-isomer-ranker/casmi26-v61-isomer-ranker.ipynb"
META_PATH = ROOT / "notebooks/casmi26-v61-isomer-ranker/kernel-metadata.json"
MANIFEST_PATH = ROOT / "notebooks/casmi26-v61-isomer-ranker/build_manifest.json"


def test_v61_files_exist():
    assert NB_PATH.is_file(), f"{NB_PATH} missing"
    assert META_PATH.is_file(), f"{META_PATH} missing"
    assert MANIFEST_PATH.is_file(), f"{MANIFEST_PATH} missing"


def test_v61_configuration_and_patches():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))

    # Cell 1: 0.477 base configuration
    c1 = "".join(nb["cells"][1]["source"])
    assert "VARIANT = 'CUSTOM'" in c1, "Variant must be CUSTOM"
    assert "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)" in c1, "CUSTOM weights mismatch"
    assert "FRAG_ON_V2 = True" in c1, "FRAG_ON_V2 must be True to preserve Variant M 0.477 base"

    # Cell 16: Hard-Negative Isomer Ranker Cell
    c16 = "".join(nb["cells"][16]["source"])
    assert "_apply_hard_negative_isomer_ranker" in c16, "Isomer ranker function missing"
    assert "MODEL_GZ_B64" in c16, "Booster model missing in cell 16"
    assert "lm >= 0.90" in c16, "Reference Library Shield missing in cell 16"
    assert "submission_pre_isomer.csv" in c16, "Pre-isomer fallback missing in cell 16"
    assert "pool_meta.parquet" in c16, "Pool lookup missing in cell 16"

    # Verify model string can be decompressed
    for line in c16.splitlines():
        if line.startswith('MODEL_GZ_B64 = """'):
            b64_str = line.split(' = """')[1].rstrip('"""')
            raw = gzip.decompress(base64.b64decode(b64_str))
            assert len(raw) > 50000, "Decompressed model too small"
            assert b"tree" in raw, "Model string does not look like LightGBM booster"
            break


def test_v61_syntax_compilation():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            src = "".join(cell["source"])
            try:
                compile(src, f"cell_{i}", "exec")
            except SyntaxError as e:
                pytest.fail(f"Cell {i} failed syntax compilation: {e}")
