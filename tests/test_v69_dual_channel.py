"""Unit tests for CASMI 2026 v69 Dual-Channel De Novo Generation Pipeline."""
from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
V69_DIR = ROOT / "notebooks/casmi26-v69-dual-channel-sota"
V69_NB = V69_DIR / "casmi26-v69-dual-channel-sota.ipynb"
V69_META = V69_DIR / "kernel-metadata.json"
V69_MANIFEST = V69_DIR / "build_manifest.json"


@pytest.fixture
def v69_notebook_dict():
    assert V69_NB.is_file(), f"Notebook missing: {V69_NB}"
    return json.loads(V69_NB.read_text(encoding="utf-8"))


def test_v69_frozen_sha256_integrity(v69_notebook_dict):
    c8 = "".join(v69_notebook_dict["cells"][8]["source"])
    m_b64 = re.search(r"FROZEN_B64\s*=\s*['\"]([^'\"]+)['\"]", c8)
    m_sha = re.search(r"FROZEN_SHA256\s*=\s*['\"]([^'\"]+)['\"]", c8)
    assert m_b64, "FROZEN_B64 not found in Cell 8"
    assert m_sha, "FROZEN_SHA256 not found in Cell 8"

    inner_bytes = base64.b64decode(m_b64.group(1))
    computed_sha = hashlib.sha256(inner_bytes).hexdigest()
    assert m_sha.group(1) == computed_sha, (
        f"FROZEN_SHA256 mismatch: {m_sha.group(1)} != {computed_sha}"
    )


def test_v69_cell8_frozen_payload_dual_channel_engine(v69_notebook_dict):
    c8 = "".join(v69_notebook_dict["cells"][8]["source"])
    m = re.search(r"FROZEN_B64\s*=\s*['\"]([^'\"]+)['\"]", c8)
    raw_inner = base64.b64decode(m.group(1)).decode("utf-8", errors="ignore")
    inner_nb = json.loads(raw_inner)

    # Verify Cell 36 has both channels enabled
    c36 = "".join(inner_nb["cells"][36]["source"])
    assert "gen_n_analog=30" in c36, "gen_n_analog=30 missing in inner Cell 36"
    assert "gen_fp_parents=15" in c36, "gen_fp_parents=15 missing in inner Cell 36"
    assert "gen_fp_win_da=45.0" in c36, "gen_fp_win_da=45.0 missing in inner Cell 36"
    assert "gen_max_total=300" in c36, "gen_max_total=300 missing in inner Cell 36"

    # Verify Cell 27 has hybrid derive and dual engine injection
    c27 = "".join(inner_nb["cells"][27]["source"])
    assert "_HYBRID_DERIVE_B64" in c27, "_HYBRID_DERIVE_B64 missing in inner Cell 27"
    assert "derive.py" in c27, "derive.py missing in inner Cell 27"
    assert "_DUAL_ENGINE_B64" in c27, "_DUAL_ENGINE_B64 missing in inner Cell 27"
    assert "engine.py" in c27, "engine.py missing in inner Cell 27"


def test_v69_cell15_strict_locked_rank1(v69_notebook_dict):
    c15 = "".join(v69_notebook_dict["cells"][15]["source"])
    assert "STRICT INCHIKEY14 DEDUPLICATION ASSERTION PASSED" in c15
    assert "PROMOTE_RANK1_ISOMER" not in c15, "Rank 1 promotion bug must NOT exist in v69"
    assert "leader = p[0]" in c15, "Physical cleavage leader preservation missing"


def test_v69_metadata_and_manifest():
    assert V69_META.is_file(), "Metadata file missing"
    assert V69_MANIFEST.is_file(), "Manifest file missing"

    meta = json.loads(V69_META.read_text(encoding="utf-8"))
    assert meta["id"] == "ravisinghiitbhu/casmi26-v69-dual-channel-sota"
    assert "ravisinghiitbhu/casmi26-curated-np-bank" in meta["dataset_sources"]
    assert "enveda-CASMI26-molecule-id-mass-spectra" in meta["competition_sources"]

    manifest = json.loads(V69_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["gen_n_analog"] == 30
    assert manifest["gen_fp_parents"] == 15
    assert manifest["gen_max_total"] == 300
