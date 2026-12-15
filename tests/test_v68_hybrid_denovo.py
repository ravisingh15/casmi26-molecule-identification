"""Unit tests for CASMI 2026 v68 Hybrid De Novo Generation Pipeline."""
from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
V68_DIR = ROOT / "notebooks/casmi26-v68-hybrid-denovo"
V68_NB = V68_DIR / "casmi26-v68-hybrid-denovo.ipynb"
V68_META = V68_DIR / "kernel-metadata.json"
V68_MANIFEST = V68_DIR / "build_manifest.json"


@pytest.fixture
def v68_notebook_dict():
    assert V68_NB.is_file(), f"Notebook missing: {V68_NB}"
    return json.loads(V68_NB.read_text(encoding="utf-8"))


def test_v68_frozen_sha256_integrity(v68_notebook_dict):
    c8 = "".join(v68_notebook_dict["cells"][8]["source"])
    m_b64 = re.search(r"FROZEN_B64\s*=\s*['\"]([^'\"]+)['\"]", c8)
    m_sha = re.search(r"FROZEN_SHA256\s*=\s*['\"]([^'\"]+)['\"]", c8)
    assert m_b64, "FROZEN_B64 not found in Cell 8"
    assert m_sha, "FROZEN_SHA256 not found in Cell 8"

    inner_bytes = base64.b64decode(m_b64.group(1))
    computed_sha = hashlib.sha256(inner_bytes).hexdigest()
    assert m_sha.group(1) == computed_sha, (
        f"FROZEN_SHA256 mismatch: {m_sha.group(1)} != {computed_sha}"
    )


def test_v68_cell8_frozen_payload_hybrid_engine(v68_notebook_dict):
    c8 = "".join(v68_notebook_dict["cells"][8]["source"])
    m = re.search(r"FROZEN_B64\s*=\s*['\"]([^'\"]+)['\"]", c8)
    raw_inner = base64.b64decode(m.group(1)).decode("utf-8", errors="ignore")
    inner_nb = json.loads(raw_inner)

    # Verify Cell 36 has gen_n_analog=30 and gen_max_total=300
    c36 = "".join(inner_nb["cells"][36]["source"])
    assert "gen_n_analog=30" in c36, "gen_n_analog=30 missing in inner Cell 36"
    assert "gen_max_total=300" in c36, "gen_max_total=300 missing in inner Cell 36"

    # Verify Cell 27 has hybrid derive injection
    c27 = "".join(inner_nb["cells"][27]["source"])
    assert "_HYBRID_DERIVE_B64" in c27, "_HYBRID_DERIVE_B64 missing in inner Cell 27"
    assert "derive.py" in c27, "derive.py missing in inner Cell 27"


def test_v68_cell15_strict_locked_rank1(v68_notebook_dict):
    c15 = "".join(v68_notebook_dict["cells"][15]["source"])
    assert "STRICT INCHIKEY14 DEDUPLICATION ASSERTION PASSED" in c15
    assert "PROMOTE_RANK1_ISOMER" not in c15, "Rank 1 promotion bug must NOT exist in v68"
    assert "leader = p[0]" in c15, "Physical cleavage leader preservation missing"


def test_v68_metadata_and_manifest():
    assert V68_META.is_file(), "Metadata file missing"
    assert V68_MANIFEST.is_file(), "Manifest file missing"

    meta = json.loads(V68_META.read_text(encoding="utf-8"))
    assert meta["id"] == "ravisinghiitbhu/casmi26-v68-hybrid-denovo"
    assert "ravisinghiitbhu/casmi26-curated-np-bank" in meta["dataset_sources"]
    assert "enveda-CASMI26-molecule-id-mass-spectra" in meta["competition_sources"]

    manifest = json.loads(V68_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["gen_n_analog"] == 30
    assert manifest["gen_max_total"] == 300
