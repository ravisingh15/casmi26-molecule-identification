"""Unit tests for v60 Deep Physics Pipeline.

Verifies:
1. Expanded top-1 contender search to rank 11.
2. Expanded adjacent swap range to rank 16.
3. Increased swap budget to 4 swaps per molecule.
4. Preserved v59 unlocked physics invariants (combined evidence pool, decisive margin override).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks/casmi26-v60-deep-physics/casmi26-v60-deep-physics.ipynb"
META_PATH = ROOT / "notebooks/casmi26-v60-deep-physics/kernel-metadata.json"
MANIFEST_PATH = ROOT / "notebooks/casmi26-v60-deep-physics/build_manifest.json"


def test_v60_files_exist():
    assert NB_PATH.is_file(), f"{NB_PATH} missing"
    assert META_PATH.is_file(), f"{META_PATH} missing"
    assert MANIFEST_PATH.is_file(), f"{MANIFEST_PATH} missing"


def test_v60_notebook_invariants():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    c10 = "".join(nb["cells"][10]["source"])

    # Invariants for deep physics
    assert "for ix,s in enumerate(control[1:min(11,n)],1):" in c10
    assert "for i in range(2,min(16,n)):" in c10
    assert "if swaps>=4:break" in c10
    assert "CUSTOM_0.477_deep_physics" in c10

    # Invariants inherited from v59
    assert "if len(outsider):listed=pd.concat([listed,outsider],ignore_index=True)" in c10
    assert "margin>=.095 and (finite(ev.neural_cos)<finite(lead_ev.neural_cos)-.05" in c10

    # Invariants from Cell 1
    c1 = "".join(nb["cells"][1]["source"])
    assert "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)" in c1
    assert "FRAG_ON_V2 = False" in c1
