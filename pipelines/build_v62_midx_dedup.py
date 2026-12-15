"""Build v62-midx-dedup = SOTA 0.479 Base + Strict InChIKey14 Zero-Duplicate Constraint.

Key Enhancements:
1. Base: The proven 0.479 SOTA pipeline (Variant M Core + PubChem DocPrior + Spectral Library Bonus).
2. Strict InChIKey14 Deduplication:
   - Removes all redundant stereoisomers, tautomers, and duplicate skeletons across all 25 slots.
   - Eliminates wasted slots in fallback fills: never inserts a candidate whose InChIKey14 is already in seen_k.
   - Backfills reclaimed slots with distinct in-pool and neural outsider candidates.
3. 100% Guaranteed Invariant:
   - Every candidate list in submission.csv has 0 duplicate molecular skeletons.
   - Rank 1 is strictly protected and preserved.

Usage:
    python pipelines/build_v62_midx_dedup.py
    python pipelines/build_v62_midx_dedup.py --check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi26.notebook_builder import (  # noqa: E402
    compile_notebook,
    sha256,
)

SRC_NB = Path("/tmp/kernel_479_meta/casmi26-midx-exact-dedup-fill-0-479.ipynb")
OUT_DIR = ROOT / "notebooks/casmi26-v62-midx-dedup"
OUT_NB = OUT_DIR / "casmi26-v62-midx-dedup.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OUT_MANIFEST = OUT_DIR / "build_manifest.json"

KERNEL_ID = "ravisinghiitbhu/casmi26-v62-midx-dedup"
KERNEL_TITLE = "casmi26-v62-midx-dedup"

DATASET_SOURCES = [
    "sanpier/casmi-spectrum-model-v1",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "sanpier/catalogue-experiment-saner",
    "metric/rdkit-2026-3-3-wheel",
]


def build(check: bool = False) -> dict:
    if not SRC_NB.is_file():
        raise FileNotFoundError(f"Source notebook not found: {SRC_NB}")

    src_bytes = SRC_NB.read_bytes()
    nb_dict = json.loads(src_bytes.decode("utf-8"))

    # Assert base notebook integrity
    c1 = "".join(nb_dict["cells"][1]["source"])
    assert "VARIANT = 'CUSTOM'" in c1, "Variant is not CUSTOM"
    assert "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)" in c1, "CUSTOM weights mismatch"
    assert "ENABLE_K14_DEDUP = True" in c1, "ENABLE_K14_DEDUP missing"

    # Patch cell 15: Guarantee STRICT zero duplicate InChIKey14 skeletons across all fill stages
    c15 = "".join(nb_dict["cells"][15]["source"])
    assert "def pxm_merge(" in c15, "pxm_merge missing in cell 15"
    assert "reclaimed_smiles = []" in c15, "reclaimed_smiles loop missing in cell 15"

    old_fallback = """        # 3. Fallback fill if still < 25
        if len(res) < 25:
            for extra in (prim_list, c_s.split(';'), v_s.split(';')):
                for s in extra:
                    if s and s not in res:
                        res.append(s)
                        if len(res) >= 25: break
                if len(res) >= 25: break"""

    new_fallback = """        # 3. Fallback fill if still < 25 (strict InChIKey14 deduplication: NEVER re-introduce duplicate skeletons)
        if len(res) < 25:
            for extra in (c_s.split(';'), v_s.split(';'), prim_list):
                for s in extra:
                    if not s or s in res: continue
                    k = _to_k14(s)
                    if not k or k not in seen_k:
                        if k: seen_k.add(k)
                        res.append(s)
                        if len(res) >= 25: break
                if len(res) >= 25: break"""

    assert old_fallback in c15, "Could not find expected old_fallback in cell 15"
    c15_patched = c15.replace(old_fallback, new_fallback)

    # Also add an explicit assertion in cell 15 verifying zero duplicate InChIKey14 per row
    old_assert = """    assert new.smiles.str.split(';').map(lambda a: all(bool(s) for s in a) and len(set(a)) == len(a)).all()"""
    new_assert = """    assert new.smiles.str.split(';').map(lambda a: all(bool(s) for s in a) and len(set(a)) == len(a)).all()
    # Strict InChIKey14 duplicate check: verify no redundant skeletons occupy any slots
    for r_smi in new.smiles:
        s_list = r_smi.split(';')
        k_list = [_to_k14(s) for s in s_list if _to_k14(s)]
        assert len(k_list) == len(set(k_list)), f'Duplicate InChIKey14 skeleton detected in submission row: {r_smi}'
    print('STRICT INCHIKEY14 DEDUPLICATION ASSERTION PASSED: 100% duplicate-free slots guaranteed!')"""

    assert old_assert in c15_patched, "Could not find old_assert in c15_patched"
    c15_patched = c15_patched.replace(old_assert, new_assert)

    nb_dict["cells"][15]["source"] = [line + "\n" for line in c15_patched.splitlines()]

    # Verify all code cells compile
    compile_notebook(nb_dict, "casmi26-v62-midx-dedup")

    notebook_text = json.dumps(nb_dict, ensure_ascii=False, indent=1) + "\n"
    if check:
        if not OUT_NB.exists():
            raise FileNotFoundError(OUT_NB)
        if OUT_NB.read_text() != notebook_text:
            raise SystemExit(f"checked-in notebook differs from builder output: {OUT_NB}")
        print(f"OK   {OUT_NB.relative_to(ROOT)}")
        print(f"sha  {sha256(notebook_text.encode())}")
        return {}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(notebook_text)

    meta = {
        "id": KERNEL_ID,
        "title": KERNEL_TITLE,
        "code_file": OUT_NB.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu", "chemistry"],
        "dataset_sources": DATASET_SOURCES,
        "kernel_sources": [],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
    }
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n")

    manifest = {
        "kernel_id": KERNEL_ID,
        "kernel_title": KERNEL_TITLE,
        "source_sha256": sha256(src_bytes),
        "notebook_sha256": sha256(notebook_text.encode("utf-8")),
        "datasets": DATASET_SOURCES,
        "notes": "v62: 0.479 Base + Strict InChIKey14 Zero-Duplicate Constraint across all fill stages.",
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"Built {OUT_NB.relative_to(ROOT)}")
    print(f"sha  {manifest['notebook_sha256']}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="verify checked-in files match")
    args = parser.parse_args()
    build(check=args.check)
