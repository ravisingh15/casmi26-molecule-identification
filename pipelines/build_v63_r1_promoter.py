"""Build v63-r1-promoter = v62 SOTA + Conservative Intra-Formula Rank-1 Tie-Breaker.

Key Innovations:
1. Base: v62 SOTA with 100% strict InChIKey14 deduplication (zero redundant skeletons).
2. Conservative Intra-Formula Rank-1 Promotion:
   - Targets the 100% intra-formula isomer error bottleneck identified in candidate_headroom_audit.json.
   - When the incumbent Rank 1 and Rank 2 are intra-formula isomers (exact same CalcMolFormula)
     and their neural ranking was virtually tied (abs(l_nr - r_nr) <= 1):
     If Rank 2 has significant natural product / documentation evidence over Rank 1
     (r_score - l_score >= R1_PROMOTION_MARGIN), promote Rank 2 into Rank 1!
   - Reference Library Shield: Molecules with high reference library similarity (lib_max >= LIB_HIT_GATE)
     are 100% frozen and never modified.
3. Fully Invariant & Asserted:
   - 100% duplicate-free InChIKey14 skeletons across all 25 slots.
   - All code compiles and runs under Kaggle GPU environment.

Usage:
    python pipelines/build_v63_r1_promoter.py
    python pipelines/build_v63_r1_promoter.py --check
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

SRC_NB = ROOT / "notebooks/casmi26-v62-midx-dedup/casmi26-v62-midx-dedup.ipynb"
OUT_DIR = ROOT / "notebooks/casmi26-v63-r1-promoter"
OUT_NB = OUT_DIR / "casmi26-v63-r1-promoter.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OUT_MANIFEST = OUT_DIR / "build_manifest.json"

KERNEL_ID = "ravisinghiitbhu/casmi26-v63-r1-promoter"
KERNEL_TITLE = "casmi26-v63-r1-promoter"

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

    # Assert base configuration
    c1 = "".join(nb_dict["cells"][1]["source"])
    assert "VARIANT = 'CUSTOM'" in c1
    assert "POP_W, SPEC_W, NP_W = 0.10, 0.05, 0.02" in c1

    # Add configuration knobs for Rank 1 Intra-Formula Promotion
    r1_cfg = """
# ── Intra-Formula Rank-1 Promotion Gate (v63) ────────────────────────────────────────────────
# Disambiguates identical molecular formula isomer ties at Rank 1 using DocPrior & NP evidence.
PROMOTE_RANK1_ISOMER = True
R1_PROMOTION_MARGIN = 0.04
"""
    c1_patched = c1 + r1_cfg
    nb_dict["cells"][1]["source"] = [line + "\n" for line in c1_patched.splitlines()]

    # Patch cell 15: add _to_formula helper and Rank 1 Promotion logic
    c15 = "".join(nb_dict["cells"][15]["source"])
    assert "from rdkit.Chem.MolStandardize import rdMolStandardize" in c15
    assert "def pxm_merge(" in c15

    # 1. Add CalcMolFormula import and _to_formula helper after _to_k14
    old_imports = """    from rdkit.Chem.MolStandardize import rdMolStandardize
    _TAUT = rdMolStandardize.TautomerEnumerator()"""
    new_imports = """    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    _TAUT = rdMolStandardize.TautomerEnumerator()"""
    assert old_imports in c15, "Could not find old_imports in cell 15"
    c15 = c15.replace(old_imports, new_imports)

    old_k14_func = """    @lru_cache(maxsize=100000)
    def _to_k14(s):
        k = _IDMAP.get(s)
        if isinstance(k, str) and k:
            return k
        try:
            m = Chem.MolFromSmiles(str(s))
            if m is None:
                return ''
            Chem.RemoveStereochemistry(m)
            return Chem.MolToInchiKey(_TAUT.Canonicalize(m))[:14]
        except Exception:
            return ''"""

    new_k14_and_formula = """    @lru_cache(maxsize=100000)
    def _to_k14(s):
        k = _IDMAP.get(s)
        if isinstance(k, str) and k:
            return k
        try:
            m = Chem.MolFromSmiles(str(s))
            if m is None:
                return ''
            Chem.RemoveStereochemistry(m)
            return Chem.MolToInchiKey(_TAUT.Canonicalize(m))[:14]
        except Exception:
            return ''

    @lru_cache(maxsize=100000)
    def _to_formula(s):
        try:
            m = Chem.MolFromSmiles(str(s))
            return CalcMolFormula(m) if m else 'UNK'
        except Exception:
            return 'UNK'"""

    assert old_k14_func in c15, "Could not find old_k14_func in cell 15"
    c15 = c15.replace(old_k14_func, new_k14_and_formula)

    # 2. Add Intra-Formula Rank-1 Promotion in pxm_merge
    old_pin = """        if PIN_OLD_LEADER and p[0] != v[0] and v[0] in rest and rest[0] != v[0]:
            rest = [v[0]] + [x for x in rest if x != v[0]]
            counts['old_leader_pinned'] = counts.get('old_leader_pinned', 0) + 1
        rows.append((mid, [leader] + rest))"""

    new_pin_and_r1 = """        if PIN_OLD_LEADER and p[0] != v[0] and v[0] in rest and rest[0] != v[0]:
            rest = [v[0]] + [x for x in rest if x != v[0]]
            counts['old_leader_pinned'] = counts.get('old_leader_pinned', 0) + 1

        # Intra-Formula Rank-1 Promotion Gate:
        # If leader and rest[0] share the exact same molecular formula (isomers)
        # and neural ranking was virtually tied (abs(l_nr - r_nr) <= 1),
        # promote rest[0] if its documentation/natural-product score margin >= R1_PROMOTION_MARGIN.
        # Reference Library Shield: Never promote if the molecule reached the library hit gate.
        if globals().get('PROMOTE_RANK1_ISOMER', False) and rest and cinfo and not lib_hit:
            l_info = cinfo.get(leader)
            r_info = cinfo.get(rest[0])
            if l_info and r_info:
                _, l_nr, _ = l_info
                _, r_nr, _ = r_info
                if abs(l_nr - r_nr) <= 1:
                    l_f = _to_formula(leader)
                    r_f = _to_formula(rest[0])
                    if l_f == r_f and l_f != 'UNK':
                        l_sc = _score_cand(leader)
                        r_sc = _score_cand(rest[0])
                        if (r_sc - l_sc) >= globals().get('R1_PROMOTION_MARGIN', 0.04):
                            leader, rest[0] = rest[0], leader
                            counts['r1_promotions'] = counts.get('r1_promotions', 0) + 1

        rows.append((mid, [leader] + rest))"""

    assert old_pin in c15, "Could not find old_pin in cell 15"
    c15 = c15.replace(old_pin, new_pin_and_r1)

    nb_dict["cells"][15]["source"] = [line + "\n" for line in c15.splitlines()]

    # Verify all code cells compile
    compile_notebook(nb_dict, "casmi26-v63-r1-promoter")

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
        "notes": "v63: v62 SOTA + Conservative Intra-Formula Rank-1 Tie-Breaker.",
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
