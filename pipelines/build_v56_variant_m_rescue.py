"""Build v56-variant-m-rescue = Variant M (0.477 base) + Tail Rescue (1 slot) + Robust Merge.

Enhancements over v54 (0.477 baseline):
1. Enables tail rescue: `CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=1)`.
   Outside candidates with high neural scores compete for slot 25 only.
   Ranks 1-24 are 100% protected and invariant.
2. Robust pxm_merge:
   Fixes the candidate-set comparison bug where an outsider rescue at slot 25 previously
   caused `sorted(p) != sorted(c)` to falsely trigger and drop valid Rank-1 leader moves.
   Now, if `p[0]` and `v[0]` are in `c`, `p[0]` is placed at Rank 1, `v[0]` at Rank 2,
   and the rest of `c` (including any rescued outsider at slot 25) is preserved in order.

Usage:
    python pipelines/build_v56_variant_m_rescue.py
    python pipelines/build_v56_variant_m_rescue.py --check
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi26.notebook_builder import (  # noqa: E402
    compile_notebook,
    sha256,
)

SRC_NB = (
    ROOT
    / "research/community_kernels/busyaprime_lb-0-477-two-0-472-fixes-merged-the-right-way/lb-0-477-two-0-472-fixes-merged-the-right-way.ipynb"
)
OUT_DIR = ROOT / "notebooks/casmi26-v56-variant-m-rescue"
OUT_NB = OUT_DIR / "casmi26-v56-variant-m-rescue.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OUT_MANIFEST = OUT_DIR / "build_manifest.json"

KERNEL_ID = "ravisinghiitbhu/casmi26-v56-variant-m-rescue"
KERNEL_TITLE = "casmi26-v56-variant-m-rescue"
DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"
)

DATASET_SOURCES = [
    "sanpier/casmi-spectrum-model-v1",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "sanpier/catalogue-experiment-saner",
]


def build(check: bool = False) -> dict:
    src_bytes = SRC_NB.read_bytes()
    nb_dict = json.loads(src_bytes.decode("utf-8"))

    # Cell 1: Patch configuration to enable rescue=1
    c1 = "".join(nb_dict["cells"][1]["source"])
    assert "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)" in c1, "Original CUSTOM config not found"
    c1_patched = c1.replace(
        "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)",
        "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=1)",
    )
    nb_dict["cells"][1]["source"] = [line + "\n" for line in c1_patched.splitlines()]

    # Cell 15: Patch pxm_merge to handle outsider rescue gracefully without dropping leader moves
    c15 = "".join(nb_dict["cells"][15]["source"])
    assert "def pxm_merge(physical, v2, custom):" in c15, "pxm_merge function missing in cell 15"
    assert "elif sorted(p) != sorted(c):" in c15, "candidate_set_differs check missing in cell 15"

    old_check = (
        "        if v[0] != c[0]:\n"
        "            reason = 'v2_custom_leader_differs'\n"
        "        elif sorted(p) != sorted(c):\n"
        "            reason = 'candidate_set_differs'\n"
        "        else:\n"
        "            reason = None\n"
        "        if reason:\n"
        "            counts['skipped'][reason] = counts['skipped'].get(reason, 0) + 1\n"
        "            counts['skipped_leader_moves'] += int(p[0] != v[0])\n"
        "        else:\n"
        "            counts['merged'] += 1\n"
        "            if p[0] != v[0]:\n"
        "                new = [p[0], v[0]] + [s for s in c if s not in (p[0], v[0])]\n"
        "                assert sorted(new) == sorted(c) and len(set(new)) == len(new), mid\n"
        "                text = ';'.join(new)\n"
        "                counts['leader_moves'] += 1\n"
        "                counts['moved_ids'].append(mid)"
    )

    new_check = (
        "        if v[0] != c[0]:\n"
        "            reason = 'v2_custom_leader_differs'\n"
        "        elif p[0] not in c or v[0] not in c:\n"
        "            reason = 'leader_not_in_candidate_pool'\n"
        "        else:\n"
        "            reason = None\n"
        "        if reason:\n"
        "            counts['skipped'][reason] = counts['skipped'].get(reason, 0) + 1\n"
        "            counts['skipped_leader_moves'] += int(p[0] != v[0])\n"
        "        else:\n"
        "            counts['merged'] += 1\n"
        "            if p[0] != v[0]:\n"
        "                new = [p[0], v[0]] + [s for s in c if s not in (p[0], v[0])]\n"
        "                assert len(new) == len(c) and len(set(new)) == len(new), mid\n"
        "                assert new[0] == p[0] and new[1] == v[0], mid\n"
        "                text = ';'.join(new)\n"
        "                counts['leader_moves'] += 1\n"
        "                counts['moved_ids'].append(mid)"
    )

    assert old_check in c15, "Could not match old pxm_merge check block"
    c15_patched = c15.replace(old_check, new_check)
    nb_dict["cells"][15]["source"] = [line + "\n" for line in c15_patched.splitlines()]

    compile_notebook(nb_dict, "casmi26-v56-variant-m-rescue")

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
        "keywords": ["gpu"],
        "dataset_sources": DATASET_SOURCES,
        "kernel_sources": [],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": [],
        "docker_image": DOCKER_IMAGE,
        "machine_shape": "NvidiaTeslaT4",
    }
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n")

    manifest = {
        "source_notebook": str(SRC_NB.relative_to(ROOT)),
        "source_notebook_sha256": sha256(src_bytes),
        "kernel": KERNEL_ID,
        "target_score": 0.480,
        "recipe": "v56 Variant M Rescue: v54 base (0.477) + tail rescue (rescue=1 on slot 25) + robust pxm_merge",
        "upstream": "busyaprime/lb-0-477-two-0-472-fixes-merged-the-right-way",
        "rescue_slots": 1,
        "w_top": 0.25,
        "w_mid": 0.75,
        "notebook_sha256": sha256(OUT_NB.read_bytes()),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify without rewriting")
    args = parser.parse_args()
    manifest = build(check=args.check)
    if args.check:
        return
    print(f"notebook:      {OUT_NB.relative_to(ROOT)}")
    print(f"notebook sha:  {manifest['notebook_sha256']}")
    print(f"kernel:        {KERNEL_ID}")
    print(f"target:        0.480+")


if __name__ == "__main__":
    main()
