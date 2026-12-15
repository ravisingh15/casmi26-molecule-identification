"""Build v54-variant-m = Variant M (public LB 0.477 frontier).

Variant M tail-merge recipe (busyaprime / Akmal Xodarev):
- Baseline + Neural 0.25 (V1)
- V2 order: leader-safe consensus (w_top=0.25, w_mid=0.50, offset=3.0)
- CUSTOM order: leader-safe consensus (w_top=0.25, w_mid=0.75, offset=3.0)
- Fragment check (Roman Tamrazov's Spectral Parallax) run on the V2 order
- Variant M merge:
    - If fragment check moved rank 1 vs V2 (p[0] != v[0]):
        rank 1 = fragment check rank 1 (p[0])
        rank 2 = former V2 leader (v[0])
        ranks 3-25 = remainder of CUSTOM order (w_mid=0.75) preserving order
    - Else:
        ranks 1-25 = CUSTOM order (w_top=0.25, w_mid=0.75)

Usage:
    python pipelines/build_v54_variant_m.py
    python pipelines/build_v54_variant_m.py --check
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
OUT_DIR = ROOT / "notebooks/casmi26-v54-variant-m"
OUT_NB = OUT_DIR / "casmi26-v54-variant-m.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OUT_MANIFEST = OUT_DIR / "build_manifest.json"

KERNEL_ID = "ravisinghiitbhu/casmi26-v54-variant-m"
KERNEL_TITLE = "casmi26-v54-variant-m"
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

    # Assertions on the notebook content
    c1 = "".join(nb_dict["cells"][1]["source"])
    assert "VARIANT = 'CUSTOM'" in c1, "Variant is not CUSTOM"
    assert "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)" in c1, "CUSTOM weights mismatch"
    assert "FRAG_ON_V2 = True" in c1, "FRAG_ON_V2 is not True"
    assert "PHYSICAL = True" in c1, "PHYSICAL is not True"
    assert "PROVENANCE = False" in c1, "PROVENANCE is not False"

    c15 = "".join(nb_dict["cells"][15]["source"])
    assert "def pxm_merge(physical, v2, custom):" in c15, "pxm_merge function missing in cell 15"
    assert "new = [p[0], v[0]] + [s for s in c if s not in (p[0], v[0])]" in c15, "Variant M merge rule missing"

    compile_notebook(nb_dict, "casmi26-v54-variant-m")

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
        "target_score": 0.477,
        "recipe": "Variant M: rank 1 from fragment check on V2 (w_top=0.25, w_mid=0.50), ranks 2-25 from CUSTOM (w_top=0.25, w_mid=0.75)",
        "upstream": "busyaprime/lb-0-477-two-0-472-fixes-merged-the-right-way",
        "provenance_disabled": True,
        "physical_on_v2": True,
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
    print(f"target:        0.477")


if __name__ == "__main__":
    main()
