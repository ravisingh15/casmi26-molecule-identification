"""Build v58-direct-physics: Direct physical fragment rescoring and isomer disambiguation on CUSTOM (0.477 base).

Key Breakthroughs over v54-v57:
1. Direct Application on CUSTOM:
   Runs the physical fragment rescorer directly on `variants/submission_CUSTOM.csv` (the 0.477 base)
   instead of `V2`. Sets `FRAG_ON_V2 = False`, eliminating the Variant M merge trap that previously
   discarded all adjacent physical isomer swaps across ranks 2-10 whenever Rank 1 didn't change.
2. Unlocked Isomer Promotions (Decisive Margin Override):
   When candidate physical fragment explanation margin is decisive (margin >= 0.095), allows
   promotion without requiring the candidate to beat the leader in neural cosine similarity
   (relaxes neural_cos from +0.003 to -0.05). Constitutional isomers with identical formulas
   are no longer blocked by Morgan fingerprint frequency bias.
3. Full Preservation of Both Rank-1 Moves AND Adjacent Swaps:
   - Rank 1 moves (p[0] != v[0]) are promoted to Rank 1.
   - Adjacent isomer swaps on ranks 2-10 are applied directly to the 0.477 CUSTOM list.
   - 100% of physical evidence is preserved in final submission.csv.

Usage:
    python pipelines/build_v58_direct_physics.py
    python pipelines/build_v58_direct_physics.py --check
"""
from __future__ import annotations

import argparse
import hashlib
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

SRC_NB = ROOT / "notebooks/casmi26-v57-adaptive-physics/casmi26-v57-adaptive-physics.ipynb"
OUT_DIR = ROOT / "notebooks/casmi26-v58-direct-physics"
OUT_NB = OUT_DIR / "casmi26-v58-direct-physics.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OUT_MANIFEST = OUT_DIR / "build_manifest.json"

KERNEL_ID = "ravisinghiitbhu/casmi26-v58-direct-physics"
KERNEL_TITLE = "casmi26-v58-direct-physics"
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

    # Cell 1: Set FRAG_ON_V2 = False so physical check runs directly on CUSTOM and writes submission.csv
    c1 = "".join(nb_dict["cells"][1]["source"])
    assert "FRAG_ON_V2 = True" in c1, "Cell 1 target FRAG_ON_V2 = True missing"
    c1 = c1.replace(
        "FRAG_ON_V2 = True   # False leaves submission.csv as the fragment check wrote it (V2 order)",
        "FRAG_ON_V2 = False  # v58: Direct application on CUSTOM; preserves rank-1 moves AND adjacent swaps",
    )
    nb_dict["cells"][1]["source"] = [line + "\n" for line in c1.splitlines()]

    # Cell 10: Patch parallax_physical.py embedded in _post
    c10 = "".join(nb_dict["cells"][10]["source"])

    # 1. Direct control target: use submission_CUSTOM.csv
    target_control = r"control=root/'variants/submission_V2.csv'"
    repl_control = r"control=root/('variants/submission_CUSTOM.csv' if (root/'variants/submission_CUSTOM.csv').is_file() else 'variants/submission_V2.csv')"
    assert target_control in c10, "Cell 10 target control missing"
    c10 = c10.replace(target_control, repl_control)

    # 2. Strong-margin override on neural cosine gate
    target_cos = r"if finite(ev.neural_cos)<finite(lead_ev.neural_cos)+.003 or finite(ev.neural_fp)<finite(lead_ev.neural_fp)-.012:continue"
    repl_cos = (
        r"if margin<.095 and (finite(ev.neural_cos)<finite(lead_ev.neural_cos)+.003 or finite(ev.neural_fp)<finite(lead_ev.neural_fp)-.012):continue\n"
        r"            if margin>=.095 and (finite(ev.neural_cos)<finite(lead_ev.neural_cos)-.05 or finite(ev.neural_fp)<finite(lead_ev.neural_fp)-.04):continue"
    )
    assert target_cos in c10, "Cell 10 target neural_cos gate missing"
    c10 = c10.replace(target_cos, repl_cos)

    # 3. Update baseline tag
    target_tag = r"'baseline':'V2_0.468_user_reported'"
    repl_tag = r"'baseline':'CUSTOM_0.477_direct_physics'"
    assert target_tag in c10, "Cell 10 target baseline tag missing"
    c10 = c10.replace(target_tag, repl_tag)

    # 4. Update hashlib assertion if needed
    c10_lines = c10.splitlines()
    nb_dict["cells"][10]["source"] = [line + "\n" for line in c10_lines]

    # Verify compilation
    compile_notebook(nb_dict)

    metadata = {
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

    manifest = {
        "kernel_id": KERNEL_ID,
        "source_base": str(SRC_NB.relative_to(ROOT)),
        "patches_applied": [
            "direct_physical_rescoring_on_custom_0477",
            "frag_on_v2_disabled_to_preserve_all_adjacent_swaps",
            "strong_margin_physical_override_on_neural_cosine",
            "adaptive_peak_count_spectrum_gate",
        ],
        "invariants": {
            "library_shield_lib_max": 0.87,
            "preserves_all_physical_swaps": True,
            "preserves_leader_moves": True,
        },
    }

    if check:
        assert OUT_NB.is_file(), f"{OUT_NB} missing"
        assert OUT_META.is_file(), f"{OUT_META} missing"
        assert OUT_MANIFEST.is_file(), f"{OUT_MANIFEST} missing"
        current_bytes = OUT_NB.read_bytes()
        built_bytes = (json.dumps(nb_dict, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
        assert sha256(current_bytes) == sha256(built_bytes), "Notebook out of sync"
        return manifest

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_NB, "w", encoding="utf-8") as f:
        json.dump(nb_dict, f, indent=1, ensure_ascii=False)
        f.write("\n")

    OUT_META.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    manifest["out_notebook"] = str(OUT_NB.relative_to(ROOT))
    manifest["out_sha256"] = sha256(OUT_NB.read_bytes())
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify build without writing")
    args = parser.parse_args()
    res = build(check=args.check)
    print(json.dumps(res, indent=2))
