"""Build v46-submit = v41 + popularity-gated aggressive PubChem slots.

Submission variant: the original ``IS_RERUN`` smoke switch is preserved, so a
visible "Save Version" run processes 12 molecules and the code-competition
rerun processes all 400. This is the artifact to submit, not the forced
full-visible audit notebook.

The only behavioural change is the slot choice in frozen cell 43::

    slots = AGGRESSIVE if rel > 600 else GENTLE
 -> slots = AGGRESSIVE if rel > 600 or top_pop >= 5 else GENTLE

Promotion, neural 0.25 fusion and every other rule are unchanged.

Usage::

    python pipelines/build_v46_submit.py
    python pipelines/build_v46_submit.py --check   # verify the checked-in artifact
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi26.notebook_builder import (  # noqa: E402
    compile_notebook,
    decode_written,
    load_frozen,
    reencode,
    replace_once,
    sha256,
    write_json,
)

SRC_DIR = ROOT / "notebooks/casmi26-v41-neural025-reproduction"
SRC_NB = SRC_DIR / "casmi26-v41-neural025-reproduction.ipynb"
OUT_DIR = ROOT / "notebooks/casmi26-v46-submit"
OUT_NB = OUT_DIR / "casmi26-v46-submit.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OUT_MANIFEST = OUT_DIR / "build_manifest.json"

KERNEL_ID = "ravisinghiitbhu/casmi26-v46-submit"
KERNEL_TITLE = "casmi26-v46-submit"

OLD_SLOT_LINE = "        slots = SLOTS_AGG if rel > REL_TH else SLOTS_GENTLE"
NEW_SLOT_LINE = (
    "        slots = SLOTS_AGG if (rel > REL_TH or "
    "float(p.get('top_pop') or 0.0) >= 5.0) else SLOTS_GENTLE"
)


def build(check: bool = False) -> dict:
    src_bytes = SRC_NB.read_bytes()
    envelope = load_frozen(SRC_NB)

    # The one behavioural edit.
    cell43 = envelope.frozen["cells"][43]
    source43 = "".join(cell43["source"])
    if source43.count(OLD_SLOT_LINE) != 1:
        raise ValueError("unexpected v41 slot line")
    cell43["source"] = source43.replace(OLD_SLOT_LINE, NEW_SLOT_LINE, 1).splitlines(keepends=True)

    new_sha = reencode(
        envelope.outer, envelope.frozen, envelope.wrapper, envelope.old_sha, envelope.old_b64
    )

    outer = envelope.outer
    outer["cells"][0]["source"] = (
        "# v46: v41 + popularity-gated aggressive PubChem slots\n"
        "Submission variant. The only behavioural change is the slot gate: "
        "aggressive slots `[2, 4, 6, 8, 10]` are used when the v41 channel "
        "margin exceeds 600 **or** the top PubChem candidate has popularity "
        "`>= 5`; otherwise the original gentle slots `[4, 8, 12, 16, 20]` are "
        "kept. Promotion, neural 0.25 fusion and every other rule are "
        "unchanged. Panel replay: `+0.0397` on the PubChem-present stress "
        "test, `-0.0008` on the truly novel test, `-0.0009/0.0000` on "
        "library-present tests. Control: v41 public LB 0.466.\n"
    )
    outer["cells"][1]["source"] = replace_once(
        outer["cells"][1]["source"],
        "# CASMI26 — Corrected PubChem + fixed neural 0.15",
        "# CASMI26 — v46 popularity-gated PubChem slots (neural 0.25)",
        "cell 1 title",
    )
    cell10_source = outer["cells"][10]["source"]
    if isinstance(cell10_source, list):
        cell10_source = "".join(cell10_source)
    outer["cells"][10]["source"] = replace_once(
        cell10_source,
        "experiment='corrected_pubchem_fixed_neural_025'",
        "experiment='v46_popularity_gated_slots'",
        "cell 10 experiment tag",
    )

    notebook_text = json.dumps(outer, ensure_ascii=False, indent=1) + "\n"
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

    meta = json.loads((SRC_DIR / "kernel-metadata.json").read_text())
    meta.update(id=KERNEL_ID, title=KERNEL_TITLE, code_file=OUT_NB.name)
    write_json(meta, OUT_META)

    # Self-checks: both the outer wrapper and the embedded notebook must parse.
    written, decoded_nb, written_sha = decode_written(OUT_NB)
    if written_sha != new_sha:
        raise ValueError("written frozen hash does not match")
    if NEW_SLOT_LINE not in "".join(decoded_nb["cells"][43]["source"]):
        raise ValueError("slot gate missing from frozen cell 43")
    if "KAGGLE_IS_COMPETITION_RERUN" not in "".join(decoded_nb["cells"][30]["source"]):
        raise ValueError("smoke switch was modified")
    if len(decoded_nb["cells"]) != 59:
        raise ValueError(f"unexpected frozen cell count: {len(decoded_nb['cells'])}")
    compile_notebook(decoded_nb, "frozen")
    compile_notebook(written, "outer")

    manifest = {
        "source_notebook": str(SRC_NB.relative_to(ROOT)),
        "source_notebook_sha256": sha256(src_bytes),
        "frozen_source_sha256_before": envelope.old_sha,
        "frozen_source_sha256_after": new_sha,
        "changes": [
            "frozen cell 43: slots = AGGRESSIVE if rel > 600 or top_pop >= 5 else GENTLE",
            "wrapper cell 4: re-encoded FROZEN_B64 and updated FROZEN_SHA256",
        ],
        "neural_weight": 0.25,
        "rrf_offset": 3.0,
        "experiment": "popularity-gated aggressive PubChem slots vs v41 margin gate",
        "control": "v41 public LB 0.466",
        "panel_replay": {
            "pubchem_only": 0.0397,
            "removed_from_both_databases": -0.0008,
            "reference_in_other_libraries": -0.0009,
            "structure_in_pool_no_reference": 0.0,
        },
        "notebook_sha256": sha256(OUT_NB.read_bytes()),
        "kernel": KERNEL_ID,
        "competition_submission": False,
        "measured_public_score": None,
    }
    write_json(manifest, OUT_MANIFEST)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify without rewriting")
    args = parser.parse_args()
    manifest = build(check=args.check)
    if args.check:
        return
    print(f"old frozen sha: {manifest['frozen_source_sha256_before']}")
    print(f"new frozen sha: {manifest['frozen_source_sha256_after']}")
    print(f"notebook:       {OUT_NB.relative_to(ROOT)}")
    print(f"notebook sha:   {manifest['notebook_sha256']}")
    print(f"kernel:         {KERNEL_ID}")


if __name__ == "__main__":
    main()
