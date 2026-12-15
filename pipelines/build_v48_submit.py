"""Build v48-submit = v46 slots + lower PubChem promotion threshold.

v46 keeps v41's promotion rule ``S > 6 and top_pop >= 5`` (or raw-channel
``rel > 150``) and only widens the interleaving slots.  The panel replay says
the larger remaining lever is *promotion*: the correct PubChem proposal is
already at PubChem rank 1 for 232/246 panel molecules, but only 100 clear the
S gate.  Lowering the gate to ``S > 4 and top_pop >= 8`` adds ~84 correct
promotions on the PubChem-present cohort with no observed wrong promotions,
while the novel/library scenarios lose at most a handful of molecules.

The two behavioural edits in frozen cell 43 are::

    slots = AGGRESSIVE if rel > 600 or top_pop >= 5 else GENTLE   (v46)
    S_TAU, POP_TAU = 4.0, 8.0                                     (was 6.0, 5.0)

Everything else (neural 0.25 fusion, raw-channel ``rel > 150`` promotion,
tail filling) is unchanged.  The visible run keeps the original smoke switch;
the competition rerun processes all 400 molecules.

Usage::

    python pipelines/build_v48_submit.py
    python pipelines/build_v48_submit.py --check   # verify the checked-in artifact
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
OUT_DIR = ROOT / "notebooks/casmi26-v48-submit"
OUT_NB = OUT_DIR / "casmi26-v48-submit.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OUT_MANIFEST = OUT_DIR / "build_manifest.json"

KERNEL_ID = "ravisinghiitbhu/casmi26-v48-submit"
KERNEL_TITLE = "casmi26-v48-submit"

OLD_SLOT_LINE = "        slots = SLOTS_AGG if rel > REL_TH else SLOTS_GENTLE"
NEW_SLOT_LINE = (
    "        slots = SLOTS_AGG if (rel > REL_TH or "
    "float(p.get('top_pop') or 0.0) >= 5.0) else SLOTS_GENTLE"
)
OLD_PROMOTION_LINE = "S_TAU, POP_TAU = 6.0, 5.0"
NEW_PROMOTION_LINE = "S_TAU, POP_TAU = 4.0, 8.0"


def build(check: bool = False) -> dict:
    src_bytes = SRC_NB.read_bytes()
    envelope = load_frozen(SRC_NB)

    # The two behavioural edits.
    cell43 = envelope.frozen["cells"][43]
    source43 = "".join(cell43["source"])
    if source43.count(OLD_SLOT_LINE) != 1:
        raise ValueError("unexpected v41 slot line")
    if source43.count(OLD_PROMOTION_LINE) != 1:
        raise ValueError("unexpected v41 promotion thresholds")
    source43 = source43.replace(OLD_SLOT_LINE, NEW_SLOT_LINE, 1)
    source43 = source43.replace(OLD_PROMOTION_LINE, NEW_PROMOTION_LINE, 1)
    cell43["source"] = source43.splitlines(keepends=True)

    new_sha = reencode(
        envelope.outer, envelope.frozen, envelope.wrapper, envelope.old_sha, envelope.old_b64
    )

    outer = envelope.outer
    outer["cells"][0]["source"] = (
        "# v48: v46 slots + lower PubChem promotion threshold\n"
        "Submission variant. Keeps v46's popularity-gated aggressive slots "
        "(`rel > 600` **or** top PubChem popularity `>= 5`) and lowers the "
        "promotion gate from `S > 6 and pop >= 5` to `S > 4 and pop >= 8`. "
        "The raw-channel `rel > 150` promotion is unchanged. Panel replay "
        "against v41: PubChem-present `+0.1416`, library-present `-0.0140`, "
        "structure-in-pool-no-reference `-0.0160`, truly novel `-0.0080`; the "
        "added PubChem promotions are 84/84 correct in the gate diagnostics. "
        "Control: v41 public LB 0.466; v46 (slots only) pending at build time.\n"
    )
    outer["cells"][1]["source"] = replace_once(
        outer["cells"][1]["source"],
        "# CASMI26 — Corrected PubChem + fixed neural 0.15",
        "# CASMI26 — v48 lower-threshold PubChem promotion (neural 0.25)",
        "cell 1 title",
    )
    cell10_source = outer["cells"][10]["source"]
    if isinstance(cell10_source, list):
        cell10_source = "".join(cell10_source)
    outer["cells"][10]["source"] = replace_once(
        cell10_source,
        "experiment='corrected_pubchem_fixed_neural_025'",
        "experiment='v48_lower_promotion_threshold'",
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
    decoded43 = "".join(decoded_nb["cells"][43]["source"])
    if NEW_SLOT_LINE not in decoded43:
        raise ValueError("slot gate missing from frozen cell 43")
    if NEW_PROMOTION_LINE not in decoded43:
        raise ValueError("promotion threshold missing from frozen cell 43")
    if OLD_PROMOTION_LINE in decoded43:
        raise ValueError("old promotion threshold still present")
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
            "frozen cell 43: S_TAU, POP_TAU = 4.0, 8.0 (was 6.0, 5.0)",
            "wrapper cell 4: re-encoded FROZEN_B64 and updated FROZEN_SHA256",
        ],
        "neural_weight": 0.25,
        "rrf_offset": 3.0,
        "promotion": {"s_tau": 4.0, "pop_tau": 8.0, "rel_promotion": 150.0},
        "slot_gate": {"rel_threshold": 600.0, "top_pop_threshold": 5.0},
        "experiment": "lower PubChem promotion threshold on top of v46 slots",
        "control": "v41 public LB 0.466",
        "panel_replay_vs_v41": {
            "pubchem_only": 0.1416,
            "reference_in_other_libraries": -0.0140,
            "structure_in_pool_no_reference": -0.0160,
            "removed_from_both_databases": -0.0080,
        },
        "caveat": (
            "Portable panel replay omits the raw-channel rel>150 promotion; "
            "gate diagnostics show the incremental S>4/pop>=8 promotions are "
            "84/84 correct on the PubChem cohort, so the replay delta is an "
            "upper bound on the incremental transfer."
        ),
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
