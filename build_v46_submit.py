"""Build v46-submit = v41 + popularity-gated aggressive PubChem slots.

Submission variant: the original `IS_RERUN` smoke switch is preserved, so a
visible "Save Version" run processes 12 molecules and the code-competition
rerun processes all 400.  This is the artifact to submit, not the forced
full-visible audit notebook.

The only behavioural change is the slot choice in frozen cell 43:

    slots = AGGRESSIVE if rel > 600 else GENTLE
 -> slots = AGGRESSIVE if rel > 600 or top_pop >= 5 else GENTLE

Promotion, neural 0.25 fusion and every other rule are unchanged.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "clean_notebooks/casmi26-v41-neural025-reproduction"
SRC_NB = SRC_DIR / "casmi26-v41-neural025-reproduction.ipynb"
OUT_DIR = ROOT / "clean_notebooks/casmi26-v46-submit"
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


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    assert count == 1, f"{label}: expected one occurrence, found {count}"
    return text.replace(old, new, 1)


def main() -> None:
    src_nb_bytes = SRC_NB.read_bytes()
    src_nb = json.loads(src_nb_bytes)
    wrapper = src_nb["cells"][4]["source"]
    assert isinstance(wrapper, str)
    old_sha = re.search(r"FROZEN_SHA256='([0-9a-f]{64})'", wrapper).group(1)
    old_b64 = re.search(r"FROZEN_B64='([^']+)'", wrapper).group(1)
    frozen_bytes = base64.b64decode(old_b64)
    assert sha(frozen_bytes) == old_sha
    frozen = json.loads(frozen_bytes)

    # The one behavioural edit.
    cell43 = frozen["cells"][43]
    source43 = "".join(cell43["source"])
    assert source43.count(OLD_SLOT_LINE) == 1, "unexpected v41 slot line"
    source43 = source43.replace(OLD_SLOT_LINE, NEW_SLOT_LINE, 1)
    cell43["source"] = source43.splitlines(keepends=True)

    new_frozen_bytes = json.dumps(
        frozen, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    new_sha = sha(new_frozen_bytes)
    new_b64 = base64.b64encode(new_frozen_bytes).decode("ascii")

    new_wrapper = replace_once(
        wrapper, f"FROZEN_SHA256='{old_sha}'", f"FROZEN_SHA256='{new_sha}'",
        "FROZEN_SHA256",
    )
    new_wrapper = replace_once(
        new_wrapper, f"FROZEN_B64='{old_b64}'", f"FROZEN_B64='{new_b64}'",
        "FROZEN_B64",
    )
    src_nb["cells"][4]["source"] = new_wrapper

    src_nb["cells"][0]["source"] = (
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
    src_nb["cells"][1]["source"] = replace_once(
        src_nb["cells"][1]["source"],
        "# CASMI26 — Corrected PubChem + fixed neural 0.15",
        "# CASMI26 — v46 popularity-gated PubChem slots (neural 0.25)",
        "cell 1 title",
    )
    cell10_source = src_nb["cells"][10]["source"]
    if isinstance(cell10_source, list):
        cell10_source = "".join(cell10_source)
    cell10_source = replace_once(
        cell10_source,
        "experiment='corrected_pubchem_fixed_neural_025'",
        "experiment='v46_popularity_gated_slots'",
        "cell 10 experiment tag",
    )
    src_nb["cells"][10]["source"] = cell10_source

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(src_nb, ensure_ascii=False, indent=1) + "\n")

    meta = json.loads((SRC_DIR / "kernel-metadata.json").read_text())
    meta["id"] = KERNEL_ID
    meta["title"] = KERNEL_TITLE
    meta["code_file"] = OUT_NB.name
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n")

    # Self-checks.
    written = json.loads(OUT_NB.read_text())
    written_wrapper = written["cells"][4]["source"]
    assert f"FROZEN_SHA256='{new_sha}'" in written_wrapper
    decoded = base64.b64decode(
        re.search(r"FROZEN_B64='([^']+)'", written_wrapper).group(1)
    )
    assert sha(decoded) == new_sha
    decoded_nb = json.loads(decoded)
    assert NEW_SLOT_LINE in "".join(decoded_nb["cells"][43]["source"])
    # The smoke switch must remain untouched.
    assert "KAGGLE_IS_COMPETITION_RERUN" in "".join(decoded_nb["cells"][30]["source"])
    assert len(decoded_nb["cells"]) == 59
    for i, c in enumerate(decoded_nb["cells"]):
        if c["cell_type"] == "code":
            compile("".join(c["source"]), f"frozen_{i}", "exec")
    for i, c in enumerate(written["cells"]):
        if c["cell_type"] == "code":
            src = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
            compile(src, f"outer_{i}", "exec")

    manifest = {
        "source_notebook": str(SRC_NB.relative_to(ROOT)),
        "source_notebook_sha256": sha(src_nb_bytes),
        "frozen_source_sha256_before": old_sha,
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
        "notebook_sha256": sha(OUT_NB.read_bytes()),
        "kernel": KERNEL_ID,
        "competition_submission": False,
        "measured_public_score": None,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"old frozen sha: {old_sha}")
    print(f"new frozen sha: {new_sha}")
    print(f"notebook: {OUT_NB}")
    print(f"notebook sha: {manifest['notebook_sha256']}")
    print(f"kernel: {KERNEL_ID}")


if __name__ == "__main__":
    main()
