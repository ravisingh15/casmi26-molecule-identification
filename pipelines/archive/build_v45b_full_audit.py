"""Build v45b: the v45 policy, forced through the full 400-molecule visible run.

The v41/v45 notebook deliberately processes only 12 visible molecules to make
"Save Version" cheap.  The competition rerun sets KAGGLE_IS_COMPETITION_RERUN
and processes all 400.  This derived notebook forces that same full path in a
visible run so the hidden-test merge audit and the full submission can be
downloaded from the ordinary kernel output.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "notebooks/archive/versions/casmi26-v45-aggressive-slots-audit"
SRC_NB = SRC_DIR / "casmi26-v45-aggressive-slots-audit.ipynb"
OUT_DIR = ROOT / "notebooks/archive/versions/casmi26-v45b-full-merge-audit"
OUT_NB = OUT_DIR / "casmi26-v45b-full-merge-audit.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OUT_MANIFEST = OUT_DIR / "build_manifest.json"

KERNEL_ID = "ravisinghiitbhu/casmi26-v45b-full-merge-audit"
KERNEL_TITLE = "casmi26-v45b-full-merge-audit"

OLD_RERUN_LINE = (
    "IS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or "
    "_sig != '654e030e4173780e945252b4a5adf70b'"
)
NEW_RERUN_LINE = (
    "IS_RERUN = True  # forced full visible audit: same path as the competition rerun"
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

    # Patch the one smoke-switch line.  All other v45 behavior is preserved.
    cell30 = frozen["cells"][30]
    source30 = "".join(cell30["source"])
    assert source30.count(OLD_RERUN_LINE) == 1, "unexpected v45 smoke-switch line"
    source30 = source30.replace(OLD_RERUN_LINE, NEW_RERUN_LINE, 1)
    cell30["source"] = source30.splitlines(keepends=True)
    assert NEW_RERUN_LINE in "".join(cell30["source"])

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
        "# v45b: full 400-molecule visible run for the v45 merge audit\n"
        "This is the v45 policy (always-aggressive PubChem slots, neural 0.25) "
        "forced through the same full path as the competition rerun. The visible "
        "run processes all 400 test molecules, so `submission.csv` and "
        "`merge_audit.csv` are downloadable without spending a hidden submission. "
        "The audit compares the v41 margin-gated slot policy with the v45 "
        "always-aggressive policy per molecule. No score is claimed before the "
        "file is measured.\n"
    )
    src_nb["cells"][1]["source"] = replace_once(
        src_nb["cells"][1]["source"],
        "# CASMI26 — v45 aggressive PubChem slots + merge audit (neural 0.25)",
        "# CASMI26 — v45b full visible merge audit (neural 0.25)",
        "cell 1 title",
    )
    cell10_source = src_nb["cells"][10]["source"]
    if isinstance(cell10_source, list):
        cell10_source = "".join(cell10_source)
    cell10_source = replace_once(
        cell10_source,
        "experiment='corrected_pubchem_fixed_neural_025'",
        "experiment='v45b_full_visible_merge_audit'",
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
    assert NEW_RERUN_LINE in "".join(decoded_nb["cells"][30]["source"])
    assert "SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [2, 4, 6, 8, 10]" in "".join(
        decoded_nb["cells"][26]["source"]
    )
    assert decoded_nb["cells"][-1]["id"] == "v45mergeaudit"

    manifest = {
        "source_notebook": str(SRC_NB.relative_to(ROOT)),
        "source_notebook_sha256": sha(src_nb_bytes),
        "frozen_source_sha256_before": old_sha,
        "frozen_source_sha256_after": new_sha,
        "changes": [
            "frozen cell 30: IS_RERUN forced True for a full visible 400-molecule run",
            "wrapper cell 4: re-encoded FROZEN_B64 and updated FROZEN_SHA256",
            "outer cell 10: experiment tag v45b_full_visible_merge_audit",
        ],
        "neural_weight": 0.25,
        "rrf_offset": 3.0,
        "experiment": "full visible run of v45; audit + submission without a blind hidden submission",
        "control": "v41 public LB 0.466",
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
