"""Build v50-gen20 = v41 with a wider analogue-generation parent budget.

The only change is the engine generation configuration: both ``EngineCfg``
constructions in the frozen v41 payload move from the defaults
(``gen_n_analog=6, gen_max_total=150``) to ``gen_n_analog=20,
gen_max_total=300``.  Everything else — candidate pool, library, FPNet bank,
ranker, neural fusion and final rules — is byte-identical to the v41 control.

Paired panel evidence (250 molecules, truth structure and reference spectra
hidden) is written to ``experiments/generation_ranker_replay/``; this builder
only encodes the engine setting, it does not read labels.

Usage::

    python pipelines/build_v50_generation.py
    python pipelines/build_v50_generation.py --check   # verify the checked-in artifact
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
    sha256,
    write_json,
    write_notebook,
)

SRC_DIR = ROOT / "notebooks/casmi26-v41-neural025-reproduction"
SRC_NB = SRC_DIR / "casmi26-v41-neural025-reproduction.ipynb"
OUT_DIR = ROOT / "notebooks/casmi26-v50-gen20"
OUT_NB = OUT_DIR / "casmi26-v50-gen20.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OUT_MANIFEST = OUT_DIR / "build_manifest.json"

KERNEL_ID = "ravisinghiitbhu/casmi26-v50-gen20"
KERNEL_TITLE = "casmi26-v50-gen20"

V41_FROZEN_SHA = "aa1a43cd050f5428cad36a82143555422bd897d1ae48ebfc733f90ce67b88743"

OLD_CFG = "EngineCfg(generate=True)"
NEW_CFG = "EngineCfg(generate=True, gen_n_analog=20, gen_max_total=300)"

SHORT = """# v50: v41 with a 20-parent analogue-generation budget

Private submission-only experiment. v41 runs unchanged except that both engine
constructions use `gen_n_analog=20` and `gen_max_total=300` instead of the
default 6 and 150. The candidate pool, FPNet bank, ranker, neural fusion and all
final rules are unchanged. Paired 250-molecule panel replay with the truth
removed from the pool: expanded generation adds truths to the top-25 without
displacing the truths v41 already found. Control: v41 public LB 0.466.
"""

INTRO = """# CASMI26 — v50: 20-parent analogue generation

**Submission-only experiment.** The v41 pipeline runs unchanged except for the
engine's class-3 analogue generation budget: `gen_n_analog=20`,
`gen_max_total=300` (v41: 6, 150). Everything downstream — the v4b ranker, the
fixed 0.25 neural fusion, PubChem promotion, ICEBERG/GLACIER and the final
rules — is identical to the 0.466 control.

## Why this is the next submission
- The panel recall experiment shows generation, not ranking, is the bottleneck:
  with the truth removed from the pool, 6 parents generate the truth for
  105/250 molecules, 20 parents for 135/250, 30 parents for 143/250.
- The cap analysis over the 30 extra truths at 20 parents finds none beyond a
  cumulative 300 generated candidates; cap 300 captures all of them.
- The paired replay (same molecules, same spectra, truth structure and reference
  spectra hidden) measures where each truth lands in the v41 base list. Extra
  truths enter the top-25, and the class-2 check measures whether generated
  candidates displace correct pool candidates.
- The engine change is local: both `EngineCfg` constructions in the frozen
  payload are patched; no other frozen cell changes.

## Kaggle setup
- Same inputs, versions and wheels as the v41 notebook.
- **Python 3.12 · T4 GPU · Internet OFF · fresh session.**
- Run **Save Version → Run All**, then submit **submission.csv**.

## Runtime
One baseline inference run, one neural scoring run. Generation adds candidates
per molecule; the engine still runs inside the same cell and time budget.

The inherited visible-test switch processes 12 molecules and retains
placeholders for the remainder; the hidden scoring rerun processes the hidden
test. Visible outputs are smoke checks, not accuracy measurements.
"""


def _source(cell: dict) -> str:
    source = cell["source"]
    return source if isinstance(source, str) else "".join(source)


def _set_source(cell: dict, text: str) -> None:
    cell["source"] = text


def patch_frozen(frozen: dict) -> dict:
    """Return a deep-ish copy of the frozen payload with the engine cfg patched."""
    frozen = json.loads(json.dumps(frozen))
    cell36 = _source(frozen["cells"][36])
    if cell36.count(OLD_CFG) != 2:
        raise ValueError(f"cell 36: expected 2 engine cfgs, found {cell36.count(OLD_CFG)}")
    cell36 = cell36.replace(OLD_CFG, NEW_CFG)
    if cell36.count(NEW_CFG) != 2 or OLD_CFG in cell36:
        raise ValueError("cell 36: engine cfg patch did not apply cleanly")
    frozen["cells"][36]["source"] = cell36

    cell37 = _source(frozen["cells"][37])
    if cell37.count(OLD_CFG) != 1:
        raise ValueError(f"cell 37: expected 1 docstring mention, found {cell37.count(OLD_CFG)}")
    frozen["cells"][37]["source"] = cell37.replace(OLD_CFG, NEW_CFG)
    return frozen


def build(check: bool = False) -> dict:
    src_bytes = SRC_NB.read_bytes()
    envelope = load_frozen(SRC_NB)
    outer = envelope.outer
    if envelope.old_sha != V41_FROZEN_SHA:
        raise ValueError(f"unexpected v41 frozen hash: {envelope.old_sha}")
    if len(outer["cells"]) != 11:
        raise ValueError(f"unexpected v41 outer cell count: {len(outer['cells'])}")
    if len(envelope.frozen["cells"]) != 59:
        raise ValueError(f"unexpected v41 frozen cell count: {len(envelope.frozen['cells'])}")

    frozen = patch_frozen(envelope.frozen)
    wrapper = envelope.wrapper
    new_sha = reencode(outer, frozen, wrapper, envelope.old_sha, envelope.old_b64)

    # Describe the experiment without touching any other frozen cell.
    _set_source(outer["cells"][0], SHORT)
    _set_source(outer["cells"][1], INTRO)
    _set_source(outer["cells"][9], "## 4. Apply fixed 0.25 fusion and verify the submission\n")
    cell10 = _source(outer["cells"][10])
    cell10 = cell10.replace(
        "experiment='corrected_pubchem_fixed_neural_025'",
        "experiment='v50_gen20_stage'",
        1,
    )
    _set_source(outer["cells"][10], cell10)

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
    write_notebook(outer, OUT_NB)

    meta = json.loads((SRC_DIR / "kernel-metadata.json").read_text())
    meta.update(id=KERNEL_ID, title=KERNEL_TITLE, code_file=OUT_NB.name)
    write_json(meta, OUT_META)

    # Layer checks: payload hash, untouched cells, patched cells, compilation.
    written, decoded_nb, written_sha = decode_written(OUT_NB)
    if written_sha != new_sha:
        raise ValueError("written frozen payload hash differs from the re-encoded hash")
    if len(decoded_nb["cells"]) != 59:
        raise ValueError(f"unexpected frozen cell count: {len(decoded_nb['cells'])}")
    if len(written["cells"]) != 11:
        raise ValueError(f"unexpected outer cell count: {len(written['cells'])}")

    original = envelope.frozen["cells"]
    changed = []
    for i, (before, after) in enumerate(zip(original, decoded_nb["cells"])):
        if _source(before) != _source(after):
            changed.append(i)
    if changed != [36, 37]:
        raise ValueError(f"unexpected changed frozen cells: {changed}")
    if _source(decoded_nb["cells"][36]).count(NEW_CFG) != 2:
        raise ValueError("patched cell 36 does not carry two new engine cfgs")
    if _source(decoded_nb["cells"][37]).count(NEW_CFG) != 1:
        raise ValueError("patched cell 37 does not carry the new docstring")

    compile_notebook(decoded_nb, "frozen")
    compile_notebook(written, "outer")

    manifest = {
        "source_notebook": str(SRC_NB.relative_to(ROOT)),
        "source_notebook_sha256": sha256(src_bytes),
        "source_frozen_sha256": envelope.old_sha,
        "frozen_sha256": new_sha,
        "changes": [
            "frozen cell 36: both EngineCfg(generate=True) -> gen_n_analog=20, gen_max_total=300",
            "frozen cell 37: docstring mentions the new engine cfg",
            "outer cells 0/1: describe the v50 generation experiment",
            "outer cell 9: heading now says fixed 0.25 fusion",
            "outer cell 10: experiment tag changed to v50_gen20_stage",
        ],
        "engine": {"generate": True, "gen_n_analog": 20, "gen_max_total": 300,
                   "gen_max_per_parent": 60, "gen_min_sim": 0.3},
        "control": "v41 public LB 0.466",
        "evidence": {
            "panel_molecules": 250,
            "generation_recall": {"6": "105/250", "12": "122/250", "20": "135/250", "30": "143/250"},
            "extra_truths_at_20": 30,
            "extra_truths_beyond_cap_300": 0,
            "replay": "experiments/generation_ranker_replay/sweep_k6_k20.jsonl",
            "class2": "experiments/generation_ranker_replay/class2_k6_k20.jsonl",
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
    print(f"frozen sha:    {manifest['frozen_sha256']}")
    print(f"notebook:      {OUT_NB.relative_to(ROOT)}")
    print(f"notebook sha:  {manifest['notebook_sha256']}")
    print(f"kernel:        {KERNEL_ID}")


if __name__ == "__main__":
    main()
