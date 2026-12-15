"""Build v49-submit = v41 + leader-safe consensus for ranks 2-25.

The public 0.468 recipe (romanrozen; kozykappa's ``V2``) keeps the one-knob
rank-1 choice and gives the neural model twice the say below it::

    rank 1      = argmax  1/(offset + b_i) + 0.25/(offset + n_i)
    ranks 2-25  = the rest by 1/(offset + b_i) + 0.50/(offset + n_i)

with ``offset = 3.0``.  v41 already writes the one-knob file.  This builder
appends one outer cell that rebuilds that file row for row with ``w_mid =
w_top`` (the reproduction check), then writes the consensus file only if the
leader and candidate set are unchanged for every molecule.

No frozen cell is modified: the pipeline, candidate set, neural scores and
one-knob leader stay byte-identical to v41.  The only change is the order of
ranks 2-25.

Usage::

    python pipelines/build_v49_submit.py
    python pipelines/build_v49_submit.py --check   # verify the checked-in artifact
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
    sha256,
    write_json,
)

SRC_DIR = ROOT / "notebooks/casmi26-v41-neural025-reproduction"
SRC_NB = SRC_DIR / "casmi26-v41-neural025-reproduction.ipynb"
OUT_DIR = ROOT / "notebooks/casmi26-v49-submit"
OUT_NB = OUT_DIR / "casmi26-v49-submit.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OUT_MANIFEST = OUT_DIR / "build_manifest.json"

KERNEL_ID = "ravisinghiitbhu/casmi26-v49-submit"
KERNEL_TITLE = "casmi26-v49-submit"

TITLE = "# v49: v41 one-knob leader + leader-safe consensus for ranks 2-25"

SHORT = """# v49: v41 one-knob leader + leader-safe consensus for ranks 2-25

Private submission-only experiment. v41's pipeline, candidate set and rank-1
choice run unchanged; a final outer cell reorders only ranks 2–25 with the
public leader-safe consensus (`w_mid = 0.50`, offset 3.0). Rank 1 and the
candidate set are asserted invariant for every molecule, and the one-knob file
is rebuilt row for row before the consensus is written. Control: v41 public LB
0.466; two public notebooks report 0.468 with this tail rule.
"""

INTRO = """# CASMI26 — v49 leader-safe consensus (neural 0.25)

**Submission-only experiment.** The v41 pipeline and its fixed neural rerank
(weight 0.25, offset 3.0) run unchanged. A final outer cell then keeps each
molecule's rank-1 candidate exactly as v41 chose it and reorders only ranks
2–25 with the public leader-safe consensus: `w_mid = 0.50` instead of 0.25.

## Why this is the next submission
- Two independent public notebooks report **0.468** with this exact tail rule
  at offset 3.0 (`romanrozen`, `kozykappa`'s V2), versus the 0.466 control.
- Rank 1 is **provably unchanged**: it is selected by the same 0.25/3.0 RRF
  expression, and the cell asserts equality for every molecule.
- The candidate set is unchanged: the cell asserts the same sorted candidates
  and 1–25 unique SMILES for every row.
- A reproduction check rebuilds the one-knob file row for row with
  `w_mid = w_top` before the consensus file is written. If it fails, the
  one-knob file is kept.

The expected public effect is small (about one molecule on a ~125-molecule
public split), so this is a controlled tail experiment, not a new pipeline.

## Kaggle setup
- Same inputs, versions and wheels as the v41 notebook.
- **Python 3.12 · T4 GPU · Internet OFF · fresh session.**
- Run **Save Version → Run All**, then submit **submission.csv**.

## Runtime
One baseline inference run, one neural scoring run and one deterministic
reorder of the final 25. No training, tuning or label access.

The inherited visible-test switch processes 12 molecules and retains
placeholders for the remainder; the hidden scoring rerun processes the hidden
test. Visible outputs are smoke checks, not accuracy measurements.
"""

CONSENSUS_CELL = r'''# --- v49: leader-safe consensus on top of the fixed one-knob file -------------------------
# Rank 1 is exactly the one-knob RRF choice (w_top=NEURAL_WEIGHT). Ranks 2-25 use
# w_mid=0.50, so the neural model gets twice the say below the leader. The candidate
# set and the leader are invariant; only the order of ranks 2-25 can change.
import hashlib
import json

import numpy as np
import pandas as pd
from ranking import stable_rank

W_TOP = float(NEURAL_WEIGHT)
W_MID = 0.50
CONSENSUS_OFFSET = float(RRF_OFFSET)
assert (W_TOP, CONSENSUS_OFFSET) == (0.25, 3.0), 'v49 is pinned to the 0.466 one-knob recipe'


def _consensus_order(neural_scores, w_top, w_mid, offset):
    scores = np.asarray(neural_scores, dtype=float)
    assert np.isfinite(scores).all(), 'nonfinite neural scores'
    n = len(scores)
    b = np.arange(1, n + 1)
    r = stable_rank(scores)
    lead = int(np.argsort(-(1.0 / (offset + b) + w_top / (offset + r)), kind='stable')[0])
    rest = [int(i) for i in np.argsort(-(1.0 / (offset + b) + w_mid / (offset + r)), kind='stable') if int(i) != lead]
    return np.asarray([lead] + rest, dtype=int)


def _build(evidence, baseline, w_top, w_mid, offset):
    frame = pd.read_parquet(evidence)
    base = pd.read_csv(baseline, dtype=str, keep_default_na=False)
    groups = {mid: g for mid, g in frame.groupby('molecule_id', sort=False)}
    assert base.molecule_id.is_unique and set(groups) == set(base.molecule_id)
    rows = []
    for mid, text in base.itertuples(index=False):
        g = groups[mid].sort_values('baseline_rank', kind='stable')
        original = text.split(';')
        assert g.smiles.tolist() == original, mid
        active = bool(g.processed.iloc[0]) and bool(g.neural_ok.all())
        order = _consensus_order(g.neural_score.values, w_top, w_mid, offset) if active else np.arange(len(g))
        new = g.smiles.iloc[order].tolist()
        assert len(new) == len(original) and set(new) == set(original), mid
        assert len(new) <= 25 and len(set(new)) == len(new), mid
        rows.append((mid, ';'.join(new)))
    return pd.DataFrame(rows, columns=['molecule_id', 'smiles'])


one_knob = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
evidence = ROOT / 'neural_candidate_features.parquet'
baseline = ROOT / 'submission_baseline0465.csv'

# Check 1: with w_mid == w_top the consensus builder must reproduce the one-knob file exactly.
same = _build(evidence, baseline, W_TOP, W_TOP, CONSENSUS_OFFSET)
assert same.equals(one_knob), 'consensus reproduction check failed; keeping the one-knob file'

# Check 2: build the consensus and prove the leader and candidate set are invariant.
consensus = _build(evidence, baseline, W_TOP, W_MID, CONSENSUS_OFFSET)
assert consensus.molecule_id.tolist() == one_knob.molecule_id.tolist()
for before, after in zip(one_knob.smiles, consensus.smiles):
    b, a = before.split(';'), after.split(';')
    assert b[0] == a[0], 'rank 1 changed'
    assert sorted(b) == sorted(a), 'candidate set changed'
    assert len(set(a)) == len(a) <= 25, 'duplicate or oversized candidate list'

# Check 3: schema and expected IDs.
expected = pd.read_csv(COMP / 'sample_submission.csv', dtype=str)
assert list(consensus.columns) == ['molecule_id', 'smiles']
assert consensus.molecule_id.is_unique
assert consensus.molecule_id.tolist() == expected.molecule_id.tolist()
assert consensus.smiles.str.split(';').map(len).between(1, 25).all()

one_knob_bytes = (ROOT / 'submission.csv').read_bytes()
(ROOT / 'submission_oneknob.csv').write_bytes(one_knob_bytes)
consensus.to_csv(ROOT / 'submission_consensus.csv', index=False)
consensus.to_csv(ROOT / 'submission.csv', index=False)

changed = int(sum(a != b for a, b in zip(one_knob.smiles, consensus.smiles)))
changed_top1 = int(sum(a.split(';')[0] != b.split(';')[0] for a, b in zip(one_knob.smiles, consensus.smiles)))
report = dict(
    method='leader-safe consensus: rank 1 from the one-knob RRF; ranks 2-25 with w_mid=0.50',
    w_top=W_TOP, w_mid=W_MID, offset=CONSENSUS_OFFSET,
    rows=len(consensus), changed_rows=changed, changed_top1=changed_top1,
    candidate_set_preserved=True, rank1_preserved=True,
    reproduction_check='consensus with w_mid=w_top rebuilds the one-knob file row for row',
    one_knob_sha256=hashlib.sha256(one_knob_bytes).hexdigest(),
    consensus_sha256=hashlib.sha256((ROOT / 'submission.csv').read_bytes()).hexdigest(),
)
(ROOT / 'consensus_report.json').write_text(json.dumps(report, indent=2))
neural_report_path = ROOT / 'neural_submission_report.json'
neural_report = json.loads(neural_report_path.read_text())
neural_report.update(experiment='v49_leader_safe_consensus',
                     one_knob_submission_sha256=report['one_knob_sha256'],
                     consensus=report)
neural_report['experimental_sha256'] = report['consensus_sha256']
neural_report_path.write_text(json.dumps(neural_report, indent=2))
print('Leader-safe consensus:', f'w_top={W_TOP}, w_mid={W_MID}, offset={CONSENSUS_OFFSET}')
print('Reordered', changed, 'of', len(consensus), 'lists below rank 1; rank-1 changes:', changed_top1)
display(consensus.head())
for name in ['submission.csv', 'submission_oneknob.csv', 'submission_consensus.csv',
             'consensus_report.json', 'neural_submission_report.json']:
    display(FileLink(str(ROOT / name)))
'''

CONSENSUS_MARKDOWN = """## 5. Leader-safe consensus for ranks 2–25

The public 0.468 recipe keeps rank 1 exactly as the one-knob file chose it and
reorders ranks 2–25 with `w_mid = 0.50`:

```
rank 1      = argmax  1/(3 + b_i) + 0.25/(3 + n_i)
ranks 2-25  = the rest by  1/(3 + b_i) + 0.50/(3 + n_i)
```

The cell first rebuilds the one-knob file with `w_mid = w_top` and asserts it
matches row for row. It then writes the consensus only after asserting that
every molecule keeps its leader, its candidate set and a valid 1–25 list.
"""


def _source(cell: dict) -> str:
    source = cell["source"]
    return source if isinstance(source, str) else "".join(source)


def _set_source(cell: dict, text: str) -> None:
    cell["source"] = text


def build(check: bool = False) -> dict:
    src_bytes = SRC_NB.read_bytes()
    envelope = load_frozen(SRC_NB)
    outer = envelope.outer

    # The frozen payload is intentionally untouched.  Verify it is the v41 payload.
    if envelope.old_sha != "aa1a43cd050f5428cad36a82143555422bd897d1ae48ebfc733f90ce67b88743":
        raise ValueError(f"unexpected v41 frozen hash: {envelope.old_sha}")

    if len(outer["cells"]) != 11:
        raise ValueError(f"unexpected v41 outer cell count: {len(outer['cells'])}")
    if "NEURAL_WEIGHT = 0.25" not in _source(outer["cells"][2]):
        raise ValueError("v41 neural weight is not 0.25")
    if "RRF_OFFSET = 3.0" not in _source(outer["cells"][2]):
        raise ValueError("v41 RRF offset is not 3.0")

    # Describe the new experiment without touching the frozen pipeline.
    _set_source(outer["cells"][0], SHORT)
    _set_source(outer["cells"][1], INTRO)
    _set_source(
        outer["cells"][9],
        "## 4. Apply fixed 0.25 fusion and verify the one-knob submission\n",
    )
    cell10 = _source(outer["cells"][10])
    cell10 = cell10.replace(
        "experiment='corrected_pubchem_fixed_neural_025'",
        "experiment='v49_one_knob_stage'",
        1,
    )
    _set_source(outer["cells"][10], cell10)

    outer["cells"].append({"cell_type": "markdown", "metadata": {}, "source": CONSENSUS_MARKDOWN})
    outer["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None,
                           "outputs": [], "source": CONSENSUS_CELL})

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

    # Self-checks: both layers parse, the frozen payload is unchanged, and the
    # consensus cell is present exactly once with the pinned constants.
    written, decoded_nb, written_sha = decode_written(OUT_NB)
    if written_sha != envelope.old_sha:
        raise ValueError("frozen payload changed")
    if len(decoded_nb["cells"]) != 59:
        raise ValueError(f"unexpected frozen cell count: {len(decoded_nb['cells'])}")
    if len(written["cells"]) != 13:
        raise ValueError(f"unexpected outer cell count: {len(written['cells'])}")
    consensus_source = _source(written["cells"][12])
    if "W_MID = 0.50" not in consensus_source:
        raise ValueError("consensus weight missing")
    if "W_TOP = float(NEURAL_WEIGHT)" not in consensus_source:
        raise ValueError("one-knob top weight missing")
    if "assert same.equals(one_knob)" not in consensus_source:
        raise ValueError("reproduction check missing")
    if "assert b[0] == a[0], 'rank 1 changed'" not in consensus_source:
        raise ValueError("rank-1 invariant missing")
    if "assert sorted(b) == sorted(a), 'candidate set changed'" not in consensus_source:
        raise ValueError("candidate-set invariant missing")
    compile_notebook(decoded_nb, "frozen")
    compile_notebook(written, "outer")

    manifest = {
        "source_notebook": str(SRC_NB.relative_to(ROOT)),
        "source_notebook_sha256": sha256(src_bytes),
        "frozen_source_sha256": envelope.old_sha,
        "changes": [
            "outer cell 0/1: describe the v49 consensus experiment",
            "outer cell 9: heading now says fixed 0.25 fusion",
            "outer cell 10: one-knob experiment tag changed to v49_one_knob_stage",
            "outer cell 11: markdown describing the leader-safe consensus",
            "outer cell 12: rebuild the one-knob file with w_mid=w_top, then apply w_mid=0.50",
            "frozen pipeline, candidate set and neural scores unchanged",
        ],
        "neural_weight": 0.25,
        "rrf_offset": 3.0,
        "consensus": {"w_top": 0.25, "w_mid": 0.50, "offset": 3.0},
        "experiment": "leader-safe consensus for ranks 2-25 on top of v41",
        "control": "v41 public LB 0.466",
        "evidence": {
            "romanrozen_public_lb": 0.468,
            "kozykappa_v2_public_lb": 0.468,
            "recipe": "rank 1 unchanged; ranks 2-25 w_mid=0.50 at offset 3.0",
            "public_split_molecules": "~125",
        },
        "invariants": [
            "rank 1 identical to the one-knob v41 file for every molecule",
            "candidate set identical to the one-knob v41 file for every molecule",
            "one-knob file rebuilt row for row with w_mid=w_top before the consensus write",
        ],
        "caveat": (
            "The public 0.468 reports are one public split; the expected effect "
            "is about one molecule. The consensus is a controlled tail reorder, "
            "not a new pipeline or a validated hidden-test gain."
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
    print(f"frozen sha:    {manifest['frozen_source_sha256']}")
    print(f"notebook:      {OUT_NB.relative_to(ROOT)}")
    print(f"notebook sha:  {manifest['notebook_sha256']}")
    print(f"kernel:        {KERNEL_ID}")


if __name__ == "__main__":
    main()
