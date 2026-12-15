"""Summarise a v45b/v46 full-run merge audit and compare the two policies.

Usage:
    python analyze_merge_audit.py audits/2026-10-26-v45b
    python analyze_merge_audit.py audits/2026-10-26-v45b audits/2026-10-26-v46

The audit file is written by the appended frozen cell in each notebook.  It is
pre-neural (cell-43 merge) and therefore measures the slot-gate effect itself,
not the later neural rerank.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


def load(run: Path):
    audit = pd.read_csv(run / "merge_audit.csv")
    manifest = json.loads((run / "run_manifest.json").read_text()) if (run / "run_manifest.json").is_file() else {}
    receipt = json.loads((run / "execution_receipt.json").read_text()) if (run / "execution_receipt.json").is_file() else {}
    return audit, manifest, receipt


def describe(name: str, audit: pd.DataFrame) -> None:
    print(f"\n===== {name}: {len(audit)} molecules =====")
    print("branch_v41:", audit.branch_v41.value_counts().to_dict())
    pop_gate = int(audit["pop_gate"].sum()) if "pop_gate" in audit.columns else "not recorded"
    changed_col = "changed_by_v46" if "changed_by_v46" in audit.columns else "changed_by_v45"
    print("lib_max<0.9:", int((audit.lib_max < 0.9).sum()),
          "| pop_gate:", pop_gate,
          "| changed:", int(audit[changed_col].sum()))
    print("order_changed:", int(audit.order_changed.sum()),
          "| top1_changed:", int(audit.top1_changed.sum()),
          "| set_changed:", int(audit.set_changed.sum()))
    treated = audit[audit[changed_col]]
    if len(treated):
        print("\ntreated molecules:")
        cols = [c for c in ["molecule_id", "lib_max", "n_pc", "n_base", "rel",
                            "channel_S", "channel_pop", "candidate_rel", "promoted",
                            "top1_changed", "set_changed", "n_pc_v41", "n_pc_v46",
                            "n_pc_v45"] if c in treated.columns]
        print(treated[cols].to_string(index=False))
        print("\ntreated summary:")
        print(treated[["rel", "channel_S", "channel_pop"]].describe().to_string())
    # Molecules where the gate fires but the merge happens to be identical.
    if "pop_gate" in audit:
        gate = audit[audit.pop_gate]
        noop = gate[~gate[changed_col]]
        print(f"\npop_gate fired on {len(gate)}; no-op merges: {len(noop)}")


def compare(a: pd.DataFrame, b: pd.DataFrame, name_a: str, name_b: str) -> None:
    a = a.set_index("molecule_id")
    b = b.set_index("molecule_id")
    common = a.index.intersection(b.index)
    print(f"\n===== compare {name_a} vs {name_b}: {len(common)} common =====")
    # Both audits carry the v41 branch and the pop gate; the policies differ on
    # gentle molecules with pop < 5.
    diff = (a.loc[common, "branch_v41"] != b.loc[common, "branch_v41"]).sum()
    print("branch disagreements:", int(diff))
    a_chg = a.loc[common, "changed_by_v46"] if "changed_by_v46" in a else a.loc[common, "changed_by_v45"]
    b_chg = b.loc[common, "changed_by_v46"] if "changed_by_v46" in b else b.loc[common, "changed_by_v45"]
    print("changed only in", name_a, ":", int((a_chg & ~b_chg).sum()))
    print("changed only in", name_b, ":", int((~a_chg & b_chg).sum()))
    print("changed in both:", int((a_chg & b_chg).sum()))
    # For the molecules where only one policy changes, show the pop/rel context.
    only_a = a.loc[common][a_chg & ~b_chg]
    only_b = b.loc[common][~a_chg & b_chg]
    for label, frame in [(name_a, only_a), (name_b, only_b)]:
        if len(frame):
            print(f"\n{label}-only changes:")
            cols = [c for c in ["branch_v41", "lib_max", "n_pc", "rel", "channel_S",
                                "channel_pop", "promoted", "top1_changed", "set_changed"] if c in frame.columns]
            print(frame[cols].to_string(index=False))


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    runs = [Path(p) for p in sys.argv[1:]]
    loaded = []
    for run in runs:
        audit, manifest, receipt = load(run)
        print(f"\n### {run} ###")
        print("run_manifest:", json.dumps(manifest, indent=1))
        print("execution_receipt:", json.dumps(receipt, indent=1))
        describe(run.name, audit)
        loaded.append((run.name, audit))
    if len(loaded) == 2:
        compare(loaded[0][1], loaded[1][1], loaded[0][0], loaded[1][0])


if __name__ == "__main__":
    main()
