"""Estimate the v48 promotion change on the NP panel with the exact gate features.

The portable replay in ``explore_promotion_gate.py`` omits v41's raw-channel
``rel > 150`` promotion.  This script uses ``gate_diagnostics.csv`` (the
FPNet-only gate quantities for the panel, at the v10-prior channel setting that
matches the submission) to include it, and models the v46 slot gate
(``rel > 600 or top_pop >= 5``).

PubChem-only cohort
-------------------
``truth_rank`` is the truth's rank in the PubChem-only list.  A correct
promotion moves it to rank 1; otherwise the v46 slot layout decides its rank.
Wrong promotions cannot move the truth because the truth is not in the main
list in this scenario, so they are neutral.

Library / no-reference / truly-novel cohorts
--------------------------------------------
Truth is in the main list; a wrong promotion inserts the PubChem leader at
rank 1 and pushes the main truth down one slot.  The published replay measures
that loss directly; this script reports a conservative upper bound assuming
the main truth was at rank 1.

Run::

    python benchmarks/estimate_v48.py \
        --diagnostics /private/var/folders/.../npbench/gate_diagnostics.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

AGGRESSIVE = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25]
GENTLE = [4, 8, 12, 16, 20, 22, 24]


def slot_position(rank: int, aggressive: bool, base_len: int = 25) -> int | None:
    slots = set(AGGRESSIVE if aggressive else GENTLE)
    out, bi, pj = [], 0, 0
    for pos in range(1, 26):
        if pos in slots and pj < 25:
            out.append(("pc", pj + 1)); pj += 1
        elif bi < base_len:
            out.append(("base", bi + 1)); bi += 1
        elif pj < 25:
            out.append(("pc", pj + 1)); pj += 1
    return next((pos for pos, (kind, r) in enumerate(out, 1) if kind == "pc" and r == rank), None)


def rr_pubchem(row, s_tau: float, pop_tau: float, slots: str) -> float:
    promote = (row.S > s_tau and row.top_pop >= pop_tau) or row.rel > 150
    if promote and row.truth_rank == 1:
        return 1.0
    if row.truth_rank and row.truth_rank > 0:
        aggressive = bool(row.aggressive) or (slots == "v46" and row.top_pop >= 5)
        pos = slot_position(int(row.truth_rank), aggressive)
        return 1.0 / pos if pos else 0.0
    return 0.0


def wrong_promotions(df: pd.DataFrame, s_tau: float, pop_tau: float) -> int:
    fire = ((df.S > s_tau) & (df.top_pop >= pop_tau)) | (df.rel > 150)
    return int((fire & (df.truth_rank != 1)).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnostics", type=Path,
                    default=Path("/private/var/folders/z9/5ycwznxd2vj84flwsk19vwsh0000gp/T/opencode/npbench/gate_diagnostics.csv"))
    ap.add_argument("--weight", type=float, default=0.2)
    ap.add_argument("--mode", default="v10_prior")
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("v48_estimate.json"))
    args = ap.parse_args()

    df = pd.read_csv(args.diagnostics)
    d = df[(df.weight == args.weight) & (df["mode"] == args.mode)].copy()
    if len(d) != 246:
        raise SystemExit(f"expected 246 panel rows, found {len(d)}")

    variants = {
        "v41": (6.0, 5.0, "v41"),
        "v46": (6.0, 5.0, "v46"),
        "v48_s4.0_pop8": (4.0, 8.0, "v46"),
        "v48_s4.5_pop10": (4.5, 10.0, "v46"),
        "v48_s5.0_pop8": (5.0, 8.0, "v46"),
        "v48_s4.0_pop5": (4.0, 5.0, "v46"),
    }
    pubchem = {}
    for name, (s_tau, pop_tau, slots) in variants.items():
        rrs = [rr_pubchem(r, s_tau, pop_tau, slots) for r in d.itertuples()]
        pubchem[name] = {
            "mrr": float(np.mean(rrs)),
            "top1": float(np.mean(np.array(rrs) == 1.0)),
            "fires": int(((((d.S > s_tau) & (d.top_pop >= pop_tau)) | (d.rel > 150))).sum()),
            "wrong_promotions": wrong_promotions(d, s_tau, pop_tau),
        }

    base = pubchem["v41"]["mrr"]
    for name in pubchem:
        pubchem[name]["delta_vs_v41"] = pubchem[name]["mrr"] - base

    # Worst-case library loss: each additional wrong promotion costs 0.5
    # (main truth rank 1 -> rank 2).  The published replay gives smaller losses.
    base_wrong = pubchem["v41"]["wrong_promotions"]
    for name in pubchem:
        extra_wrong = pubchem[name]["wrong_promotions"] - base_wrong
        pubchem[name]["worst_case_other_loss"] = -0.5 * extra_wrong / len(d)

    # Expected LB delta under a range of PubChem-present fractions.  "other"
    # uses the replay's three non-PubChem scenarios, weighted 70/20/10
    # (truly novel / no-reference / library-present), with the worst-case
    # wrong-promotion loss replacing the replay's smaller measured loss.
    replay_other = {
        "v48_s4.0_pop8": (-0.008, -0.016, -0.014),
        "v48_s4.5_pop10": (-0.002, -0.004, -0.002),
        "v48_s5.0_pop8": (-0.002, -0.006, -0.006),
        "v48_s4.0_pop5": (-0.020, -0.040, -0.030),
    }
    fractions = [0.15, 0.20, 0.25, 0.30, 0.35]
    expected = {}
    for name in replay_other:
        pub = pubchem[name]["delta_vs_v41"]
        measured = 0.7 * replay_other[name][0] + 0.2 * replay_other[name][1] + 0.1 * replay_other[name][2]
        worst = pubchem[name]["worst_case_other_loss"]
        expected[name] = {
            "pubchem_delta": pub,
            "measured_other": measured,
            "worst_case_other": worst,
            "expected_lb_delta": {str(f): pub * f + measured * (1 - f) for f in fractions},
            "worst_case_lb_delta": {str(f): pub * f + worst * (1 - f) for f in fractions},
        }

    result = {
        "protocol": "NP panel gate diagnostics; development proxy, thresholds selected on the same panel",
        "channel": {"weight": args.weight, "mode": args.mode, "molecules": len(d)},
        "pubchem_only": pubchem,
        "expected_lb": expected,
        "caveat": "Panel is 246 well-documented natural products; hidden class mix and PubChem fraction are unknown.  The worst case assumes every extra wrong promotion pushes a rank-1 library truth to rank 2.",
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["pubchem_only"], indent=2))
    print("\nExpected LB delta (measured other-scenario losses):")
    for name, row in expected.items():
        print(f"  {name:18s} " + " ".join(f"f={f}:{v:+.4f}" for f, v in row["expected_lb_delta"].items()))
    print("\nWorst-case LB delta:")
    for name, row in expected.items():
        print(f"  {name:18s} " + " ".join(f"f={f}:{v:+.4f}" for f, v in row["worst_case_lb_delta"].items()))


if __name__ == "__main__":
    main()
