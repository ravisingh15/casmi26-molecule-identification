"""Replay PubChem *promotion* thresholds on the NP panel.

The v41 notebook promotes the best PubChem proposal only when
``S = z(f.z) + 0.25*pop > 6`` and ``top_pop >= 5`` (or channel ``rel > 150``,
which the portable replay cannot express).  On the panel, 232 of 246
PubChem-present molecules have the correct structure at PubChem rank 1, but
only 100 clear ``S > 6``.  This script measures whether a lower S threshold
recovers those correct promotions without damaging library-present or
structure-in-pool scenarios.

Development proxy; thresholds inspected on the same 250 molecules.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from replay_strategy import (
    AGGRESSIVE,
    GENTLE,
    main_order,
    merge,
    pubchem_order,
    reciprocal_rank,
    summarize,
)
from explore_main_confidence_gate import main_features

SCENARIOS = {
    "reference_in_other_libraries": "reference_in_other_libraries",
    "structure_in_pool_no_reference": "structure_in_pool_no_reference",
    "pubchem_only": "structure_removed_from_pool",
    "removed_from_both_databases": "structure_removed_from_pool",
}

PROMOTIONS = {
    # (S threshold, popularity threshold, optional extra predicate name)
    "s6_pop5": (6.0, 5.0, None),
    "s5.5_pop5": (5.5, 5.0, None),
    "s5_pop5": (5.0, 5.0, None),
    "s4.5_pop5": (4.5, 5.0, None),
    "s4.0_pop5": (4.0, 5.0, None),
    "s5_pop8": (5.0, 8.0, None),
    "s4.5_pop8": (4.5, 8.0, None),
    "s4.0_pop8": (4.0, 8.0, None),
    "s4.5_pop10": (4.5, 10.0, None),
    "s5_pop3": (5.0, 3.0, None),
    "s5_pop1": (5.0, 1.0, None),
    "s5_pop0": (5.0, 0.0, None),
    "s5_pop5_ts3": (5.0, 5.0, "ts3"),
    "s5_pop5_ts2.5": (5.0, 5.0, "ts2.5"),
    "s4.5_pop5_ts3": (4.5, 5.0, "ts3"),
    "s5_pop5_lib0.8": (5.0, 5.0, "lib0.8"),
    "s4.5_pop5_lib0.8": (4.5, 5.0, "lib0.8"),
    "s5_pop3_ts3": (5.0, 3.0, "ts3"),
}


def _extra_ok(name, f, lib_max):
    if name is None:
        return True
    if name == "ts3":
        return f["ts"] < 3.0
    if name == "ts2.5":
        return f["ts"] < 2.5
    if name == "lib0.8":
        return lib_max < 0.8
    raise ValueError(name)


def policy(base, pc, score, pop, lib_max, slots_gate, promotion, f):
    if lib_max >= 0.9 or not pc:
        return base
    if slots_gate == "v41_proxy":
        use_aggressive = score is not None and score > 5.0
    elif slots_gate == "v46":
        use_aggressive = score is not None and (score > 5.0 or pop >= 5.0)
    elif slots_gate == "always":
        use_aggressive = True
    else:
        raise ValueError(slots_gate)
    usual = merge(base, pc, AGGRESSIVE if use_aggressive else GENTLE)
    tau, pop_tau, extra = promotion
    fire = score is not None and score > tau and pop >= pop_tau and _extra_ok(extra, f, lib_max)
    if fire:
        return ([pc[0]] + [x for x in usual if x != pc[0]])[:25]
    return usual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "promotion_gate_replay.json")
    args = parser.parse_args()

    panel = pd.read_parquet(args.data / "panel.parquet")
    main = pd.read_parquet(args.data / "main_candidates.parquet")
    pc = pd.read_parquet(args.data / "pubchem_candidates.parquet")
    truths = sorted(panel.molecule.astype(str))
    pc_groups = {str(k): g for k, g in pc.groupby("molecule", observed=True)}
    main_groups = {(str(s), str(k)): g for (s, k), g in main.groupby(["scenario", "molecule"], observed=True)}
    rng = np.random.default_rng(20261026)

    # Cache scenario inputs once.
    cases = {}
    for scenario, source in SCENARIOS.items():
        rows = []
        for truth in truths:
            group = main_groups.get((source, truth))
            base = main_order(group) if group is not None else []
            lib_max = float(group.lib_max.iloc[0]) if group is not None else 0.0
            f = main_features(group) if group is not None else dict(ts=9.0, margin=9.0, tpop=0.0)
            extra, score, pop = (
                pubchem_order(pc_groups[truth], truth, scenario)
                if truth in pc_groups
                else ([], None, 0.0)
            )
            rows.append(dict(truth=truth, base=base, lib_max=lib_max, f=f,
                             extra=extra, score=score, pop=pop,
                             pc_top_truth=bool(extra and extra[0] == truth)))
        cases[scenario] = rows

    report = {}
    for slots_gate in ("v41_proxy", "v46"):
        report[slots_gate] = {}
        for scenario, rows in cases.items():
            baseline = [
                reciprocal_rank(policy(r["base"], r["extra"], r["score"], r["pop"], r["lib_max"],
                                       slots_gate, PROMOTIONS["s6_pop5"], r["f"]), r["truth"])
                for r in rows
            ]
            report[slots_gate][scenario] = {
                "molecules": len(rows),
                "policies": {},
            }
            for name, promotion in PROMOTIONS.items():
                values, fires, correct = [], 0, 0
                for r in rows:
                    values.append(reciprocal_rank(
                        policy(r["base"], r["extra"], r["score"], r["pop"], r["lib_max"],
                               slots_gate, promotion, r["f"]), r["truth"]))
                    tau, pop_tau, extra = promotion
                    fire = (r["score"] is not None and r["score"] > tau and r["pop"] >= pop_tau
                            and _extra_ok(extra, r["f"], r["lib_max"]) and r["lib_max"] < 0.9
                            and bool(r["extra"]))
                    fires += int(fire)
                    correct += int(fire and r["pc_top_truth"])
                report[slots_gate][scenario]["policies"][name] = dict(
                    summarize(values, baseline, rng), fires=fires, correct=correct)
            print(f"\n=== slots={slots_gate} scenario={scenario} (n={len(rows)}) ===")
            for name, m in report[slots_gate][scenario]["policies"].items():
                print(f"  {name:20s} MRR={m['mrr25']:.4f} top1={m['top1']:.3f} "
                      f"delta={m['delta_vs_gentle']:+.4f} wins/losses={m['wins_vs_gentle']}/{m['losses_vs_gentle']} "
                      f"fires={m['fires']} correct={m['correct']}")

    args.out.write_text(json.dumps({"protocol": "NP panel development proxy", "promotions": report}, indent=2) + "\n")


if __name__ == "__main__":
    main()
