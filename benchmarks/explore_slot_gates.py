"""Explore PubChem slot gates on the public NP panel.

Development proxy only.  The v41 notebook uses:

    slots = AGGRESSIVE if rel > 600 else GENTLE
    promote if (S > 6 and pop >= 5) or rel > 150

The portable replay lacks the raw channel margin `rel`, so it approximates the
policy with `S > 5` for early slots (the existing strategy_replay convention).
This script asks whether a simpler gate on S/pop captures the PubChem-present
gain of always-aggressive slots without paying the truly-novel loss.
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
    unique,
)

SCENARIOS = {
    "reference_in_other_libraries": "reference_in_other_libraries",
    "structure_in_pool_no_reference": "structure_in_pool_no_reference",
    "pubchem_only": "structure_removed_from_pool",
    "removed_from_both_databases": "structure_removed_from_pool",
}


def _promote(score, pop):
    return bool(score is not None and score > 6.0 and pop >= 5.0)


def _slots(score, pop, lib_max, gate):
    if lib_max >= 0.9 or score is None:
        return None
    if gate == "always":
        return AGGRESSIVE
    if gate == "S5":
        return AGGRESSIVE if score > 5.0 else GENTLE
    if gate == "S6":
        return AGGRESSIVE if score > 6.0 else GENTLE
    if gate == "pop5":
        return AGGRESSIVE if pop >= 5.0 else GENTLE
    if gate == "S5_or_pop5":
        return AGGRESSIVE if (score > 5.0 or pop >= 5.0) else GENTLE
    if gate == "S6_or_pop5":
        return AGGRESSIVE if (score > 6.0 or pop >= 5.0) else GENTLE
    if gate == "promoted":
        return AGGRESSIVE if _promote(score, pop) else GENTLE
    raise ValueError(gate)


def policy(base, pc, score, pop, lib_max, gate, promote=True):
    if lib_max >= 0.9 or not pc:
        return base
    slots = _slots(score, pop, lib_max, gate)
    usual = merge(base, pc, slots)
    if promote and _promote(score, pop):
        return ([pc[0]] + [x for x in usual if x != pc[0]])[:25]
    return usual


def summarize(values, baseline, rng):
    values, baseline = np.asarray(values), np.asarray(baseline)
    delta = values - baseline
    samples = rng.integers(0, len(delta), (5000, len(delta)))
    ci = np.quantile(delta[samples].mean(axis=1), [0.025, 0.975]).tolist()
    return {
        "mrr25": float(values.mean()),
        "top1": float((values == 1).mean()),
        "hit25": float((values > 0).mean()),
        "delta_vs_v41": float(delta.mean()),
        "paired_molecule_bootstrap_ci95": ci,
        "wins_vs_v41": int((delta > 1e-12).sum()),
        "losses_vs_v41": int((delta < -1e-12).sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "slot_gate_replay.json")
    args = parser.parse_args()

    panel = pd.read_parquet(args.data / "panel.parquet")
    main = pd.read_parquet(args.data / "main_candidates.parquet")
    pc = pd.read_parquet(args.data / "pubchem_candidates.parquet")
    truths = sorted(panel.molecule.astype(str))
    pc_groups = {str(k): g for k, g in pc.groupby("molecule", observed=True)}
    main_groups = {(str(s), str(k)): g for (s, k), g in main.groupby(["scenario", "molecule"], observed=True)}
    rng = np.random.default_rng(20261026)

    gates = ["always", "S5", "S6", "pop5", "S5_or_pop5", "S6_or_pop5", "promoted"]
    report = {}
    for scenario, source in SCENARIOS.items():
        outcomes = {g: [] for g in gates}
        outcomes["v41_proxy"] = []
        features = []
        for truth in truths:
            group = main_groups.get((source, truth))
            base = main_order(group) if group is not None else []
            lib_max = float(group.lib_max.iloc[0]) if group is not None else 0.0
            extra, score, pop = (
                pubchem_order(pc_groups[truth], truth, scenario)
                if truth in pc_groups
                else ([], None, 0.0)
            )
            outcomes["v41_proxy"].append(
                reciprocal_rank(policy(base, extra, score, pop, lib_max, "S5", promote=True), truth)
            )
            for gate in gates:
                outcomes[gate].append(
                    reciprocal_rank(policy(base, extra, score, pop, lib_max, gate, promote=True), truth)
                )
            features.append(dict(
                scenario=scenario, molecule=truth, lib_max=lib_max,
                n_pc=len(extra), pc_top_score=score, pc_top_pop=pop,
                pubchem_top_is_truth=bool(extra and extra[0] == truth),
                promotion_fired=_promote(score, pop),
            ))
        baseline = outcomes["v41_proxy"]
        report[scenario] = {
            "molecules": len(truths),
            "policies": {name: summarize(vals, baseline, rng) for name, vals in outcomes.items()},
            "features": pd.DataFrame(features),
        }

    # Flatten feature frames for a compact JSON summary.
    out = {"protocol": "public NP panel development proxy; not clean CV", "gates": {}}
    for scenario, row in report.items():
        out["gates"][scenario] = row["policies"]
    args.out.write_text(json.dumps(out, indent=2) + "\n")

    # Console table.
    for scenario, row in report.items():
        print(f"\n=== {scenario} (n={row['molecules']}) ===")
        for name, m in row["policies"].items():
            print(f"  {name:14s} MRR={m['mrr25']:.4f} top1={m['top1']:.3f} "
                  f"delta={m['delta_vs_v41']:+.4f} wins/losses={m['wins_vs_v41']}/{m['losses_vs_v41']}")

    # Feature summaries for the changed subsets.
    for scenario, row in report.items():
        df = row["features"]
        changed = df[(df.lib_max < 0.9) & (df.n_pc > 0)]
        print(f"\n{scenario}: eligible={len(changed)}/{len(df)} "
              f"promoted={int(changed.promotion_fired.sum())} "
              f"pc_top_truth={int(changed.pubchem_top_is_truth.sum())}")
        if len(changed):
            print(changed[["lib_max", "n_pc", "pc_top_score", "pc_top_pop", "promotion_fired", "pubchem_top_is_truth"]]
                  .describe(include="all").to_string())


if __name__ == "__main__":
    main()
