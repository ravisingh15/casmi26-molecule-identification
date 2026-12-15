"""Replay main-list-confidence gates for aggressive PubChem slots on the NP panel.

The v41 slot policy uses the PubChem channel margin ``rel`` alone.  This script
asks whether the *main channel's own confidence* (top ranker score, margin over
the runner-up, top popularity) identifies the molecules whose answer is absent
from the pool, so that aggressive slots can be enabled there without paying the
library-present / structure-in-pool loss.

Development proxy.  Not clean CV: thresholds are inspected on the same panel.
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


def main_features(group):
    """Features of the *main channel* before PubChem merge.

    ``ts`` and ``margin`` reproduce the published audit: raw ranker score of the
    public main-list rank 1 and its lead over rank 2 (stable rank order, not the
    post-popularity re-rank).
    """
    g = group.sort_values("rank", kind="stable").drop_duplicates("candidate_key")
    scores = g.ranker_score.to_numpy(dtype=np.float64)
    pop = g.popularity.to_numpy(dtype=np.float64)
    ts = float(scores[0]) if len(scores) else np.nan
    margin = float(scores[0] - scores[1]) if len(scores) > 1 else 9.0
    tpop = float(pop[0]) if len(pop) else 0.0
    return dict(ts=ts, margin=margin, tpop=tpop)


def aggressive(gate, score, pop, f, lib_max):
    """Whether to use early PubChem slots.  ``score`` is S (z + 0.25 pop)."""
    if gate == "v41_proxy":
        return score is not None and score > 5.0
    if gate == "always":
        return True
    if gate == "ts2.0":
        return score is not None and (score > 5.0 or f["ts"] < 2.0)
    if gate == "ts2.5":
        return score is not None and (score > 5.0 or f["ts"] < 2.5)
    if gate == "ts3.0":
        return score is not None and (score > 5.0 or f["ts"] < 3.0)
    if gate == "ts3.5":
        return score is not None and (score > 5.0 or f["ts"] < 3.5)
    if gate == "ts3.0_only":
        return score is not None and f["ts"] < 3.0
    if gate == "margin1.5":
        return score is not None and (score > 5.0 or f["margin"] < 1.5)
    if gate == "margin2.0":
        return score is not None and (score > 5.0 or f["margin"] < 2.0)
    if gate == "margin2.5":
        return score is not None and (score > 5.0 or f["margin"] < 2.5)
    if gate == "tpop10":
        return score is not None and (score > 5.0 or f["tpop"] < 10.0)
    if gate == "ts3_and_margin2":
        return score is not None and (score > 5.0 or (f["ts"] < 3.0 and f["margin"] < 2.0))
    if gate == "ts3_or_margin1.5":
        return score is not None and (score > 5.0 or f["ts"] < 3.0 or f["margin"] < 1.5)
    if gate == "ts3_lib0.8":
        return score is not None and (score > 5.0 or (f["ts"] < 3.0 and lib_max < 0.8))
    if gate == "ts3_lib0.7":
        return score is not None and (score > 5.0 or (f["ts"] < 3.0 and lib_max < 0.7))
    if gate == "ts3_margin2_lib0.8":
        return score is not None and (
            score > 5.0 or (f["ts"] < 3.0 and f["margin"] < 2.0 and lib_max < 0.8)
        )
    if gate == "ts3_S2":
        return score is not None and (score > 5.0 or (f["ts"] < 3.0 and score > 2.0))
    if gate == "ts3_S4":
        return score is not None and (score > 5.0 or (f["ts"] < 3.0 and score > 4.0))
    if gate == "ts2.5_S4":
        return score is not None and (score > 5.0 or (f["ts"] < 2.5 and score > 4.0))
    if gate == "ts3_pop1":
        return score is not None and (score > 5.0 or (f["ts"] < 3.0 and pop >= 1.0))
    if gate == "ts3_pop3":
        return score is not None and (score > 5.0 or (f["ts"] < 3.0 and pop >= 3.0))
    if gate == "ts3_S3_pop1":
        return score is not None and (
            score > 5.0 or (f["ts"] < 3.0 and score > 3.0 and pop >= 1.0)
        )
    if gate == "S5_or_ts3_S3":
        # aggressive already above S5; add low-confidence only if the PubChem
        # proposal is at least mid-strength
        return score is not None and (score > 5.0 or (f["ts"] < 3.0 and score > 3.0))
    raise ValueError(gate)


def policy(base, pc, score, pop, lib_max, gate, f, slot_lib=0.9):
    if lib_max >= slot_lib or not pc:
        return base
    use_aggressive = aggressive(gate, score, pop, f, lib_max)
    usual = merge(base, pc, AGGRESSIVE if use_aggressive else GENTLE)
    if _promote(score, pop):
        return ([pc[0]] + [x for x in usual if x != pc[0]])[:25]
    return usual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "main_confidence_replay.json")
    args = parser.parse_args()

    panel = pd.read_parquet(args.data / "panel.parquet")
    main = pd.read_parquet(args.data / "main_candidates.parquet")
    pc = pd.read_parquet(args.data / "pubchem_candidates.parquet")
    truths = sorted(panel.molecule.astype(str))
    pc_groups = {str(k): g for k, g in pc.groupby("molecule", observed=True)}
    main_groups = {(str(s), str(k)): g for (s, k), g in main.groupby(["scenario", "molecule"], observed=True)}
    rng = np.random.default_rng(20261026)

    gates = [
        "v41_proxy", "ts2.0", "ts2.5", "ts3.0", "ts3.5", "ts3.0_only",
        "margin1.5", "margin2.0", "margin2.5", "tpop10",
        "ts3_and_margin2", "ts3_or_margin1.5", "ts3_lib0.8", "ts3_lib0.7",
        "ts3_margin2_lib0.8", "ts3_S2", "ts3_S4", "ts2.5_S4",
        "ts3_pop1", "ts3_pop3", "ts3_S3_pop1", "always",
    ]
    report, features_out = {}, []
    for scenario, source in SCENARIOS.items():
        outcomes = {g: [] for g in gates}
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
            for gate in gates:
                outcomes[gate].append(
                    reciprocal_rank(policy(base, extra, score, pop, lib_max, gate, f), truth)
                )
            features_out.append(dict(
                scenario=scenario, molecule=truth, lib_max=lib_max,
                ts=f["ts"], margin=f["margin"], tpop=f["tpop"],
                n_pc=len(extra), pc_score=score, pc_pop=pop,
                pc_top_truth=bool(extra and extra[0] == truth),
                main_top_truth=bool(base and base[0] == truth),
            ))
        baseline = outcomes["v41_proxy"]
        report[scenario] = {
            "molecules": len(truths),
            "policies": {name: summarize(vals, baseline, rng) for name, vals in outcomes.items()},
        }
        print(f"\n=== {scenario} (n={len(truths)}) ===")
        for name, m in report[scenario]["policies"].items():
            print(f"  {name:22s} MRR={m['mrr25']:.4f} top1={m['top1']:.3f} "
                  f"delta={m['delta_vs_gentle']:+.4f} wins/losses={m['wins_vs_gentle']}/{m['losses_vs_gentle']}")

    features = pd.DataFrame(features_out)
    features.to_csv(args.data / "main_confidence_features.csv", index=False)
    args.out.write_text(json.dumps({"protocol": "NP panel development proxy", "gates": report}, indent=2) + "\n")


if __name__ == "__main__":
    main()
