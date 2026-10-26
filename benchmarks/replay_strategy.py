"""Replay fixed ranking policies and diagnose coverage on the public NP panel.

Run: python benchmarks/replay_strategy.py

This is a development proxy, not clean model validation. The fourth scenario
removes the answer from BOTH structure databases, while retaining structures
already reconstructed by the public analogue generator. Those reconstructions
are optimistic for genuinely novel chemistry. No test-set labels are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


AGGRESSIVE = {2, 4, 6, 8, 10}
GENTLE = {4, 8, 12, 16, 20}
SCENARIOS = {
    "reference_in_other_libraries": "reference_in_other_libraries",
    "structure_in_pool_no_reference": "structure_in_pool_no_reference",
    "pubchem_only": "structure_removed_from_pool",
    "removed_from_both_databases": "structure_removed_from_pool",
}


def unique(values):
    return list(dict.fromkeys(values))


def reciprocal_rank(candidates, truth):
    return next((1.0 / (i + 1) for i, key in enumerate(candidates[:25]) if key == truth), 0.0)


def main_order(group):
    # Reproduce the published main-list policy, including fixed generated slots.
    group = group.sort_values("rank", kind="stable").drop_duplicates("candidate_key").head(60)
    score = group.ranker_score.to_numpy(dtype=np.float64)
    z = (score - score.mean()) / (score.std() + 1e-9)
    generated = group.pool_row.to_numpy() < 0
    adjusted = z + 0.15 * np.where(generated, 0, group.popularity.to_numpy())
    order = np.arange(len(group))
    pool = np.flatnonzero(~generated)
    order[~generated] = pool[np.argsort(-adjusted[pool], kind="stable")]
    return group.candidate_key.astype(str).to_numpy()[order].tolist()[:25]


def pubchem_order(group, truth, scenario, pop_lambda=0.25, np_bonus=0.0):
    # Pin the public 5,000 cheap-score + 200 popularity shortlist. The novelty
    # simulation removes truth before selection and normalization, not afterward.
    if scenario == "removed_from_both_databases":
        group = group.loc[~group.is_truth]
    group = group.loc[np.isfinite(group.fpnet_score)].copy()
    if group.empty:
        return [], None, 0.0
    pop = (group.log_substances.astype(np.float32) + group.log_pubmed.astype(np.float32)).to_numpy()
    pop = pop + np_bonus * (group.np_flags.to_numpy() != 0)
    partial = group.partial_score.to_numpy()
    count = len(group)
    shortlist = np.arange(count) if count <= 5000 else np.argpartition(-partial, 4999)[:5000]
    n_pop = min(200, count)
    shortlist = np.union1d(shortlist, np.argpartition(-pop, n_pop - 1)[:n_pop])
    score = group.fpnet_score.to_numpy(dtype=np.float64)[shortlist]
    adjusted = (score - score.mean()) / (score.std() + 1e-9) + pop_lambda * pop[shortlist]
    order = np.argsort(-adjusted, kind="stable")
    selected = group.iloc[shortlist].copy()
    ident = np.where(selected.scorer_key != "", selected.scorer_key, selected.connectivity).astype(str)
    # Truth flags are used only to implement the prescribed benchmark scenario.
    # All other in-pool structures remain excluded, matching public merge replay.
    # Archived np_eval.py instead removes ALL 250 panel identities from its pool
    # exclusion set. That different protocol gives 0.951333, versus 0.969 here.
    exclude = selected.in_pool.to_numpy().copy()
    if scenario == "pubchem_only":
        exclude &= ~selected.is_truth.to_numpy()
    out, seen, top_score, top_pop = [], set(), None, 0.0
    for index in order:
        key = ident[index]
        if key in seen:
            continue
        seen.add(key)
        if exclude[index]:
            continue
        if top_score is None:
            top_score, top_pop = float(adjusted[index]), float(pop[shortlist[index]])
        out.append(key)
        if len(out) == 25:
            break
    if scenario == "removed_from_both_databases":
        assert truth not in out
    return out, top_score, top_pop


def merge(base, extra, slots):
    base = unique(base)
    base_set = set(base)
    extra = [key for key in unique(extra) if key not in base_set]
    out, i, j = [], 0, 0
    for position in range(1, 26):
        if position in slots and j < len(extra):
            out.append(extra[j]); j += 1
        elif i < len(base):
            out.append(base[i]); i += 1
        elif j < len(extra):
            out.append(extra[j]); j += 1
    assert len(out) == len(set(out)) and len(out) <= 25
    return out


def policies(base, pc, score, pop, lib_max):
    gentle = merge(base, pc, GENTLE) if lib_max < 0.9 else base
    early = merge(base, pc, AGGRESSIVE) if lib_max < 0.9 else base
    promote = bool(pc and lib_max < 0.9 and score is not None and score > 6 and pop >= 5)
    hybrid = early if score is not None and score > 5 else gentle
    return {
        "main_only": base,
        "pubchem_only": pc,
        "fixed_gentle_slots": gentle,
        "fixed_early_slots": early,
        "fixed_promotion_s6_pop5_early_s5": ([pc[0]] + [x for x in hybrid if x != pc[0]])[:25] if promote else hybrid,
        "pubchem_first_when_library_below_0.9": merge(base, pc, {1, 3, 5, 7, 9}) if lib_max < 0.9 else base,
    }


def summarize(values, baseline, rng):
    values, baseline = np.asarray(values), np.asarray(baseline)
    delta = values - baseline
    samples = rng.integers(0, len(delta), (5000, len(delta)))
    ci = np.quantile(delta[samples].mean(axis=1), [0.025, 0.975]).tolist()
    return {
        "mrr25": float(values.mean()), "top1": float((values == 1).mean()),
        "hit25": float((values > 0).mean()), "delta_vs_gentle": float(delta.mean()),
        "paired_molecule_bootstrap_ci95": ci,
        "wins_vs_gentle": int((delta > 1e-12).sum()), "losses_vs_gentle": int((delta < -1e-12).sum()),
    }


def run(root, pop_lambda=0.25, np_bonus=0.0):
    panel = pd.read_parquet(root / "panel.parquet")
    main = pd.read_parquet(root / "main_candidates.parquet")
    pc = pd.read_parquet(root / "pubchem_candidates.parquet")
    truths = sorted(panel.molecule.astype(str))
    pc_groups = {str(k): g for k, g in pc.groupby("molecule", observed=True)}
    main_groups = {(str(s), str(k)): g for (s, k), g in main.groupby(["scenario", "molecule"], observed=True)}
    rng = np.random.default_rng(20261018)
    report, errors = {}, []
    for scenario, source in SCENARIOS.items():
        outcomes, union_coverage, main_coverage = {}, [], []
        for truth in truths:
            group = main_groups.get((source, truth))
            base = main_order(group) if group is not None else []
            lib_max = float(group.lib_max.iloc[0]) if group is not None else 0.0
            extra, score, pop = pubchem_order(pc_groups[truth], truth, scenario, pop_lambda, np_bonus) if truth in pc_groups else ([], None, 0.0)
            ranked = policies(base, extra, score, pop, lib_max)
            for name, candidates in ranked.items():
                outcomes.setdefault(name, []).append(reciprocal_rank(candidates, truth))
                if name == "fixed_promotion_s6_pop5_early_s5":
                    rr = reciprocal_rank(candidates, truth)
                    errors.append(dict(scenario=scenario, molecule=truth, rr=rr,
                        bucket="rank1" if rr == 1 else "rank2_to_5" if rr >= .2 else "rank6_to_25" if rr > 0 else "missing_top25",
                        truth_in_main_candidates=bool(group is not None and group.is_truth.any()),
                        truth_in_main_top25=truth in base, truth_in_pubchem_top25=truth in extra,
                        lib_max=lib_max, pc_top_score=score, pc_top_pop=pop,
                        promotion_fired=bool(extra and lib_max < .9 and score is not None and score > 6 and pop >= 5),
                        pubchem_top_is_truth=bool(extra and extra[0] == truth)))
            main_coverage.append(bool(group is not None and group.is_truth.any()))
            union_coverage.append(truth in base or truth in extra)
        reference = outcomes["fixed_gentle_slots"]
        report[scenario] = {
            "molecules": len(truths), "main_candidate_recall": float(np.mean(main_coverage)),
            "union_top25_oracle_mrr_upper_bound": float(np.mean(union_coverage)),
            "policies": {k: summarize(v, reference, rng) for k, v in outcomes.items()},
        }
    return report, pd.DataFrame(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "strategy_replay.json")
    parser.add_argument("--pop-lambda", type=float, default=0.25)
    parser.add_argument("--np-bonus", type=float, default=0.0)
    args = parser.parse_args()
    report, errors = run(args.data, args.pop_lambda, args.np_bonus)
    inputs = {name: hashlib.sha256((args.data / name).read_bytes()).hexdigest()
              for name in ("panel.parquet", "main_candidates.parquet", "pubchem_candidates.parquet")}
    result = dict(protocol="fixed-policy development replay; not clean CV", input_sha256=inputs,
        configuration=dict(pop_lambda=args.pop_lambda, np_bonus=args.np_bonus),
        limitations=["Public checkpoints and ranker features may have seen panel structures.",
            "The panel contains 250 predominantly well-documented natural products.",
            "Thresholds come from prior development on this same panel, so intervals do not correct selection bias.",
            "Removing a database answer does not erase checkpoint exposure or close analogues.",
            "ICEBERG/GLACIER rescoring and relative-FP gates are not present in the portable tables; this is not a submission reproduction.",
            "PubChem-only removes the current answer from pool exclusion; archived np_eval.py removes all panel answers, giving different channel scores.",
            "Unknown hidden novelty proportions prevent turning scenario scores into a predicted leaderboard score."],
        scenarios=report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    errors.to_csv(args.out.with_name(args.out.stem + "_errors.csv"), index=False)
    for scenario, group in errors.groupby("scenario"):
        report[scenario]["promotion_decisions"] = {
            "fired": int(group.promotion_fired.sum()),
            "correct": int((group.promotion_fired & group.pubchem_top_is_truth).sum()),
            "incorrect": int((group.promotion_fired & ~group.pubchem_top_is_truth).sum()),
        }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    for scenario, row in report.items():
        print(scenario, "oracle", round(row["union_top25_oracle_mrr_upper_bound"], 4))
        for policy, metrics in row["policies"].items():
            print(f"  {policy:47s} MRR={metrics['mrr25']:.4f} top1={metrics['top1']:.3f} hit25={metrics['hit25']:.3f}")


if __name__ == "__main__":
    main()
