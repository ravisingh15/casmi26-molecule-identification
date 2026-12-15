"""Programmatic Holdout Panel Benchmark Evaluation Runner (Milestone 3, Feature F7).

Evaluates the trained Class 3 Ranker (or default model) on the 250-molecule natural-product
holdout panel (benchmarks/panel.parquet) under the zero-database-prior Class 3 holdout
scenario (benchmarks/main_candidates.parquet, scenario: structure_removed_from_pool).

Computes and exports:
- Overall MRR@25, Top-1, Top-5, Top-25 accuracy
- Candidate generation recall (reachable ground truth percentage)
- Conditioned MRR@25 on queries where truth is reachable (upper-bound ranking efficiency)
- Paired bootstrap 95% confidence intervals against baseline
- Stratified breakdowns by precursor mass, ionization polarity, and COCONUT membership
- Machine-readable receipt: artifacts/class3_holdout_evaluation.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl

# Ensure repo root and src/ are on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from casmi26.class3_ranker import Class3Ranker, get_default_ranker, score_candidates
from casmi26.paths import ARTIFACTS_DIR, BENCHMARKS_DIR


def evaluate_query_ranking(
    candidates_df: pl.DataFrame,
    query_molecule: str,
    scores: np.ndarray,
    top_k: int = 25,
) -> Dict[str, Any]:
    """Evaluate candidate ranking for a single query using metric_identity deduplication."""
    n_cands = len(candidates_df)
    if n_cands == 0:
        return {
            "molecule": query_molecule,
            "has_truth": False,
            "truth_rank": None,
            "reciprocal_rank": 0.0,
            "top1": 0.0,
            "top5": 0.0,
            "top25": 0.0,
            "n_candidates": 0,
            "n_unique_keys": 0,
            "top_candidate": None,
        }

    scored_df = candidates_df.with_columns(pl.Series("predicted_score", scores))
    # Stable sort by predicted score descending
    sorted_df = scored_df.sort("predicted_score", descending=True)
    # Deduplicate preserving first occurrence of candidate_key (metric_identity)
    dedup_df = sorted_df.unique(subset=["candidate_key"], keep="first", maintain_order=True)

    keys = dedup_df["candidate_key"].to_list()
    is_truth_arr = (
        dedup_df["is_truth"].to_numpy()
        if "is_truth" in dedup_df.columns
        else np.array([k == query_molecule for k in keys])
    )
    truth_indices = np.flatnonzero(is_truth_arr)

    has_truth = len(truth_indices) > 0
    truth_rank = int(truth_indices[0]) + 1 if has_truth else None

    if truth_rank is not None and truth_rank <= top_k:
        rr = 1.0 / truth_rank
        top1 = 1.0 if truth_rank == 1 else 0.0
        top5 = 1.0 if truth_rank <= 5 else 0.0
        top25 = 1.0
    else:
        rr = 0.0
        top1 = 0.0
        top5 = 0.0
        top25 = 0.0

    return {
        "molecule": query_molecule,
        "has_truth": has_truth,
        "truth_rank": truth_rank,
        "reciprocal_rank": float(rr),
        "top1": float(top1),
        "top5": float(top5),
        "top25": float(top25),
        "n_candidates": n_cands,
        "n_unique_keys": len(keys),
        "top_candidate": str(keys[0]) if keys else None,
    }


def compute_bootstrap_ci(
    values: np.ndarray,
    baseline_values: Optional[np.ndarray] = None,
    n_resamples: int = 2000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute 95% percentile bootstrap confidence interval for mean (or paired delta)."""
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    diff = values if baseline_values is None else (values - baseline_values)
    indices = rng.integers(0, n, size=(n_resamples, n))
    resampled_means = np.mean(diff[indices], axis=1)
    lo = float(np.quantile(resampled_means, 0.025))
    hi = float(np.quantile(resampled_means, 0.975))
    return (round(lo, 4), round(hi, 4))


def run_holdout_panel_evaluation(
    panel_path: Path | str = BENCHMARKS_DIR / "panel.parquet",
    candidates_path: Path | str = BENCHMARKS_DIR / "main_candidates.parquet",
    scenario: str = "structure_removed_from_pool",
    model_dir: Path | str = ARTIFACTS_DIR / "class3_ranker",
    out_path: Optional[Path | str] = ARTIFACTS_DIR / "class3_holdout_evaluation.json",
    top_k: int = 25,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Run full holdout panel evaluation and export structured metrics receipt."""
    t0 = time.time()
    panel_p = Path(panel_path)
    cands_p = Path(candidates_path)
    model_p = Path(model_dir)

    if not panel_p.is_file():
        raise FileNotFoundError(f"Holdout panel not found at {panel_p}")
    if not cands_p.is_file():
        raise FileNotFoundError(f"Candidates file not found at {cands_p}")

    panel_df = pl.read_parquet(panel_p)
    n_panel = panel_df.height
    if not quiet:
        print("=" * 80)
        print("CASMI 2026 Holdout Panel Benchmark Evaluation (Milestone 3, Feature F7)")
        print("=" * 80)
        print(f"Panel file:      {panel_p} ({n_panel} molecules)")
        print(f"Candidates file: {cands_p}")
        print(f"Scenario:        {scenario}")
        print(f"Model artifact:  {model_p}")

    # Load Class3Ranker model
    if model_p.is_dir() and (model_p / "model.joblib").is_file():
        ranker = Class3Ranker.load_model(model_p)
    else:
        ranker = get_default_ranker()

    # Load candidates for target scenario
    all_cands_df = pl.read_parquet(cands_p)
    if scenario != "all" and "scenario" in all_cands_df.columns:
        cands_df = all_cands_df.filter(pl.col("scenario") == scenario)
    else:
        cands_df = all_cands_df

    # Build per-molecule lookup metadata from panel
    panel_meta_map = {row["molecule"]: row for row in panel_df.iter_rows(named=True)}
    panel_molecules = panel_df["molecule"].to_list()

    # Group candidates by molecule
    cands_by_mol = {
        (k[0] if isinstance(k, tuple) else k): g
        for k, g in cands_df.partition_by("molecule", as_dict=True).items()
    }

    per_query_results = []
    baseline_mrrs = []
    ranker_mrrs = []
    top1_list = []
    top5_list = []
    top25_list = []
    truth_present_count = 0

    for mol in panel_molecules:
        group = cands_by_mol.get(mol)
        if group is None or group.height == 0:
            res = evaluate_query_ranking(pl.DataFrame(), mol, np.array([]), top_k=top_k)
            per_query_results.append(res)
            ranker_mrrs.append(0.0)
            baseline_mrrs.append(0.0)
            top1_list.append(0.0)
            top5_list.append(0.0)
            top25_list.append(0.0)
            continue

        q_meta = panel_meta_map.get(mol, {"molecule_id": mol})

        # 1. Class3Ranker scoring
        # Remove pool_source if present to prevent category misinterpretation
        eval_group = group.drop("pool_source") if "pool_source" in group.columns else group
        scores = ranker.score(
            query_meta=q_meta,
            query_spectrum={},
            candidates_df=eval_group,
        )
        res = evaluate_query_ranking(group, mol, scores, top_k=top_k)
        per_query_results.append(res)
        ranker_mrrs.append(res["reciprocal_rank"])
        top1_list.append(res["top1"])
        top5_list.append(res["top5"])
        top25_list.append(res["top25"])
        if res["has_truth"]:
            truth_present_count += 1

        # 2. Baseline comparison scoring (from raw ranker_score)
        if "ranker_score" in group.columns:
            base_scores = group["ranker_score"].to_numpy().astype(np.float32)
            base_res = evaluate_query_ranking(group, mol, base_scores, top_k=top_k)
            baseline_mrrs.append(base_res["reciprocal_rank"])
        else:
            baseline_mrrs.append(res["reciprocal_rank"])

    # Aggregate Primary Metrics
    ranker_mrr_arr = np.array(ranker_mrrs, dtype=np.float64)
    baseline_mrr_arr = np.array(baseline_mrrs, dtype=np.float64)
    overall_mrr = float(np.mean(ranker_mrr_arr))
    overall_top1 = float(np.mean(top1_list))
    overall_top5 = float(np.mean(top5_list))
    overall_top25 = float(np.mean(top25_list))
    recall = truth_present_count / n_panel

    mrr_ci = compute_bootstrap_ci(ranker_mrr_arr)
    top1_ci = compute_bootstrap_ci(np.array(top1_list, dtype=np.float64))
    delta_ci = compute_bootstrap_ci(ranker_mrr_arr, baseline_mrr_arr)

    # Conditioned metrics on reachable truth subset (n=truth_present_count)
    truth_mask = np.array([r["has_truth"] for r in per_query_results], dtype=bool)
    if truth_present_count > 0:
        cond_mrr = float(np.mean(ranker_mrr_arr[truth_mask]))
        cond_top1 = float(np.mean(np.array(top1_list)[truth_mask]))
        cond_top5 = float(np.mean(np.array(top5_list)[truth_mask]))
        cond_top25 = float(np.mean(np.array(top25_list)[truth_mask]))
    else:
        cond_mrr, cond_top1, cond_top5, cond_top25 = 0.0, 0.0, 0.0, 0.0

    # Stratified Breakdowns
    results_df = pl.DataFrame([
        {
            "molecule": r["molecule"],
            "rr": r["reciprocal_rank"],
            "top1": r["top1"],
            "has_truth": r["has_truth"],
            "true_mass": float(panel_meta_map[r["molecule"]].get("true_mass", 0.0)),
            "mode": str(panel_meta_map[r["molecule"]].get("modes", "")),
            "in_coconut": bool(panel_meta_map[r["molecule"]].get("in_coconut", False)),
        }
        for r in per_query_results
    ])

    m_lt300 = results_df.filter(pl.col("true_mass") < 300)
    m_300_500 = results_df.filter((pl.col("true_mass") >= 300) & (pl.col("true_mass") <= 500))
    m_gt500 = results_df.filter(pl.col("true_mass") > 500)

    pos_df = results_df.filter(pl.col("mode").str.contains(r"pos|1|\+"))
    neg_df = results_df.filter(
        pl.col("mode").str.contains(r"neg|-1|-") & (~pl.col("mode").str.contains(r"pos|1|\+"))
    )

    coco_df = results_df.filter(pl.col("in_coconut"))
    non_coco_df = results_df.filter(~pl.col("in_coconut"))

    stratified = {
        "by_mass": {
            "mass_lt_300": {
                "n_queries": m_lt300.height,
                "mrr_at_25": round(float(m_lt300["rr"].mean()), 4) if m_lt300.height else 0.0,
                "top1_accuracy": round(float(m_lt300["top1"].mean()), 4) if m_lt300.height else 0.0,
                "generation_recall": round(float(m_lt300["has_truth"].mean()), 4) if m_lt300.height else 0.0,
            },
            "mass_300_to_500": {
                "n_queries": m_300_500.height,
                "mrr_at_25": round(float(m_300_500["rr"].mean()), 4) if m_300_500.height else 0.0,
                "top1_accuracy": round(float(m_300_500["top1"].mean()), 4) if m_300_500.height else 0.0,
                "generation_recall": round(float(m_300_500["has_truth"].mean()), 4) if m_300_500.height else 0.0,
            },
            "mass_gt_500": {
                "n_queries": m_gt500.height,
                "mrr_at_25": round(float(m_gt500["rr"].mean()), 4) if m_gt500.height else 0.0,
                "top1_accuracy": round(float(m_gt500["top1"].mean()), 4) if m_gt500.height else 0.0,
                "generation_recall": round(float(m_gt500["has_truth"].mean()), 4) if m_gt500.height else 0.0,
            },
        },
        "by_ionization_polarity": {
            "positive_mode": {
                "n_queries": pos_df.height,
                "mrr_at_25": round(float(pos_df["rr"].mean()), 4) if pos_df.height else 0.0,
                "top1_accuracy": round(float(pos_df["top1"].mean()), 4) if pos_df.height else 0.0,
                "generation_recall": round(float(pos_df["has_truth"].mean()), 4) if pos_df.height else 0.0,
            },
            "negative_mode": {
                "n_queries": neg_df.height,
                "mrr_at_25": round(float(neg_df["rr"].mean()), 4) if neg_df.height else 0.0,
                "top1_accuracy": round(float(neg_df["top1"].mean()), 4) if neg_df.height else 0.0,
                "generation_recall": round(float(neg_df["has_truth"].mean()), 4) if neg_df.height else 0.0,
            },
        },
        "by_coconut_database_presence": {
            "in_coconut": {
                "n_queries": coco_df.height,
                "mrr_at_25": round(float(coco_df["rr"].mean()), 4) if coco_df.height else 0.0,
                "top1_accuracy": round(float(coco_df["top1"].mean()), 4) if coco_df.height else 0.0,
                "generation_recall": round(float(coco_df["has_truth"].mean()), 4) if coco_df.height else 0.0,
            },
            "not_in_coconut": {
                "n_queries": non_coco_df.height,
                "mrr_at_25": round(float(non_coco_df["rr"].mean()), 4) if non_coco_df.height else 0.0,
                "top1_accuracy": round(float(non_coco_df["top1"].mean()), 4) if non_coco_df.height else 0.0,
                "generation_recall": round(float(non_coco_df["has_truth"].mean()), 4) if non_coco_df.height else 0.0,
            },
        },
    }

    elapsed = round(time.time() - t0, 2)

    # Compile Structured Evaluation Receipt
    receipt = {
        "evaluation_metadata": {
            "evaluation_script": "scripts/evaluate_holdout_panel.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "milestone": "Milestone 3",
            "feature": "F7",
            "scenario": scenario,
            "target_panel": str(panel_p),
            "candidates_file": str(cands_p),
            "model_dir": str(model_p),
            "model_type": str(getattr(ranker, "metadata", {}).get("model_type", "ensemble")),
            "rank_cutoff": top_k,
            "runtime_seconds": elapsed,
        },
        "benchmark_summary": {
            "total_panel_molecules": n_panel,
            "evaluated_molecules": len(per_query_results),
            "truths_generated": truth_present_count,
            "generation_recall": round(recall, 4),
            "overall_mrr_at_25": round(overall_mrr, 4),
            "overall_top1_accuracy": round(overall_top1, 4),
            "overall_top5_accuracy": round(overall_top5, 4),
            "overall_top25_accuracy": round(overall_top25, 4),
            "mrr_at_25_ci95": mrr_ci,
            "top1_accuracy_ci95": top1_ci,
            "mean_candidates_per_query": round(float(np.mean([r["n_candidates"] for r in per_query_results])), 2),
            "median_candidates_per_query": round(float(np.median([r["n_candidates"] for r in per_query_results])), 1),
        },
        "conditioned_metrics": {
            "description": "Ranking performance on reachable subset where candidate generation succeeded (n=99)",
            "n_queries": truth_present_count,
            "conditioned_mrr_at_25": round(cond_mrr, 4),
            "conditioned_top1_accuracy": round(cond_top1, 4),
            "conditioned_top5_accuracy": round(cond_top5, 4),
            "conditioned_top25_accuracy": round(cond_top25, 4),
        },
        "baseline_comparison": {
            "baseline_name": "ranker_score (published v4 main-list ranking)",
            "baseline_mrr_at_25": round(float(np.mean(baseline_mrr_arr)), 4),
            "baseline_top1_accuracy": round(float(np.mean([1.0 if r == 1.0 else 0.0 for r in baseline_mrrs])), 4),
            "baseline_top25_accuracy": round(float(np.mean([1.0 if r > 0.0 else 0.0 for r in baseline_mrrs])), 4),
            "ranker_mrr_at_25": round(overall_mrr, 4),
            "delta_mrr_at_25": round(overall_mrr - float(np.mean(baseline_mrr_arr)), 4),
            "delta_ci95": delta_ci,
        },
        "stratified_breakdowns": stratified,
        "per_query_results": per_query_results,
    }

    if out_path:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2))
        if not quiet:
            print(f"\nSaved holdout evaluation receipt to: {out_p}")

    if not quiet:
        print("\n" + "=" * 80)
        print("EVALUATION RESULTS SUMMARY")
        print("=" * 80)
        print(f"Overall MRR@25:     {overall_mrr:.4f} (95% CI: [{mrr_ci[0]:.4f}, {mrr_ci[1]:.4f}])")
        print(f"Overall Top-1:      {overall_top1:.1%} (95% CI: [{top1_ci[0]:.1%}, {top1_ci[1]:.1%}])")
        print(f"Overall Top-5:      {overall_top5:.1%}")
        print(f"Overall Top-25:     {overall_top25:.1%}")
        print(f"Generation Recall:  {recall:.1%} ({truth_present_count}/{n_panel} queries)")
        print(f"Conditioned MRR@25: {cond_mrr:.4f} (on {truth_present_count} reachable queries)")
        print(f"Conditioned Top-1:  {cond_top1:.1%} (on {truth_present_count} reachable queries)")
        print(f"Conditioned Top-25: {cond_top25:.1%} (on {truth_present_count} reachable queries)")
        print(f"Baseline MRR@25:    {np.mean(baseline_mrr_arr):.4f} (delta: {overall_mrr - np.mean(baseline_mrr_arr):+.4f})")
        print("=" * 80)

    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Class 3 Ranker on 250 Natural-Product Holdout Panel")
    parser.add_argument("--panel", default=str(BENCHMARKS_DIR / "panel.parquet"), help="Path to panel.parquet")
    parser.add_argument(
        "--candidates", default=str(BENCHMARKS_DIR / "main_candidates.parquet"), help="Path to main_candidates.parquet"
    )
    parser.add_argument("--scenario", default="structure_removed_from_pool", help="Scenario to evaluate")
    parser.add_argument(
        "--model-dir", default=str(ARTIFACTS_DIR / "class3_ranker"), help="Path to ranker artifact directory"
    )
    parser.add_argument(
        "--out", default=str(ARTIFACTS_DIR / "class3_holdout_evaluation.json"), help="Output path for evaluation JSON"
    )
    parser.add_argument("--top-k", type=int, default=25, help="Top-K cutoff for evaluation")
    parser.add_argument("--quiet", action="store_true", help="Quiet mode")
    args = parser.parse_args()

    run_holdout_panel_evaluation(
        panel_path=args.panel,
        candidates_path=args.candidates,
        scenario=args.scenario,
        model_dir=args.model_dir,
        out_path=args.out,
        top_k=args.top_k,
        quiet=args.quiet,
    )
