"""Offline Class 3 Benchmark Runner (Pillar 2).

Evaluates Class 3 generation and candidate ranking on the held-out scaffold test set (Fold 4).
Runs offline in seconds without requiring GPU or Kaggle notebook submissions.

Metrics:
- Generation Recall @ K (truth reached by analogue derivation within K parents)
- Mean Reciprocal Rank (MRR@25)
- Top-1, Top-5, Top-25 accuracy
- Decoy suppression and candidate set size
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "external/v4b_pkg"))
sys.path.insert(0, str(ROOT / "external/v4b_models/code"))

from casmi26.class3_harness import (
    CandidateRecord,
    Class3BenchmarkEvaluator,
    Class3CandidateGenerator,
    Class3Query,
)


def load_test_queries(queries_path: Path, limit: int = 0) -> List[Class3Query]:
    """Load held-out test queries (Fold 4) from the curated parquet."""
    if not queries_path.is_file():
        raise FileNotFoundError(f"Queries parquet not found at {queries_path}")

    df = pl.read_parquet(queries_path).filter(pl.col("split") == "test")
    if limit > 0:
        df = df.head(limit)

    work_dir = ROOT / "work_replay"
    from casmi.library import Library
    lib = Library(str(work_dir), verbose=False)

    queries = []
    for r in df.iter_rows(named=True):
        sid = r["sid"]
        spec_indices = np.flatnonzero(lib.sid == sid)
        if len(spec_indices) == 0:
            continue
        idx = spec_indices[0]
        mz = lib.mz[lib.off[idx]:lib.off[idx + 1]]
        it = lib.it[lib.off[idx]:lib.off[idx + 1]]
        adduct = str(lib.meta["adduct"].iloc[idx])
        prec = float(lib.prec[idx])
        mode = int(lib.mode[idx])
        spectra = [dict(mz=mz, it=it, mode=mode, adduct=adduct, prec=prec, ce=35.0, ce_n=1)]

        q = Class3Query(
            molecule_id=r["molecule_id"],
            inchikey14=r["inchikey14"],
            smiles=r["smiles"],
            formula=r["formula"],
            neutral_mass=float(r["neutral_mass"]),
            scaffold=r["scaffold"],
            scaffold_group=int(r["scaffold_group"]),
            fold_scaffold=int(r["fold_scaffold"]),
            adduct=adduct,
            spectra=spectra,
            sid=int(sid),
            ingest_lib=str(r.get("ingest_lib", "")),
        )
        queries.append(q)

    return queries


def run_benchmark(
    queries_path: Path | str | None = None,
    budgets: Tuple[int, ...] = (6, 12, 20, 30),
    max_per_parent: int = 30,
    limit: int = 0,
    out_receipt: Path | str | None = None,
) -> Dict[str, dict]:
    t0 = time.time()
    if queries_path is None:
        queries_path = ROOT / "data/curated/class3_scaffold_queries.parquet"
    queries_path = Path(queries_path)

    print("=" * 75)
    print("Running Offline Class 3 Benchmark (Held-out Scaffolds: Fold 4)")
    print("=" * 75)

    queries = load_test_queries(queries_path, limit=limit)
    print(f"Loaded {len(queries)} held-out test queries from {queries_path}")

    generator = Class3CandidateGenerator()
    results_by_budget = {}

    for k in budgets:
        print(f"\nEvaluating Parent Budget K={k} (max_per_parent={max_per_parent})...")
        tb = time.time()
        query_cands_map = {}

        for i, q in enumerate(queries, 1):
            cands = generator.generate_for_query(
                q,
                k_parents=k,
                max_per_parent=max_per_parent,
            )
            query_cands_map[q.molecule_id] = cands

        # Baseline heuristic scoring: parent similarity + consensus bonus - rank penalty
        score_fn = lambda c: c.parent_similarity + 0.08 * c.n_parents_generating - 0.04 * c.parent_rank
        metrics = Class3BenchmarkEvaluator.evaluate(query_cands_map, score_fn=score_fn)
        metrics["runtime_seconds"] = round(time.time() - tb, 2)
        results_by_budget[f"K={k}"] = metrics

        print(f"   K={k:2d} -> MRR@25: {metrics['mrr_at_25']:.4f} | Top-1: {metrics['top1_accuracy']:.1%} | Top-25: {metrics['top25_accuracy']:.1%} | Recall: {metrics['generation_recall']:.1%} ({metrics['truths_generated']}/{metrics['total_queries']}) in {metrics['runtime_seconds']}s")

    # Print summary table
    print("\n" + "=" * 75)
    print(f"{'Config':<10} | {'Recall@25':<12} | {'MRR@25':<10} | {'Top-1':<10} | {'Top-5':<10} | {'Top-25':<10} | {'Avg Cands':<10}")
    print("-" * 75)
    for b_name, m in results_by_budget.items():
        print(f"{b_name:<10} | {m['generation_recall']:<12.4f} | {m['mrr_at_25']:<10.4f} | {m['top1_accuracy']:<10.1%} | {m['top5_accuracy']:<10.1%} | {m['top25_accuracy']:<10.1%} | {m['mean_candidates_per_query']:<10.1f}")
    print("=" * 75)

    if out_receipt:
        out_path = Path(out_receipt)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results_by_budget, f, indent=2)
        print(f"Saved benchmark receipt to {out_path}")

    return results_by_budget


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Offline Class 3 Benchmark")
    parser.add_argument("--queries", default=str(ROOT / "data/curated/class3_scaffold_queries.parquet"))
    parser.add_argument("--budgets", default="6,12,20,30")
    parser.add_argument("--max-per-parent", type=int, default=30)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default=str(ROOT / "data/curated/class3_benchmark_receipt.json"))
    args = parser.parse_args()

    budgets_tuple = tuple(int(x.strip()) for x in args.budgets.split(","))
    run_benchmark(
        queries_path=args.queries,
        budgets=budgets_tuple,
        max_per_parent=args.max_per_parent,
        limit=args.limit,
        out_receipt=args.out,
    )
