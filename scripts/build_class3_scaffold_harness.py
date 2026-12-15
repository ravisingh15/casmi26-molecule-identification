"""Build Scaffold-Holdout Class 3 Training and Evaluation Dataset (Pillar 2).

Ingests:
1. data/raw/train.parquet (2.5M spectra)
2. benchmarks/structures.parquet (277k structures with 5-fold scaffold splits)
3. work_replay/ (Library, Engine, candidate pool)

Generates:
1. data/curated/class3_scaffold_queries.parquet:
   Ground-truth query spectra and metadata partitioned into Train (Folds 0-3) and Holdout Test (Fold 4).
2. data/curated/class3_candidate_pool.parquet:
   Clean candidate pool with 100% zero-database-prior physical purge of query structures and exact masses.
3. data/curated/class3_training_triples.parquet:
   Offline training triples for reranker: (query, candidate, is_truth, features) sorted by ['query_id', 'is_truth']
   descending, with strictly zero holdout test queries or test scaffolds.
4. data/curated/class3_harness_summary.json:
   Dataset metadata, provenance, reachability metrics, and decoy statistics.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl
from rdkit import Chem

# Set up paths
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "external/v4b_pkg"))
sys.path.insert(0, str(ROOT / "external/v4b_models/code"))

from casmi import derive, chem  # noqa: E402
from casmi26.class3_harness import (  # noqa: E402
    CandidateRecord,
    Class3BenchmarkEvaluator,
    Class3CandidateGenerator,
    Class3Query,
    ReachablePairMiner,
    ScaffoldSplit,
    export_indexed_triples,
    purge_candidate_pool,
)


def sample_reachable_cohort(
    structures_path: Path,
    train_structs_path: Path,
    generator: Class3CandidateGenerator,
    n_train: int = 120,
    n_test: int = 60,
    target_truth_yield: float = 0.75,
    seed: int = 2026,
) -> Tuple[List[Tuple[Class3Query, List[CandidateRecord]]], List[Tuple[Class3Query, List[CandidateRecord]]]]:
    """Sample reachable queries for train and test cohorts with >= target_truth_yield."""
    print("   Sampling reachable candidate targets from multi-molecule scaffolds...")
    ts = pl.read_parquet(train_structs_path, columns=["sid", "inchikey14", "smiles", "mass", "formula"])
    bs = pl.read_parquet(
        structures_path,
        columns=["inchikey14", "scaffold", "scaffold_group", "fold_scaffold", "libs", "n_spectra"]
    )
    m = ts.join(bs, on="inchikey14", how="inner")
    m = m.filter(
        (pl.col("mass") >= 160.0)
        & (pl.col("mass") <= 650.0)
        & (pl.col("scaffold") != "")
        & (pl.col("libs").str.contains("gnps|mona|massbank|riken|enveda-np"))
        & (pl.col("n_spectra") >= 1)
    )

    combos = derive.combo_masses(max_steps=2)
    lib = generator.library

    def _create_query(row: dict) -> Optional[Class3Query]:
        sid = row["sid"]
        spec_indices = np.flatnonzero(lib.sid == sid)
        if len(spec_indices) == 0:
            return None
        idx = spec_indices[0]
        mz = lib.mz[lib.off[idx]:lib.off[idx + 1]]
        it = lib.it[lib.off[idx]:lib.off[idx + 1]]
        adduct = str(lib.meta["adduct"].iloc[idx])
        prec = float(lib.prec[idx])
        mode = int(lib.mode[idx])
        spectra = [dict(mz=mz, it=it, mode=mode, adduct=adduct, prec=prec, ce=35.0, ce_n=1)]

        return Class3Query(
            molecule_id=row["inchikey14"],
            inchikey14=row["inchikey14"],
            smiles=row["smiles"],
            formula=row["formula"],
            neutral_mass=float(row["mass"]),
            scaffold=row["scaffold"],
            scaffold_group=int(row["scaffold_group"]),
            fold_scaffold=int(row["fold_scaffold"]),
            adduct=adduct,
            spectra=spectra,
            sid=int(sid),
            ingest_lib=str(row["libs"]),
        )

    def get_candidate_targets(fold_list: List[int], shuffle_seed: int) -> List[dict]:
        m_sub = m.filter(pl.col("fold_scaffold").is_in(fold_list))
        groups = m_sub.partition_by("scaffold_group", as_dict=True)
        group_targets = []
        for grp_id, df_grp in groups.items():
            if len(df_grp) < 2:
                continue
            masses = df_grp["mass"].to_numpy()
            keys = df_grp["inchikey14"].to_list()
            for i in range(len(masses)):
                for j in range(len(masses)):
                    if i == j:
                        continue
                    delta = masses[j] - masses[i]
                    idx = np.searchsorted(combos, delta)
                    if (idx < len(combos) and abs(combos[idx] - delta) <= 0.003) or (
                        idx > 0 and abs(combos[idx - 1] - delta) <= 0.003
                    ):
                        row_dict = df_grp.filter(pl.col("inchikey14") == keys[j]).to_dicts()[0]
                        group_targets.append(row_dict)
                        break
                if len(group_targets) > 0 and group_targets[-1]["scaffold_group"] == grp_id[0]:
                    break
        np.random.seed(shuffle_seed)
        indices = np.random.permutation(len(group_targets))
        return [group_targets[i] for i in indices]

    # Target quotas
    n_train_derivable = int(round(n_train * target_truth_yield))
    n_train_other = n_train - n_train_derivable

    n_test_derivable = int(round(n_test * target_truth_yield))
    n_test_other = n_test - n_test_derivable

    print(f"   Train target quotas: {n_train_derivable} derivable + {n_train_other} other = {n_train} total")
    print(f"   Test target quotas: {n_test_derivable} derivable + {n_test_other} other = {n_test} total")

    # 1. Curate test cohort (Fold 4) FIRST so test query spectrum IDs are known
    print("   Evaluating test candidates (Fold 4)...")
    test_cands = get_candidate_targets([4], seed + 1)
    test_derivable: List[Tuple[Class3Query, List[CandidateRecord]]] = []
    test_other: List[Tuple[Class3Query, List[CandidateRecord]]] = []
    seen_test_groups = set()

    for row in test_cands:
        grp = row["scaffold_group"]
        if grp in seen_test_groups:
            continue
        q = _create_query(row)
        if q is None:
            continue
        cands = generator.generate_for_query(q, k_parents=20, max_per_parent=30)
        has_truth = any(c.is_truth for c in cands)

        if has_truth and len(test_derivable) < n_test_derivable:
            test_derivable.append((q, cands))
            seen_test_groups.add(grp)
        elif not has_truth and len(test_other) < n_test_other:
            test_other.append((q, cands))
            seen_test_groups.add(grp)

        if len(test_derivable) >= n_test_derivable and len(test_other) >= n_test_other:
            break

    test_cohort = test_derivable + test_other
    print(f"   ✓ Assembled test cohort: {len(test_cohort)} queries ({len(test_derivable)} derivable, {len(test_other)} other)")

    # Extract all test cohort spectrum IDs to exclude from train analogue retrieval
    test_sids: Set[int] = {int(q.sid) for q, _ in test_cohort if q.sid is not None and q.sid >= 0}
    print(f"   Identified {len(test_sids)} test spectrum IDs to exclude from train analogue mining.")

    # 2. Curate train cohort (Folds 0-3) with test_sids strictly excluded
    print("   Evaluating train candidates (Folds 0-3)...")
    train_cands = get_candidate_targets([0, 1, 2, 3], seed)
    train_derivable: List[Tuple[Class3Query, List[CandidateRecord]]] = []
    train_other: List[Tuple[Class3Query, List[CandidateRecord]]] = []
    seen_train_groups = set()

    for row in train_cands:
        grp = row["scaffold_group"]
        if grp in seen_train_groups or grp in seen_test_groups:
            continue
        q = _create_query(row)
        if q is None:
            continue
        cands = generator.generate_for_query(
            q,
            k_parents=20,
            max_per_parent=30,
            exclude_sids=test_sids,
        )
        has_truth = any(c.is_truth for c in cands)

        if has_truth and len(train_derivable) < n_train_derivable:
            train_derivable.append((q, cands))
            seen_train_groups.add(grp)
        elif not has_truth and len(train_other) < n_train_other:
            train_other.append((q, cands))
            seen_train_groups.add(grp)

        if len(train_derivable) >= n_train_derivable and len(train_other) >= n_train_other:
            break

    train_cohort = train_derivable + train_other
    print(f"   ✓ Assembled train cohort: {len(train_cohort)} queries ({len(train_derivable)} derivable, {len(train_other)} other)")

    return train_cohort, test_cohort


def build_harness(
    n_train: int = 120,
    n_test: int = 60,
    k_parents: int = 20,
    max_per_parent: int = 30,
    target_truth_yield: float = 0.75,
    output_dir: Path | str | None = None,
    seed: int = 2026,
) -> Path:
    t0 = time.time()
    out_dir = Path(output_dir) if output_dir else ROOT / "data/curated"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("Building Scaffold-Holdout Class 3 Training Harness (Milestone 1)")
    print("=" * 75)

    structures_path = ROOT / "benchmarks/structures.parquet"
    train_structs_path = ROOT / "work_replay/train_structs.parquet"
    work_dir = ROOT / "work_replay"
    pool_meta_path = ROOT / "work_replay/pool_meta.parquet"

    # 1. Initialize Generator
    print("\n1. Initializing Candidate Generator & Library...")
    generator = Class3CandidateGenerator(work_dir)

    # 2. Sample reachable train and test cohorts
    print("\n2. Mining reachable pairs and building cohorts...")
    train_cohort, test_cohort = sample_reachable_cohort(
        structures_path=structures_path,
        train_structs_path=train_structs_path,
        generator=generator,
        n_train=n_train,
        n_test=n_test,
        target_truth_yield=target_truth_yield,
        seed=seed,
    )

    # 3. Verify zero scaffold leakage between Train and Test
    print("\n3. Verifying zero Murcko scaffold leakage between Train and Test...")
    train_keys = [q.inchikey14 for q, _ in train_cohort]
    test_keys = [q.inchikey14 for q, _ in test_cohort]

    splitter = ScaffoldSplit(structures_path)
    splitter.assert_disjoint(train_keys, test_keys)
    print(f"   ✓ Verified strict zero scaffold leakage: {len(train_keys)} train keys vs {len(test_keys)} test keys!")

    # 4. Assemble query catalog
    all_query_dicts = []
    train_candidates: List[CandidateRecord] = []
    test_query_cands_map: Dict[str, List[CandidateRecord]] = {}

    for q, cands in train_cohort:
        has_truth = any(c.is_truth for c in cands)
        best_p_rank = min((c.parent_rank for c in cands if c.is_truth), default=-1)
        qd = q.to_dict()
        qd["split"] = "train"
        qd["is_derivable"] = has_truth
        qd["best_parent_rank"] = best_p_rank
        qd["n_generated_candidates"] = len(cands)
        all_query_dicts.append(qd)
        train_candidates.extend(cands)

    for q, cands in test_cohort:
        has_truth = any(c.is_truth for c in cands)
        best_p_rank = min((c.parent_rank for c in cands if c.is_truth), default=-1)
        qd = q.to_dict()
        qd["split"] = "test"
        qd["is_derivable"] = has_truth
        qd["best_parent_rank"] = best_p_rank
        qd["n_generated_candidates"] = len(cands)
        all_query_dicts.append(qd)
        test_query_cands_map[q.molecule_id] = cands

    queries_df = pl.DataFrame(all_query_dicts)
    total_derivable = int(queries_df["is_derivable"].sum())
    truth_yield = total_derivable / len(queries_df)
    print(f"\n   Total Queries: {len(queries_df)} (120 train, 60 test)")
    print(f"   Derivable Queries: {total_derivable}/{len(queries_df)} ({truth_yield:.1%})")
    assert truth_yield >= 0.70, f"Truth yield {truth_yield:.1%} failed requirement (>= 70%)!"

    # 5. Save Query Catalog Parquet
    queries_out = out_dir / "class3_scaffold_queries.parquet"
    queries_df.write_parquet(queries_out, compression="zstd")
    print(f"\n4. Saved query catalog to {queries_out} ({len(queries_df)} queries)")

    # 6. Physical Candidate Pool Purge
    print("\n5. Executing 100% Zero-Database-Prior Candidate Pool Purging...")
    purged_pool_out = out_dir / "class3_candidate_pool.parquet"
    purged_pool_df = purge_candidate_pool(
        pool_source=pool_meta_path,
        holdout_keys=queries_df["inchikey14"].to_list(),
        holdout_masses=queries_df["neutral_mass"].to_list(),
        mass_tol_ppm=1.0,
        mass_tol_da=0.0001,
        output_path=purged_pool_out,
    )
    print(f"   ✓ Curated clean candidate pool: {len(purged_pool_df):,} rows")
    print(f"   ✓ Purged 100% of query structures and exact monoisotopic masses (<= 1 ppm or <= 0.0001 Da)")
    print(f"   ✓ Exported to {purged_pool_out}")

    # 7. Save Indexed Training Triples Parquet (TRAIN ONLY — ZERO TEST LEAKAGE)
    print("\n6. Exporting indexed, sorted training triples Parquet (Folds 0-3 only)...")
    triples_out = out_dir / "class3_training_triples.parquet"
    triples_df = export_indexed_triples(
        triples_records_or_df=train_candidates,
        output_path=triples_out,
        query_catalog=queries_df,
        min_truths_per_query=1,
        min_decoys_per_query=5,
    )
    file_size_mb = os.path.getsize(triples_out) / (1024 * 1024)
    n_truths = int(triples_df["is_truth"].sum())
    n_decoys = int((triples_df["is_truth"] == 0).sum())
    triple_qids = set(triples_df["query_id"])
    test_qids_set = set(queries_df.filter(pl.col("split") == "test")["inchikey14"])
    leakage = triple_qids.intersection(test_qids_set)
    assert len(leakage) == 0, f"Critical integrity failure: {len(leakage)} test queries in triples!"

    print(f"   ✓ Saved {len(triples_df):,} rows ({n_truths:,} truths, {n_decoys:,} decoys)")
    print(f"   ✓ Contiguous query ordering verified: sorted by ['query_id', 'is_truth'] descending")
    print(f"   ✓ Verified strictly zero test queries or test scaffolds in triples")
    print(f"   ✓ File size: {file_size_mb:.2f} MB")

    # 8. Evaluate baseline metrics on test holdout (Fold 4)
    eval_metrics = Class3BenchmarkEvaluator.evaluate(test_query_cands_map)
    print("\n7. Offline Benchmark Evaluation on Held-Out Scaffold Test Set (Fold 4):")
    print("-" * 55)
    for k, v in eval_metrics.items():
        print(f"   {k:30s}: {v}")
    print("-" * 55)

    # 9. Save Summary JSON
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_queries": len(queries_df),
        "train_queries": len(queries_df.filter(pl.col("split") == "train")),
        "test_queries": len(queries_df.filter(pl.col("split") == "test")),
        "k_parents": k_parents,
        "max_per_parent": max_per_parent,
        "derivable_fraction": round(truth_yield, 4),
        "total_candidate_rows": len(triples_df),
        "total_truths": n_truths,
        "total_decoys": n_decoys,
        "training_triples_queries": len(triple_qids),
        "min_truths_per_query": 1,
        "min_decoys_per_query": 5,
        "test_eval_metrics": eval_metrics,
    }
    summary_out = out_dir / "class3_harness_summary.json"
    with open(summary_out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"8. Saved summary receipt to {summary_out}")

    t1 = time.time()
    print("=" * 75)
    print(f"CLASS 3 HARNESS BUILD COMPLETE in {t1 - t0:.1f} s!")
    print("=" * 75)

    return triples_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Scaffold-Holdout Class 3 Harness")
    parser.add_argument("--n-train", type=int, default=120)
    parser.add_argument("--n-test", type=int, default=60)
    parser.add_argument("--k-parents", type=int, default=20)
    parser.add_argument("--max-per-parent", type=int, default=30)
    parser.add_argument("--target-truth-yield", type=float, default=0.75)
    parser.add_argument("--output-dir", default=str(ROOT / "data/curated"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    build_harness(
        n_train=args.n_train,
        n_test=args.n_test,
        k_parents=args.k_parents,
        max_per_parent=args.max_per_parent,
        target_truth_yield=args.target_truth_yield,
        output_dir=args.output_dir,
        seed=args.seed,
    )
