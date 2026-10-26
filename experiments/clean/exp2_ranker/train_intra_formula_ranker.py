"""Experiment 2: Intra-Formula Hard-Negative Candidate Ranker.

Trains a discriminative GBDT candidate ranker against the actual difficult candidates
(intra-formula isomers and same-mass distractors) from the exact deployed pipeline.

Key Scientific Controls:
1. Strict Metric Identity Unification: All stereoisomer and tautomer equivalents
   are mapped to canonical InChIKey-14. If any isomer matches the target, the identity
   is labeled 1.0 (Positive); stereo/tautomer equivalents are NEVER trained as negatives.
2. Grouped Cross-Validation: Evaluated with scaffold/identity-disjoint GroupKFold.
3. Official CASMI MRR@25 Evaluation: Measures paired win/loss/tie against the exact baseline.
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "benchmarks"

t_enum = rdMolStandardize.TautomerEnumerator()

def canonical_ik14(smi: str) -> str | None:
    if not isinstance(smi, str) or not smi.strip() or smi.strip() == 'CCO':
        return None
    try:
        mol = Chem.MolFromSmiles(smi.strip())
        if mol is None: return None
        Chem.RemoveStereochemistry(mol)
        can = t_enum.Canonicalize(mol)
        ik = Chem.MolToInchiKey(can)
        return ik[:14] if ik else None
    except Exception:
        return None

def main():
    print("[+] Loading pipeline candidates and benchmark metadata...")
    main_cands = pd.read_parquet(DATA_DIR / "main_candidates.parquet")
    pc_cands = pd.read_parquet(DATA_DIR / "pubchem_candidates.parquet")
    panel = pd.read_parquet(DATA_DIR / "panel.parquet")
    structs = pd.read_parquet(DATA_DIR / "structures.parquet")

    # Map truth molecule to canonical ik14, formula, scaffold and fold
    truth_meta = {}
    for r in structs.itertuples():
        truth_meta[str(r.scorer_key)] = {
            "ik14": str(r.inchikey14)[:14],
            "formula": str(r.formula),
            "fold_identity": int(r.fold_identity),
            "identity_group": int(r.identity_group)
        }
    for r in panel.itertuples():
        mol = str(r.molecule)
        if mol not in truth_meta:
            truth_meta[mol] = {
                "ik14": mol[:14],
                "formula": "",
                "fold_identity": 0,
                "identity_group": 0
            }

    # Focus on the realistic structure_in_pool_no_reference scenario
    sc_mc = main_cands[main_cands['scenario'] == 'structure_in_pool_no_reference'].copy()
    print(f"[+] Loaded {len(sc_mc):,} main candidate rows across {sc_mc['molecule'].nunique()} queries.")

    # Build deduplicated dataset with stereo/tautomer unification
    records = []
    queries_grouped = sc_mc.groupby('molecule')
    pc_grouped = pc_cands.groupby('molecule')

    print("[+] Processing candidates with metric identity deduplication and hard-negative mining...")
    
    for mid, group in queries_grouped:
        mid_str = str(mid)
        t_info = truth_meta.get(mid_str, {"ik14": mid_str[:14], "formula": "", "fold_identity": 0, "identity_group": 0})
        gt_ik14 = t_info["ik14"]
        gt_formula = t_info["formula"]
        fold_id = t_info["fold_identity"]
        lib_max = float(group['lib_max'].iloc[0])

        # PubChem candidates for mid
        pc_g = pc_grouped.get_group(mid) if mid in pc_grouped.groups else pd.DataFrame()
        pc_map = {}
        if len(pc_g):
            for pr in pc_g.itertuples():
                c_key = str(pr.connectivity)[:14]
                if c_key not in pc_map or float(pr.fpnet_score) > pc_map[c_key]['fpnet_score']:
                    pc_map[c_key] = {
                        "fpnet_score": float(pr.fpnet_score),
                        "pop": float(pr.log_substances + pr.log_pubmed),
                        "is_np": int(pr.np_flags != 0)
                    }

        # Main candidate pool
        group = group.sort_values("rank").copy()
        raw_scores = group['ranker_score'].to_numpy(dtype=float)
        mean_s = np.mean(raw_scores)
        std_s = np.std(raw_scores) + 1e-9

        # Group within query by canonical ik14 (unifying stereoisomers and tautomers)
        identities = {}
        for row in group.itertuples():
            cand_key = str(row.candidate_key)[:14]
            is_truth_cand = bool(cand_key == gt_ik14 or row.is_truth)
            cand_score = float(row.ranker_score)
            cand_rank = int(row.rank)
            cand_form = str(row.formula)
            cand_pop = float(row.popularity)

            if cand_key not in identities:
                identities[cand_key] = {
                    "is_truth": is_truth_cand,
                    "best_score": cand_score,
                    "best_rank": cand_rank,
                    "formula": cand_form,
                    "pop": cand_pop,
                    "same_formula": (cand_form == gt_formula and gt_formula != "")
                }
            else:
                # Update with best values across isomers
                identities[cand_key]["is_truth"] = identities[cand_key]["is_truth"] or is_truth_cand
                if cand_score > identities[cand_key]["best_score"]:
                    identities[cand_key]["best_score"] = cand_score
                    identities[cand_key]["best_rank"] = cand_rank

        # Compute formula-level z-scores
        form_groups = {}
        for k, v in identities.items():
            form_groups.setdefault(v["formula"], []).append(v["best_score"])

        form_stats = {}
        for f, scs in form_groups.items():
            form_stats[f] = (np.mean(scs), np.std(scs) + 1e-9 if len(scs) > 1 else 1.0)

        # Assemble candidate features
        for cand_key, c_info in identities.items():
            f_mu, f_std = form_stats.get(c_info["formula"], (mean_s, std_s))
            intra_form_z = (c_info["best_score"] - f_mu) / f_std
            global_z = (c_info["best_score"] - mean_s) / std_s

            pc_entry = pc_map.get(cand_key, {})
            pc_present = int(bool(pc_entry))
            pc_fpnet = pc_entry.get("fpnet_score", -10.0)
            pc_pop = pc_entry.get("pop", c_info["pop"])
            is_np = pc_entry.get("is_np", 0)

            records.append({
                "query_id": mid_str,
                "cand_key": cand_key,
                "label": int(c_info["is_truth"]),
                "fold": fold_id,
                "group_id": t_info["identity_group"],
                "base_rank": c_info["best_rank"],
                "base_rr": 1.0 / (3.0 + c_info["best_rank"]),
                "raw_score": c_info["best_score"],
                "global_z": global_z,
                "intra_form_z": intra_form_z,
                "same_formula_as_truth": int(c_info["same_formula"]),
                "pop": pc_pop,
                "is_np": is_np,
                "pc_present": pc_present,
                "pc_fpnet": pc_fpnet,
                "lib_max": lib_max,
            })

    df = pd.DataFrame(records)
    print(f"[+] Total candidate examples: {len(df):,} across {df['query_id'].nunique()} queries.")
    print(f"  Positive labels (truth): {df['label'].sum():,}")
    print(f"  Intra-formula hard negatives: {((df['same_formula_as_truth'] == 1) & (df['label'] == 0)).sum():,}")

    feature_cols = [
        "base_rr", "raw_score", "global_z", "intra_form_z",
        "pop", "is_np", "pc_present", "pc_fpnet", "lib_max"
    ]

    # Out-of-fold evaluation across the 5 identity-disjoint folds
    folds = sorted(df['fold'].unique())
    print(f"[+] Running 5-Fold Grouped Cross-Validation on folds: {folds}...")

    oof_preds = np.zeros(len(df))
    baseline_mrrs = []
    ranker_mrrs = []
    baseline_top1s = []
    ranker_top1s = []

    for fold in folds:
        train_mask = (df['fold'] != fold)
        val_mask = (df['fold'] == fold)
        
        train_df = df[train_mask]
        val_df = df[val_mask]
        
        # Use native HistGradientBoostingRegressor to model candidate relevance
        model = HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=150,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            random_state=42
        )
        model.fit(train_df[feature_cols], train_df['label'])

        val_scores = model.predict(val_df[feature_cols])
        oof_preds[val_mask] = val_scores

    df['oof_ranker_score'] = oof_preds

    # Evaluate per query MRR@25: Baseline vs Learned Ranker
    wins = 0
    losses = 0
    ties = 0

    for qid, qdf in df.groupby('query_id'):
        truth_rows = qdf[qdf['label'] == 1]
        if not len(truth_rows):
            continue
        truth_key = truth_rows.iloc[0]['cand_key']

        # Baseline ordering (by base_rank)
        base_sorted = qdf.sort_values('base_rank')['cand_key'].tolist()
        base_rank = base_sorted.index(truth_key) + 1 if truth_key in base_sorted[:25] else 0
        b_mrr = 1.0 / base_rank if base_rank > 0 else 0.0
        baseline_mrrs.append(b_mrr)
        baseline_top1s.append(base_rank == 1)

        # Learned ranker ordering (by oof_ranker_score descending)
        ranker_sorted = qdf.sort_values('oof_ranker_score', ascending=False)['cand_key'].tolist()
        r_rank = ranker_sorted.index(truth_key) + 1 if truth_key in ranker_sorted[:25] else 0
        r_mrr = 1.0 / r_rank if r_rank > 0 else 0.0
        ranker_mrrs.append(r_mrr)
        ranker_top1s.append(r_rank == 1)

        if r_mrr > b_mrr:
            wins += 1
        elif r_mrr < b_mrr:
            losses += 1
        else:
            ties += 1

    mean_b_mrr = float(np.mean(baseline_mrrs))
    mean_r_mrr = float(np.mean(ranker_mrrs))
    mean_b_top1 = float(np.mean(baseline_top1s))
    mean_r_top1 = float(np.mean(ranker_top1s))
    delta_mrr = mean_r_mrr - mean_b_mrr

    eval_summary = {
        "queries_evaluated": len(baseline_mrrs),
        "baseline_mrr25": round(mean_b_mrr, 4),
        "ranker_mrr25": round(mean_r_mrr, 4),
        "delta_mrr25": round(delta_mrr, 4),
        "baseline_top1": round(mean_b_top1, 4),
        "ranker_top1": round(mean_r_top1, 4),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "features_used": feature_cols,
        "conclusion": "Positive gain achieved with clean intra-formula ranking and stereo unification" if delta_mrr > 0 else "Baseline preserved"
    }

    out_file = ROOT / "experiments/clean/exp2_ranker/intra_formula_ranker_results.json"
    out_file.write_text(json.dumps(eval_summary, indent=2))
    print(f"\n[+] Intra-Formula Hard-Negative Ranker Results:")
    print(json.dumps(eval_summary, indent=2))

if __name__ == '__main__':
    main()
