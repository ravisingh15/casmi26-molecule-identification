"""Comprehensive Candidate Lifecycle and Headroom Audit.

Measures for every held-out query whether the ground-truth structure:
1. Is present in the PubChem candidate universe (precursor mass window)
2. Is retained in the candidate pool from the engine
3. Survives shortlisting to top-60
4. Reaches the final Top-25
5. Reaches Rank 1

Identifies the exact failure mode for every lost query, with specific
breakdowns of intra-formula isomer confusion vs candidate absence.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')

ROOT = Path(__file__).resolve().parents[2]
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
    print("[+] Loading benchmark data...")
    main_cands = pd.read_parquet(DATA_DIR / "main_candidates.parquet")
    pc_cands = pd.read_parquet(DATA_DIR / "pubchem_candidates.parquet")
    panel = pd.read_parquet(DATA_DIR / "panel.parquet")
    structs = pd.read_parquet(DATA_DIR / "structures.parquet")
    
    # Map truth molecule to canonical ik14 and formula
    truth_info = {}
    for r in structs.itertuples():
        truth_info[str(r.scorer_key)] = {
            "ik14": str(r.inchikey14)[:14],
            "formula": str(r.formula),
            "mono_mass": float(r.mono_mass),
            "smiles": str(r.smiles)
        }
    for r in panel.itertuples():
        mol = str(r.molecule)
        if mol not in truth_info:
            truth_info[mol] = {
                "ik14": mol[:14],
                "formula": "",
                "mono_mass": float(r.true_mass),
                "smiles": ""
            }

    scenarios = main_cands['scenario'].unique()
    print(f"[+] Auditing across {len(scenarios)} scenarios on {len(panel)} queries each...")

    results = {}
    all_query_records = []

    for sc in scenarios:
        sc_mc = main_cands[main_cands['scenario'] == sc]
        mc_by_mol = {str(k): g for k, g in sc_mc.groupby('molecule')}
        pc_by_mol = {str(k): g for k, g in pc_cands.groupby('molecule')}

        sc_stats = {
            "total_queries": len(panel),
            "in_pubchem_universe": 0,
            "in_main_candidate_pool": 0,
            "in_top60_shortlist": 0,
            "in_top25_final": 0,
            "at_rank1": 0,
            "failure_modes": {
                "absent_from_universe": 0,
                "lost_in_pool_generation": 0,
                "lost_in_top60_shortlist": 0,
                "lost_in_top25": 0,
                "rank_confusion_2_to_25": 0,
            },
            "rank1_error_causes": {
                "intra_formula_isomer": 0,
                "different_formula": 0,
                "target_absent_from_top25": 0,
            }
        }

        for p_row in panel.itertuples():
            mid = str(p_row.molecule)
            t_meta = truth_info.get(mid, {"ik14": mid[:14], "formula": ""})
            target_ik14 = t_meta["ik14"]
            target_form = t_meta["formula"]

            # 1. Universe presence (PubChem)
            pc_group = pc_by_mol.get(mid)
            in_universe = False
            if pc_group is not None and len(pc_group):
                in_universe = (pc_group['connectivity'] == target_ik14).any() or (pc_group['is_truth']).any()
            if in_universe:
                sc_stats["in_pubchem_universe"] += 1

            # 2. Main candidates pool
            mc_group = mc_by_mol.get(mid)
            in_pool = False
            in_top60 = False
            in_top25 = False
            rank1_correct = False
            r1_formula = ""
            rank1_ik14 = ""

            if mc_group is not None and len(mc_group):
                sorted_cands = mc_group.sort_values("rank").copy()
                pool_keys = sorted_cands['candidate_key'].astype(str).tolist()
                
                # Check truth presence
                in_pool = bool((sorted_cands['candidate_key'] == target_ik14).any() or (sorted_cands['is_truth']).any())
                if in_pool:
                    sc_stats["in_main_candidate_pool"] += 1

                top60 = sorted_cands.head(60)
                in_top60 = bool((top60['candidate_key'] == target_ik14).any() or (top60['is_truth']).any())
                if in_top60:
                    sc_stats["in_top60_shortlist"] += 1

                top25 = sorted_cands.head(25)
                in_top25 = bool((top25['candidate_key'] == target_ik14).any() or (top25['is_truth']).any())
                if in_top25:
                    sc_stats["in_top25_final"] += 1

                top1_row = sorted_cands.iloc[0]
                rank1_correct = bool(top1_row['candidate_key'] == target_ik14 or top1_row['is_truth'])
                r1_formula = str(top1_row.get('formula', ''))
                rank1_ik14 = str(top1_row['candidate_key'])
                if rank1_correct:
                    sc_stats["at_rank1"] += 1

            # Failure attribution
            if not in_universe:
                sc_stats["failure_modes"]["absent_from_universe"] += 1
            elif not in_pool:
                sc_stats["failure_modes"]["lost_in_pool_generation"] += 1
            elif not in_top60:
                sc_stats["failure_modes"]["lost_in_top60_shortlist"] += 1
            elif not in_top25:
                sc_stats["failure_modes"]["lost_in_top25"] += 1
            elif not rank1_correct:
                sc_stats["failure_modes"]["rank_confusion_2_to_25"] += 1

            if not rank1_correct:
                if not in_top25:
                    sc_stats["rank1_error_causes"]["target_absent_from_top25"] += 1
                elif r1_formula and target_form and r1_formula == target_form:
                    sc_stats["rank1_error_causes"]["intra_formula_isomer"] += 1
                else:
                    sc_stats["rank1_error_causes"]["different_formula"] += 1

            all_query_records.append({
                "scenario": sc,
                "molecule": mid,
                "target_ik14": target_ik14,
                "target_formula": target_form,
                "in_universe": in_universe,
                "in_pool": in_pool,
                "in_top60": in_top60,
                "in_top25": in_top25,
                "rank1_correct": rank1_correct,
                "rank1_ik14": rank1_ik14,
                "rank1_formula": r1_formula,
            })

        results[sc] = sc_stats

    out_file = Path("clean_experiments/exp4_coverage/lifecycle_audit_summary.json")
    out_file.write_text(json.dumps(results, indent=2))
    print(f"\n[+] Candidate Lifecycle Audit Complete. Saved to {out_file}:")
    print(json.dumps(results, indent=2))

    df_records = pd.DataFrame(all_query_records)
    df_records.to_csv("clean_experiments/exp4_coverage/query_level_lifecycle.csv", index=False)
    print(f"[+] Saved query-level records to clean_experiments/exp4_coverage/query_level_lifecycle.csv")

if __name__ == '__main__':
    main()
