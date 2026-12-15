"""Build Curated Natural Product Matched Molecular Pair (NP-MMP) Substituent Bank.

Scans 100,000+ verified natural products from the 1.125M candidate bank,
extracts high-frequency single-cut substituents, records exact masses,
and produces a compact, high-precision fragment bank for de novo Class 3 generation.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMMPA

ROOT = Path(__file__).resolve().parents[1]
BANK_PATH = ROOT / "data/curated/natural_products_candidate_bank.parquet"
OUT_PARQUET = ROOT / "data/curated/np_substituents.parquet"
OUT_JSON = ROOT / "data/curated/np_substituents.json"


def extract_substituents(
    n_sample: int = 100000,
    min_count: int = 5,
) -> pd.DataFrame:
    if not BANK_PATH.is_file():
        raise FileNotFoundError(f"Candidate bank missing: {BANK_PATH}")

    print(f"Loading candidate bank from {BANK_PATH}...", flush=True)
    df = pd.read_parquet(
        BANK_PATH,
        columns=["smiles", "in_coconut", "in_lotus", "source_count"],
    )
    # Select high-confidence natural products
    mask = df.in_coconut | df.in_lotus | (df.source_count >= 2)
    sample = df[mask].head(n_sample)
    print(f"Scanning {len(sample):,} high-confidence natural products...", flush=True)

    t0 = time.time()
    subst_counter = Counter()

    for i, smi in enumerate(sample.smiles):
        m = Chem.MolFromSmiles(smi)
        if not m:
            continue
        try:
            frags = rdMMPA.FragmentMol(m, maxCuts=1, maxCutBonds=20)
            for _, f in frags:
                parts = Chem.MolToSmiles(f).split(".")
                if len(parts) == 2:
                    s1, s2 = parts
                    # The smaller component is typically the sidechain/substituent
                    side = s1 if len(s1) < len(s2) else s2
                    subst_counter[side] += 1
        except Exception:
            continue

    dt = time.time() - t0
    print(f"Extraction done in {dt:.1f}s. Unique fragments: {len(subst_counter):,}", flush=True)

    rows = []
    # Always include hydrogen / proton placeholder
    # When substituent is replaced by [H], the group mass is mass of H (1.007825 Da)
    rows.append({
        "subst_smiles": "[H][*:1]",
        "clean_smiles": "[H]",
        "exact_mass": 1.007825032,
        "attach_element": "H",
        "occurrence_count": 999999,
        "formula": "H",
    })

    for smi, cnt in subst_counter.items():
        if cnt < min_count:
            continue
        m = Chem.MolFromSmiles(smi)
        if not m:
            continue

        # Find attachment atom
        dummy_idx = None
        for atom in m.GetAtoms():
            if atom.GetAtomicNum() == 0:
                dummy_idx = atom.GetIdx()
                break
        if dummy_idx is None:
            continue

        dummy_atom = m.GetAtomWithIdx(dummy_idx)
        neighbors = dummy_atom.GetNeighbors()
        if not neighbors:
            continue
        attach_elem = neighbors[0].GetSymbol()

        # Compute exact monoisotopic mass of the radical/substituent
        # Replace dummy with H to compute neutral, then subtract mass of H
        smi_clean = smi.replace("[*:1]", "[H]").replace("[*:2]", "[H]")
        m_clean = Chem.MolFromSmiles(smi_clean)
        if not m_clean:
            continue

        mol_wt = Descriptors.ExactMolWt(m_clean)
        subst_mass = float(mol_wt - 1.007825032)
        formula = Chem.rdMolDescriptors.CalcMolFormula(m_clean)

        rows.append({
            "subst_smiles": smi,
            "clean_smiles": smi_clean,
            "exact_mass": subst_mass,
            "attach_element": attach_elem,
            "occurrence_count": int(cnt),
            "formula": formula,
        })

    out_df = pd.DataFrame(rows).sort_values("exact_mass").reset_index(drop=True)
    print(f"Final Curated NP Substituent Bank: {len(out_df):,} entries", flush=True)
    return out_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-sample", type=int, default=100000)
    parser.add_argument("--min-count", type=int, default=5)
    args = parser.parse_args()

    df = extract_substituents(n_sample=args.n_sample, min_count=args.min_count)
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PARQUET, index=False)
    print(f"Saved: {OUT_PARQUET} ({OUT_PARQUET.stat().st_size / 1024:.1f} KB)")

    # Save summary json
    summary = {
        "n_entries": len(df),
        "min_mass": float(df.exact_mass.min()),
        "max_mass": float(df.exact_mass.max()),
        "top_substituents": df.nlargest(20, "occurrence_count")[
            ["subst_smiles", "exact_mass", "attach_element", "occurrence_count"]
        ].to_dict(orient="records"),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"Saved summary: {OUT_JSON}")


if __name__ == "__main__":
    main()
