"""Canonical CASMI 2026 Metric and Molecular Identity Utilities.

This module provides the authoritative, exact definition of candidate identity
and scoring metrics according to the official CASMI 2026 rules:
- Stereochemistry is removed.
- Tautomer is canonicalized via RDKit TautomerEnumerator.
- Heavy-atom skeleton is truncated to InChIKey-14.
- Stereo/tautomer equivalents share the exact same metric identity.
"""
from __future__ import annotations
from functools import lru_cache
from typing import Dict, List, Optional, Tuple, Set
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')

_tautomer_canonicalizer = rdMolStandardize.TautomerEnumerator()

def canonicalize_smiles_to_ik14(smiles: str) -> Optional[str]:
    """Canonicalize SMILES to InChIKey14, or None if parsing fails.
    
    Stereochemistry is explicitly removed BEFORE tautomer canonicalization so
    stereoisomers and tautomers reliably map to the identical 14-character skeleton.
    """
    if not isinstance(smiles, str) or not smiles.strip() or smiles.strip() == 'CCO':
        return None
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        canonical_mol = _tautomer_canonicalizer.Canonicalize(mol)
        inchikey = Chem.MolToInchiKey(canonical_mol)
        return inchikey[:14] if inchikey else None
    except (ValueError, RuntimeError, TypeError):
        return None

def heavy_atom_composition(smiles: str) -> Optional[Tuple[Tuple[str, int], ...]]:
    """Heavy-atom element counts (excluding H, ignoring charge) as a hashable tuple."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return None
        counts: Dict[str, int] = {}
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol()
            if sym != 'H':
                counts[sym] = counts.get(sym, 0) + 1
        return tuple(sorted(counts.items()))
    except Exception:
        return None

@lru_cache(maxsize=200000)
def get_metric_identity(smiles: str) -> Optional[Tuple[str, Optional[Tuple[Tuple[str, int], ...]]]]:
    """Returns (InChIKey14, heavy_atom_composition) or None."""
    key = canonicalize_smiles_to_ik14(smiles)
    if not key:
        return None
    return (key, heavy_atom_composition(smiles))

def deduplicate_smiles(smiles_list: List[str], max_len: int = 25) -> List[str]:
    """Deduplicate SMILES candidates preserving first occurrence of each metric identity."""
    out = []
    seen: Set[str] = set()
    for smi in smiles_list:
        if not smi:
            continue
        smi = str(smi).strip()
        ik = canonicalize_smiles_to_ik14(smi)
        if ik is not None and ik not in seen:
            seen.add(ik)
            out.append(smi)
            if len(out) == max_len:
                break
    return out

def compute_mrr25(ranked_smiles: List[str], ground_truth_smiles: str) -> Tuple[float, int]:
    """Compute official MRR@25 and rank (1-indexed, 0 if not in top 25)."""
    gt_ik = canonicalize_smiles_to_ik14(ground_truth_smiles)
    if not gt_ik:
        return 0.0, 0
    dedup = deduplicate_smiles(ranked_smiles, max_len=25)
    for rank, smi in enumerate(dedup, 1):
        if canonicalize_smiles_to_ik14(smi) == gt_ik:
            return 1.0 / rank, rank
    return 0.0, 0
