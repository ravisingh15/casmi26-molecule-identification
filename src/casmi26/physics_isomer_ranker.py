"""Physics-Informed Isomer Disambiguation and Rescoring Module for CASMI 2026.

Uses fundamental mass spectrometry fragmentation principles (bond cleavage masses matching
observed MS/MS peaks) to disambiguate constitutional isomers in top-ranked candidate shortlists.

Authoritative Safety Principles:
1. Reference Library Shield: If lib_max >= 0.90, Rank 1 is unconditionally preserved.
2. Intra-Formula Scope: Only candidates sharing the EXACT same heavy-atom formula as Rank 1 are compared.
3. Conservative Threshold: Rank 1 is only swapped if the candidate isomer explains >= tau (default 0.20)
   MORE of the total observed peak intensity than Rank 1.
4. Strict Metric Deduplication: Preserves first occurrence of each InChIKey-14; zero wasted candidate slots.
5. Invariant Cardinality: Exactly preserves candidate count (up to 25).
"""
from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple, Set, Any
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

try:  # package import
    from . import frag_rescore
except ImportError:  # standalone file embedded in a notebook
    import frag_rescore

RDLogger.DisableLog('rdApp.*')

_tautomer_canonicalizer = rdMolStandardize.TautomerEnumerator()

def canonical_ik14(smiles: str) -> Optional[str]:
    """Canonicalize SMILES to InChIKey-14 with stereochemistry removed and tautomers normalized."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        can_mol = _tautomer_canonicalizer.Canonicalize(mol)
        ik = Chem.MolToInchiKey(can_mol)
        return ik[:14] if ik else None
    except Exception:
        return None

def mol_formula(smiles: str) -> Optional[str]:
    """Compute exact molecular formula from SMILES."""
    try:
        m = Chem.MolFromSmiles(smiles)
        return CalcMolFormula(m) if m else None
    except Exception:
        return None

def deduplicate_candidates(smiles_list: List[str], max_len: int = 25) -> List[str]:
    """Strictly deduplicate candidates by InChIKey-14, preserving first occurrence order."""
    out = []
    seen: Set[str] = set()
    for smi in smiles_list:
        if not smi:
            continue
        ik = canonical_ik14(smi)
        if ik is not None and ik not in seen:
            seen.add(ik)
            out.append(smi)
            if len(out) == max_len:
                break
    return out

def disambiguate_isomers(
    candidate_smiles: List[str],
    spectra: List[Dict[str, Any]],
    lib_max: float = 0.0,
    lib_shield_tau: float = 0.90,
    swap_delta_tau: float = 0.20,
    top_k_scope: int = 5,
    max_candidates: int = 25,
    frag_cache: Optional[Dict] = None
) -> Tuple[List[str], Dict[str, Any]]:
    """Apply Physics-Informed Isomer Disambiguation to a candidate list.
    
    Returns:
        (reranked_smiles, audit_info)
    """
    cleaned = [s for s in candidate_smiles if s]
    if not cleaned:
        return ['CCO'], {'action': 'empty_input', 'swapped': False}
    
    # Initial deduplication
    dedup = deduplicate_candidates(cleaned, max_len=max_candidates)
    if not dedup:
        return ['CCO'], {'action': 'no_valid_structures', 'swapped': False}
    
    audit = {
        'initial_top1': dedup[0],
        'lib_max': float(lib_max),
        'shielded': False,
        'has_isomers': False,
        'swapped': False,
        'swap_details': None
    }
    
    # 1. Reference Library Shield
    if lib_max >= lib_shield_tau:
        audit['shielded'] = True
        audit['action'] = 'library_shield_active'
        return dedup, audit

    # Need at least 2 candidates and valid spectra to score
    if len(dedup) < 2 or not spectra:
        audit['action'] = 'insufficient_candidates_or_spectra'
        return dedup, audit

    # 2. Check for same-formula isomers within top_k_scope
    scope_len = min(len(dedup), top_k_scope)
    formulas = [mol_formula(s) for s in dedup[:scope_len]]
    top1_formula = formulas[0]
    
    if not top1_formula:
        audit['action'] = 'top1_unparsable'
        return dedup, audit
        
    isomer_indices = [i for i in range(1, scope_len) if formulas[i] == top1_formula]
    if not isomer_indices:
        audit['action'] = 'no_same_formula_isomers_in_top_k'
        return dedup, audit
        
    audit['has_isomers'] = True
    audit['isomer_formula'] = top1_formula
    audit['isomer_candidate_ranks'] = [i + 1 for i in isomer_indices]

    # 3. Compute in-silico fragmentation explained intensity
    eval_indices = [0] + isomer_indices
    eval_smiles = [dedup[i] for i in eval_indices]
    
    try:
        scores = frag_rescore.score_molecule(spectra, eval_smiles, cache=frag_cache)
    except Exception as e:
        audit['action'] = f'frag_rescore_error: {e}'
        return dedup, audit

    sc1 = scores[0] if scores and scores[0] is not None else 0.0
    audit['top1_explained_intensity'] = float(sc1)
    
    best_candidate_idx = 0
    best_candidate_score = sc1
    best_delta = 0.0
    candidate_scores = [{'rank': 1, 'score': float(sc1)}]

    for k_pos, orig_idx in enumerate(isomer_indices, 1):
        sck = scores[k_pos] if scores and scores[k_pos] is not None else 0.0
        delta = sck - sc1
        candidate_scores.append({'rank': orig_idx + 1, 'score': float(sck), 'delta': float(delta)})
        if delta > best_delta:
            best_delta = delta
            best_candidate_idx = orig_idx
            best_candidate_score = sck

    audit['candidate_scores'] = candidate_scores
    audit['best_delta'] = float(best_delta)

    # 4. Gated Swap Decision
    if best_delta >= swap_delta_tau and best_candidate_idx > 0:
        promoted_smi = dedup[best_candidate_idx]
        rest = [s for i, s in enumerate(dedup) if i != best_candidate_idx]
        new_list = [promoted_smi] + rest
        
        audit['swapped'] = True
        audit['action'] = 'isomer_promoted_to_rank1'
        audit['swap_details'] = {
            'previous_rank': best_candidate_idx + 1,
            'delta_explained': float(best_delta),
            'promoted_score': float(best_candidate_score),
            'demoted_score': float(sc1)
        }
        return deduplicate_candidates(new_list, max_len=max_candidates), audit

    audit['action'] = 'confidence_threshold_not_met_order_preserved'
    return dedup, audit
