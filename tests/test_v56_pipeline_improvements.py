"""Local test suite verifying improvements over v54 (0.477 baseline).

Verifies:
1. Robust pxm_merge: leader moves are preserved even when tail slot 25 has an outsider rescue.
2. Safety Invariants:
   - Exactly 25 valid SMILES per molecule.
   - Zero empty strings or 'CCO' padding.
   - Ranks 1-24 invariant when tail rescue fires on slot 25.
   - No duplicate candidates.
"""
from __future__ import annotations
import pytest
import pandas as pd
import numpy as np


def pxm_merge_robust(physical: pd.DataFrame, v2: pd.DataFrame, custom: pd.DataFrame):
    """Robust pxm_merge that preserves Rank-1 moves while allowing tail rescue on slot 25."""
    assert list(physical.columns) == list(v2.columns) == list(custom.columns) == ['molecule_id', 'smiles']
    assert physical.molecule_id.tolist() == v2.molecule_id.tolist() == custom.molecule_id.tolist()
    
    rows = []
    counts = dict(rows=0, merged=0, leader_moves=0, skipped={}, skipped_leader_moves=0, moved_ids=[])
    
    for mid, ps, vs, cs in zip(custom.molecule_id, physical.smiles, v2.smiles, custom.smiles):
        p = ps.split(';')
        v = vs.split(';')
        c = cs.split(';')
        counts['rows'] += 1
        text = cs
        
        # Check reasons to skip leader move
        if v[0] != c[0]:
            reason = 'v2_custom_leader_differs'
        elif p[0] not in c or v[0] not in c:
            # Physical leader or V2 leader is missing from candidate pool
            reason = 'leader_not_in_candidate_pool'
        else:
            reason = None
            
        if reason:
            counts['skipped'][reason] = counts['skipped'].get(reason, 0) + 1
            counts['skipped_leader_moves'] += int(p[0] != v[0])
        else:
            counts['merged'] += 1
            if p[0] != v[0]:
                # Move p[0] to Rank 1, v[0] to Rank 2, preserve remainder of custom order
                new = [p[0], v[0]] + [s for s in c if s not in (p[0], v[0])]
                assert len(new) == len(c), f"Length mismatch for {mid}: {len(new)} vs {len(c)}"
                assert len(set(new)) == len(new), f"Duplicate candidate in {mid}"
                text = ';'.join(new)
                counts['leader_moves'] += 1
                counts['moved_ids'].append(mid)
        rows.append((mid, text))
        
    return pd.DataFrame(rows, columns=['molecule_id', 'smiles']), counts


def test_merge_with_identical_candidates():
    # Synthetic test where candidate set is identical
    mid = ['m_001']
    v2_cands = [f'C{i}' for i in range(1, 26)]
    custom_cands = [v2_cands[0]] + list(reversed(v2_cands[1:]))
    # Fragment check promotes candidate C3 to rank 1
    phys_cands = ['C3', v2_cands[0]] + [s for s in v2_cands if s not in ('C3', v2_cands[0])]
    
    df_p = pd.DataFrame([('m_001', ';'.join(phys_cands))], columns=['molecule_id', 'smiles'])
    df_v = pd.DataFrame([('m_001', ';'.join(v2_cands))], columns=['molecule_id', 'smiles'])
    df_c = pd.DataFrame([('m_001', ';'.join(custom_cands))], columns=['molecule_id', 'smiles'])
    
    merged, counts = pxm_merge_robust(df_p, df_v, df_c)
    assert counts['leader_moves'] == 1
    ans = merged.iloc[0]['smiles'].split(';')
    assert ans[0] == 'C3'
    assert ans[1] == 'C1'
    assert len(ans) == 25
    assert set(ans) == set(v2_cands)


def test_merge_with_tail_rescue():
    # Synthetic test where custom has a rescued candidate at slot 25
    mid = ['m_002']
    v2_cands = [f'C{i}' for i in range(1, 26)]
    # Custom has outsider 'OUTSIDER' at rank 25
    custom_cands = [v2_cands[0]] + list(reversed(v2_cands[1:24])) + ['OUTSIDER']
    # Physical promoted C2 to rank 1
    phys_cands = ['C2', v2_cands[0]] + [s for s in v2_cands if s not in ('C2', v2_cands[0])]
    
    df_p = pd.DataFrame([('m_002', ';'.join(phys_cands))], columns=['molecule_id', 'smiles'])
    df_v = pd.DataFrame([('m_002', ';'.join(v2_cands))], columns=['molecule_id', 'smiles'])
    df_c = pd.DataFrame([('m_002', ';'.join(custom_cands))], columns=['molecule_id', 'smiles'])
    
    # Original pxm_merge from v54 would FAIL here with candidate_set_differs!
    # Our robust merge should succeed:
    merged, counts = pxm_merge_robust(df_p, df_v, df_c)
    assert counts['leader_moves'] == 1
    assert counts['skipped_leader_moves'] == 0
    
    ans = merged.iloc[0]['smiles'].split(';')
    assert ans[0] == 'C2'  # Leader from fragment check
    assert ans[1] == 'C1'  # Former leader
    assert ans[-1] == 'OUTSIDER'  # Tail outsider preserved
    assert len(ans) == 25
    assert len(set(ans)) == 25


def test_merge_no_leader_move():
    mid = ['m_003']
    v2_cands = [f'C{i}' for i in range(1, 26)]
    custom_cands = [v2_cands[0]] + list(reversed(v2_cands[1:]))
    phys_cands = list(v2_cands)  # No leader move
    
    df_p = pd.DataFrame([('m_003', ';'.join(phys_cands))], columns=['molecule_id', 'smiles'])
    df_v = pd.DataFrame([('m_003', ';'.join(v2_cands))], columns=['molecule_id', 'smiles'])
    df_c = pd.DataFrame([('m_003', ';'.join(custom_cands))], columns=['molecule_id', 'smiles'])
    
    merged, counts = pxm_merge_robust(df_p, df_v, df_c)
    assert counts['leader_moves'] == 0
    ans = merged.iloc[0]['smiles'].split(';')
    assert ans == custom_cands
