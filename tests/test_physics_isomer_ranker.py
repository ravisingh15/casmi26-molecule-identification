"""Unit and behavioral tests for Physics-Informed Isomer Disambiguation."""
import pytest
import numpy as np
from casmi26 import physics_isomer_ranker as pir

def make_dummy_spectrum():
    # Synthetic spectrum with precursor and peaks
    return [{
        'mz': np.array([57.07, 91.05, 119.08, 147.11]),
        'it': np.array([0.3, 0.5, 0.8, 1.0]),
        'adduct': '[M+H]+',
        'prec': 148.12,
        'mode': 1
    }]

def test_library_shield():
    # Two isomers: Butanol and Diethyl ether (both C4H10O)
    cands = ['CCCCO', 'CCOCC']
    specs = make_dummy_spectrum()
    
    # When lib_max >= 0.90, order must be strictly preserved
    reranked, audit = pir.disambiguate_isomers(cands, specs, lib_max=0.95, swap_delta_tau=0.01)
    assert reranked == cands
    assert audit['shielded'] is True
    assert audit['action'] == 'library_shield_active'

def test_no_isomers():
    # Different formulas: Ethanol (C2H6O) vs Propyl amine (C3H9N)
    cands = ['CCO', 'CCCN']
    specs = make_dummy_spectrum()
    
    reranked, audit = pir.disambiguate_isomers(cands, specs, lib_max=0.0)
    assert reranked == cands
    assert audit['has_isomers'] is False
    assert audit['action'] == 'no_same_formula_isomers_in_top_k'

def test_deduplication():
    # Ethanol + stereoisomers / duplicates
    cands = ['CCO', 'CCO', 'CCCCO', 'CCO']
    specs = make_dummy_spectrum()
    
    reranked, audit = pir.disambiguate_isomers(cands, specs, lib_max=0.0)
    assert len(reranked) == 2
    assert reranked[0] == 'CCO'
    assert reranked[1] == 'CCCCO'

def test_empty_or_cco():
    reranked, audit = pir.disambiguate_isomers([], [])
    assert reranked == ['CCO']
    
    reranked, audit = pir.disambiguate_isomers(['CCO'], [])
    assert reranked == ['CCO']

def test_swap_respects_threshold():
    # Synthetic test where we verify threshold behavior
    cands = ['CN(Cc1ccc(C(=O)O)cn1)CC1(c2ccc(Br)cc2)CC1', 'CN(Cc1ncccc1C(=O)O)CC1(c2ccc(Br)cc2)CC1']
    specs = [{
        'mz': np.array([100.0, 150.0, 200.0]),
        'it': np.array([0.5, 0.5, 1.0]),
        'adduct': '[M+H]+',
        'prec': 347.0,
        'mode': 1
    }]
    # High threshold -> should NOT swap
    reranked, audit = pir.disambiguate_isomers(cands, specs, lib_max=0.0, swap_delta_tau=0.99)
    assert reranked[0] == cands[0]
    assert audit['swapped'] is False

print("All test functions defined.")

def test_successful_isomer_swap():
    # Construct two isomers: Diethyl ether (Rank 1) and Butan-1-ol (Rank 2)
    # Spectrum shows peak at 57.07 ([M+H - H2O]+ from water loss)
    # Diethyl ether cannot lose H2O (score=0.0); Butan-1-ol has free OH and loses H2O (score=1.0)
    cands = ['CCOCC', 'CCCCO']
    specs = [{
        'mz': np.array([57.070]),
        'it': np.array([1.0]),
        'adduct': '[M+H]+',
        'prec': 75.08,
        'mode': 1
    }]
    # Run with swap_delta_tau=0.20
    reranked, audit = pir.disambiguate_isomers(cands, specs, lib_max=0.0, swap_delta_tau=0.20)
    # Check that Butan-1-ol was promoted to Rank 1 because it explains the water loss peak
    assert audit['swapped'] is True
    assert reranked[0] == 'CCCCO'
    assert reranked[1] == 'CCOCC'
    assert audit['swap_details']['previous_rank'] == 2
    assert audit['swap_details']['delta_explained'] == 1.0
