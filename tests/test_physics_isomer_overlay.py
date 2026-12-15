"""Test the physics isomer overlay directly against downloaded v40 smoke outputs."""
import json
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from casmi26 import physics_isomer_ranker as pir

ROOT = Path(__file__).resolve().parents[1]

def test_physics_isomer_overlay():
    v40_dir = ROOT / "audits/2026-10-25-recovery/v40_out"
    sub_path = v40_dir / "submission.csv"
    assert sub_path.exists(), "v40 submission.csv missing"
    
    control_bytes = sub_path.read_bytes()
    control_sha = hashlib.sha256(control_bytes).hexdigest()
    
    frame = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    te = pd.read_parquet(ROOT / "data/raw/test.parquet")
    sample = pd.read_csv(ROOT / "data/raw/sample_submission.csv")
    
    assert list(frame.columns) == ['molecule_id', 'smiles']
    assert frame.molecule_id.tolist() == sample.molecule_id.tolist()
    
    # Spectra dictionary by molecule_id
    spectra_by_mid = {}
    for mid, group in te.groupby('molecule_id', sort=False):
        specs = []
        for r in group.itertuples():
            specs.append({
                'mz': np.asarray(r.ms2_mzs, np.float64),
                'it': np.asarray(r.ms2_normalized_intensities, np.float64),
                'adduct': r.adduct,
                'prec': float(r.precursor_mz),
                'mode': 1 if r.ionization_mode == 'positive' else -1
            })
        spectra_by_mid[str(mid)] = specs
        
    out_rows = []
    audits = []
    swaps_performed = 0
    molecules_evaluated = 0
    isomers_found = 0
    
    frag_cache = {}
    
    for mid, ans in frame.itertuples(index=False):
        cands = [s for s in str(ans).split(';') if s and s != 'CCO']
        if not cands:
            out_rows.append((mid, 'CCO'))
            continue
            
        molecules_evaluated += 1
        specs = spectra_by_mid.get(str(mid), [])
        
        # Disambiguate with conservative tau=0.20
        reranked, audit = pir.disambiguate_isomers(
            cands,
            specs,
            lib_max=0.0, # conservative lib_max default if not passed
            lib_shield_tau=0.90,
            swap_delta_tau=0.20,
            top_k_scope=5,
            max_candidates=25,
            frag_cache=frag_cache
        )
        
        if audit.get('has_isomers'):
            isomers_found += 1
        if audit.get('swapped'):
            swaps_performed += 1
            
        audits.append({'molecule_id': str(mid), **audit})
        out_rows.append((mid, ';'.join(reranked)))
        
    out_df = pd.DataFrame(out_rows, columns=['molecule_id', 'smiles'])
    assert len(out_df) == len(sample)
    assert out_df.molecule_id.tolist() == sample.molecule_id.tolist()
    assert out_df.smiles.notna().all()
    
    # Deduplication check
    for s in out_df.smiles:
        if s != 'CCO':
            ids = [pir.canonical_ik14(x) for x in s.split(';')]
            assert None not in ids
            assert len(ids) == len(set(ids)), "Duplicate InChIKey14 detected!"
            
    print(f"Overlay Test SUCCESS:")
    print(f"  Molecules evaluated: {molecules_evaluated}")
    print(f"  Isomer cases found: {isomers_found}")
    print(f"  Swaps performed: {swaps_performed}")
    print(f"  Control SHA256: {control_sha}")

if __name__ == "__main__":
    run_overlay_test()
