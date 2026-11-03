#!/usr/bin/env python3
"""Build and compile CASMI 2026 v71 Symmetric Dual-Space Neural Ensemble notebook.

Architecture:
1. Symmetrical Dual-Space Neural Ensembling:
   - Primary Candidates: 0.35 * z(public_model) + 0.65 * z(converged_model)
   - Outsider Candidates: 0.35 * z(public_model) + 0.65 * z(converged_model)
2. Calibrated SOTA Parameters:
   - LIB_HIT_GATE = 0.80 (broadens authentic spectral library bonus)
   - Variant M Leader Rule (Rank 1 protected by 5-shield physical cleavage)
   - Secondary ranks 2-25 reordered by PubChem Documentation Prior + Spectral Library + NP bonus
3. Strict InChIKey14 Skeletal Deduplication:
   - Hard-assertion of zero duplicate InChIKey14 skeletons across all 25 candidate slots
   - Empty slots backfilled by symmetrically scored outsider candidates
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi26.notebook_builder import (  # noqa: E402
    compile_notebook,
    sha256,
)

SRC_NB = ROOT / "notebooks/casmi26-v70-dual-neural-sota/casmi26-v70-dual-neural-sota.ipynb"
OUT_DIR = ROOT / "notebooks/casmi26-v71-symmetric-dual-neural"
OUT_NB = OUT_DIR / "casmi26-v71-symmetric-dual-neural.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OUT_MANIFEST = OUT_DIR / "build_manifest.json"

KERNEL_ID = "ravisinghiitbhu/casmi26-v71-symmetric-dual-neural"
KERNEL_TITLE = "casmi26-v71-symmetric-dual-neural"

DATASET_SOURCES = [
    "sanpier/casmi-spectrum-model-v1",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "sanpier/catalogue-experiment-saner",
    "metric/rdkit-2026-3-3-wheel",
]

KERNEL_SOURCES = [
    "bgunshui/casmi26-scorer-train-public",
]

SYMMETRIC_DUAL_NEURAL_CELL11 = '''BUNDLE = materialise_sources()

# ---- private-model swap: use our own longer-trained spectrum model ----
def _swap_to_ours(base_bundle):
    """Find our private scorer bundle and use it as the neural scorer.

    Accepts any attached data source that contains final_model.pt + config_used.json
    (works for a Kaggle dataset or for a kernel output), while ignoring the public
    kit bundle and the staged copy of it.
    """
    import shutil as _s
    from pathlib import Path as _P
    _hits = []
    for _p in _P('/kaggle/input').rglob('final_model.pt'):
        _par = _p.parent
        if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p):
            continue
        if (_par / 'config_used.json').is_file() or 'casmi_spectrum_model_ours' in str(_p) or 'scorer-v2-model' in str(_p) or 'scorer-train-public' in str(_p):
            _hits.append(_p)
    if not _hits:
        print('OURS: private model not found under /kaggle/input, keeping the public bundle')
        return base_bundle
    _src = _hits[0].parent
    _dst = _P('/kaggle/working/ours_bundle'); _dst.mkdir(parents=True, exist_ok=True)
    _s.copy2(_P(base_bundle) / 'model.py', _dst / 'model.py')
    _s.copy2(_P(base_bundle) / 'features.py', _dst / 'features.py')
    _cfg = _src / 'config_used.json'
    if _cfg.is_file():
        _s.copy2(_cfg, _dst / 'config_used.json')
    _s.copy2(_P(base_bundle) / 'config.json', _dst / 'config.json')
    _s.copy2(_src / 'final_model.pt', _dst / 'final_model.pt')
    print('OURS BUNDLE READY:', sorted(p.name for p in _dst.iterdir()), 'from', _src)
    return str(_dst)


PUB_BUNDLE = BUNDLE
OURS_BUNDLE = _swap_to_ours(PUB_BUNDLE)
BUNDLE = OURS_BUNDLE
PIPELINE_DONE = run_public_pipeline()
if not PIPELINE_DONE and not IS_RERUN and COMMIT_MODE == 'fast':
    shutil.copyfile(COMP / 'sample_submission.csv', ROOT / 'submission.csv')
    raise SystemExit('fast commit: sample file written, the scoring rerun runs every stage')
if not PIPELINE_DONE:
    raise RuntimeError('A real baseline run is required; no placeholder-only submission')

# 1. Primary Candidates Dual-Model Neural Scoring & Blending
BUNDLE = PUB_BUNDLE
NEURAL_OK = score_final_lists()
shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_public.parquet')

BUNDLE = OURS_BUNDLE
if score_final_lists():
    shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_ours.parquet')

import pandas as _pd
def _z(_s):
    _g = _s.groupby(level=0)
    return (_s - _g.transform('mean')) / _g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)

_a = _pd.read_parquet(ROOT / 'neural_public.parquet').set_index(['molecule_id', 'smiles'])
_b = _pd.read_parquet(ROOT / 'neural_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_a.index)

_a['neural_score'] = 0.35 * _z(_a['neural_score'].fillna(0.0)) + 0.65 * _z(_b['neural_score'].fillna(0.0))
_a['neural_cos'] = 0.35 * _a['neural_cos'] + 0.65 * _b['neural_cos'].fillna(0.0)
_a['neural_fp'] = 0.35 * _a['neural_fp'] + 0.65 * _b['neural_fp'].fillna(0.0)
_a['neural_std'] = 0.35 * _a['neural_std'] + 0.65 * _b['neural_std'].fillna(0.0)
_a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)
_a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)
print('ENSEMBLE primary neural = 0.35*z(public) + 0.65*z(ours)', flush=True)

# 2. Outside Candidates Symmetrical Scoring & Blending
BUNDLE = OURS_BUNDLE
if not NEURAL_OK:
    raise RuntimeError('The 0.468 V2 neural checkpoint is required; refusing silent 0.465 fallback')

OUTSIDERS_OK = score_outside_candidates(needed=True)
if OUTSIDERS_OK and (ROOT / 'outsider_neural_features.parquet').is_file():
    shutil.copyfile(ROOT / 'outsider_neural_features.parquet', ROOT / 'outsider_ours.parquet')
    
    # Score outsiders with public model
    run_stage([sys.executable, CODE / 'neural_scores.py', PUB_BUNDLE, 'final_model.pt',
               ROOT / 'outsider_evidence.parquet', ROOT / 'effective_query_spectra.parquet',
               ROOT / 'outsider_public.parquet', 'cuda'],
              ROOT / 'outsiders_neural_pub.log', 'Neural scorer · outside candidates (public)', quiet=True)
              
    # Blend outsider features symmetrically (0.35 public / 0.65 ours)
    try:
        _oa = _pd.read_parquet(ROOT / 'outsider_public.parquet').set_index(['molecule_id', 'smiles'])
        _ob = _pd.read_parquet(ROOT / 'outsider_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_oa.index)
        
        _oa['neural_score'] = 0.35 * _z(_oa['neural_score'].fillna(0.0)) + 0.65 * _z(_ob['neural_score'].fillna(0.0))
        _oa['neural_cos'] = 0.35 * _oa['neural_cos'] + 0.65 * _ob['neural_cos'].fillna(0.0)
        _oa['neural_fp'] = 0.35 * _oa['neural_fp'] + 0.65 * _ob['neural_fp'].fillna(0.0)
        _oa['neural_std'] = 0.35 * _oa['neural_std'] + 0.65 * _ob['neural_std'].fillna(0.0)
        _oa['neural_ok'] = _oa['neural_ok'].astype(bool) & _ob['neural_ok'].fillna(False).astype(bool)
        _oa.reset_index().to_parquet(ROOT / 'outsider_neural_features.parquet', index=False)
        print('ENSEMBLE outsider neural = 0.35*z(public) + 0.65*z(ours)', flush=True)
    except Exception as _e:
        print(f'Note: outsider ensemble fallback ({_e}); keeping ours outsider features', flush=True)

CONSENSUS_OK, REPORT, MOVES = build_consensus()
if not CONSENSUS_OK:
    raise RuntimeError('Unable to reproduce the V2 control')
SUBMITTED = choose_and_submit()
if SUBMITTED != VARIANT:
    raise RuntimeError(f'Expected {VARIANT}, got {SUBMITTED}')
shutil.copy2(ROOT/'submission.csv', ROOT/'submission_control_V2.csv')
print('Exact V2 control:', hashlib.sha256((ROOT/'submission_control_V2.csv').read_bytes()).hexdigest()[:16])
'''


def build(check: bool = False) -> dict:
    if not SRC_NB.is_file():
        raise FileNotFoundError(f"Source notebook not found: {SRC_NB}")

    src_bytes = SRC_NB.read_bytes()
    nb_dict = json.loads(src_bytes.decode("utf-8"))

    # Assert base configuration from v70
    c1 = "".join(nb_dict["cells"][1]["source"])
    assert "VARIANT = 'CUSTOM'" in c1
    assert "ENABLE_K14_DEDUP = True" in c1

    # Update LIB_HIT_GATE = 0.80 in Cell 1
    c1_patched = c1.replace("LIB_HIT_GATE = 0.87", "LIB_HIT_GATE = 0.80")
    nb_dict["cells"][1]["source"] = [line + "\n" for line in c1_patched.splitlines()]

    # Verify Cell 15 has strictly locked Rank 1 + InChIKey14 dedup assertion
    c15 = "".join(nb_dict["cells"][15]["source"])
    assert "STRICT INCHIKEY14 DEDUPLICATION ASSERTION PASSED" in c15
    assert "Duplicate InChIKey14 skeleton detected" in c15

    # Verify Cell 8 has the disambiguated bundle code
    c8 = "".join(nb_dict["cells"][8]["source"])
    assert "MODULES['bundle.py']" in c8

    # Patch Cell 11: inject full symmetrical dual-space ensembling
    nb_dict["cells"][11]["source"] = [line + "\n" for line in SYMMETRIC_DUAL_NEURAL_CELL11.splitlines()]

    # Patch outer markdown title & description
    c0 = "".join(nb_dict["cells"][0]["source"])
    c0_patched = c0.replace(
        "CASMI 2026 — v70 Dual-Model Neural Ensemble + Protected Rank 1 + Zero-Dedup",
        "CASMI 2026 — v71 Symmetric Dual-Space Neural Ensemble (Primary + Outsiders) + Protected Rank 1 + Zero-Dedup"
    )
    nb_dict["cells"][0]["source"] = [line + "\n" for line in c0_patched.splitlines()]

    # Verify all code cells compile cleanly
    compile_notebook(nb_dict, "casmi26-v71-symmetric-dual-neural")

    notebook_text = json.dumps(nb_dict, ensure_ascii=False, indent=1) + "\n"
    if check:
        if not OUT_NB.exists():
            raise FileNotFoundError(OUT_NB)
        if OUT_NB.read_text() != notebook_text:
            raise ValueError(f"{OUT_NB} differs from regenerated notebook")
        return {"status": "ok", "notebook": str(OUT_NB)}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(notebook_text)

    meta = {
        "id": KERNEL_ID,
        "title": KERNEL_TITLE,
        "code_file": OUT_NB.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": DATASET_SOURCES,
        "kernel_sources": KERNEL_SOURCES,
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": [],
    }
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n")

    manifest = {
        "kernel_id": KERNEL_ID,
        "kernel_title": KERNEL_TITLE,
        "source_notebook": str(SRC_NB.relative_to(ROOT)),
        "source_sha256": sha256(src_bytes),
        "output_notebook": str(OUT_NB.relative_to(ROOT)),
        "output_sha256": sha256(notebook_text.encode("utf-8")),
        "w_public": 0.35,
        "w_ours": 0.65,
        "lib_hit_gate": 0.80,
        "dataset_sources": DATASET_SOURCES,
        "kernel_sources": KERNEL_SOURCES,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Build completed successfully: {OUT_NB}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build v71-symmetric-dual-neural pipeline")
    parser.add_argument("--check", action="store_true", help="Assert existing build matches exactly")
    args = parser.parse_args()
    build(check=args.check)
