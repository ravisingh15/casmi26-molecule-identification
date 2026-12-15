"""Build v70-dual-neural-sota = v62 SOTA (0.479 Verified Base + Zero-Dedup)
+ Dual-Model Neural Ensemble (Public Scorer + bgunshui Fully Converged Scorer)
+ Strict Rank-1 Shield & InChIKey14 Deduplication.

Key Mechanics:
1. Base: SOTA 0.479 verified pipeline (clean baseline without de novo decoy pollution).
2. Dual-Model Orthogonal Neural Ensemble:
   - Primary: sanpier v1 public spectrum-to-structure model (weight 0.35)
   - Secondary: bgunshui fully converged spectrum-to-structure model (weight 0.65)
   - Ensembles per-query z-scored candidate features on ranks 2-25:
     0.35 * z(public) + 0.65 * z(ours)
3. Guaranteed Rank 1 Shield:
   - Preserves Variant M physical bond cleavage leader; 0% regression risk on Rank 1.
4. Strict Zero-Duplicate InChIKey14 Deduplication:
   - Hard-asserted 0 redundant molecular skeletons across all 25 prediction slots.

Usage:
    python pipelines/build_v70_dual_neural_sota.py
    python pipelines/build_v70_dual_neural_sota.py --check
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

SRC_NB = ROOT / "notebooks/casmi26-v62-midx-dedup/casmi26-v62-midx-dedup.ipynb"
OUT_DIR = ROOT / "notebooks/casmi26-v70-dual-neural-sota"
OUT_NB = OUT_DIR / "casmi26-v70-dual-neural-sota.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OUT_MANIFEST = OUT_DIR / "build_manifest.json"

KERNEL_ID = "ravisinghiitbhu/casmi26-v70-dual-neural-sota"
KERNEL_TITLE = "casmi26-v70-dual-neural-sota"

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

NEW_BUNDLE_CODE = '''import hashlib,json,zipfile
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def find_bundle(input_root,output_root,pins):
    roots=[]
    for path in Path(input_root).rglob('final_model.pt'):
        if (path.parent/'config.json').is_file():roots.append(path.parent)
    if not roots:
        archives=list(Path(input_root).rglob('casmi_spectrum_model_v1.zip'))
        assert len(archives)==1, 'Attach the supplied casmi_spectrum_model_v1.zip as a Kaggle dataset (zipped or extracted)'
        dest=Path(output_root)/'uploaded_model';dest.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(archives[0]) as z:
            for item in z.infolist():
                target=(dest/item.filename).resolve()
                assert target.is_relative_to(dest.resolve()),'Unsafe ZIP member'
            z.extractall(dest)
        roots=[p.parent for p in dest.rglob('final_model.pt')]
    matching=[r for r in roots if all((r/n).is_file() and sha(r/n)==h for n,h in pins.items())]
    if len(matching)>1:
        v1=[r for r in matching if 'casmi-spectrum-model-v1' in str(r)]
        if len(v1)==1:
            matching=v1
    assert len(matching)==1, f'Expected exactly one matching model bundle, found {len(matching)}. Use the attached v1 artifacts.'
    return matching[0]
'''

DUAL_NEURAL_CELL11 = '''BUNDLE = materialise_sources()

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
BUNDLE = PUB_BUNDLE
NEURAL_OK = score_final_lists()
shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_public.parquet')
BUNDLE = OURS_BUNDLE
if score_final_lists():
    shutil.copyfile(ROOT / 'neural_candidate_features.parquet', ROOT / 'neural_ours.parquet')
    import pandas as _pd
    _a = _pd.read_parquet(ROOT / 'neural_public.parquet').set_index(['molecule_id', 'smiles'])
    _b = _pd.read_parquet(ROOT / 'neural_ours.parquet').set_index(['molecule_id', 'smiles']).reindex(_a.index)
    def _z(_s):
        _g = _s.groupby(level=0)
        return (_s - _g.transform('mean')) / _g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)
    _a['neural_score'] = 0.35 * _z(_a['neural_score'].fillna(0.0)) + 0.65 * _z(_b['neural_score'].fillna(0.0))
    _a['neural_cos'] = 0.35 * _a['neural_cos'] + 0.65 * _b['neural_cos'].fillna(0.0)
    _a['neural_fp'] = 0.35 * _a['neural_fp'] + 0.65 * _b['neural_fp'].fillna(0.0)
    _a['neural_std'] = 0.35 * _a['neural_std'] + 0.65 * _b['neural_std'].fillna(0.0)
    _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)
    _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)
    print('ENSEMBLE neural = 0.35*z(public) + 0.65*z(ours)', flush=True)
BUNDLE = OURS_BUNDLE
if not NEURAL_OK:
    raise RuntimeError('The 0.468 V2 neural checkpoint is required; refusing silent 0.465 fallback')
OUTSIDERS_OK = score_outside_candidates(needed=True)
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

    # Assert base configuration from v62
    c1 = "".join(nb_dict["cells"][1]["source"])
    assert "VARIANT = 'CUSTOM'" in c1
    assert "ENABLE_K14_DEDUP = True" in c1

    # Verify Cell 15 has strictly locked Rank 1 + InChIKey14 dedup assertion
    c15 = "".join(nb_dict["cells"][15]["source"])
    assert "STRICT INCHIKEY14 DEDUPLICATION ASSERTION PASSED" in c15
    assert "Duplicate InChIKey14 skeleton detected" in c15

    # Patch Cell 8: update bundle.py with disambiguation logic for attached models
    c8 = "".join(nb_dict["cells"][8]["source"])
    assert "MODULES['bundle.py']" in c8, "MODULES['bundle.py'] missing in cell 8"
    assert "MODULE_SHA256 = {" in c8, "MODULE_SHA256 missing in cell 8"

    bundle_hash = hashlib.sha256(NEW_BUNDLE_CODE.encode("utf-8")).hexdigest()
    lines_c8 = c8.splitlines()
    patched_c8 = []
    for line in lines_c8:
        if line.startswith("MODULES['bundle.py'] = "):
            patched_c8.append(f"MODULES['bundle.py'] = {repr(NEW_BUNDLE_CODE)}")
        elif '"bundle.py":' in line and len(line.strip().split('"bundle.py":')[1]) > 10:
            prefix = line[:line.find('"bundle.py":')]
            patched_c8.append(f'{prefix}"bundle.py": "{bundle_hash}",')
        else:
            patched_c8.append(line)

    c8_patched = "\n".join(patched_c8)
    # Validate Cell 8 execution and hash integrity
    ns = {}
    exec(c8_patched, ns)
    assert ns["MODULE_SHA256"]["bundle.py"] == bundle_hash, "Hash mismatch in cell 8"
    assert hashlib.sha256(ns["MODULES"]["bundle.py"].encode("utf-8")).hexdigest() == bundle_hash
    nb_dict["cells"][8]["source"] = [line + "\n" for line in c8_patched.splitlines()]

    # Patch Cell 11: inject dual neural model ensembling
    nb_dict["cells"][11]["source"] = [line + "\n" for line in DUAL_NEURAL_CELL11.splitlines()]

    # Patch outer markdown title & description
    c0 = "".join(nb_dict["cells"][0]["source"])
    c0_patched = c0.replace(
        "LB 0.480+ · Variant M Core + PubChem Documentation Prior (Ranks 2–25) + In-Pool InChIKey14 Deduplication",
        "CASMI 2026 — v70 Dual-Model Neural Ensemble + Protected Rank 1 + Zero-Dedup"
    )
    nb_dict["cells"][0]["source"] = [line + "\n" for line in c0_patched.splitlines()]

    # Verify all code cells compile cleanly
    compile_notebook(nb_dict, "casmi26-v70-dual-neural-sota")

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
        "dataset_sources": DATASET_SOURCES,
        "kernel_sources": KERNEL_SOURCES,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Build completed successfully: {OUT_NB}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build v70-dual-neural-sota pipeline")
    parser.add_argument("--check", action="store_true", help="Assert existing build matches exactly")
    args = parser.parse_args()
    build(check=args.check)
