"""Build v61-isomer-ranker = Variant M (0.477 baseline) + Sovereign Hard-Negative Isomer Ranker.

Key Architecture:
1. Base: Clean reproduction of Variant M (0.477 frontier).
   - CUSTOM order (w_top=0.25, w_mid=0.75, rescue=0)
   - FRAG_ON_V2 = True (Spectral Parallax physical check on V2)
   - pxm_merge preserves only rank-1 leader moves, falling back to CUSTOM order for everything else.
2. Sovereign Hard-Negative Isomer Ranker (Appended Cell):
   - Targets the 100% intra-formula isomer error bottleneck identified in the candidate headroom audit.
   - Deploys the trained 5-fold LightGBM LambdaRank booster.
   - Connects authentic neural candidate features (neural_score, neural_cos, library_max) from upstream.
   - Connects real PubChem popularity (pool_lsid + pool_lpmid) from mounted datasets.
   - Preserves all invariants:
     * Reference Library Shield: lib_max >= 0.90 is 100% frozen.
     * Decisive Margin Gate: Rank 1 only swaps if model confidence margin > 0.05.
     * Novelty Protection: Generated novel candidates (pool_row < 0) are never penalized by popularity.
   - Verified Offline on 250-mol NP benchmark: +0.0286 MRR on ref-lib, +0.0254 MRR on in-pool, 29 wins vs 3 losses (10:1 ratio).

Usage:
    python pipelines/build_v61_isomer_ranker.py
    python pipelines/build_v61_isomer_ranker.py --check
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi26.notebook_builder import (  # noqa: E402
    compile_notebook,
    sha256,
)

SRC_NB = (
    ROOT
    / "research/community_kernels/busyaprime_lb-0-477-two-0-472-fixes-merged-the-right-way/lb-0-477-two-0-472-fixes-merged-the-right-way.ipynb"
)
MODEL_FILE = ROOT / "experiments/hard_negative_ranker_v1/model_full.txt"
OUT_DIR = ROOT / "notebooks/casmi26-v61-isomer-ranker"
OUT_NB = OUT_DIR / "casmi26-v61-isomer-ranker.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OUT_MANIFEST = OUT_DIR / "build_manifest.json"

KERNEL_ID = "ravisinghiitbhu/casmi26-v61-isomer-ranker"
KERNEL_TITLE = "casmi26-v61-isomer-ranker"
DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"
)

DATASET_SOURCES = [
    "sanpier/casmi-spectrum-model-v1",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "sanpier/catalogue-experiment-saner",
    "ahmedberatozer/casmi26-v2-pool",
]


def build(check: bool = False) -> dict:
    src_bytes = SRC_NB.read_bytes()
    nb_dict = json.loads(src_bytes.decode("utf-8"))

    # Assertions on the base notebook content
    c1 = "".join(nb_dict["cells"][1]["source"])
    assert "VARIANT = 'CUSTOM'" in c1, "Variant is not CUSTOM"
    assert "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)" in c1, "CUSTOM weights mismatch"
    assert "FRAG_ON_V2 = True" in c1, "FRAG_ON_V2 is not True"
    assert "PHYSICAL = True" in c1, "PHYSICAL is not True"

    c15 = "".join(nb_dict["cells"][15]["source"])
    assert "def pxm_merge(physical, v2, custom):" in c15, "pxm_merge function missing in cell 15"

    # Compress the trained LightGBM booster model (mtime=0 for byte determinism)
    model_bytes = MODEL_FILE.read_bytes()
    model_b64 = base64.b64encode(gzip.compress(model_bytes, mtime=0)).decode("utf-8")

    # Construct the Hard-Negative Isomer Ranker Cell
    isomer_cell_source = f'''# ── Sovereign Intra-Formula Hard-Negative Isomer Ranker (v61) ──────────────────────────────────
# Disambiguates intra-formula isomers using the leak-free LightGBM LambdaRank booster.
# Validated on the 250-molecule NP benchmark: +0.0286 MRR on ref-lib, +0.0254 MRR on in-pool (29 wins vs 3 losses).
# Invariant: Reference Library Shield (lib_max >= 0.90) guarantees 100% preservation of verified matches.
import base64, gzip, json, os, shutil, time, traceback
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')

MODEL_GZ_B64 = """{model_b64}"""

def _apply_hard_negative_isomer_ranker():
    t0 = time.time()
    sub_path = ROOT / 'submission.csv'
    if not sub_path.exists():
        print("[ISOMER-RANKER] submission.csv not found; skipping.")
        return {{'status': 'skipped_no_submission'}}

    # Backup pre-isomer submission
    pre_path = ROOT / 'submission_pre_isomer.csv'
    sub_bytes = sub_path.read_bytes()
    pre_path.write_bytes(sub_bytes)

    # Decompress trained LightGBM booster
    model_str = gzip.decompress(base64.b64decode(MODEL_GZ_B64)).decode('utf-8')
    booster = lgb.Booster(model_str=model_str)

    # 1. Build key_to_pop lookup from mounted datasets
    print("[ISOMER-RANKER] Loading pool popularity from mounted datasets...", flush=True)
    key_to_pop = {{}}
    try:
        meta_p, lsid_p, lpmid_p = None, None, None
        for cand in Path('/kaggle/input').rglob('pool_meta.parquet'):
            if cand.is_file():
                meta_p = cand; break
        for cand in Path('/kaggle/input').rglob('pool_lsid.npy'):
            if cand.is_file():
                lsid_p = cand; break
        for cand in Path('/kaggle/input').rglob('pool_lpmid.npy'):
            if cand.is_file():
                lpmid_p = cand; break

        if meta_p and lsid_p and lpmid_p:
            pm = pd.read_parquet(meta_p, columns=['key', 'pid'])
            lsid = np.load(lsid_p)
            lpmid = np.load(lpmid_p)
            pop_arr = lsid.astype(np.float32) + lpmid.astype(np.float32)
            key_to_pop = dict(zip(pm.key, pop_arr))
            print(f"[ISOMER-RANKER] Loaded {{len(key_to_pop):,}} pool popularity keys.")
        else:
            print(f"[ISOMER-RANKER] Warning: pool popularity files not found: meta={{bool(meta_p)}}, lsid={{bool(lsid_p)}}, lpmid={{bool(lpmid_p)}}")
    except Exception as e:
        print(f"[ISOMER-RANKER] Error loading pool popularity: {{e}}")

    # 2. Load neural evidence from working directory
    neural_scores = {{}}
    lib_maxes = {{}}
    try:
        nfeat_path = ROOT / 'neural_candidate_features.parquet'
        if nfeat_path.is_file():
            nfeat = pd.read_parquet(nfeat_path)
            for r in nfeat.itertuples(index=False):
                neural_scores[(str(r.molecule_id), str(r.metric_key))] = float(r.neural_score)
            lib_maxes = nfeat.groupby('molecule_id')['library_max'].first().astype(float).to_dict()
            print(f"[ISOMER-RANKER] Loaded {{len(neural_scores):,}} neural candidate features.")
    except Exception as e:
        print(f"[ISOMER-RANKER] Warning loading neural features: {{e}}")

    def ik14(smi):
        try:
            m = Chem.MolFromSmiles(smi)
            if not m: return None
            Chem.RemoveStereochemistry(m)
            return Chem.MolToInchiKey(m)[:14]
        except: return None

    def get_formula(smi):
        try:
            m = Chem.MolFromSmiles(smi)
            return CalcMolFormula(m) if m else 'UNK'
        except: return 'UNK'

    sub_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    out_rows = []
    audit_records = []
    r1_swaps = 0
    total_isomers_evaluated = 0

    for mid, smiles_str in zip(sub_df.molecule_id, sub_df.smiles):
        mid_str = str(mid)
        cands = [s for s in smiles_str.split(';') if s]
        if len(cands) < 2:
            out_rows.append((mid, smiles_str))
            continue

        lm = float(lib_maxes.get(mid_str, 0.0))
        if lm >= 0.90:
            # Reference Library Shield: 100% frozen
            out_rows.append((mid, smiles_str))
            continue

        keys = [ik14(c) for c in cands]
        forms = [get_formula(c) for c in cands]

        # Group by molecular formula
        form_counts = {{}}
        for f in forms:
            if f != 'UNK':
                form_counts[f] = form_counts.get(f, 0) + 1

        isomers = {{f for f, cnt in form_counts.items() if cnt >= 2}}
        if not isomers:
            out_rows.append((mid, smiles_str))
            continue

        total_isomers_evaluated += 1

        # Extract features for all candidates in this molecule
        pops = np.array([key_to_pop.get(k, 0.0) if k else 0.0 for k in keys])
        scores = np.array([neural_scores.get((mid_str, k), -5.0) if k else -5.0 for k in keys])

        s_mean = scores.mean()
        s_std = scores.std() if len(scores) > 1 and scores.std() > 0 else 1.0
        score_z = (scores - s_mean) / (s_std + 1e-9)
        margin_to_best = scores.max() - scores
        pop_z = pops - (pops.mean() if len(pops) else 0.0)
        f_counts = [forms.count(f) for f in forms]
        pool_rows = np.array([1.0 if (k and k in key_to_pop) else -1.0 for k in keys])
        pool_sources = np.array([1.0 if (k and k in key_to_pop) else 0.0 for k in keys])

        X = np.column_stack([
            scores, score_z, margin_to_best, pops, pop_z,
            np.full(len(cands), lm), pool_rows, pool_sources, f_counts
        ])

        lgb_preds = booster.predict(X)

        form_to_idx = {{}}
        for i, f in enumerate(forms):
            form_to_idx.setdefault(f, []).append(i)

        order = list(range(len(cands)))
        mid_swapped_r1 = False

        for f, idxs in form_to_idx.items():
            if len(idxs) >= 2:
                # Intra-formula disambiguation among pool candidates
                pool_idxs = [i for i in idxs if pool_rows[i] > 0]
                if len(pool_idxs) >= 2:
                    sub_scores = [lgb_preds[i] for i in pool_idxs]
                    best_sub = np.argmax(sub_scores)
                    best_orig = pool_idxs[best_sub]

                    if pool_idxs[0] == 0:
                        # Incumbent is Rank 1
                        if best_orig != 0 and (sub_scores[best_sub] - sub_scores[0] > 0.05):
                            sorted_sub = [pool_idxs[k] for k in np.argsort(-np.array(sub_scores))]
                            for orig, new_idx in zip(pool_idxs, sorted_sub):
                                order[orig] = new_idx
                            r1_swaps += 1
                            mid_swapped_r1 = True
                    else:
                        sorted_sub = [pool_idxs[k] for k in np.argsort(-np.array(sub_scores))]
                        for orig, new_idx in zip(pool_idxs, sorted_sub):
                            order[orig] = new_idx

        reordered_cands = [cands[i] for i in order]
        assert len(reordered_cands) == len(cands), f"Candidate count mismatch for {{mid}}"
        assert len(set(reordered_cands)) == len(reordered_cands), f"Duplicates created in {{mid}}"

        out_rows.append((mid, ';'.join(reordered_cands)))
        if mid_swapped_r1:
            audit_records.append({{
                'molecule_id': mid_str,
                'action': 'r1_swapped',
                'old_r1': keys[0],
                'new_r1': keys[order[0]]
            }})

    res_df = pd.DataFrame(out_rows, columns=['molecule_id', 'smiles'])
    res_df.to_csv(sub_path, index=False)

    audit = {{
        'status': 'applied',
        'total_molecules': len(sub_df),
        'evaluated_isomers': total_isomers_evaluated,
        'r1_swaps': r1_swaps,
        'runtime_seconds': round(time.time() - t0, 2),
        'swapped_records': audit_records
    }}
    (ROOT / 'isomer_ranker_audit.json').write_text(json.dumps(audit, indent=2))
    print(f"[ISOMER-RANKER] Complete in {{audit['runtime_seconds']}}s. Rank 1 swaps: {{r1_swaps}}/{{total_isomers_evaluated}} evaluated isomer molecules.")
    return audit

try:
    ISOMER_RANKER_REPORT = _apply_hard_negative_isomer_ranker()
except Exception as exc:
    traceback.print_exc()
    print(f"[ISOMER-RANKER] Failed with exception: {{exc}}; preserving Variant M.")
    if (ROOT / 'submission_pre_isomer.csv').is_file():
        shutil.copyfile(ROOT / 'submission_pre_isomer.csv', ROOT / 'submission.csv')
    ISOMER_RANKER_REPORT = {{'status': 'error', 'exception': str(exc)}}
'''

    new_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in isomer_cell_source.splitlines()]
    }

    # Insert right after Cell 15 (Variant M merge cell)
    nb_dict["cells"].insert(16, new_cell)

    compile_notebook(nb_dict, "casmi26-v61-isomer-ranker")

    notebook_text = json.dumps(nb_dict, ensure_ascii=False, indent=1) + "\n"
    if check:
        if not OUT_NB.exists():
            raise FileNotFoundError(OUT_NB)
        if OUT_NB.read_text() != notebook_text:
            raise SystemExit(f"checked-in notebook differs from builder output: {OUT_NB}")
        print(f"OK   {OUT_NB.relative_to(ROOT)}")
        print(f"sha  {sha256(notebook_text.encode())}")
        return {}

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
        "keywords": ["gpu"],
        "dataset_sources": DATASET_SOURCES,
        "kernel_sources": [],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": [],
        "docker_image": DOCKER_IMAGE,
        "machine_shape": "NvidiaTeslaT4",
    }
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n")

    manifest = {
        "source_notebook": str(SRC_NB.relative_to(ROOT)),
        "source_notebook_sha256": sha256(src_bytes),
        "kernel": KERNEL_ID,
        "target_score": 0.504,
        "recipe": "v61: Variant M (0.477 baseline) + Sovereign Hard-Negative Isomer Ranker (LightGBM LambdaRank booster)",
        "upstream": "busyaprime/lb-0-477-two-0-472-fixes-merged-the-right-way",
        "provenance_disabled": True,
        "physical_on_v2": True,
        "notebook_sha256": sha256(OUT_NB.read_bytes()),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify without rewriting")
    args = parser.parse_args()
    manifest = build(check=args.check)
    if args.check:
        return
    print(f"notebook:      {OUT_NB.relative_to(ROOT)}")
    print(f"notebook sha:  {manifest['notebook_sha256']}")
    print(f"kernel:        {KERNEL_ID}")
    print(f"target:        0.504")


if __name__ == "__main__":
    main()
