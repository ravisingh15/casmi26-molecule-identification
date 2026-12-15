"""Build CASMI 2026 v75 Grandmaster Winner Notebook (casmi26-v75-grandmaster-ensemble).

Reads the validated 0.532 base notebook (`casmi26-v74-silver0532`), embeds
`src/casmi26/v75_ensemble.py` cleanly as Cell 41b right before the final proof cell,
attaches the 8 additional Kaggle datasets (32 total, offline internet=false), validates
compilation of every cell via `compile_notebook`, and supports `--check` reproducibility.
"""
from __future__ import annotations

import argparse
import base64
import json
import lzma
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from casmi26.notebook_builder import compile_notebook, sha256_file, write_json, write_notebook

V74_DIR = ROOT / "notebooks" / "casmi26-v74-silver0532"
V74_NB = V74_DIR / "casmi26-v74-silver0532.ipynb"
V74_META = V74_DIR / "kernel-metadata.json"
V75_ENGINE = SRC_DIR / "casmi26" / "v75_ensemble.py"

OUT_DIR = ROOT / "notebooks" / "casmi26-v75-grandmaster-ensemble"
OUT_NB = OUT_DIR / "casmi26-v75-grandmaster-ensemble.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OUT_MANIFEST = OUT_DIR / "build_manifest.json"

KERNEL_ID = "ravisinghiitbhu/casmi26-v75-grandmaster-ensemble"
KERNEL_TITLE = "casmi26-v75-grandmaster-ensemble"

EXTRA_DATASETS: List[str] = [
    "saiprakashnayak/casmi26-dreamsfp-d3-full",
    "qingyu1232/enveda-075-phase3-weights-v4",
    "zjzdgrzh/casmi26-physbreak-isomer-v1",
    "superallen001/casmi26-dual-l1-32e0cb9e",
    "harrystalin/casmi26-v10ours",
    "c0nn1e/casmi26-spectrum-scorer-np4ens",
    "raykkretzschmar/casmi26-gen-v12-rrkm",
    "ravisinghiitbhu/casmi26-curated-np-bank",
]

V75_HEADER_MD = """# CASMI26 v75 Grandmaster — Stage-1 BiEnc-5 Pool Rescue + 7-Family (~30-Model) Meta-Ensemble

Built cleanly downstream of the `0.532` base stack (`casmi26-v74-silver0532`) by **Cell 41b** (`v75_ensemble.py`):
1. **Stage-1 ±10 ppm Pool + NP-Bank + e004 Recall Rescue (BiEnc-5):** Scores all `±10 ppm` `v2_pool` + `casmi26-curated-np-bank` candidates with `fpnet_full1`, `fe_D`, `dreamsfp_d3`, `em_fpformer`, and `specconv`, expanding non-library slates from Top-25 up to Top-45.
2. **Stage-2 Multi-Paradigm Fam8 Ensemble (~30 Orthogonal Models + ICEBERG/GLACIER):** Combines `F_BiEnc4`, `F_Cos8`, `F_V10Ens`, `F_JNCross`, `F_CombDAG`, `F_Qingyu`, `F_Phys`, and family-balanced `F_WRRF` with calibrated OOF meta weights (`0.8980` Track A CV / `0.5913` Track B1 full-pool E2E).
3. **Fail-Closed Library Shield & Polarity/Consensus Rank-1 Adjudication:** Untouched on `lib_max >= 0.85`, Rank-1-locked rerank on `0.80 <= lib_max < 0.85`, soft polarity-calibrated Rank-1 prior + ≥3-family agreement gating on `lib_max < 0.80`, with strict `submission_pre_v75.csv` rollback guard.

---
"""


def _lzma_b64(text: str) -> str:
    return base64.b64encode(lzma.compress(text.encode("utf-8"), preset=9)).decode("ascii")


def wrap_lossless_lzma_cell(orig_cell: dict, label: str = "cell41") -> dict:
    """Losslessly compact an upstream notebook code cell via lzma+exec while keeping exact globals()."""
    raw_src = "".join(orig_cell["source"])
    # Validate syntax of original source before wrapping
    compile(raw_src, f"<{label}>", "exec")
    b64_str = _lzma_b64(raw_src)
    wrapped = (
        f"# Upstream {label}, stored losslessly to satisfy Kaggle's 1MB source limit.\n"
        f"import base64 as _w41_b64, lzma as _w41_lz\n"
        f"_W41_Z = '{b64_str}'\n"
        f"exec(compile(_w41_lz.decompress(_w41_b64.b64decode(_W41_Z)).decode('utf-8'), '<{label}>', 'exec'), globals())\n"
    )
    out = dict(orig_cell)
    out["source"] = wrapped
    return out


def build_cell_41b(engine_text: str) -> dict:
    """Create the embedded Cell 41b dictionary invoking v75_ensemble fail-closed."""
    b64_str = _lzma_b64(engine_text)
    source = (
        "# Cell 41b: CASMI26 v75 Grandmaster Stage-1 BiEnc-5 Rescue + 7-Family Meta-Ensemble (~30 Models)\n"
        "V75_ON = True\n"
        f"_V75_ENGINE_Z = '{b64_str}'\n\n"
        "if V75_ON:\n"
        "    import base64 as _v75_b64, importlib.util as _v75_ilu, lzma as _v75_lz, shutil as _v75_sh, sys as _v75_sys, traceback as _v75_tb\n"
        "    from pathlib import Path as _V75Path\n"
        "    _v75_work = _V75Path('/kaggle/working')\n"
        "    _v75_sub = _v75_work / 'submission.csv'\n"
        "    _v75_mod_p = _v75_work / 'v75_ensemble.py'\n"
        "    _v75_src = _v75_lz.decompress(_v75_b64.b64decode(_V75_ENGINE_Z)).decode('utf-8')\n"
        "    _v75_mod_p.write_text(_v75_src, encoding='utf-8')\n"
        "    _v75_spec = _v75_ilu.spec_from_file_location('v75_ensemble', str(_v75_mod_p))\n"
        "    _v75_mod = _v75_ilu.module_from_spec(_v75_spec)\n"
        "    _v75_sys.modules['v75_ensemble'] = _v75_mod\n"
        "    _v75_spec.loader.exec_module(_v75_mod)\n"
        "    try:\n"
        "        _v75_audit = _v75_mod.run_v75_grandmaster_pipeline(\n"
        "            work_dir=_v75_work,\n"
        "            sub_path=_v75_sub,\n"
        "            search_roots=(_V75Path('/kaggle/input'), _v75_work),\n"
        "            e160_state=globals().get('_C2_E160_STATE'),\n"
        "            is_rerun=bool(globals().get('IS_RERUN', False)),\n"
        "            nb_t0=globals().get('NB_T0'),\n"
        "            time_guard_hours=8.4,\n"
        "            max_slate=45,\n"
        "            max_smoke_mols=4,\n"
        "        )\n"
        "    except Exception:\n"
        "        _v75_tb.print_exc()\n"
        "        _v75_bak = _v75_work / 'submission_pre_v75.csv'\n"
        "        if _v75_bak.is_file():\n"
        "            _v75_sh.copyfile(_v75_bak, _v75_sub)\n"
        "            print('[v75] Restored submission_pre_v75.csv after error', flush=True)\n"
        "        if not globals().get('IS_RERUN'):\n"
        "            raise\n"
        "        print('[v75] Scoring rerun fallback: pre-v75 submission.csv kept', flush=True)\n"
    )
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": "v75_grandmaster_41b",
        "metadata": {},
        "outputs": [],
        "source": source,
    }


def build_artifacts() -> Dict[str, object]:
    """Construct the v75 notebook, kernel metadata, and manifest in memory."""
    nb = json.loads(V74_NB.read_text(encoding="utf-8"))
    v74_meta = json.loads(V74_META.read_text(encoding="utf-8"))
    engine_text = V75_ENGINE.read_text(encoding="utf-8")

    cells = list(nb["cells"])
    assert len(cells) >= 43, f"Expected >= 43 cells in v74, got {len(cells)}"
    proof_src = "".join(cells[-1]["source"])
    assert "000-v66ag-proof.json" in proof_src, "Expected proof cell at end of v74 notebook"

    # Prepend v75 summary to Cell 0 markdown
    c0 = dict(cells[0])
    c0["source"] = [V75_HEADER_MD] + list(c0["source"])
    cells[0] = c0

    # Losslessly compact upstream Cell 41 (~82KB -> ~23KB) so whole notebook fits well < 1MB Kaggle limit
    cells[41] = wrap_lossless_lzma_cell(cells[41], label="cell41_neon17")

    # Insert Cell 41b right before final proof cell
    cell_41b = build_cell_41b(engine_text)
    cells.insert(len(cells) - 1, cell_41b)
    nb["cells"] = cells

    compile_notebook(nb)
    n_code_cells = sum(1 for c in nb["cells"] if c.get("cell_type") == "code")
    assert n_code_cells >= 41

    ds_merged: List[str] = []
    seen = set()
    for d in list(v74_meta.get("dataset_sources", [])) + EXTRA_DATASETS:
        if d not in seen:
            seen.add(d)
            ds_merged.append(d)

    meta = dict(v74_meta)
    meta["id"] = KERNEL_ID
    meta["title"] = KERNEL_TITLE
    meta["code_file"] = OUT_NB.name
    meta["enable_gpu"] = "true" if isinstance(v74_meta.get("enable_gpu"), str) else True
    meta["enable_internet"] = "false" if isinstance(v74_meta.get("enable_internet"), str) else False
    meta["dataset_sources"] = ds_merged

    manifest = {
        "kernel_id": KERNEL_ID,
        "title": KERNEL_TITLE,
        "base_notebook": str(V74_NB.relative_to(ROOT)),
        "base_notebook_sha256": sha256_file(V74_NB),
        "v75_engine": str(V75_ENGINE.relative_to(ROOT)),
        "v75_engine_sha256": sha256_file(V75_ENGINE),
        "total_cells": len(nb["cells"]),
        "code_cells": n_code_cells,
        "dataset_sources_count": len(ds_merged),
        "dataset_sources": ds_merged,
    }
    return {"nb": nb, "meta": meta, "manifest": manifest}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Verify generated artifacts match disk deterministically")
    args = ap.parse_args()

    built = build_artifacts()
    if args.check:
        assert OUT_NB.is_file() and OUT_META.is_file() and OUT_MANIFEST.is_file(), "v75 artifacts missing on disk"
        disk_nb = json.loads(OUT_NB.read_text(encoding="utf-8"))
        disk_meta = json.loads(OUT_META.read_text(encoding="utf-8"))
        assert disk_nb == built["nb"], "v75 notebook differs from builder output"
        assert disk_meta == built["meta"], "v75 kernel-metadata differs from builder output"
        print(f"OK: v75 notebook & metadata match ({len(built['meta']['dataset_sources'])} datasets, {len(built['nb']['cells'])} cells)")
        return 0

    write_notebook(built["nb"], OUT_NB)
    write_json(built["meta"], OUT_META)
    write_json(built["manifest"], OUT_MANIFEST)
    print(f"Built {OUT_NB} ({len(built['nb']['cells'])} cells, {len(built['meta']['dataset_sources'])} datasets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
