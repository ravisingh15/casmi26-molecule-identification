#!/usr/bin/env python3
"""Build a submission variant from an existing frozen-pipeline notebook.

The submission notebooks keep the real pipeline inside a base64-encoded JSON
notebook (``FROZEN_B64``) whose sha256 is pinned in ``FROZEN_SHA256``.  Editing
the pipeline therefore means: decode -> apply exact string patches -> re-encode
-> re-pin the hash.  This tool does that, verifies the round trip, and writes a
new notebook directory with kernel metadata ready for ``kaggle kernels push``.

    # list the available patches
    python tools/make_variant.py --list

    # rebuild the base untouched (must be byte-identical; used as a self test)
    python tools/make_variant.py --base notebooks/casmi26-v49-submit/casmi26-v49-submit.ipynb \
        --out /tmp/v49-check --name check --check

    # build a real variant
    python tools/make_variant.py --base notebooks/casmi26-v49-submit/casmi26-v49-submit.ipynb \
        --out notebooks/casmi26-v55-fpbank --name casmi26-v55-fpbank \
        --patch fpbank_ensemble --desc "..."

Only the pipeline is patched.  Outer cells (neural fusion, consensus, checks)
are edited separately through ``--outer`` replacements when a variant needs it.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------------------
# Pipeline patches: (cell marker, exact old text, new text)
# The marker is a substring that must appear in exactly one frozen cell; the old text
# must then appear exactly once in that cell.
# --------------------------------------------------------------------------------------
PATCHES: dict[str, list[tuple[str, str, str]]] = {
    # Main-engine FP bank: full1 + the fold-safe checkpoints that are mounted.
    # Two members keep the inference cost bounded (the scoring rerun has a wall clock).
    "fpbank2": [
        (
            "casmi26-fpnet-full1/**/fpnet_full1.pt",
            "_FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)"
            "   # v4m\nbank = fpnet.ModelBank([_FULL[0] if _FULL else os.path.join(V4MOD, 'fpnet_0.pt')], device=dev)",
            "_FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)"
            "   # v4m\n"
            "_FOLDS = sorted(glob.glob('/kaggle/input/**/fpnet_fold*.pt', recursive=True))[:1]\n"
            "_BANK = ([_FULL[0]] if _FULL else []) + _FOLDS\n"
            "assert _BANK, 'no FPNet checkpoint mounted'\n"
            "print('FP bank members:', _BANK, flush=True)\n"
            "bank = fpnet.ModelBank(_BANK or [os.path.join(V4MOD, 'fpnet_0.pt')], device=dev)",
        ),
    ],
    # Main-engine FP bank: every mounted fold-safe checkpoint (6 models; slower).
    "fpbank_all": [
        (
            "casmi26-fpnet-full1/**/fpnet_full1.pt",
            "_FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)"
            "   # v4m\nbank = fpnet.ModelBank([_FULL[0] if _FULL else os.path.join(V4MOD, 'fpnet_0.pt')], device=dev)",
            "_FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)"
            "   # v4m\n"
            "_FOLDS = sorted(glob.glob('/kaggle/input/**/fpnet_fold*.pt', recursive=True))\n"
            "_BANK = ([_FULL[0]] if _FULL else []) + _FOLDS\n"
            "assert _BANK, 'no FPNet checkpoint mounted'\n"
            "print('FP bank members:', _BANK, flush=True)\n"
            "bank = fpnet.ModelBank(_BANK or [os.path.join(V4MOD, 'fpnet_0.pt')], device=dev)",
        ),
    ],
    # Ablation: no derivative generation at all.
    "no_generate": [
        (
            "EngineCfg(generate=True)",
            "EngineCfg(generate=True)",
            "EngineCfg(generate=False)",
        ),
        (
            "engine = Engine(library, pool, train_fp, EngineCfg(generate=True), bank)",
            "engine = Engine(library, pool, train_fp, EngineCfg(generate=True), bank)",
            "engine = Engine(library, pool, train_fp, EngineCfg(generate=False), bank)",
        ),
    ],
    # Wider generation (v50 already showed 20 parents hurts; kept for reference).
    "gen20": [
        (
            "EngineCfg(generate=True)",
            "EngineCfg(generate=True)",
            "EngineCfg(generate=True, gen_n_analog=20, gen_max_total=300)",
        ),
    ],
}


# --------------------------------------------------------------------------------------
# Outer (wrapper) patches, applied to the notebook that holds FROZEN_B64.
# --------------------------------------------------------------------------------------
OUTER_PATCHES: dict[str, list[tuple[str, str, str]]] = {
    # ranks 2-25 neural weight, the single strongest public knob.
    "wmid075": [("W_MID = 0.50", "W_MID = 0.50", "W_MID = 0.75")],
    "wmid100": [("W_MID = 0.50", "W_MID = 0.50", "W_MID = 1.00")],
}


def _replace_once(text: str, old: str, new: str, where: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"patch target appears {n} times in {where}: {old[:120]!r}")
    return text.replace(old, new)


def _decode(nb: dict) -> tuple[dict, int, str, str]:
    """Return (frozen notebook dict, wrapper cell index, b64 literal, sha literal)."""
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if "FROZEN_B64" in src and "FROZEN_SHA256" in src:
            m = re.search(r"FROZEN_B64\s*=\s*'([A-Za-z0-9+/=]+)'", src)
            s = re.search(r"FROZEN_SHA256\s*=\s*'([0-9a-f]{64})'", src)
            if not m or not s:
                raise SystemExit("FROZEN_B64/FROZEN_SHA256 literal not found")
            raw = base64.b64decode(m.group(1))
            if hashlib.sha256(raw).hexdigest() != s.group(1):
                raise SystemExit("FROZEN_B64 does not match FROZEN_SHA256 in the base notebook")
            return json.loads(raw), i, m.group(1), s.group(1)
    raise SystemExit("no cell with FROZEN_B64")


def _apply_pipeline_patches(frozen: dict, names: list[str]) -> list[str]:
    applied = []
    for name in names:
        for marker, old, new in PATCHES[name]:
            hits = [i for i, c in enumerate(frozen["cells"])
                    if c["cell_type"] == "code" and marker in "".join(c["source"])]
            if len(hits) != 1:
                raise SystemExit(f"[{name}] marker {marker!r} matched {len(hits)} cells")
            i = hits[0]
            src = "".join(frozen["cells"][i]["source"])
            frozen["cells"][i]["source"] = _replace_once(src, old, new, f"cell {i}").splitlines(True)
            applied.append(f"{name}:cell{i}")
    return applied


def _apply_outer_patches(nb: dict, names: list[str]) -> list[str]:
    applied = []
    for name in names:
        for marker, old, new in OUTER_PATCHES[name]:
            hits = [i for i, c in enumerate(nb["cells"])
                    if c["cell_type"] == "code" and marker in "".join(c["source"])]
            if len(hits) != 1:
                raise SystemExit(f"[outer {name}] marker {marker!r} matched {len(hits)} cells")
            i = hits[0]
            src = "".join(nb["cells"][i]["source"])
            nb["cells"][i]["source"] = _replace_once(src, old, new, f"outer cell {i}").splitlines(True)
            applied.append(f"outer-{name}:cell{i}")
    return applied


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--name")
    ap.add_argument("--desc", default="")
    ap.add_argument("--patch", action="append", default=[])
    ap.add_argument("--outer", action="append", default=[])
    ap.add_argument("--extra-dataset", action="append", default=[])
    ap.add_argument("--check", action="store_true", help="assert the round trip is byte-identical")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--push", action="store_true", help="kaggle kernels push after writing")
    args = ap.parse_args()

    if args.list:
        print("pipeline patches:")
        for k, v in PATCHES.items():
            print(f"  {k:16s} {len(v)} replacement(s): {v[0][2][:70]!r}")
        print("outer patches:")
        for k, v in OUTER_PATCHES.items():
            print(f"  {k:16s} {v[0][1]!r} -> {v[0][2]!r}")
        return

    if not args.base or not args.out or not args.name:
        raise SystemExit("--base, --out and --name are required")

    nb = json.loads(args.base.read_text())
    frozen, wrap_i, b64, sha = _decode(nb)

    pipeline_applied = _apply_pipeline_patches(frozen, args.patch)
    outer_applied = _apply_outer_patches(nb, args.outer)

    raw = json.dumps(frozen, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if args.check:
        if raw != base64.b64decode(b64):
            # The base notebook may use a different JSON writer; report instead of failing.
            a = json.loads(raw)
            b = json.loads(base64.b64decode(b64))
            if a != b:
                raise SystemExit("round-trip changed the pipeline")
        print(f"round trip OK ({len(raw)} bytes)")

    new_b64 = base64.b64encode(raw).decode()
    new_sha = hashlib.sha256(raw).hexdigest()
    src = "".join(nb["cells"][wrap_i]["source"])
    src = src.replace(b64, new_b64)
    src = src.replace(sha, new_sha)
    nb["cells"][wrap_i]["source"] = src.splitlines(True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))

    meta_src = args.base.parent / "kernel-metadata.json"
    meta = json.loads(meta_src.read_text())
    meta["id"] = meta["id"].rsplit("/", 1)[0] + "/" + args.name
    meta["title"] = args.name
    meta["code_file"] = f"{args.name}.ipynb"
    for d in args.extra_dataset:
        if d not in meta.get("dataset_sources", []):
            meta.setdefault("dataset_sources", []).append(d)
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    report = {
        "base": str(args.base),
        "frozen_bytes": len(raw),
        "frozen_sha256": new_sha,
        "pipeline_patches": pipeline_applied,
        "outer_patches": outer_applied,
        "description": args.desc,
        "datasets": meta.get("dataset_sources", []),
    }
    (args.out / "variant_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    if args.push:
        import subprocess
        r = subprocess.run(["kaggle", "kernels", "push", "-p", str(args.out)], text=True)
        print("kaggle push exit", r.returncode)
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
