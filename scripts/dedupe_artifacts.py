#!/usr/bin/env python3
"""Find exact duplicate data files and replace them with hard links.

The workspace accumulated multiple copies of the same multi-gigabyte arrays
(validation matrices, spectra caches, embeddings). Hard linking preserves every
historical path while storing the bytes once.

Usage:
    python scripts/dedupe_artifacts.py            # report only
    python scripts/dedupe_artifacts.py --apply    # create the links
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_SUFFIXES = {
    ".npy", ".npz", ".parquet", ".pt", ".pth", ".ckpt", ".pkl", ".pickle",
    ".zip", ".tar", ".gz", ".tgz", ".h5", ".safetensors",
}
EXCLUDED_PARTS = {
    ".git", ".venv-formula", ".venv-generation", "__pycache__", ".pytest_cache",
    "external",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(32 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_score(path: Path) -> tuple[int, int, str]:
    """Lower is better. Keep canonical copies in stable, top-level locations."""
    text = path.as_posix()
    score = 0
    if path.parts[0] in {"data", "benchmarks"}:
        score -= 100
    if text.startswith("audits/2026-10-21-v480-validation/matrix/inputs/"):
        score -= 90
    if text.startswith("archive/runtime/work/"):
        score -= 85
    if "external_reference_" in text and "audits/2026-10-26-v45-smoke/" in text:
        score -= 80
    if text.startswith("experiments/dreams_v1/"):
        score -= 70
    if "archive/kaggle_runs" in text:
        score += 60
    if "matched_validation_preflight" in text:
        score += 50
    if "download/matrix" in text:
        score += 40
    if "test_v850_output" in text:
        score += 30
    return score, len(path.parts), text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="replace duplicates with hard links")
    parser.add_argument("--min-size", type=int, default=10_000_000, help="minimum file size in bytes")
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "dedupe-report.json")
    args = parser.parse_args()

    candidates: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDED_PARTS]
        for name in filenames:
            path = Path(dirpath) / name
            if path.suffix.lower() not in DATA_SUFFIXES:
                continue
            try:
                if path.stat().st_size < args.min_size:
                    continue
            except OSError:
                continue
            candidates.append(path)

    by_size: dict[int, list[Path]] = defaultdict(list)
    for path in candidates:
        by_size[path.stat().st_size].append(path)

    groups: list[dict] = []
    for size, paths in sorted(by_size.items()):
        if len(paths) < 2:
            continue
        by_hash: dict[str, list[Path]] = defaultdict(list)
        for path in paths:
            by_hash[sha256(path)].append(path)
        for digest, duplicates in by_hash.items():
            if len(duplicates) < 2:
                continue
            duplicates.sort(key=canonical_score)
            groups.append(
                {
                    "sha256": digest,
                    "size": size,
                    "wasted_bytes": size * (len(duplicates) - 1),
                    "paths": [p.relative_to(ROOT).as_posix() for p in duplicates],
                }
            )

    groups.sort(key=lambda item: item["wasted_bytes"], reverse=True)
    total = sum(item["wasted_bytes"] for item in groups)
    print(f"scanned {len(candidates)} data files")
    print(f"found {len(groups)} duplicate groups, {total / 1e9:.2f} GB reclaimable")

    for group in groups:
        print(f"  {group['wasted_bytes'] / 1e9:7.2f} GB  x{len(group['paths'])}  {group['size'] / 1e6:8.0f} MB")
        print(f"      keep: {group['paths'][0]}")

    report = {
        "scanned_files": len(candidates),
        "duplicate_groups": groups,
        "reclaimable_bytes": total,
        "applied": args.apply,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")

    if not args.apply:
        print(f"\nreport: {args.report.relative_to(ROOT)} (dry run; pass --apply to link)")
        return 0

    linked = 0
    for group in groups:
        canonical = ROOT / group["paths"][0]
        for relative in group["paths"][1:]:
            duplicate = ROOT / relative
            if duplicate.stat().st_ino == canonical.stat().st_ino:
                continue
            if sha256(duplicate) != group["sha256"]:
                print(f"  skipped changed file: {relative}", file=sys.stderr)
                continue
            duplicate.unlink()
            os.link(canonical, duplicate)
            linked += 1

    print(f"\nlinked {linked} duplicate files")
    print(f"report: {args.report.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
