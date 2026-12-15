#!/usr/bin/env python3
"""One entry point for the CASMI26 Kaggle loop.

Commands
--------
    python scripts/kaggle_workflow.py push
    python scripts/kaggle_workflow.py status
    python scripts/kaggle_workflow.py watch --download
    python scripts/kaggle_workflow.py output
    python scripts/kaggle_workflow.py submit-code --kernel ravisinghiitbhu/casmi26-v75-grandmaster-ensemble
    python scripts/kaggle_workflow.py submit artifacts/kaggle/casmi26-v48-submit/submission.csv

``submit-code`` is the kernels-only path used by this competition; it submits a
notebook version and the output file name that version produces. ``push``
records the returned kernel version under ``artifacts/kaggle/<slug>/`` so the
submission step does not have to guess it. ``submit`` remains for CSV
competitions.

The defaults point at the active submission kernel (``casmi26-v75-grandmaster-ensemble``).
Every command accepts ``--kernel`` so an archived or experimental kernel can be
driven without editing the script.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi26 import paths  # noqa: E402

KAGGLE_BIN = os.environ.get("KAGGLE_BIN") or shutil.which("kaggle") or "/opt/miniconda3/bin/kaggle"
DEFAULT_KERNEL = paths.CURRENT_KERNEL
DEFAULT_KERNEL_DIR = paths.CURRENT_NOTEBOOK
DEFAULT_OUTPUT_ROOT = paths.ARTIFACTS_DIR / "kaggle"
COMPETITION = paths.KAGGLE_COMPETITION

DONE_STATES = ("COMPLETE", "ERROR", "CANCEL", "CANCELLED")


def kaggle(*args: str, check: bool = True, capture_output: bool = False) -> subprocess.CompletedProcess[str]:
    if not Path(KAGGLE_BIN).exists() and shutil.which(KAGGLE_BIN) is None:
        raise SystemExit("kaggle CLI not found; set KAGGLE_BIN or install kaggle")
    command = [KAGGLE_BIN, *args]
    return subprocess.run(command, text=True, check=check, capture_output=capture_output)


def resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def display(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def kernel_slug(kernel: str) -> str:
    return kernel.rsplit("/", 1)[-1]


def default_output_dir(kernel: str) -> Path:
    return DEFAULT_OUTPUT_ROOT / kernel_slug(kernel)


def version_file(kernel: str) -> Path:
    return default_output_dir(kernel) / "kernel_version.txt"


def recorded_version(kernel: str) -> int | None:
    path = version_file(kernel)
    if not path.is_file():
        return None
    text = path.read_text().strip()
    return int(text) if text else None


def command_push(args: argparse.Namespace) -> None:
    folder = resolve(args.path)
    metadata = folder / "kernel-metadata.json"
    if not metadata.is_file():
        raise SystemExit(f"missing {metadata}")
    meta = json.loads(metadata.read_text())
    kernel = meta.get("id")
    if not kernel:
        raise SystemExit(f"{metadata} has no kernel id")
    print(f"pushing {display(folder)} ({kernel})")
    result = subprocess.run(
        [KAGGLE_BIN, "kernels", "push", "-p", str(folder)],
        text=True,
        capture_output=True,
    )
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    if result.returncode:
        raise SystemExit(f"kernel push failed with exit code {result.returncode}")
    match = re.search(r"Kernel version\s+(\d+)", result.stdout + "\n" + result.stderr, re.I)
    if match:
        version = int(match.group(1))
        destination = version_file(kernel)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(f"{version}\n")
        print(f"recorded kernel version {version} -> {display(destination)}")
    else:
        print("warning: could not parse the kernel version from the push output")


def command_status(args: argparse.Namespace) -> None:
    kaggle("kernels", "status", args.kernel)


def command_output(args: argparse.Namespace) -> None:
    destination = resolve(args.dir) if args.dir else default_output_dir(args.kernel)
    destination.mkdir(parents=True, exist_ok=True)
    print(f"downloading {args.kernel} -> {display(destination)}")
    kaggle("kernels", "output", args.kernel, "-p", str(destination))
    submission = destination / "submission.csv"
    if submission.is_file():
        print(f"submission: {submission}")


def command_submit(args: argparse.Namespace) -> None:
    submission = resolve(args.file)
    if not submission.is_file():
        raise SystemExit(f"submission not found: {submission}")
    print(f"submitting {display(submission)}")
    kaggle(
        "competitions",
        "submit",
        "-c",
        args.competition,
        "-f",
        str(submission),
        "-m",
        args.message,
    )


def command_submit_code(args: argparse.Namespace) -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi

    version = args.version if args.version is not None else recorded_version(args.kernel)
    if version is None:
        raise SystemExit(
            f"kernel version for {args.kernel} is unknown; run `push` first or pass --version"
        )
    api = KaggleApi()
    api.authenticate()
    print(
        f"submitting code: {args.kernel} version {version}, "
        f"output {args.file}, competition {args.competition}"
    )
    receipt = api.competition_submit_code(
        args.file,
        args.message,
        competition=args.competition,
        kernel=args.kernel,
        kernel_version=version,
        quiet=False,
    )
    destination = default_output_dir(args.kernel) / "code_submission_receipt.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            {
                "kernel": args.kernel,
                "version": version,
                "file": args.file,
                "competition": args.competition,
                "message": args.message,
                "response": str(receipt),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"receipt -> {display(destination)}")
    print(receipt)


def command_watch(args: argparse.Namespace) -> None:
    deadline = time.monotonic() + args.timeout
    while True:
        result = kaggle("kernels", "status", args.kernel, check=False, capture_output=True)
        line = (result.stdout or result.stderr or "").strip()
        print(line, flush=True)
        upper = line.upper()
        if any(state in upper for state in DONE_STATES):
            if "ERROR" in upper or "CANCEL" in upper:
                raise SystemExit(1)
            break
        if time.monotonic() >= deadline:
            raise SystemExit(f"timed out after {args.timeout}s")
        time.sleep(args.interval)

    destination = resolve(args.dir) if args.dir else default_output_dir(args.kernel)
    if args.download:
        destination.mkdir(parents=True, exist_ok=True)
        kaggle("kernels", "output", args.kernel, "-p", str(destination))
        submission = destination / "submission.csv"
        print(f"downloaded -> {display(destination)}")
        if submission.is_file():
            print(f"submission: {submission}")

    if args.submit_code:
        command_submit_code(
            argparse.Namespace(
                kernel=args.kernel,
                version=args.version,
                file=args.file or "submission.csv",
                competition=args.competition,
                message=args.message,
            )
        )
    elif args.submit:
        submission = Path(args.file) if args.file else destination / "submission.csv"
        if not submission.is_file():
            raise SystemExit(f"cannot submit; file not found: {submission}")
        command_submit(
            argparse.Namespace(
                file=str(submission),
                competition=args.competition,
                message=args.message,
            )
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    push = sub.add_parser("push", help="upload a kernel folder")
    push.add_argument("--path", default=str(DEFAULT_KERNEL_DIR), help="kernel folder (default: active submission)")
    push.set_defaults(func=command_push)

    status = sub.add_parser("status", help="show kernel status")
    status.add_argument("--kernel", default=DEFAULT_KERNEL)
    status.set_defaults(func=command_status)

    output = sub.add_parser("output", help="download kernel output")
    output.add_argument("--kernel", default=DEFAULT_KERNEL)
    output.add_argument("--dir", help="destination (default: artifacts/kaggle/<slug>)")
    output.set_defaults(func=command_output)

    submit = sub.add_parser("submit", help="submit a CSV to the competition")
    submit.add_argument("file", help="submission CSV")
    submit.add_argument("--competition", default=COMPETITION)
    submit.add_argument("--message", default="casmi26-v75-grandmaster-ensemble")
    submit.set_defaults(func=command_submit)

    submit_code = sub.add_parser(
        "submit-code", help="submit a notebook version to a kernels-only competition"
    )
    submit_code.add_argument("--kernel", default=DEFAULT_KERNEL)
    submit_code.add_argument("--version", type=int, help="kernel version (default: recorded by push)")
    submit_code.add_argument("--file", default="submission.csv", help="output file produced by the kernel")
    submit_code.add_argument("--competition", default=COMPETITION)
    submit_code.add_argument("--message", default="casmi26-v75-grandmaster-ensemble")
    submit_code.set_defaults(func=command_submit_code)

    watch = sub.add_parser("watch", help="poll until the kernel finishes, then optionally download/submit")
    watch.add_argument("--kernel", default=DEFAULT_KERNEL)
    watch.add_argument("--interval", type=int, default=60, help="seconds between checks (default: 60)")
    watch.add_argument("--timeout", type=int, default=7200, help="maximum wait in seconds (default: 7200)")
    watch.add_argument("--dir", help="download destination")
    watch.add_argument("--download", dest="download", action="store_true", default=True)
    watch.add_argument("--no-download", dest="download", action="store_false")
    watch.add_argument("--submit", action="store_true", help="submit the downloaded CSV (CSV competitions)")
    watch.add_argument("--submit-code", dest="submit_code", action="store_true",
                       help="submit the notebook version (kernels-only competitions)")
    watch.add_argument("--version", type=int, help="kernel version for --submit-code")
    watch.add_argument("--file", help="CSV to submit, or output file name for --submit-code")
    watch.add_argument("--competition", default=COMPETITION)
    watch.add_argument("--message", default="casmi26-v75-grandmaster-ensemble")
    watch.set_defaults(func=command_watch)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
