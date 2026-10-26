#!/usr/bin/env python3
"""One entry point for the CASMI26 Kaggle loop.

Commands
--------
    python scripts/kaggle_workflow.py push
    python scripts/kaggle_workflow.py status
    python scripts/kaggle_workflow.py watch --download
    python scripts/kaggle_workflow.py output
    python scripts/kaggle_workflow.py submit artifacts/kaggle/casmi26-v46-submit/submission.csv

The defaults point at the active submission kernel (``casmi26-v46-submit``).
Every command accepts ``--kernel`` so an archived or experimental kernel can be
driven without editing the script.
"""
from __future__ import annotations

import argparse
import os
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


def kaggle(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    if not Path(KAGGLE_BIN).exists() and shutil.which(KAGGLE_BIN) is None:
        raise SystemExit("kaggle CLI not found; set KAGGLE_BIN or install kaggle")
    command = [KAGGLE_BIN, *args]
    return subprocess.run(command, text=True, check=check)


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


def command_push(args: argparse.Namespace) -> None:
    folder = resolve(args.path)
    metadata = folder / "kernel-metadata.json"
    if not metadata.is_file():
        raise SystemExit(f"missing {metadata}")
    print(f"pushing {display(folder)}")
    kaggle("kernels", "push", "-p", str(folder))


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


def command_watch(args: argparse.Namespace) -> None:
    deadline = time.monotonic() + args.timeout
    while True:
        result = kaggle("kernels", "status", args.kernel, check=False)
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

    if args.submit:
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
    submit.add_argument("--message", default="casmi26-v46-submit")
    submit.set_defaults(func=command_submit)

    watch = sub.add_parser("watch", help="poll until the kernel finishes, then optionally download/submit")
    watch.add_argument("--kernel", default=DEFAULT_KERNEL)
    watch.add_argument("--interval", type=int, default=60, help="seconds between checks (default: 60)")
    watch.add_argument("--timeout", type=int, default=7200, help="maximum wait in seconds (default: 7200)")
    watch.add_argument("--dir", help="download destination")
    watch.add_argument("--download", dest="download", action="store_true", default=True)
    watch.add_argument("--no-download", dest="download", action="store_false")
    watch.add_argument("--submit", action="store_true", help="submit after the output is downloaded")
    watch.add_argument("--file", help="CSV to submit (default: <dir>/submission.csv)")
    watch.add_argument("--competition", default=COMPETITION)
    watch.add_argument("--message", default="casmi26-v46-submit")
    watch.set_defaults(func=command_watch)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
