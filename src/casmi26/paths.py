"""Repository paths shared by local scripts.

All paths are resolved from this file, so the checkout can be moved without
editing code. Kaggle notebooks intentionally keep using /kaggle/input because
that is where the competition mounts the data at runtime.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = REPO_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
DERIVED_DATA_DIR = DATA_DIR / "derived"

NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
PIPELINES_DIR = REPO_ROOT / "pipelines"
SCRIPTS_DIR = REPO_ROOT / "scripts"
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
EXTERNAL_DIR = REPO_ROOT / "external"
AUDITS_DIR = REPO_ROOT / "audits"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
ARCHIVE_DIR = REPO_ROOT / "archive"

TRAIN_PATH = RAW_DATA_DIR / "train.parquet"
TEST_PATH = RAW_DATA_DIR / "test.parquet"
SAMPLE_SUBMISSION_PATH = RAW_DATA_DIR / "sample_submission.csv"

CURRENT_NOTEBOOK = NOTEBOOKS_DIR / "casmi26-v75-grandmaster-ensemble"
BASE_NOTEBOOK = NOTEBOOKS_DIR / "casmi26-v74-silver0532"

KAGGLE_COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
CURRENT_KERNEL = "ravisinghiitbhu/casmi26-v75-grandmaster-ensemble"


def ensure_repo_on_path() -> None:
    """Make ``import casmi26`` work when running a script from the checkout."""
    import sys

    src = str(REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
