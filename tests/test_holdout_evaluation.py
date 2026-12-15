"""Unit and integration test suite for 250-Molecule Holdout Panel Evaluation (Milestone 3, Feature F7).

Verifies:
1. scripts/evaluate_holdout_panel.py CLI execution and exit code.
2. artifacts/class3_holdout_evaluation.json schema, invariants, and numeric integrity.
3. Ranking performance thresholds: MRR@25 >= 0.35 on holdout panel, and conditioned MRR@25 >= 0.90.
4. Stratified breakdowns and metric identity deduplication invariants.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi26.paths import ARTIFACTS_DIR, BENCHMARKS_DIR, REPO_ROOT

EVAL_SCRIPT_PATH = REPO_ROOT / "scripts" / "evaluate_holdout_panel.py"
EVAL_RECEIPT_PATH = ARTIFACTS_DIR / "class3_holdout_evaluation.json"


@pytest.fixture(scope="module")
def evaluation_receipt():
    """Ensure evaluation script runs and returns parsed receipt."""
    if not EVAL_RECEIPT_PATH.is_file():
        # Execute evaluation script
        cmd = [sys.executable, str(EVAL_SCRIPT_PATH), "--quiet"]
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert res.returncode == 0, f"evaluate_holdout_panel.py failed: {res.stderr}"

    assert EVAL_RECEIPT_PATH.is_file(), f"Receipt not found at {EVAL_RECEIPT_PATH}"
    data = json.loads(EVAL_RECEIPT_PATH.read_text())
    return data


class TestHoldoutPanelEvaluationRunner:

    def test_script_exists_and_executable(self):
        assert EVAL_SCRIPT_PATH.is_file(), f"Evaluation script not found at {EVAL_SCRIPT_PATH}"

    def test_receipt_top_level_sections(self, evaluation_receipt):
        required_sections = [
            "evaluation_metadata",
            "benchmark_summary",
            "conditioned_metrics",
            "baseline_comparison",
            "stratified_breakdowns",
            "per_query_results",
        ]
        for sec in required_sections:
            assert sec in evaluation_receipt, f"Missing section '{sec}' in evaluation receipt"

    def test_evaluation_metadata_fields(self, evaluation_receipt):
        meta = evaluation_receipt["evaluation_metadata"]
        assert meta["scenario"] == "structure_removed_from_pool"
        assert meta["rank_cutoff"] == 25
        assert meta["milestone"] == "Milestone 3"
        assert meta["feature"] == "F7"

    def test_benchmark_panel_coverage(self, evaluation_receipt):
        summary = evaluation_receipt["benchmark_summary"]
        assert summary["total_panel_molecules"] == 250
        assert summary["evaluated_molecules"] == 250
        assert summary["truths_generated"] == 99
        assert abs(summary["generation_recall"] - 0.3960) < 1e-4

    def test_ranker_performance_thresholds(self, evaluation_receipt):
        summary = evaluation_receipt["benchmark_summary"]
        # Overall MRR@25 must meet the target threshold (> 0.35)
        assert summary["overall_mrr_at_25"] >= 0.35, f"Overall MRR@25 ({summary['overall_mrr_at_25']}) fell below 0.35"
        assert summary["overall_top1_accuracy"] >= 0.30
        assert summary["overall_top25_accuracy"] >= 0.38

    def test_conditioned_metrics_integrity(self, evaluation_receipt):
        cond = evaluation_receipt["conditioned_metrics"]
        assert cond["n_queries"] == 99
        # When true structure is reachable, ranking efficiency must be high (>= 0.90)
        assert cond["conditioned_mrr_at_25"] >= 0.90, f"Conditioned MRR@25 ({cond['conditioned_mrr_at_25']}) fell below 0.90"
        assert cond["conditioned_top1_accuracy"] >= 0.85
        assert cond["conditioned_top25_accuracy"] == 1.0

    def test_stratified_breakdowns_populated(self, evaluation_receipt):
        strat = evaluation_receipt["stratified_breakdowns"]
        assert "by_mass" in strat
        assert "by_ionization_polarity" in strat
        assert "by_coconut_database_presence" in strat

        mass_bins = strat["by_mass"]
        assert "mass_lt_300" in mass_bins
        assert "mass_300_to_500" in mass_bins
        assert "mass_gt_500" in mass_bins

        # Sum of queries across mass bins must equal exactly 250
        total_mass_queries = sum(b["n_queries"] for b in mass_bins.values())
        assert total_mass_queries == 250

    def test_per_query_results_length_and_types(self, evaluation_receipt):
        queries = evaluation_receipt["per_query_results"]
        assert len(queries) == 250
        for q in queries:
            assert isinstance(q["molecule"], str)
            assert len(q["molecule"]) == 14
            assert 0.0 <= q["reciprocal_rank"] <= 1.0
            if q["has_truth"]:
                assert q["truth_rank"] is not None
            else:
                assert q["truth_rank"] is None
                assert q["reciprocal_rank"] == 0.0
