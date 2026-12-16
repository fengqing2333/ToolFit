"""Frozen invariant, budget equality, and reproducibility tests for v2-P3 fixed-step scaling."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_v2_p3_fixed_step_scaling as p3_runner  # noqa: E402


def test_p3_historical_frozen_invariants_and_nested_subsets() -> None:
    shas = p3_runner.verify_all_prior_frozen_invariants(ROOT)
    assert set(shas.keys()) == {"v1", "v2_stress", "v2_ablation", "v2_m2_1_pos", "v2_p0", "v2_p1"}


@pytest.mark.requires_runs
def test_p3_runs_budgets_and_reproducibility() -> None:
    summary_path = ROOT / "runs" / "v2_p3" / "v2_p3_summary.json"
    assert summary_path.exists(), "Run scripts/run_v2_p3_fixed_step_scaling.py --phase all first"

    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    recomputed = p3_runner.recompute_v2_p3_summary(ROOT)
    assert saved == recomputed

    assert len(saved["run_compute"]) == 30
    assert len(saved["scaling_table"]) == 18  # 2 regimes x 3 scales x 3 recipes

    for row in saved["scaling_table"]:
        reg = row["regime"]
        n_sz = row["scale_n"]
        m = row["mean_2seed"]
        if reg == "fixed_150steps":
            assert m["steps_completed"] == 150.0
            exp_ep = {120: 15.0, 240: 7.5, 360: 5.0}[n_sz]
            assert m["exposure_epochs"] == exp_ep
        else:
            exp_st = {120: 50.0, 240: 100.0, 360: 150.0}[n_sz]
            assert m["steps_completed"] == exp_st
            assert m["exposure_epochs"] == 5.0
        assert m["total_input_tokens"] > 0
        assert m["total_supervised_tokens"] > 0


@pytest.mark.requires_runs
def test_p3_bootstrap_contrasts_complete() -> None:
    summary_path = ROOT / "runs" / "v2_p3" / "v2_p3_summary.json"
    assert summary_path.exists(), "Run scripts/run_v2_p3_fixed_step_scaling.py --phase all first"
    saved = json.loads(summary_path.read_text(encoding="utf-8"))

    for grp in ("pure_coverage_fixed150", "pure_repetition_150st_vs_5ep", "cross_recipe"):
        for sp in ("test_main", "test_id", "test_ood", "confirm_v2"):
            block = saved["bootstraps"][grp][sp]
            assert len(block) > 0
            for pair_res in block.values():
                for scheme in ("group_swap_block", "group_ancestor_merged"):
                    ci = pair_res[scheme]
                    assert ci["ci95_low"] <= ci["ci95_high"]
