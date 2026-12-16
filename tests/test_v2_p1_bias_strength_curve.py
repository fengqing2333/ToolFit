"""Frozen invariant, monotonic nesting, S2 linkage, and reproducibility tests for v2-P1."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from toolfit.bias_curve import (
    BIAS_LADDER_LEVELS,
    EXPECTED_MISSING_ARG_SLOTS,
    FORWARD_NESTED_LEVELS,
)
from toolfit.position_study import target_slot_counts
from toolfit.schema import compute_file_sha256, load_samples_jsonl

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_v2_p1_bias_strength_curve as p1_runner  # noqa: E402


def test_p1_historical_frozen_invariants() -> None:
    shas = p1_runner.verify_all_prior_frozen_invariants(ROOT)
    assert set(shas.keys()) == {"v1", "v2_stress", "v2_ablation", "v2_m2_1_pos", "v2_p0"}
    assert "train_smix_balanced.jsonl" in shas["v2_m2_1_pos"]
    assert "fewshot_exemplars.json" in shas["v2_p0"]


def test_p1_bias_ladder_manifest_nesting_and_linkage() -> None:
    p1_dir = ROOT / "data" / "v2" / "p1"
    manifest_path = p1_dir / "manifest.json"
    assert manifest_path.exists(), "Run scripts/run_v2_p1_bias_strength_curve.py --phase build first"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["schema_version"] == "v2_p1_bias_ladder_manifest_1.0"
    assert manifest["audit"]["nesting_verified"] is True
    assert manifest["audit"]["forward_moved_sample_counts"] == {
        "bias_0": 0,
        "bias_20": 30,
        "bias_40": 60,
        "bias_60": 90,
        "bias_80": 120,
        "bias_100": 150,
    }
    assert manifest["audit"]["reverse_bias_moved_sample_count"] == 150

    # Verify every frozen P1 file SHA256, exact slot vectors, and token budgets
    base_samps = load_samples_jsonl(ROOT / "data" / "v2" / "m2_1_pos" / "train_smix_balanced.jsonl")
    assert manifest["bias_0_reused_source"]["sha256"] == compute_file_sha256(
        ROOT / "data" / "v2" / "m2_1_pos" / "train_smix_balanced.jsonl"
    )
    loaded: dict[str, list] = {"bias_0": base_samps}

    for lvl in p1_runner.NEW_BIAS_LEVELS:
        fname = f"train_{lvl}.jsonl"
        fpath = p1_dir / fname
        assert compute_file_sha256(fpath) == manifest["files"][fname]["sha256"]
        samps = load_samples_jsonl(fpath)
        assert len(samps) == 360
        assert target_slot_counts(samps, "callable") == [30, 30, 30, 30]
        assert target_slot_counts(samps, "missing_arg") == EXPECTED_MISSING_ARG_SLOTS[lvl]
        loaded[lvl] = samps

    for lvl in BIAS_LADDER_LEVELS:
        chk = manifest["audit"]["paired_token_checks"][lvl]
        assert chk["pairs_verified"] == 360
        assert chk["supervised_tokens_per_epoch"] == 6175
        assert chk["max_input_tokens"] <= 768
        assert chk["s2_shared_table_units"] == 60

    # Independently re-verify strict monotonic nesting directly from frozen JSONLs
    base_tables = {s.sample_id: s.tool_table.tool_names() for s in base_samps}
    prev_moved: dict[str, tuple[str, ...]] = {}
    for idx_m, lvl in enumerate(FORWARD_NESTED_LEVELS):
        cur_moved = {
            s.sample_id: s.tool_table.tool_names()
            for s in loaded[lvl]
            if s.tool_table.tool_names() != base_tables[s.sample_id]
        }
        assert len(cur_moved) == 30 * idx_m
        for sid, tbl in prev_moved.items():
            assert cur_moved.get(sid) == tbl
        prev_moved = cur_moved


@pytest.mark.requires_runs
def test_p1_runs_and_reproducibility() -> None:
    summary_path = ROOT / "runs" / "v2_p1" / "v2_p1_summary.json"
    assert summary_path.exists(), "Run scripts/run_v2_p1_bias_strength_curve.py --phase all first"

    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    recomputed = p1_runner.recompute_v2_p1_summary(ROOT)
    assert saved == recomputed

    assert len(saved["curve_table"]) == 8
    assert [r["level"] for r in saved["curve_table"]] == list(BIAS_LADDER_LEVELS) + ["smix_orig_ref"]
    for lvl in BIAS_LADDER_LEVELS:
        for sd in (17, 42):
            ts = saved["train_summaries"][f"{lvl}_seed{sd}"]
            assert ts["steps_completed"] == 150
            assert ts["total_supervised_tokens"] == 30875
