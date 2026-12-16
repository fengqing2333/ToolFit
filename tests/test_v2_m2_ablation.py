"""Audit and reproducibility tests for ToolFit v2-M2 ablation datasets and runs."""

from __future__ import annotations

import json
import sys
import pytest

from pathlib import Path

from toolfit.ablation import (
    build_rotation_datasets,
    build_smix_dataset,
    select_nested_scaling_units,
)
from toolfit.schema import load_samples_jsonl

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_v2_m2_ablation  # noqa: E402


def test_v1_frozen_data_invariant_for_m2() -> None:
    shas = run_v2_m2_ablation.verify_v1_frozen_invariant(ROOT)
    assert len(shas) >= 5


def test_rotation_smix_and_nested_scaling_builders() -> None:
    v1_dir = ROOT / "data" / "v1"
    s1 = load_samples_jsonl(v1_dir / "train_s1.jsonl")
    s2 = load_samples_jsonl(v1_dir / "train_s2.jsonl")

    s1_r1, s2_r1, lin1 = build_rotation_datasets(1, v1_lineage_path=v1_dir / "train_pool_lineage.json")
    s1_r2, s2_r2, lin2 = build_rotation_datasets(2, v1_lineage_path=v1_dir / "train_pool_lineage.json")
    assert len(s1_r1) == len(s2_r1) == len(s1_r2) == len(s2_r2) == 360
    assert lin1[0]["X"]["parent_id"] != lin2[0]["X"]["parent_id"]

    smix = build_smix_dataset(s1, s2)
    assert len(smix) == 360
    s1_reqs = {s.user_request for s in s1}
    s2_reqs = {s.user_request for s in s2}
    # Even local units come from S1, odd local units from S2
    even_units = {s.budget_unit_id for s in smix if int(str(s.budget_unit_id).split("_")[1]) % 40 % 2 == 0}
    odd_units = {s.budget_unit_id for s in smix if int(str(s.budget_unit_id).split("_")[1]) % 40 % 2 == 1}
    assert len(even_units) == 60 and len(odd_units) == 60
    assert all(s.user_request in s1_reqs for s in smix if s.budget_unit_id in even_units)
    assert all(s.user_request in s2_reqs for s in smix if s.budget_unit_id in odd_units)

    units = select_nested_scaling_units()
    assert len(units[120]) == 40 and len(units[240]) == 80 and len(units[360]) == 120
    assert set(units[120]).issubset(units[240])
    assert sum(1 for u in units[120] if int(u.split("_")[1]) % 40 % 2 == 0) == 20
    assert sum(1 for u in units[240] if int(u.split("_")[1]) % 40 % 2 == 0) == 40


def test_frozen_ablation_manifest_token_equality_and_zero_leakage() -> None:
    manifest_path = ROOT / "data" / "v2" / "ablation" / "manifest.json"
    assert manifest_path.exists(), "Run scripts/run_v2_m2_ablation.py --phase build first"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 11
    for chk in manifest["audit"]["paired_token_checks"].values():
        assert chk["max_input_tokens_a"] <= 768
        assert chk["max_input_tokens_b"] <= 768
    for overlap in manifest["audit"]["leakage_checks"].values():
        assert overlap["exact_request"] == 0
        assert overlap["skeleton"] == 0
        assert overlap["entity"] == 0


@pytest.mark.requires_runs
def test_v2_m2_runs_budgets_and_reproducibility() -> None:
    summary_path = ROOT / "runs" / "v2_m2_ablation" / "v2_m2_summary.json"
    assert summary_path.exists(), "Run scripts/run_v2_m2_ablation.py first"
    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    recomputed = run_v2_m2_ablation.recompute_v2_m2_summary(ROOT)
    assert saved == recomputed
    assert len(saved["train_summaries"]) == 16  # 4 from v1 + 12 from v2-M2
