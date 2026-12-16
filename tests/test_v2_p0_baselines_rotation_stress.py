"""Frozen invariant, few-shot exemplar, 3x2 rotation, and 5-recipe stress tests for v2-P0."""

from __future__ import annotations

from collections import Counter
import json
import sys
from pathlib import Path

import pytest

from toolfit.domains import TRAIN_DOMAINS
from toolfit.fewshot import select_fewshot_exemplars
from toolfit.schema import load_samples_jsonl

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_v2_p0_baselines_rotation_stress as p0_runner  # noqa: E402


def test_p0_historical_frozen_invariants() -> None:
    shas = p0_runner.verify_all_frozen_invariants(ROOT)
    assert set(shas.keys()) == {"v1", "v2_stress", "v2_ablation", "v2_m2_1_pos"}
    assert "test_main.jsonl" in shas["v1"]
    assert "test_anon_tools.jsonl" in shas["v2_stress"]
    assert "train_smix.jsonl" in shas["v2_ablation"]
    assert "train_smix_balanced.jsonl" in shas["v2_m2_1_pos"]


def test_p0_fewshot_exemplars_balance_leakage_and_tokens() -> None:
    manifest_path = ROOT / "data" / "v2" / "p0" / "fewshot_exemplars.json"
    assert manifest_path.exists(), "Run scripts/run_v2_p0_baselines_rotation_stress.py --phase build first"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["schema_version"] == "v2_p0_fewshot_exemplars_1.0"
    assert manifest["max_context_tokens"] == 4096

    for shot_label, exp_per_cat in (("3shot", 1), ("6shot", 2)):
        exs = manifest["exemplars"][shot_label]
        assert len(exs) == exp_per_cat * 3
        action_counts = Counter(e["expected_action"] for e in exs)
        domain_counts = Counter(e["domain"] for e in exs)
        assert action_counts == {"call": exp_per_cat, "clarify": exp_per_cat, "unavailable": exp_per_cat}
        assert set(domain_counts.keys()) == set(TRAIN_DOMAINS)
        assert all(v == exp_per_cat for v in domain_counts.values())

        # Zero leakage across all 4 eval splits
        for sp_name in ("dev", "test_main", "challenge_double_missing", "confirm_v2"):
            leak = manifest["leakage_audit"][shot_label][sp_name]
            assert all(v == 0 for v in leak.values()), f"Leakage on {shot_label}/{sp_name}: {leak}"
            tok_stats = manifest["token_length_audit"][shot_label][sp_name]
            assert tok_stats["max"] <= 4096

    # Deterministic identity check against select_fewshot_exemplars
    train_s1 = load_samples_jsonl(ROOT / "data" / "v1" / "train_s1.jsonl")
    eval_all = (
        load_samples_jsonl(ROOT / "data" / "v1" / "dev.jsonl")
        + load_samples_jsonl(ROOT / "data" / "v1" / "test_main.jsonl")
        + load_samples_jsonl(ROOT / "data" / "v1" / "test_challenge_double_missing.jsonl")
        + load_samples_jsonl(ROOT / "data" / "v2" / "m2_1_pos" / "confirm_v2.jsonl")
    )
    selected = select_fewshot_exemplars(train_s1, eval_all)
    for shot_label in ("3shot", "6shot"):
        assert [s.sample_id for s in selected[shot_label]] == [
            e["sample_id"] for e in manifest["exemplars"][shot_label]
        ]


@pytest.mark.requires_runs
def test_p0_runs_and_reproducibility() -> None:
    summary_path = ROOT / "runs" / "v2_p0" / "v2_p0_summary.json"
    assert summary_path.exists(), "Run scripts/run_v2_p0_baselines_rotation_stress.py --phase all first"

    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    recomputed = p0_runner.recompute_v2_p0_summary(ROOT)
    assert saved == recomputed

    rot = saved["rotation_3x2_analysis"]
    assert len(rot["train_summaries"]) == 12
    assert len(rot["per_cell"]) == 6
    for run_name, exp_tok in (
        ("s1_rot1_seed42", 31010),
        ("s2_rot1_seed42", 31010),
        ("s1_rot2_seed42", 30905),
        ("s2_rot2_seed42", 30905),
    ):
        ts = rot["train_summaries"][run_name]
        assert ts["steps_completed"] == 150
        assert ts["total_supervised_tokens"] == exp_tok

    stress = saved["stress_5recipe_analysis"]
    assert set(stress["recipe_means"].keys()) == {
        "base_normal",
        "base_strong",
        "s1_mean",
        "s2_mean",
        "smix_orig_mean",
        "smix_posonly_mean",
        "smix_balanced_mean",
    }
    for cfg in p0_runner.ALL_STRESS_CONFIGS:
        assert set(stress["summaries"][cfg].keys()) == {
            "orig",
            "anon_tools",
            "order_p0",
            "order_p1",
            "order_p2",
            "hard_distractor",
        }
