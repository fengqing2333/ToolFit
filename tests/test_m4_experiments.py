"""Verification tests for completed v1-M4 formal runs and aligned predictions."""

from __future__ import annotations

import json
import math
import pytest

from pathlib import Path

from toolfit.schema import compute_file_sha256, load_samples_jsonl
from toolfit.scorer import score_prediction, summarize_scores

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "v1"
RUN_ROOT = REPO_ROOT / "runs" / "v1_m4_formal"


@pytest.mark.requires_runs
def test_m4_all_four_training_runs_complete_and_token_matched() -> None:
    manifest_path = RUN_ROOT / "m4_manifest.json"
    assert manifest_path.exists(), f"Missing {manifest_path}; run scripts/run_v1_experiments.py"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    summaries = manifest["train_summaries"]
    expected_runs = ("s1_seed17", "s1_seed42", "s2_seed17", "s2_seed42")
    assert set(summaries.keys()) == set(expected_runs)

    step_tokens_by_run: dict[str, list[int]] = {}
    for run_name in expected_runs:
        sm = summaries[run_name]
        assert sm["steps_completed"] == 150
        run_dir = RUN_ROOT / f"train_{run_name}"
        adapter_file = run_dir / "adapter" / "adapter_model.safetensors"
        assert adapter_file.exists()
        assert compute_file_sha256(adapter_file) == sm["adapter_sha256"]

        steps_rows = [
            json.loads(line)
            for line in (run_dir / "train_steps.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(steps_rows) == 150
        for row in steps_rows:
            assert math.isfinite(row["loss"])
            assert math.isfinite(row["action_token_loss"])
            assert math.isfinite(row["grad_norm"])
        step_tokens_by_run[run_name] = [int(r["valid_tokens"]) for r in steps_rows]

    for seed in (17, 42):
        k1, k2 = f"s1_seed{seed}", f"s2_seed{seed}"
        assert summaries[k1]["total_supervised_tokens"] == summaries[k2]["total_supervised_tokens"]
        assert step_tokens_by_run[k1] == step_tokens_by_run[k2]


@pytest.mark.requires_runs
def test_m4_predictions_complete_aligned_and_reproducible() -> None:
    manifest = json.loads((RUN_ROOT / "m4_manifest.json").read_text(encoding="utf-8"))

    dev_samples = load_samples_jsonl(DATA_DIR / "dev.jsonl")
    test_main = load_samples_jsonl(DATA_DIR / "test_main.jsonl")
    test_chal = load_samples_jsonl(DATA_DIR / "test_challenge_double_missing.jsonl")
    split_samples = {
        "dev": dev_samples,
        "test_main": test_main,
        "challenge_double_missing": test_chal,
    }

    expected_configs = (
        "base_normal",
        "base_strong",
        "s1_seed17",
        "s1_seed42",
        "s2_seed17",
        "s2_seed42",
        "request_only_rule",
        "tools_only_rule",
        "lexical_matcher",
    )
    assert set(manifest["prediction_files"].keys()) == set(expected_configs)
    assert set(manifest["scores"].keys()) == set(expected_configs)

    for cfg_name in expected_configs:
        for split_name, samples in split_samples.items():
            meta = manifest["prediction_files"][cfg_name][split_name]
            pred_path = REPO_ROOT / meta["path"]
            assert pred_path.exists()
            assert compute_file_sha256(pred_path) == meta["sha256"]

            rows = [
                json.loads(line)
                for line in pred_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            assert len(rows) == len(samples)
            assert [r["sample_id"] for r in rows] == [s.sample_id for s in samples]
            assert all(r["error"] is None for r in rows)
            assert all(r["raw_output"] is not None for r in rows)

            # Verify exact score reproducibility from raw prediction JSONL.
            row_map = {r["sample_id"]: r for r in rows}
            recomputed = summarize_scores(
                [score_prediction(s, row_map[s.sample_id]["raw_output"]) for s in samples]
            )
            assert recomputed == manifest["scores"][cfg_name][split_name]
