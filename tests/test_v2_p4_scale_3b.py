"""Config pinning, 3B tokenizer alignment, BF16 pilot, and reproducibility tests for v2-P4."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from toolfit.infer import load_model_config
from toolfit.train import TrainConfig

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_v2_p4_scale_3b as p4_runner  # noqa: E402


@pytest.mark.requires_tokenizer(scale="both")
def test_p4_configs_pinned_and_tokenizer_alignment() -> None:
    mcfg = load_model_config(ROOT / "configs" / "model_3b_v2.yaml")
    assert mcfg["model_id"] == "Qwen/Qwen2.5-3B-Instruct"
    assert len(mcfg["revision"]) == 40
    assert mcfg["dtype"] == "bfloat16"

    tcfg = TrainConfig.from_yaml(ROOT / "configs" / "train_3b_v2.yaml")
    assert tcfg.effective_batch_size == 12
    assert tcfg.micro_batch_size == 1
    assert tcfg.grad_accum_steps == 12
    assert tcfg.gradient_checkpointing is True

    audit = p4_runner.audit_3b_tokenizer_alignment(ROOT)
    for key in ("smix_orig", "smix_posonly", "smix_balanced"):
        assert audit["train_checks"][key]["supervised_tokens_per_epoch"] == 6175
        assert audit["train_checks"][key]["max_input_tokens"] <= 768


@pytest.mark.requires_runs
def test_p4_bf16_pilot_passed() -> None:
    pilot_path = ROOT / "runs" / "v2_p4" / "pilot_bf16_5step" / "train_summary.json"
    assert pilot_path.exists(), "Run scripts/run_v2_p4_scale_3b.py --phase pilot first"
    pts = json.loads(pilot_path.read_text(encoding="utf-8"))
    assert pts["steps_completed"] == 5
    assert (pts.get("lora_b_l2_norm") or 0.0) > 0.0
    assert float(pts["peak_vram_mib"]) < 10800.0


@pytest.mark.requires_runs
def test_p4_runs_and_reproducibility() -> None:
    summary_path = ROOT / "runs" / "v2_p4" / "v2_p4_summary.json"
    assert summary_path.exists(), "Run scripts/run_v2_p4_scale_3b.py --phase all first"

    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    recomputed = p4_runner.recompute_v2_p4_summary(ROOT)
    assert saved == recomputed

    assert len(saved["scale_comparison_table"]) == 14
    for rcp in ("smix_orig", "smix_posonly", "smix_balanced"):
        for sd in (17, 42):
            ts = saved["lora_train_summaries"][f"lora_3b_{rcp}_seed{sd}"]
            assert ts["steps_completed"] == 150
            assert ts["total_supervised_tokens"] == 30875
            assert (ts["lora_b_l2_norm"] or 0.0) > 0.0

    for sp in ("test_main", "test_id", "test_ood", "confirm_v2"):
        b = saved["paired_bootstraps"][sp]
        assert "q1_lora_1.5b_balanced_vs_base_3b_6shot" in b
        assert "q3_3b_balanced_vs_orig" in b
        assert "q4_lora_3b_vs_1.5b_smix_balanced" in b
