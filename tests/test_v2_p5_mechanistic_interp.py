"""Span localization, Logit Lens consistency, and reproducibility tests for v2-P5."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from transformers import AutoTokenizer

from toolfit.infer import load_model_config
from toolfit.mech_interp import REGION_KEYS, SLOT_KEYS, locate_prompt_region_spans
from toolfit.schema import load_samples_jsonl

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_v2_p5_mechanistic_interp as p5_runner  # noqa: E402


@pytest.mark.requires_tokenizer
def test_p5_region_span_localization_accuracy() -> None:
    mcfg = load_model_config(ROOT / "configs" / "model_v1.yaml")
    tok = AutoTokenizer.from_pretrained(mcfg["model_id"], revision=mcfg["revision"], local_files_only=True)
    pos1 = load_samples_jsonl(ROOT / "data" / "v2" / "m2_1_pos" / "test_main_pos_1.jsonl")
    tgt_map = {s.group_id: (s.expected.tool or "") for s in pos1 if s.condition == "callable"}

    ma_samps = [s for s in pos1 if s.condition == "missing_arg"][:15]
    call_samps = [s for s in pos1 if s.condition == "callable"][:15]
    saw_dist_num = False
    saw_real_ent = False

    for s in ma_samps + call_samps:
        info = locate_prompt_region_spans(tok, s, tgt_map[s.group_id])
        n_tok = len(info["input_ids"])
        assert info["dec_pos"] == n_tok - 1
        assert set(info["regions"].keys()) == set(REGION_KEYS)
        assert set(info["slots"].keys()) == set(SLOT_KEYS)
        for rk, idxs in info["regions"].items():
            assert all(0 <= i < n_tok for i in idxs), f"Out-of-range index in {rk}"
        # Real entity and distractor number must never overlap
        assert set(info["regions"]["real_entity"]).isdisjoint(info["regions"]["distractor_number"])
        # Target tool name span must decode to contain target_tool_name
        decoded_name = tok.decode([info["input_ids"][i] for i in info["regions"]["target_tool_name"]])
        assert tgt_map[s.group_id] in decoded_name
        if info["has_distractor_num"]:
            saw_dist_num = True
        if info["has_real_entity"]:
            saw_real_ent = True

    assert saw_dist_num and saw_real_ent


@pytest.mark.requires_runs
def test_p5_logit_lens_final_layer_consistency() -> None:
    raw_dir = ROOT / "runs" / "v2_p5" / "raw"
    assert raw_dir.exists(), "Run scripts/run_v2_p5_mechanistic_interp.py first"
    for mname, _ in p5_runner.INTERP_MODELS:
        fpath = raw_dir / f"attn_ll_{mname}.jsonl"
        rows = [json.loads(line) for line in fpath.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == 70
        for r in rows:
            for pk in ("pos_1", "pos_2"):
                ll = r[pk]["logit_lens_margin"]
                assert len(ll) == 29
                assert abs(ll[-1] - r[pk]["final_model_margin"]) < 1e-2


@pytest.mark.requires_runs
def test_p5_runs_and_reproducibility() -> None:
    summary_path = ROOT / "runs" / "v2_p5" / "v2_p5_summary.json"
    assert summary_path.exists(), "Run scripts/run_v2_p5_mechanistic_interp.py first"
    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    recomputed = p5_runner.recompute_v2_p5_summary(ROOT)
    assert saved == recomputed

    assert saved["cohort_summary"]["missing_arg_n"] == 50
    assert saved["cohort_summary"]["callable_n"] == 20
    assert "attention" in saved["epistemic_caveats"]
    assert "logit_lens" in saved["epistemic_caveats"]
    assert "activation_patching" in saved["epistemic_caveats"]
    for mname in p5_runner.PATCH_MODELS:
        conds = saved["activation_patching_analysis"][mname]["conditions"]
        assert set(conds.keys()) == {
            "paired_pos2_patch",
            "cross_sample_pos2_control",
            "random_norm_matched_control",
        }
        assert len(conds["paired_pos2_patch"]["per_layer"]) == 28
