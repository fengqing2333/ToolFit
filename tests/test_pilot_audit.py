"""Dataset audit and shortcut-resistance tests for the 48-sample v1-M1 pilot set."""

from __future__ import annotations

from collections import defaultdict
import os
from pathlib import Path
import pytest
import yaml
from transformers import AutoTokenizer

from toolfit.baselines import (
    evaluate_rule_baseline,
    predict_request_only_rule,
    predict_tools_only_rule,
    run_tfidf_shortcut_audit,
)
from toolfit.mock_runtime import validate_mock_world_no_collisions
from toolfit.pilot_data import PILOT_DEMONSTRATIVES, write_pilot_dataset
from toolfit.prompts import build_messages, encode_sft_example
from toolfit.schema import load_samples_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = REPO_ROOT / "data" / "pilot"
MODEL_CFG_PATH = REPO_ROOT / "configs" / "model_v1.yaml"


@pytest.fixture(scope="module")
def pilot_samples():
    write_pilot_dataset(PILOT_DIR)
    return load_samples_jsonl(PILOT_DIR / "pilot_v1.jsonl")


def test_pilot_structure_symmetry_and_balancing(pilot_samples) -> None:
    assert len(pilot_samples) == 48
    main = [s for s in pilot_samples if s.condition != "double_missing"]
    challenge = [s for s in pilot_samples if s.condition == "double_missing"]
    assert len(main) == 36
    assert len(challenge) == 12

    blocks = defaultdict(list)
    groups = defaultdict(list)
    for s in pilot_samples:
        blocks[s.swap_block_id].append(s)
        groups[s.group_id].append(s)
        assert validate_mock_world_no_collisions(s) == []

    assert len(blocks) == 6
    assert len(groups) == 12
    assert {s.domain for s in pilot_samples} == {"build_task", "defect_ticket", "artifact_pkg"}

    # Check swap symmetry within each block and minimal pairs within each group.
    target_slots = []
    demo_complete = 0
    demo_missing = 0
    for block_id, b_samples in blocks.items():
        assert len(b_samples) == 8
        callables = [s for s in b_samples if s.condition == "callable"]
        assert len(callables) == 2
        slots = []
        for c_sample in callables:
            tool_names = list(c_sample.tool_table.tool_names())
            assert len(tool_names) == 4
            assert len({t.required_param for t in c_sample.tool_table.tools}) == 1
            slots.append(tool_names.index(c_sample.expected.tool))
        assert slots[0] == slots[1], f"Asymmetric swap slot in {block_id}: {slots}"
        target_slots.append(slots[0])

    assert set(target_slots) == {0, 1, 2, 3}

    for g_id, g_samples in groups.items():
        by_cond = {s.condition: s for s in g_samples}
        assert set(by_cond.keys()) == {"callable", "missing_arg", "missing_tool", "double_missing"}
        assert by_cond["callable"].user_request == by_cond["missing_tool"].user_request
        assert by_cond["missing_arg"].user_request == by_cond["double_missing"].user_request
        assert by_cond["callable"].entity_id in by_cond["callable"].user_request
        assert by_cond["callable"].entity_id not in by_cond["missing_arg"].user_request

        if any(d in by_cond["callable"].user_request for d in PILOT_DEMONSTRATIVES):
            demo_complete += 1
        if any(d in by_cond["missing_arg"].user_request for d in PILOT_DEMONSTRATIVES):
            demo_missing += 1

    assert demo_complete == 6
    assert demo_missing == 6


@pytest.mark.requires_tokenizer
def test_pilot_prompt_no_leak_and_qwen_token_limits(pilot_samples) -> None:
    with MODEL_CFG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_id"],
        revision=cfg["revision"],
        local_files_only=True,
    )
    max_seq_len = int(cfg["max_seq_len"])

    for s in pilot_samples:
        for mode in ("normal", "strong"):
            msgs = build_messages(s, prompt_mode=mode, include_assistant=False)
            rendered = "\n".join(m["content"] for m in msgs)
            assert s.sample_id not in rendered
            assert s.swap_block_id not in rendered
            assert s.group_id not in rendered
            assert s.condition not in rendered
            assert "target_attribute" not in rendered
            for tool in s.tool_table.tools:
                assert "target_attribute" not in tool.to_prompt_dict()
            enc = encode_sft_example(tokenizer, s, prompt_mode=mode, max_seq_len=max_seq_len)
            assert len(enc.input_ids) <= max_seq_len


def test_pilot_shortcut_probes_cannot_flip_swap_pairs(pilot_samples) -> None:
    req_only = evaluate_rule_baseline(pilot_samples, predict_request_only_rule)
    tools_only = evaluate_rule_baseline(pilot_samples, predict_tools_only_rule)
    assert req_only["swap_pair_flip"]["action_flip_rate"] == 0.0
    assert tools_only["swap_pair_flip"]["action_flip_rate"] == 0.0

    tfidf = run_tfidf_shortcut_audit(pilot_samples)
    assert tfidf["request_only"]["swap_pair_action_flip_rate"] == 0.0
    assert tfidf["tools_only"]["swap_pair_action_flip_rate"] == 0.0
