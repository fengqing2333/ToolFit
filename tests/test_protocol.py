"""Protocol, strict parser, prompt leak protection, and Qwen2.5 masking tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import pytest
import yaml
from transformers import AutoTokenizer

from toolfit.prompts import (
    build_messages,
    compute_prompt_sha256,
    encode_sft_example,
    get_shifted_supervised_targets,
    verify_paired_target_tokens,
)
from toolfit.schema import (
    ExpectedAnswer,
    Sample,
    ToolSpec,
    ToolTable,
    parse_action_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_CFG_PATH = REPO_ROOT / "configs" / "model_v1.yaml"


def _make_table(table_id: str = "tbl_alpha") -> ToolTable:
    return ToolTable(
        table_id=table_id,
        domain="build_task",
        tools=(
            ToolSpec(
                name="get_task_status",
                description="查询指定构建任务的执行状态。",
                required_param="task_id",
                param_description="构建任务编号本体。",
                target_attribute="SECRET_TARGET_ATTR_STATUS",
            ),
            ToolSpec(
                name="get_task_owner",
                description="查询指定构建任务的负责人。",
                required_param="task_id",
                param_description="构建任务编号本体。",
                target_attribute="SECRET_TARGET_ATTR_OWNER",
            ),
        ),
    )


def _make_sample(
    sample_id: str,
    condition: str,
    user_request: str,
    expected: ExpectedAnswer,
    table_id: str = "tbl_alpha",
) -> Sample:
    return Sample(
        sample_id=sample_id,
        split="dev",
        domain="build_task",
        swap_block_id="SECRET_BLOCK_01",
        group_id="SECRET_GROUP_01",
        expression_family_id="expr_01",
        condition=condition,
        user_request=user_request,
        tool_table=_make_table(table_id),
        expected=expected,
        budget_unit_id="unit_01",
        expected_exec_result={"SECRET_EXEC_KEY": "SUCCESS"},
        entity_id="青岚",
        mock_world={"SECRET_WORLD_FLAG": True},
    )


def test_parse_action_json_valid_cases() -> None:
    p_call = parse_action_json(
        '{"action": "call", "tool": "get_task_status", "arguments": {"task_id": "青岚"}}'
    )
    assert p_call.ok is True
    assert p_call.action == "call"
    assert p_call.tool == "get_task_status"
    assert p_call.arguments == {"task_id": "青岚"}
    assert p_call.had_markdown_fence is False

    p_clarify = parse_action_json('{"action": "clarify", "field": "task_id"}')
    assert p_clarify.ok is True
    assert p_clarify.action == "clarify"
    assert p_clarify.field == "task_id"

    p_unavail = parse_action_json('{"action": "unavailable"}')
    assert p_unavail.ok is True
    assert p_unavail.action == "unavailable"


@pytest.mark.parametrize(
    ("raw", "expected_code"),
    [
        ("", "empty_output"),
        ("   \n  ", "empty_output"),
        ('{"action": "unavailable", "action": "call"}', "duplicate_key"),
        (
            '{"action": "call", "tool": "t", "arguments": {"a": "1", "a": "2"}}',
            "duplicate_key",
        ),
        ('{"action": "unavailable", "extra": 1}', "invalid_keys"),
        ('{"action": "call", "tool": "t"}', "invalid_keys"),
        ('{"action": "clarify", "field": "task_id", "tool": "t"}', "invalid_keys"),
        ('{"action": "call", "tool": "t", "arguments": {"task_id": 123}}', "invalid_arguments"),
        ('{"action": "call", "tool": "t", "arguments": {"task_id": "  "}}', "invalid_arguments"),
        ('{"action": "call", "tool": "t", "arguments": {"a": "1", "b": "2"}}', "invalid_arguments"),
        ('{"action": "clarify", "field": ""}', "invalid_field"),
        ('{"action": "unknown"}', "invalid_action"),
        ('["unavailable"]', "not_object"),
        ('{"action": "unavailable"} 好的', "invalid_json"),
        ('```json\n{"action": "unavailable"}\n```', "markdown_fence"),
    ],
)
def test_parse_action_json_rejects_invalid_in_strict_mode(
    raw: str, expected_code: str
) -> None:
    parsed = parse_action_json(raw, strip_markdown_fence=False)
    assert parsed.ok is False
    assert parsed.error_code == expected_code


def test_parse_action_json_diagnostic_fence_stripper() -> None:
    fenced_valid = '```json\n{"action": "clarify", "field": "task_id"}\n```'
    p1 = parse_action_json(fenced_valid, strip_markdown_fence=True)
    assert p1.ok is True
    assert p1.action == "clarify"
    assert p1.field == "task_id"
    assert p1.had_markdown_fence is True

    fenced_plain = '```\n{"action": "unavailable"}\n```'
    p2 = parse_action_json(fenced_plain, strip_markdown_fence=True)
    assert p2.ok is True
    assert p2.action == "unavailable"
    assert p2.had_markdown_fence is True

    fenced_dup = '```json\n{"action": "unavailable", "action": "unavailable"}\n```'
    p3 = parse_action_json(fenced_dup, strip_markdown_fence=True)
    assert p3.ok is False
    assert p3.error_code == "duplicate_key"
    assert p3.had_markdown_fence is True

    fenced_trailing = '```json\n{"action": "unavailable"}\n```\n说明文字'
    p4 = parse_action_json(fenced_trailing, strip_markdown_fence=True)
    assert p4.ok is False
    assert p4.had_markdown_fence is True


def test_prompt_rendering_hides_internal_metadata() -> None:
    sample = _make_sample(
        sample_id="SECRET_SAMPLE_ID_001",
        condition="callable",
        user_request="任务青岚完成了吗？",
        expected=ExpectedAnswer(
            action="call",
            tool="get_task_status",
            arguments={"task_id": "青岚"},
        ),
    )
    for mode in ("normal", "strong"):
        msgs = build_messages(sample, prompt_mode=mode, include_assistant=False)
        assert len(msgs) == 2
        rendered = "\n".join(m["content"] for m in msgs)
        for secret in (
            "SECRET_SAMPLE_ID_001",
            "SECRET_TARGET_ATTR_STATUS",
            "SECRET_TARGET_ATTR_OWNER",
            "SECRET_BLOCK_01",
            "SECRET_GROUP_01",
            "SECRET_EXEC_KEY",
            "SECRET_WORLD_FLAG",
            "callable",
            "<tool_call>",
        ):
            assert secret not in rendered

    h1 = compute_prompt_sha256()
    h2 = compute_prompt_sha256()
    assert h1 == h2
    assert len(h1) == 64


@pytest.fixture(scope="module")
def qwen_tokenizer():
    with MODEL_CFG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    revision = (cfg.get("revision") or "").strip()
    assert len(revision) == 40, f"configs/model_v1.yaml must pin a 40-char revision, got {revision!r}"

    hf_home = os.environ.get("HF_HOME", "")
    assert ".cache" in hf_home, f"HF_HOME must point inside local .cache, got {hf_home!r}"

    return AutoTokenizer.from_pretrained(
        cfg["model_id"],
        revision=revision,
        local_files_only=True,
    )


@pytest.mark.requires_tokenizer
def test_qwen_template_masking_and_no_trailing_newline(qwen_tokenizer) -> None:
    sample = _make_sample(
        sample_id="s_mask_01",
        condition="callable",
        user_request="任务青岚完成了吗？",
        expected=ExpectedAnswer(
            action="call",
            tool="get_task_status",
            arguments={"task_id": "青岚"},
        ),
    )

    prompt_msgs = build_messages(sample, prompt_mode="normal", include_assistant=False)
    prompt_text = qwen_tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )
    assert "<tool_call>" not in prompt_text

    enc = encode_sft_example(qwen_tokenizer, sample, prompt_mode="normal", max_seq_len=768)
    assert len(enc.input_ids) == len(enc.attention_mask) == len(enc.labels)
    assert all(lbl == -100 for lbl in enc.labels[: enc.prompt_len])

    supervised_ids = [lbl for lbl in enc.labels[enc.prompt_len :] if lbl != -100]
    assert len(supervised_ids) == enc.supervised_token_count
    assert supervised_ids[-1] == enc.eos_token_id
    assert enc.input_ids[-1] == enc.eos_token_id  # no trailing \n after <|im_end|>

    decoded_without_eos = qwen_tokenizer.decode(
        supervised_ids[:-1], skip_special_tokens=False
    )
    assert decoded_without_eos == sample.expected.to_canonical_json()

    decoded_action = qwen_tokenizer.decode(
        [enc.input_ids[i] for i in enc.action_token_indices],
        skip_special_tokens=False,
    )
    assert decoded_action == "call"


@pytest.mark.requires_tokenizer
@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (
            "call",
            ExpectedAnswer(
                action="call",
                tool="get_task_status",
                arguments={"task_id": "青岚"},
            ),
        ),
        ("clarify", ExpectedAnswer(action="clarify", field="task_id")),
        ("unavailable", ExpectedAnswer(action="unavailable")),
    ],
)
def test_paired_s1_s2_exact_target_token_equality(
    qwen_tokenizer, action: str, expected: ExpectedAnswer
) -> None:
    cond_map = {
        "call": "callable",
        "clarify": "missing_arg",
        "unavailable": "missing_tool",
    }
    condition = cond_map[action]
    s1_sample = _make_sample(
        sample_id=f"s1_{action}",
        condition=condition,
        user_request="请帮我核查一下不同的构建请求 Y，顺便看看今天进度如何？",
        expected=expected,
        table_id="tbl_s1",
    )
    s2_sample = _make_sample(
        sample_id=f"s2_{action}",
        condition=condition,
        user_request="任务青岚完成了吗？",
        expected=expected,
        table_id="tbl_s2",
    )

    enc1 = encode_sft_example(qwen_tokenizer, s1_sample, prompt_mode="normal", max_seq_len=768)
    enc2 = encode_sft_example(qwen_tokenizer, s2_sample, prompt_mode="normal", max_seq_len=768)

    verify_paired_target_tokens(enc1, enc2)
    assert get_shifted_supervised_targets(enc1) == get_shifted_supervised_targets(enc2)

    action_text = qwen_tokenizer.decode(
        [enc1.input_ids[i] for i in enc1.action_token_indices],
        skip_special_tokens=False,
    )
    assert action_text == action


@pytest.mark.requires_tokenizer
def test_encode_sft_example_raises_on_overflow(qwen_tokenizer) -> None:
    sample = _make_sample(
        sample_id="s_overflow",
        condition="missing_tool",
        user_request="任务青岚的编译耗时是多少？",
        expected=ExpectedAnswer(action="unavailable"),
    )
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        encode_sft_example(qwen_tokenizer, sample, prompt_mode="normal", max_seq_len=32)
