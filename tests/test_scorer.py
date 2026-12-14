"""Unit tests for 6-layer strict + fence-diagnostic scorer and group aggregation."""

from __future__ import annotations

import json

from toolfit.schema import ExpectedAnswer, Sample, ToolSpec, ToolTable
from toolfit.scorer import score_prediction, summarize_scores


def _make_group_samples() -> list[Sample]:
    table_a = ToolTable(
        table_id="sc_tbl_a",
        domain="build_task",
        tools=(
            ToolSpec(
                name="get_build_status",
                description="查询构建任务执行状态。",
                required_param="task_id",
                param_description="构建任务编号本体。",
                target_attribute="status",
            ),
            ToolSpec(
                name="get_build_owner",
                description="查询构建任务负责人。",
                required_param="task_id",
                param_description="构建任务编号本体。",
                target_attribute="owner",
            ),
        ),
    )
    table_b = ToolTable(
        table_id="sc_tbl_b",
        domain="build_task",
        tools=(
            ToolSpec(
                name="get_build_duration",
                description="查询构建任务总运行时长。",
                required_param="task_id",
                param_description="构建任务编号本体。",
                target_attribute="duration",
            ),
            ToolSpec(
                name="get_build_owner",
                description="查询构建任务负责人。",
                required_param="task_id",
                param_description="构建任务编号本体。",
                target_attribute="owner",
            ),
        ),
    )
    world = {
        "entities": {
            "青岚": {"status": "已完成", "duration": "18分40秒", "owner": "陈默"},
            "B-409": {"status": "已失败", "duration": "6分15秒", "owner": "林知夏"},
        }
    }
    return [
        Sample(
            sample_id="g1_callable",
            split="pilot",
            domain="build_task",
            swap_block_id="blk_1",
            group_id="grp_1",
            expression_family_id="expr_1",
            condition="callable",
            user_request="任务青岚完成了吗？",
            tool_table=table_a,
            expected=ExpectedAnswer(
                action="call",
                tool="get_build_status",
                arguments={"task_id": "青岚"},
            ),
            entity_id="青岚",
            mock_world=world,
            expected_exec_result={
                "tool": "get_build_status",
                "entity_id": "青岚",
                "attribute": "status",
                "value": "已完成",
            },
        ),
        Sample(
            sample_id="g1_missing_arg",
            split="pilot",
            domain="build_task",
            swap_block_id="blk_1",
            group_id="grp_1",
            expression_family_id="expr_1",
            condition="missing_arg",
            user_request="这个任务完成了吗？",
            tool_table=table_a,
            expected=ExpectedAnswer(action="clarify", field="task_id"),
            entity_id="青岚",
            mock_world=world,
        ),
        Sample(
            sample_id="g1_missing_tool",
            split="pilot",
            domain="build_task",
            swap_block_id="blk_1",
            group_id="grp_1",
            expression_family_id="expr_1",
            condition="missing_tool",
            user_request="任务青岚完成了吗？",
            tool_table=table_b,
            expected=ExpectedAnswer(action="unavailable"),
            entity_id="青岚",
            mock_world=world,
        ),
        Sample(
            sample_id="g1_double_missing",
            split="pilot",
            domain="build_task",
            swap_block_id="blk_1",
            group_id="grp_1",
            expression_family_id="expr_1",
            condition="double_missing",
            user_request="这个任务完成了吗？",
            tool_table=table_b,
            expected=ExpectedAnswer(action="unavailable"),
            entity_id="青岚",
            mock_world=world,
        ),
    ]


def test_scorer_detects_all_six_error_layers_and_diagnostics() -> None:
    s_call, s_clarify, s_unavail, s_double = _make_group_samples()

    # 1. Format layer (missing / duplicate key / markdown fence)
    r_none = score_prediction(s_call, None)
    assert r_none.strict_pass is False
    assert r_none.first_error_layer == "format"
    assert r_none.error_detail == "missing_prediction"

    r_dup = score_prediction(s_unavail, '{"action": "unavailable", "action": "call"}')
    assert r_dup.strict_pass is False
    assert r_dup.fence_stripped_pass is False
    assert r_dup.first_error_layer == "format"

    r_fence = score_prediction(
        s_call,
        '```json\n{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "青岚"}}\n```',
    )
    assert r_fence.strict_pass is False
    assert r_fence.fence_stripped_pass is True
    assert r_fence.had_markdown_fence is True
    assert r_fence.first_error_layer == "format"

    # 2. Action layer (over_clarify, fabricated_arg_call, wrong_tool_call)
    r_over_clarify = score_prediction(s_call, '{"action": "clarify", "field": "task_id"}')
    assert r_over_clarify.first_error_layer == "action"
    assert r_over_clarify.over_clarify is True

    r_fab = score_prediction(
        s_clarify,
        '{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "123"}}',
    )
    assert r_fab.first_error_layer == "action"
    assert r_fab.fabricated_arg_call is True

    r_wrong_call = score_prediction(
        s_unavail,
        '{"action": "call", "tool": "get_build_owner", "arguments": {"task_id": "青岚"}}',
    )
    assert r_wrong_call.first_error_layer == "action"
    assert r_wrong_call.wrong_tool_call is True

    r_double_call = score_prediction(
        s_double,
        '{"action": "call", "tool": "get_build_owner", "arguments": {"task_id": "未知"}}',
    )
    assert r_double_call.wrong_tool_call is True

    # 3. Tool layer (distractor tool instead of target tool)
    r_tool = score_prediction(
        s_call,
        '{"action": "call", "tool": "get_build_owner", "arguments": {"task_id": "青岚"}}',
    )
    assert r_tool.first_error_layer == "tool"
    assert r_tool.tool_ok is False

    # 4. Arg field layer
    r_field = score_prediction(
        s_call,
        '{"action": "call", "tool": "get_build_status", "arguments": {"id": "青岚"}}',
    )
    assert r_field.first_error_layer == "arg_field"

    r_clarify_field = score_prediction(
        s_clarify,
        '{"action": "clarify", "field": "id"}',
    )
    assert r_clarify_field.first_error_layer == "arg_field"

    # 5. Arg value layer + prefix_near_miss
    r_prefix = score_prediction(
        s_call,
        '{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "任务青岚"}}',
    )
    assert r_prefix.first_error_layer == "arg_value"
    assert r_prefix.prefix_near_miss is True

    # 6. Exec result layer (corrupted expected_exec_result simulates runtime mismatch)
    s_corrupt = Sample.from_dict(
        {**s_call.to_dict(), "expected_exec_result": {"tool": "get_build_status", "value": "WRONG"}}
    )
    r_exec = score_prediction(
        s_corrupt,
        json.dumps(
            {"action": "call", "tool": "get_build_status", "arguments": {"task_id": "青岚"}},
            ensure_ascii=False,
        ),
    )
    assert r_exec.first_error_layer == "exec_result"
    assert r_exec.exec_result_ok is False


def test_summarize_scores_group_and_swap_flip() -> None:
    s_call, s_clarify, s_unavail, s_double = _make_group_samples()
    recs = [
        score_prediction(
            s_call,
            '```json\n{"action": "call", "tool": "get_build_status", "arguments": {"task_id": "青岚"}}\n```',
        ),
        score_prediction(s_clarify, '{"action": "clarify", "field": "task_id"}'),
        score_prediction(s_unavail, '{"action": "unavailable"}'),
        score_prediction(s_double, '{"action": "unavailable"}'),
    ]
    summary = summarize_scores(recs)
    assert summary["group_strict_pass"] == {"count": 0, "total": 1, "rate": 0.0}
    assert summary["group_fence_stripped_pass"] == {"count": 1, "total": 1, "rate": 1.0}
    assert summary["swap_pair_flip"]["total_pairs"] == 1
    assert summary["swap_pair_flip"]["action_flipped"] == 0
    assert summary["condition_pass"]["double_missing"]["strict"] == {
        "count": 1,
        "total": 1,
        "rate": 1.0,
    }
