"""Unit tests for deterministic mock_runtime and collision checking."""

from __future__ import annotations

from toolfit.mock_runtime import execute_mock_call, validate_mock_world_no_collisions
from toolfit.schema import ExpectedAnswer, Sample, ToolSpec, ToolTable


def _make_runtime_sample(mock_world: dict) -> Sample:
    table = ToolTable(
        table_id="rt_tbl",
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
    return Sample(
        sample_id="rt_01",
        split="pilot",
        domain="build_task",
        swap_block_id="rt_blk",
        group_id="rt_grp",
        expression_family_id="rt_expr",
        condition="callable",
        user_request="任务青岚完成了吗？",
        tool_table=table,
        expected=ExpectedAnswer(
            action="call",
            tool="get_build_status",
            arguments={"task_id": "青岚"},
        ),
        entity_id="青岚",
        mock_world=mock_world,
        expected_exec_result={
            "tool": "get_build_status",
            "entity_id": "青岚",
            "attribute": "status",
            "value": "已完成",
        },
    )


def test_execute_mock_call_paths() -> None:
    sample = _make_runtime_sample(
        {
            "entities": {
                "青岚": {"status": "已完成", "owner": "陈默"},
                "B-409": {"status": "已失败", "owner": "林知夏"},
            }
        }
    )
    assert validate_mock_world_no_collisions(sample) == []

    ok_res = execute_mock_call(sample, "get_build_status", {"task_id": "青岚"})
    assert ok_res.ok is True
    assert ok_res.payload == sample.expected_exec_result

    unk_tool = execute_mock_call(sample, "no_such_tool", {"task_id": "青岚"})
    assert unk_tool.ok is False
    assert unk_tool.error_code == "unknown_tool"

    bad_param = execute_mock_call(sample, "get_build_status", {"ticket_id": "青岚"})
    assert bad_param.ok is False
    assert bad_param.error_code == "wrong_param_field"

    unk_entity = execute_mock_call(sample, "get_build_status", {"task_id": "不存在"})
    assert unk_entity.ok is False
    assert unk_entity.error_code == "unknown_entity"


def test_validate_mock_world_detects_intra_and_cross_entity_collisions() -> None:
    intra_sample = _make_runtime_sample(
        {
            "entities": {
                "青岚": {"status": "已完成", "owner": "已完成"},
                "B-409": {"status": "已失败", "owner": "林知夏"},
            }
        }
    )
    intra_violations = validate_mock_world_no_collisions(intra_sample)
    assert any("intra-entity collision" in v for v in intra_violations)

    cross_sample = _make_runtime_sample(
        {
            "entities": {
                "青岚": {"status": "已完成", "owner": "陈默"},
                "B-409": {"status": "已完成", "owner": "林知夏"},
            }
        }
    )
    cross_violations = validate_mock_world_no_collisions(cross_sample)
    assert any("cross-entity collision" in v for v in cross_violations)
