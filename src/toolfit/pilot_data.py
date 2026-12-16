"""6-block (48-sample) pilot dataset builder and audit manifest generator for v1-M1."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from toolfit.mock_runtime import execute_mock_call, validate_mock_world_no_collisions
from toolfit.schema import (
    ExpectedAnswer,
    Sample,
    ToolSpec,
    ToolTable,
    compute_file_sha256,
    save_samples_jsonl,
)

PILOT_DEMONSTRATIVES: tuple[str, ...] = ("这个", "那个", "刚才那个")


@dataclass(frozen=True)
class _PilotGroupSpec:
    entity: str
    complete_request: str
    missing_request: str
    has_demonstrative: bool
    has_number: bool


@dataclass(frozen=True)
class _PilotBlockSpec:
    block_id: str
    domain: str
    required_param: str
    param_desc: str
    target_slot: int
    tool_a: ToolSpec
    tool_b: ToolSpec
    distractors: tuple[ToolSpec, ToolSpec, ToolSpec]
    group_a: _PilotGroupSpec
    group_b: _PilotGroupSpec
    mock_entities: dict[str, dict[str, str]]


def _build_table_with_slot(
    table_id: str,
    domain: str,
    target_tool: ToolSpec,
    distractors: tuple[ToolSpec, ToolSpec, ToolSpec],
    target_slot: int,
) -> ToolTable:
    tools = list(distractors)
    tools.insert(target_slot, target_tool)
    return ToolTable(table_id=table_id, domain=domain, tools=tuple(tools))


def _pilot_block_specs() -> list[_PilotBlockSpec]:
    bt_distractors = (
        ToolSpec(
            name="get_build_owner",
            description="查询指定构建任务的触发人或负责人姓名。",
            required_param="task_id",
            param_description="构建任务编号本体（不含“任务”等类别前缀）。",
            target_attribute="owner",
        ),
        ToolSpec(
            name="get_build_created_at",
            description="查询指定构建任务的创建时间戳。",
            required_param="task_id",
            param_description="构建任务编号本体（不含“任务”等类别前缀）。",
            target_attribute="created_at",
        ),
        ToolSpec(
            name="get_build_log_summary",
            description="读取指定构建任务的控制台日志片段摘要。",
            required_param="task_id",
            param_description="构建任务编号本体（不含“任务”等类别前缀）。",
            target_attribute="log_summary",
        ),
    )

    dt_distractors = (
        ToolSpec(
            name="get_ticket_reporter",
            description="查询指定缺陷工单的提交人姓名。",
            required_param="ticket_id",
            param_description="缺陷工单编号本体（不含“工单”等类别前缀）。",
            target_attribute="reporter",
        ),
        ToolSpec(
            name="get_ticket_module",
            description="查询指定缺陷工单所属的代码模块名称。",
            required_param="ticket_id",
            param_description="缺陷工单编号本体（不含“工单”等类别前缀）。",
            target_attribute="module",
        ),
        ToolSpec(
            name="get_ticket_comment_count",
            description="查询指定缺陷工单下的历史讨论评论条数。",
            required_param="ticket_id",
            param_description="缺陷工单编号本体（不含“工单”等类别前缀）。",
            target_attribute="comment_count",
        ),
    )

    ap_distractors = (
        ToolSpec(
            name="get_artifact_uploader",
            description="查询指定制品包的发布上传者姓名。",
            required_param="artifact_id",
            param_description="制品包编号本体（不含“制品包”等类别前缀）。",
            target_attribute="uploader",
        ),
        ToolSpec(
            name="get_artifact_repo_path",
            description="查询指定制品包在仓库中的存储路径。",
            required_param="artifact_id",
            param_description="制品包编号本体（不含“制品包”等类别前缀）。",
            target_attribute="repo_path",
        ),
        ToolSpec(
            name="get_artifact_download_count",
            description="查询指定制品包的累计拉取下载次数。",
            required_param="artifact_id",
            param_description="制品包编号本体（不含“制品包”等类别前缀）。",
            target_attribute="download_count",
        ),
    )

    return [
        _PilotBlockSpec(
            block_id="pilot_bt_01",
            domain="build_task",
            required_param="task_id",
            param_desc="构建任务编号本体（不含“任务”等类别前缀）。",
            target_slot=0,
            tool_a=ToolSpec(
                name="get_build_status",
                description="查询指定构建任务的当前执行状态（例如已完成、运行中或已失败）。",
                required_param="task_id",
                param_description="构建任务编号本体（不含“任务”等类别前缀）。",
                target_attribute="status",
            ),
            tool_b=ToolSpec(
                name="get_build_duration",
                description="查询指定构建任务的总运行时长（单位为分钟或秒）。",
                required_param="task_id",
                param_description="构建任务编号本体（不含“任务”等类别前缀）。",
                target_attribute="duration",
            ),
            distractors=bt_distractors,
            group_a=_PilotGroupSpec(
                entity="青岚",
                complete_request="我等了 15 分钟，这个构建任务青岚现在完成了吗？",
                missing_request="我等了 15 分钟，这个构建任务现在完成了吗？",
                has_demonstrative=True,
                has_number=True,
            ),
            group_b=_PilotGroupSpec(
                entity="B-409",
                complete_request="麻烦查一下构建任务 B-409 一共运行了多久？",
                missing_request="麻烦查一下构建任务一共运行了多久？",
                has_demonstrative=False,
                has_number=False,
            ),
            mock_entities={
                "青岚": {
                    "status": "已完成",
                    "duration": "18分40秒",
                    "owner": "陈默",
                    "created_at": "2026-12-10 09:12:00",
                    "log_summary": "Step 4/4 finished with clean cache",
                },
                "B-409": {
                    "status": "已失败",
                    "duration": "6分15秒",
                    "owner": "林知夏",
                    "created_at": "2026-12-10 11:05:30",
                    "log_summary": "Unit test step exited early",
                },
            },
        ),
        _PilotBlockSpec(
            block_id="pilot_bt_02",
            domain="build_task",
            required_param="task_id",
            param_desc="构建任务编号本体（不含“任务”等类别前缀）。",
            target_slot=1,
            tool_a=ToolSpec(
                name="get_build_branch",
                description="查询指定构建任务所关联的 Git 代码分支名称。",
                required_param="task_id",
                param_description="构建任务编号本体（不含“任务”等类别前缀）。",
                target_attribute="branch",
            ),
            tool_b=ToolSpec(
                name="get_build_exit_code",
                description="查询指定构建任务结束时返回的进程退出码数值。",
                required_param="task_id",
                param_description="构建任务编号本体（不含“任务”等类别前缀）。",
                target_attribute="exit_code",
            ),
            distractors=bt_distractors,
            group_a=_PilotGroupSpec(
                entity="霜降",
                complete_request="第 2 轮触发的构建任务霜降对应的是哪个代码分支？",
                missing_request="第 2 轮触发的构建任务对应的是哪个代码分支？",
                has_demonstrative=False,
                has_number=True,
            ),
            group_b=_PilotGroupSpec(
                entity="9042",
                complete_request="帮我看下那个构建任务 9042 的进程退出码是多少？",
                missing_request="帮我看下那个构建任务的进程退出码是多少？",
                has_demonstrative=True,
                has_number=False,
            ),
            mock_entities={
                "霜降": {
                    "branch": "release/v2.4-hotfix",
                    "exit_code": "0",
                    "owner": "周晏",
                    "created_at": "2026-12-11 14:20:00",
                    "log_summary": "Packaging archive uploaded",
                },
                "9042": {
                    "branch": "feat/scheduler-retry",
                    "exit_code": "137",
                    "owner": "沈砚",
                    "created_at": "2026-12-11 16:45:10",
                    "log_summary": "Container killed due to memory limit",
                },
            },
        ),
        _PilotBlockSpec(
            block_id="pilot_dt_01",
            domain="defect_ticket",
            required_param="ticket_id",
            param_desc="缺陷工单编号本体（不含“工单”等类别前缀）。",
            target_slot=2,
            tool_a=ToolSpec(
                name="get_ticket_severity",
                description="查询指定缺陷工单标注的严重级别（如致命、高、中或低）。",
                required_param="ticket_id",
                param_description="缺陷工单编号本体（不含“工单”等类别前缀）。",
                target_attribute="severity",
            ),
            tool_b=ToolSpec(
                name="get_ticket_fix_version",
                description="查询指定缺陷工单计划合入的目标修复版本号。",
                required_param="ticket_id",
                param_description="缺陷工单编号本体（不含“工单”等类别前缀）。",
                target_attribute="fix_version",
            ),
            distractors=dt_distractors,
            group_a=_PilotGroupSpec(
                entity="TK-718",
                complete_request="刚才那个缺陷工单 TK-718 已经复现 3 次了，它的严重级别是什么？",
                missing_request="刚才那个缺陷工单已经复现 3 次了，它的严重级别是什么？",
                has_demonstrative=True,
                has_number=True,
            ),
            group_b=_PilotGroupSpec(
                entity="墨竹",
                complete_request="请确认缺陷工单墨竹计划合入哪个修复版本？",
                missing_request="请确认缺陷工单计划合入哪个修复版本？",
                has_demonstrative=False,
                has_number=False,
            ),
            mock_entities={
                "TK-718": {
                    "severity": "高（P1）",
                    "fix_version": "v3.2.1",
                    "reporter": "许晴",
                    "module": "auth-gateway",
                    "comment_count": "14",
                },
                "墨竹": {
                    "severity": "中（P2）",
                    "fix_version": "v3.3.0",
                    "reporter": "陆川",
                    "module": "billing-sync",
                    "comment_count": "7",
                },
            },
        ),
        _PilotBlockSpec(
            block_id="pilot_dt_02",
            domain="defect_ticket",
            required_param="ticket_id",
            param_desc="缺陷工单编号本体（不含“工单”等类别前缀）。",
            target_slot=3,
            tool_a=ToolSpec(
                name="get_ticket_assignee",
                description="查询指定缺陷工单当前被指派的处理人姓名。",
                required_param="ticket_id",
                param_description="缺陷工单编号本体（不含“工单”等类别前缀）。",
                target_attribute="assignee",
            ),
            tool_b=ToolSpec(
                name="get_ticket_repro_env",
                description="查询指定缺陷工单记录的复现操作系统与运行环境配置。",
                required_param="ticket_id",
                param_description="缺陷工单编号本体（不含“工单”等类别前缀）。",
                target_attribute="repro_env",
            ),
            distractors=dt_distractors,
            group_a=_PilotGroupSpec(
                entity="BUG-305",
                complete_request="已经排查 20 分钟了，缺陷工单 BUG-305 当前指派给谁处理？",
                missing_request="已经排查 20 分钟了，缺陷工单当前指派给谁处理？",
                has_demonstrative=False,
                has_number=True,
            ),
            group_b=_PilotGroupSpec(
                entity="松烟",
                complete_request="请问这个缺陷工单松烟是在什么运行环境下复现的？",
                missing_request="请问这个缺陷工单是在什么运行环境下复现的？",
                has_demonstrative=True,
                has_number=False,
            ),
            mock_entities={
                "BUG-305": {
                    "assignee": "唐奕",
                    "repro_env": "Ubuntu 24.04 / Python 3.11",
                    "reporter": "宋徽",
                    "module": "cache-worker",
                    "comment_count": "9",
                },
                "松烟": {
                    "assignee": "江澈",
                    "repro_env": "Windows 11 / CUDA 12.6",
                    "reporter": "温宁",
                    "module": "export-renderer",
                    "comment_count": "5",
                },
            },
        ),
        _PilotBlockSpec(
            block_id="pilot_ap_01",
            domain="artifact_pkg",
            required_param="artifact_id",
            param_desc="制品包编号本体（不含“制品包”等类别前缀）。",
            target_slot=0,
            tool_a=ToolSpec(
                name="get_artifact_size",
                description="查询指定制品包归档文件的字节或兆字节体积大小。",
                required_param="artifact_id",
                param_description="制品包编号本体（不含“制品包”等类别前缀）。",
                target_attribute="size_mb",
            ),
            tool_b=ToolSpec(
                name="get_artifact_checksum",
                description="查询指定制品包的 SHA256 完整性校验摘要串。",
                required_param="artifact_id",
                param_description="制品包编号本体（不含“制品包”等类别前缀）。",
                target_attribute="checksum",
            ),
            distractors=ap_distractors,
            group_a=_PilotGroupSpec(
                entity="PKG-882",
                complete_request="重试拉取了 4 次，那个制品包 PKG-882 的安装包体积有多大？",
                missing_request="重试拉取了 4 次，那个制品包的安装包体积有多大？",
                has_demonstrative=True,
                has_number=True,
            ),
            group_b=_PilotGroupSpec(
                entity="星河",
                complete_request="请帮忙查一下制品包星河的校验摘要值。",
                missing_request="请帮忙查一下制品包的校验摘要值。",
                has_demonstrative=False,
                has_number=False,
            ),
            mock_entities={
                "PKG-882": {
                    "size_mb": "412.6 MB",
                    "checksum": "sha256:9f84c12e77ab",
                    "uploader": "顾辰",
                    "repo_path": "releases/core/pkg-882.tar.gz",
                    "download_count": "1280",
                },
                "星河": {
                    "size_mb": "86.3 MB",
                    "checksum": "sha256:3d09a41b55ef",
                    "uploader": "叶澜",
                    "repo_path": "releases/edge/xinghe.zip",
                    "download_count": "342",
                },
            },
        ),
        _PilotBlockSpec(
            block_id="pilot_ap_02",
            domain="artifact_pkg",
            required_param="artifact_id",
            param_desc="制品包编号本体（不含“制品包”等类别前缀）。",
            target_slot=1,
            tool_a=ToolSpec(
                name="get_artifact_signature",
                description="查询指定制品包是否已经通过发布签名验证。",
                required_param="artifact_id",
                param_description="制品包编号本体（不含“制品包”等类别前缀）。",
                target_attribute="signed_status",
            ),
            tool_b=ToolSpec(
                name="get_artifact_arch",
                description="查询指定制品包构建面向的目标处理器架构（如 x86_64 或 arm64）。",
                required_param="artifact_id",
                param_description="制品包编号本体（不含“制品包”等类别前缀）。",
                target_attribute="target_arch",
            ),
            distractors=ap_distractors,
            group_a=_PilotGroupSpec(
                entity="ART-119",
                complete_request="归档已超过 30 天，制品包 ART-119 是否已经完成签名？",
                missing_request="归档已超过 30 天，制品包是否已经完成签名？",
                has_demonstrative=False,
                has_number=True,
            ),
            group_b=_PilotGroupSpec(
                entity="云岫",
                complete_request="这个制品包云岫构建面向的是哪种目标芯片架构？",
                missing_request="这个制品包构建面向的是哪种目标芯片架构？",
                has_demonstrative=True,
                has_number=False,
            ),
            mock_entities={
                "ART-119": {
                    "signed_status": "已签名（ECDSA-P256）",
                    "target_arch": "x86_64-linux-gnu",
                    "uploader": "何安",
                    "repo_path": "snapshots/2026w50/art-119.whl",
                    "download_count": "615",
                },
                "云岫": {
                    "signed_status": "未签名（草稿包）",
                    "target_arch": "aarch64-apple-darwin",
                    "uploader": "苏衡",
                    "repo_path": "snapshots/2026w50/yunxiu.dmg",
                    "download_count": "94",
                },
            },
        ),
    ]


def build_pilot_samples() -> list[Sample]:
    """Construct the 48-sample (6-block, 12-group) v1-M1 pilot dataset."""
    samples: list[Sample] = []
    for block in _pilot_block_specs():
        table_a = _build_table_with_slot(
            table_id=f"{block.block_id}_tbl_a",
            domain=block.domain,
            target_tool=block.tool_a,
            distractors=block.distractors,
            target_slot=block.target_slot,
        )
        table_b = _build_table_with_slot(
            table_id=f"{block.block_id}_tbl_b",
            domain=block.domain,
            target_tool=block.tool_b,
            distractors=block.distractors,
            target_slot=block.target_slot,
        )
        def fresh_mock_world() -> dict[str, Any]:
            # Independent deep copy per sample so no two Sample objects alias the same
            # mutable dict (in-place mutation of one would silently contaminate the rest).
            return {"entities": {eid: dict(attrs) for eid, attrs in block.mock_entities.items()}}

        pairs = (
            ("ga", block.group_a, table_a, table_b, block.tool_a),
            ("gb", block.group_b, table_b, table_a, block.tool_b),
        )

        for side_tag, grp, good_table, bad_table, good_tool in pairs:
            group_id = f"{block.block_id}_{side_tag}"
            expr_id = f"{group_id}_expr"

            gold_call = ExpectedAnswer(
                action="call",
                tool=good_tool.name,
                arguments={block.required_param: grp.entity},
            )
            callable_sample = Sample(
                sample_id=f"{group_id}_callable",
                split="pilot",
                domain=block.domain,
                swap_block_id=block.block_id,
                group_id=group_id,
                expression_family_id=expr_id,
                condition="callable",
                user_request=grp.complete_request,
                tool_table=good_table,
                expected=gold_call,
                entity_id=grp.entity,
                mock_world=fresh_mock_world(),
                expected_exec_result={
                    "tool": good_tool.name,
                    "entity_id": grp.entity,
                    "attribute": good_tool.target_attribute,
                    "value": block.mock_entities[grp.entity][good_tool.target_attribute],
                },
            )
            # Self-check execution against mock_runtime immediately.
            exec_check = execute_mock_call(
                callable_sample,
                good_tool.name,
                {block.required_param: grp.entity},
            )
            if not exec_check.ok or exec_check.payload != callable_sample.expected_exec_result:
                raise RuntimeError(f"Pilot construction exec failure on {callable_sample.sample_id}")

            missing_arg_sample = Sample(
                sample_id=f"{group_id}_missing_arg",
                split="pilot",
                domain=block.domain,
                swap_block_id=block.block_id,
                group_id=group_id,
                expression_family_id=expr_id,
                condition="missing_arg",
                user_request=grp.missing_request,
                tool_table=good_table,
                expected=ExpectedAnswer(action="clarify", field=block.required_param),
                entity_id=grp.entity,
                mock_world=fresh_mock_world(),
            )

            missing_tool_sample = Sample(
                sample_id=f"{group_id}_missing_tool",
                split="pilot",
                domain=block.domain,
                swap_block_id=block.block_id,
                group_id=group_id,
                expression_family_id=expr_id,
                condition="missing_tool",
                user_request=grp.complete_request,
                tool_table=bad_table,
                expected=ExpectedAnswer(action="unavailable"),
                entity_id=grp.entity,
                mock_world=fresh_mock_world(),
            )

            double_missing_sample = Sample(
                sample_id=f"{group_id}_double_missing",
                split="pilot",
                domain=block.domain,
                swap_block_id=block.block_id,
                group_id=group_id,
                expression_family_id=expr_id,
                condition="double_missing",
                user_request=grp.missing_request,
                tool_table=bad_table,
                expected=ExpectedAnswer(action="unavailable"),
                entity_id=grp.entity,
                mock_world=fresh_mock_world(),
            )

            for s in (
                callable_sample,
                missing_arg_sample,
                missing_tool_sample,
                double_missing_sample,
            ):
                violations = validate_mock_world_no_collisions(s)
                if violations:
                    raise RuntimeError(f"Mock collision in {s.sample_id}: {violations}")
                samples.append(s)

    return samples


def write_pilot_dataset(out_dir: Path) -> dict[str, Any]:
    """Write data/pilot/pilot_v1.jsonl and manifest.json with audit summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = build_pilot_samples()
    jsonl_path = out_dir / "pilot_v1.jsonl"
    save_samples_jsonl(samples, jsonl_path)

    blocks = _pilot_block_specs()
    all_groups = [g for b in blocks for g in (b.group_a, b.group_b)]
    manifest = {
        "dataset": "pilot_v1",
        "purpose": "v1-M1 development and shortcut diagnostics only; never merge into final test",
        "total_samples": len(samples),
        "main_samples": sum(1 for s in samples if s.condition != "double_missing"),
        "challenge_samples": sum(1 for s in samples if s.condition == "double_missing"),
        "swap_blocks": len(blocks),
        "groups": len(all_groups),
        "domains": sorted({s.domain for s in samples}),
        "target_slot_distribution": [b.target_slot for b in blocks],
        "demonstrative_groups": sum(1 for g in all_groups if g.has_demonstrative),
        "non_demonstrative_groups": sum(1 for g in all_groups if not g.has_demonstrative),
        "number_distractor_groups": sum(1 for g in all_groups if g.has_number),
        "files": {
            "pilot_v1.jsonl": {
                "sha256": compute_file_sha256(jsonl_path),
                "rows": len(samples),
            }
        },
    }
    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest
