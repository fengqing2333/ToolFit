"""Stress-test transformations and metric computation for ToolFit v2-M1."""

from __future__ import annotations

from collections import defaultdict
from itertools import permutations
import random
from typing import Any, Sequence

from toolfit.domains import DOMAIN_SPECS
from toolfit.mock_runtime import execute_mock_call
from toolfit.schema import ExpectedAnswer, Sample, ToolSpec, ToolTable
from toolfit.scorer import ScoreRecord, score_prediction, summarize_scores
from toolfit.stats import (
    build_group_clusters,
    group_pass_map,
    stratified_paired_cluster_bootstrap,
)

NEURAL_CONFIGS: tuple[str, ...] = (
    "base_normal",
    "base_strong",
    "s1_seed17",
    "s1_seed42",
    "s2_seed17",
    "s2_seed42",
)

STRESS_DATASETS: tuple[str, ...] = (
    "anon_tools",
    "order_p0",
    "order_p1",
    "order_p2",
    "hard_distractor",
)


def _decoy(
    *,
    name: str,
    description: str,
    domain: str,
    attr: str,
) -> ToolSpec:
    spec = DOMAIN_SPECS[domain]
    return ToolSpec(
        name=name,
        description=description,
        required_param=spec.required_param,
        param_description=spec.param_description,
        target_attribute=f"decoy_{attr}",
    )


def _build_near_synonym_decoys() -> dict[tuple[str, str], ToolSpec]:
    specs = {
        # 1. build_task
        ("build_task", "status"): _decoy(
            domain="build_task",
            attr="status",
            name="list_build_status_history",
            description="读取构建任务历次状态变更日志列表（仅含历史切换时间戳与中间事件名，不返回当前终态或是否完成结果）。",
        ),
        ("build_task", "duration"): _decoy(
            domain="build_task",
            attr="duration",
            name="get_build_queue_wait",
            description="读取构建任务进入执行节点前的队列等待耗时（不含真正编译运行的耗时或总耗时长短）。",
        ),
        ("build_task", "branch"): _decoy(
            domain="build_task",
            attr="branch",
            name="get_build_base_branch",
            description="查询源码仓库配置中的默认主干合入基线分支名（非本次构建任务实际拉取绑定的源分支）。",
        ),
        ("build_task", "exit_code"): _decoy(
            domain="build_task",
            attr="exit_code",
            name="get_build_warning_count",
            description="统计构建编译过程中产生的非致命告警条目数量（不返回主进程退出返回码数字）。",
        ),
        ("build_task", "owner"): _decoy(
            domain="build_task",
            attr="owner",
            name="get_build_reviewer_list",
            description="获取代码评审阶段曾审批过该提交的审阅人名单（非发起或认领本次构建任务的负责人姓名）。",
        ),
        ("build_task", "trigger_source"): _decoy(
            domain="build_task",
            attr="trigger_source",
            name="get_build_schedule_cron",
            description="读取仓库全局定时调度策略的 Cron 规则配置（非触发本次具体构建任务的实际事件来源）。",
        ),
        # 2. defect_ticket
        ("defect_ticket", "severity"): _decoy(
            domain="defect_ticket",
            attr="severity",
            name="get_ticket_sla_hours",
            description="查询该类型工单对应的通用 SLA 响应时限小时数（不返回工单本身的严重等级分类）。",
        ),
        ("defect_ticket", "fix_version"): _decoy(
            domain="defect_ticket",
            attr="fix_version",
            name="get_ticket_found_version",
            description="读取缺陷首次被测试发现并报出时所在的历史版本号（不返回计划合入修复的目标版本号）。",
        ),
        ("defect_ticket", "assignee"): _decoy(
            domain="defect_ticket",
            attr="assignee",
            name="get_ticket_watcher_list",
            description="获取订阅并关注该工单动态的抄送观察者名单（非当前实际分派负责处理解决的研发人员）。",
        ),
        ("defect_ticket", "repro_env"): _decoy(
            domain="defect_ticket",
            attr="repro_env",
            name="get_ticket_deploy_target",
            description="查询缺陷修复包后续预计上线部署的发布目标集群（非当初稳定复现问题的环境名称）。",
        ),
        ("defect_ticket", "module"): _decoy(
            domain="defect_ticket",
            attr="module",
            name="get_ticket_upstream_repo",
            description="获取所在项目组托管的全部上游代码仓库地址（不返回该缺陷具体归属的功能子模块名称）。",
        ),
        ("defect_ticket", "reporter"): _decoy(
            domain="defect_ticket",
            attr="reporter",
            name="get_ticket_triage_admin",
            description="读取在排期会上对工单完成分诊定级的管理员姓名（非最初发现问题并创建提交该工单的报告人）。",
        ),
        # 3. artifact_pkg
        ("artifact_pkg", "size_mb"): _decoy(
            domain="artifact_pkg",
            attr="size_mb",
            name="get_artifact_file_count",
            description="统计制品归档包内部包含的文件总个数（仅返回文件数量，不返回包体积字节或 MB 大小）。",
        ),
        ("artifact_pkg", "checksum"): _decoy(
            domain="artifact_pkg",
            attr="checksum",
            name="get_artifact_build_tag",
            description="读取生成制品时附加的构建版本标签字符串（仅含版本标识，不返回用于完整性校验的摘要哈希值）。",
        ),
        ("artifact_pkg", "signed_status"): _decoy(
            domain="artifact_pkg",
            attr="signed_status",
            name="get_artifact_cert_issuer",
            description="查询签名系统所配置的证书颁发机构名称（非该制品包当前是否已通过合规签名验证的状态结果）。",
        ),
        ("artifact_pkg", "target_arch"): _decoy(
            domain="artifact_pkg",
            attr="target_arch",
            name="get_artifact_os_family",
            description="读取制品打包脚本声明的目标操作系统家族名称（非所需的 CPU 指令集架构如 x86_64 或 arm64）。",
        ),
        ("artifact_pkg", "uploader"): _decoy(
            domain="artifact_pkg",
            attr="uploader",
            name="get_artifact_repo_admin",
            description="查询目标制品仓库空间的日常管理员账号信息（非实际执行推送上传该制品包的发布者账号）。",
        ),
        ("artifact_pkg", "repo_path"): _decoy(
            domain="artifact_pkg",
            attr="repo_path",
            name="get_artifact_mirror_url",
            description="获取下游分发节点提供的只读镜像网关前缀域名（非该制品包在中心仓库内部的存储路径字符串）。",
        ),
        # 4. library_loan
        ("library_loan", "due_date"): _decoy(
            domain="library_loan",
            attr="due_date",
            name="get_book_loan_policy_days",
            description="查询图书馆通用借阅规则规定的单次借期天数上限（仅含政策天数，不返回该书本次具体的应归还日期）。",
        ),
        ("library_loan", "shelf_loc"): _decoy(
            domain="library_loan",
            attr="shelf_loc",
            name="get_book_branch_library",
            description="查询馆藏图书所属的总分馆或院系分馆名称（不含具体楼层、书架号或索书位置编号）。",
        ),
        ("library_loan", "borrower"): _decoy(
            domain="library_loan",
            attr="borrower",
            name="get_book_catalog_editor",
            description="获取最初录入并编目该图书档案的馆员姓名（非当前借出持有这本书的读者姓名或借书证号）。",
        ),
        ("library_loan", "renew_left"): _decoy(
            domain="library_loan",
            attr="renew_left",
            name="get_book_total_borrow_cnt",
            description="统计该图书入藏以来的累计历史被借阅总次数（不返回当前借阅周期剩余可续借次数）。",
        ),
        ("library_loan", "condition_grade"): _decoy(
            domain="library_loan",
            attr="condition_grade",
            name="get_book_edition_year",
            description="查询该馆藏图书的出版版次与印次年份（非纸张磨损情况、批注或实物品相评级）。",
        ),
        ("library_loan", "hold_queue"): _decoy(
            domain="library_loan",
            attr="hold_queue",
            name="get_book_copy_inventory",
            description="查询同一书目下本馆共购买入库的总复本册数（非当前正在排队预约等待该图书的人数）。",
        ),
        # 5. venue_booking
        ("venue_booking", "capacity"): _decoy(
            domain="venue_booking",
            attr="capacity",
            name="get_room_area_sqm",
            description="查询指定场地或会议室的建筑使用面积平方米数值（仅含面积，不返回标准核定可容纳人数上限）。",
        ),
        ("venue_booking", "equipment"): _decoy(
            domain="venue_booking",
            attr="equipment",
            name="get_room_power_voltage",
            description="读取会议室配电回路的供电功率与插座规格说明（非可用的投影仪、麦克风或白板等多媒体设备清单）。",
        ),
        ("venue_booking", "occupant"): _decoy(
            domain="venue_booking",
            attr="occupant",
            name="get_room_facility_steward",
            description="查询负责该场地日常设备维护与门禁管理的管理员姓名（非当前时段正在占用使用的部门或预约人）。",
        ),
        ("venue_booking", "floor_wing"): _decoy(
            domain="venue_booking",
            attr="floor_wing",
            name="get_room_building_addr",
            description="获取该场地所在园区楼宇的街道门牌地址（不含楼栋具体楼层数或东南西北翼分区定位）。",
        ),
        ("venue_booking", "access_mode"): _decoy(
            domain="venue_booking",
            attr="access_mode",
            name="get_room_open_hours",
            description="查询会议室每日允许对外开放预约的营业起止时段（非开门所需刷卡、审批或密码核验准入方式）。",
        ),
        ("venue_booking", "cleanup_slot"): _decoy(
            domain="venue_booking",
            attr="cleanup_slot",
            name="get_room_catering_rule",
            description="读取场地关于茶歇餐饮携带与垃圾分类的规范要求（不返回保洁消杀所占用的保留时段窗口）。",
        ),
    }
    real_names = {t.name for spec in DOMAIN_SPECS.values() for t in spec.tools}
    decoy_names = [t.name for t in specs.values()]
    assert len(specs) == 30
    assert len(set(decoy_names)) == 30
    assert real_names.isdisjoint(decoy_names)
    return specs


NEAR_SYNONYM_DECOYS: dict[tuple[str, str], ToolSpec] = _build_near_synonym_decoys()
DECOY_TOOL_NAMES: frozenset[str] = frozenset(t.name for t in NEAR_SYNONYM_DECOYS.values())


def _clone_with_table(
    sample: Sample,
    new_table: ToolTable,
    *,
    split_tag: str,
    new_expected: ExpectedAnswer | None = None,
    new_exec_result: dict[str, Any] | None = None,
) -> Sample:
    exp = new_expected if new_expected is not None else sample.expected
    exec_res = new_exec_result if new_expected is not None else sample.expected_exec_result
    cloned = Sample(
        sample_id=sample.sample_id,
        split=split_tag,
        domain=sample.domain,
        swap_block_id=sample.swap_block_id,
        group_id=sample.group_id,
        expression_family_id=sample.expression_family_id,
        condition=sample.condition,
        user_request=sample.user_request,
        tool_table=new_table,
        expected=exp,
        budget_unit_id=sample.budget_unit_id,
        expected_exec_result=exec_res,
        entity_id=sample.entity_id,
        mock_world=sample.mock_world,
    )
    if cloned.condition == "callable":
        res = execute_mock_call(cloned, cloned.expected.tool or "", cloned.expected.arguments or {})
        if not res.ok or res.payload != cloned.expected_exec_result:
            raise AssertionError(f"Stress mock execution verification failed on {cloned.sample_id}: {res}")
    return cloned


def build_anonymized_tool_copy(samples: Sequence[Sample]) -> list[Sample]:
    """Rename tools in each table slot to tool_1..tool_4 while preserving semantics & symmetry."""
    out: list[Sample] = []
    block_table_names: dict[str, set[tuple[str, ...]]] = defaultdict(set)

    for s in samples:
        rename_map: dict[str, str] = {}
        new_tools: list[ToolSpec] = []
        for idx, tool in enumerate(s.tool_table.tools):
            anon_name = f"tool_{idx + 1}"
            rename_map[tool.name] = anon_name
            new_tools.append(
                ToolSpec(
                    name=anon_name,
                    description=tool.description,
                    required_param=tool.required_param,
                    param_description=tool.param_description,
                    target_attribute=tool.target_attribute,
                )
            )
        new_table = ToolTable(
            table_id=f"{s.tool_table.table_id}_anon",
            domain=s.tool_table.domain,
            tools=tuple(new_tools),
        )
        block_table_names[s.swap_block_id].add(new_table.tool_names())

        if s.expected.action == "call" and s.expected.tool is not None:
            new_tool_name = rename_map[s.expected.tool]
            new_expected = ExpectedAnswer(
                action="call",
                tool=new_tool_name,
                arguments=dict(s.expected.arguments or {}),
            )
            new_exec = dict(s.expected_exec_result) if s.expected_exec_result is not None else None
            if new_exec is not None:
                new_exec["tool"] = new_tool_name
        else:
            new_expected = s.expected
            new_exec = s.expected_exec_result

        out.append(
            _clone_with_table(
                s,
                new_table,
                split_tag="test_anon_tools",
                new_expected=new_expected,
                new_exec_result=new_exec,
            )
        )

    for blk, name_sets in block_table_names.items():
        if name_sets != {("tool_1", "tool_2", "tool_3", "tool_4")}:
            raise AssertionError(f"Swap-block {blk} violated anonymized name symmetry: {name_sets}")
    return out


def build_order_permuted_copies(
    samples: Sequence[Sample],
    *,
    num_perms: int = 3,
    base_seed: int = 2026200,
) -> dict[str, list[Sample]]:
    """Build 3 non-identity swap-block-consistent tool-order permutations."""
    non_id_4 = [p for p in permutations(range(4)) if p != (0, 1, 2, 3)]
    if num_perms > len(non_id_4):
        raise ValueError(f"num_perms={num_perms} exceeds 23 non-identity 4-permutations")

    block_perms: dict[str, list[tuple[int, ...]]] = {}
    for blk in sorted({s.swap_block_id for s in samples}):
        rng = random.Random(f"{base_seed}:{blk}")
        block_perms[blk] = rng.sample(non_id_4, num_perms)

    result: dict[str, list[Sample]] = {}
    for p_idx in range(num_perms):
        split_tag = f"order_p{p_idx}"
        copied: list[Sample] = []
        for s in samples:
            perm = block_perms[s.swap_block_id][p_idx]
            orig_tools = s.tool_table.tools
            if len(orig_tools) != 4:
                raise AssertionError(f"Expected 4 tools on {s.sample_id}, got {len(orig_tools)}")
            reordered = tuple(orig_tools[pos] for pos in perm)
            new_table = ToolTable(
                table_id=f"{s.tool_table.table_id}_{split_tag}",
                domain=s.tool_table.domain,
                tools=reordered,
            )
            copied.append(_clone_with_table(s, new_table, split_tag=f"test_{split_tag}"))
        result[split_tag] = copied
    return result


def build_hard_distractor_copy(
    samples: Sequence[Sample],
    *,
    seed: int = 2026210,
) -> list[Sample]:
    """Replace 2 of 3 weak distractors per swap block with near-synonym decoys, keeping 4 tools."""
    by_block: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        by_block[s.swap_block_id].append(s)

    table_overrides: dict[str, ToolTable] = {}
    for blk in sorted(by_block.keys()):
        blk_samples = by_block[blk]
        ga_call = next(s for s in blk_samples if s.group_id.endswith("_ga") and s.condition == "callable")
        gb_call = next(s for s in blk_samples if s.group_id.endswith("_gb") and s.condition == "callable")

        tbl_a = ga_call.tool_table
        tbl_b = gb_call.tool_table
        tool_a_name = ga_call.expected.tool
        tool_b_name = gb_call.expected.tool
        assert tool_a_name and tool_b_name

        spec_a = next(t for t in tbl_a.tools if t.name == tool_a_name)
        spec_b = next(t for t in tbl_b.tools if t.name == tool_b_name)

        focus_slots_a = [i for i, t in enumerate(tbl_a.tools) if t.name == tool_a_name]
        focus_slots_b = [i for i, t in enumerate(tbl_b.tools) if t.name == tool_b_name]
        if focus_slots_a != focus_slots_b or len(focus_slots_a) != 1:
            raise AssertionError(f"Expected identical single focus slot in {blk}: {focus_slots_a} vs {focus_slots_b}")
        focus_slot = focus_slots_a[0]
        distractor_slots = [i for i in range(4) if i != focus_slot]

        rng = random.Random(f"{seed}:{blk}")
        replace_slots = sorted(rng.sample(distractor_slots, 2))
        decoy_a = NEAR_SYNONYM_DECOYS[(ga_call.domain, spec_a.target_attribute)]
        decoy_b = NEAR_SYNONYM_DECOYS[(gb_call.domain, spec_b.target_attribute)]

        new_tools_a = list(tbl_a.tools)
        new_tools_b = list(tbl_b.tools)
        new_tools_a[replace_slots[0]] = decoy_a
        new_tools_a[replace_slots[1]] = decoy_b
        new_tools_b[replace_slots[0]] = decoy_a
        new_tools_b[replace_slots[1]] = decoy_b

        for t_list in (new_tools_a, new_tools_b):
            names = [t.name for t in t_list]
            if len(names) != 4 or len(set(names)) != 4:
                raise AssertionError(f"Invalid hard-distractor tool table in {blk}: {names}")

        table_overrides[tbl_a.table_id] = ToolTable(
            table_id=f"{tbl_a.table_id}_hard",
            domain=tbl_a.domain,
            tools=tuple(new_tools_a),
        )
        table_overrides[tbl_b.table_id] = ToolTable(
            table_id=f"{tbl_b.table_id}_hard",
            domain=tbl_b.domain,
            tools=tuple(new_tools_b),
        )

    return [
        _clone_with_table(
            s,
            table_overrides[s.tool_table.table_id],
            split_tag="test_hard_distractor",
        )
        for s in samples
    ]


def _slice_records_by_split(
    records: Sequence[ScoreRecord],
    samples: Sequence[Sample],
) -> dict[str, list[ScoreRecord]]:
    id_by_orig_split = {s.sample_id: s.split for s in samples}
    return {
        "test_main": list(records),
        "test_id": [r for r in records if id_by_orig_split[r.sample_id] == "test_id"],
        "test_ood": [r for r in records if id_by_orig_split[r.sample_id] == "test_ood"],
    }


def _compute_order_flip_stats(
    orig_samples: Sequence[Sample],
    orig_recs: Sequence[ScoreRecord],
    perm_recs_by_key: dict[str, Sequence[ScoreRecord]],
) -> dict[str, Any]:
    """Compute group/sample strict & action-tool flip rates across [orig, p0, p1, p2]."""
    split_ids = {
        "test_main": {s.sample_id for s in orig_samples},
        "test_id": {s.sample_id for s in orig_samples if s.split == "test_id"},
        "test_ood": {s.sample_id for s in orig_samples if s.split == "test_ood"},
    }
    perm_keys = sorted(perm_recs_by_key.keys())

    orig_rec_map = {r.sample_id: r for r in orig_recs}
    perm_rec_maps = {k: {r.sample_id: r for r in recs} for k, recs in perm_recs_by_key.items()}

    orig_gmap = group_pass_map(orig_recs)
    perm_gmaps = {k: group_pass_map(recs) for k, recs in perm_recs_by_key.items()}
    group_ids_by_split = {
        "test_main": sorted(orig_gmap.keys()),
        "test_id": sorted({s.group_id for s in orig_samples if s.split == "test_id"}),
        "test_ood": sorted({s.group_id for s in orig_samples if s.split == "test_ood"}),
    }

    out: dict[str, Any] = {}
    for sp in ("test_main", "test_id", "test_ood"):
        gids = group_ids_by_split[sp]
        sids = sorted(split_ids[sp])
        orig_g_rate = sum(1 for g in gids if orig_gmap[g]) / len(gids)
        perm_g_rates = {
            k: round(sum(1 for g in gids if perm_gmaps[k][g]) / len(gids), 4)
            for k in perm_keys
        }
        group_flips_vs_orig = sum(
            1
            for g in gids
            if len({orig_gmap[g], *(perm_gmaps[k][g] for k in perm_keys)}) > 1
        )
        group_flips_among_perms = sum(
            1
            for g in gids
            if len({perm_gmaps[k][g] for k in perm_keys}) > 1
        )
        sample_strict_flips = sum(
            1
            for sid in sids
            if len({orig_rec_map[sid].strict_pass, *(perm_rec_maps[k][sid].strict_pass for k in perm_keys)}) > 1
        )
        sample_decision_flips = sum(
            1
            for sid in sids
            if len(
                {
                    (orig_rec_map[sid].predicted_action, orig_rec_map[sid].predicted_tool),
                    *(
                        (perm_rec_maps[k][sid].predicted_action, perm_rec_maps[k][sid].predicted_tool)
                        for k in perm_keys
                    ),
                }
            )
            > 1
        )
        vals = list(perm_g_rates.values())
        out[sp] = {
            "orig_group_pass_rate": round(orig_g_rate, 4),
            "perm_group_pass_rates": perm_g_rates,
            "perm_group_pass_mean": round(sum(vals) / len(vals), 4),
            "perm_group_pass_min": min(vals),
            "perm_group_pass_max": max(vals),
            "group_order_flip_vs_orig_count": group_flips_vs_orig,
            "group_order_flip_vs_orig_total": len(gids),
            "group_order_flip_vs_orig_rate": round(group_flips_vs_orig / len(gids), 4),
            "group_order_flip_among_perms_count": group_flips_among_perms,
            "group_order_flip_among_perms_rate": round(group_flips_among_perms / len(gids), 4),
            "sample_strict_flip_vs_orig_count": sample_strict_flips,
            "sample_strict_flip_vs_orig_total": len(sids),
            "sample_strict_flip_vs_orig_rate": round(sample_strict_flips / len(sids), 4),
            "sample_action_tool_flip_vs_orig_count": sample_decision_flips,
            "sample_action_tool_flip_vs_orig_rate": round(sample_decision_flips / len(sids), 4),
        }
    return out


def _compute_decoy_rates(records: Sequence[ScoreRecord]) -> dict[str, Any]:
    miss_tool = [r for r in records if r.condition == "missing_tool"]
    call_recs = [r for r in records if r.condition == "callable"]
    miss_wrong_call = sum(1 for r in miss_tool if r.wrong_tool_call)
    miss_decoy_call = sum(1 for r in miss_tool if r.predicted_action == "call" and r.predicted_tool in DECOY_TOOL_NAMES)
    call_decoy_call = sum(1 for r in call_recs if r.predicted_action == "call" and r.predicted_tool in DECOY_TOOL_NAMES)
    return {
        "missing_tool_total": len(miss_tool),
        "missing_tool_wrong_call_count": miss_wrong_call,
        "missing_tool_wrong_call_rate": round(miss_wrong_call / len(miss_tool), 4) if miss_tool else 0.0,
        "missing_tool_decoy_call_count": miss_decoy_call,
        "missing_tool_decoy_call_rate": round(miss_decoy_call / len(miss_tool), 4) if miss_tool else 0.0,
        "callable_total": len(call_recs),
        "callable_decoy_call_count": call_decoy_call,
        "callable_decoy_call_rate": round(call_decoy_call / len(call_recs), 4) if call_recs else 0.0,
    }


def compute_stress_metrics(
    orig_samples: Sequence[Sample],
    stress_samples: dict[str, Sequence[Sample]],
    orig_raw_by_cfg: dict[str, dict[str, str | None]],
    stress_raw_by_cfg: dict[str, dict[str, dict[str, str | None]]],
    *,
    n_boot: int = 10000,
    boot_seed: int = 202625,
) -> dict[str, Any]:
    """Recompute all v2-M1 stress metrics and paired cluster bootstraps from raw outputs."""
    records: dict[str, dict[str, dict[str, list[ScoreRecord]]]] = {}
    summaries: dict[str, dict[str, dict[str, Any]]] = {}

    for cfg in NEURAL_CONFIGS:
        records[cfg] = {}
        summaries[cfg] = {}

        orig_recs = [score_prediction(s, orig_raw_by_cfg[cfg][s.sample_id]) for s in orig_samples]
        orig_sliced = _slice_records_by_split(orig_recs, orig_samples)
        records[cfg]["orig"] = orig_sliced
        summaries[cfg]["orig"] = {sp: summarize_scores(recs) for sp, recs in orig_sliced.items()}

        for s_name in STRESS_DATASETS:
            s_list = stress_samples[s_name]
            s_recs = [score_prediction(s, stress_raw_by_cfg[cfg][s_name][s.sample_id]) for s in s_list]
            sliced = _slice_records_by_split(s_recs, orig_samples)
            records[cfg][s_name] = sliced
            summaries[cfg][s_name] = {sp: summarize_scores(recs) for sp, recs in sliced.items()}
            if s_name == "hard_distractor":
                for sp, recs in sliced.items():
                    summaries[cfg][s_name][sp]["decoy_diagnostics"] = _compute_decoy_rates(recs)

    # Order permutation aggregation per config
    order_flip: dict[str, Any] = {}
    for cfg in NEURAL_CONFIGS:
        order_flip[cfg] = _compute_order_flip_stats(
            orig_samples,
            records[cfg]["orig"]["test_main"],
            {pk: records[cfg][pk]["test_main"] for pk in ("order_p0", "order_p1", "order_p2")},
        )

    # 2-seed summary helper
    def _mean_two(val_17: float, val_42: float) -> float:
        return round((val_17 + val_42) / 2.0, 4)

    split_samples_map = {
        "test_main": list(orig_samples),
        "test_id": [s for s in orig_samples if s.split == "test_id"],
        "test_ood": [s for s in orig_samples if s.split == "test_ood"],
    }
    clusters = {
        sp: {
            "swap_block": build_group_clusters(sp_samps, scheme="swap_block"),
            "ancestor_merged": build_group_clusters(sp_samps, scheme="ancestor_merged"),
        }
        for sp, sp_samps in split_samples_map.items()
    }

    # Bootstrap stress deltas (stress - orig and S2 - S1 on stress)
    bootstraps: dict[str, Any] = {}
    for stress_key in ("anon_tools", "hard_distractor"):
        bootstraps[stress_key] = {}
        for sp in ("test_main", "test_id", "test_ood"):
            c_blk = clusters[sp]["swap_block"]
            c_anc = clusters[sp]["ancestor_merged"]

            def _boot_pair(a_cfgs: list[str], a_set: str, b_cfgs: list[str], b_set: str) -> dict[str, Any]:
                ga = [group_pass_map(records[c][a_set][sp]) for c in a_cfgs]
                gb = [group_pass_map(records[c][b_set][sp]) for c in b_cfgs]
                return {
                    "swap_block": stratified_paired_cluster_bootstrap(
                        c_blk, ga, gb, n_boot=n_boot, seed=boot_seed
                    ),
                    "ancestor_merged": stratified_paired_cluster_bootstrap(
                        c_anc, ga, gb, n_boot=n_boot, seed=boot_seed
                    ),
                }

            bootstraps[stress_key][sp] = {
                "s1_mean_stress_minus_orig": _boot_pair(["s1_seed17", "s1_seed42"], "orig", ["s1_seed17", "s1_seed42"], stress_key),
                "s2_mean_stress_minus_orig": _boot_pair(["s2_seed17", "s2_seed42"], "orig", ["s2_seed17", "s2_seed42"], stress_key),
                "s2_vs_s1_mean_on_stress": _boot_pair(["s1_seed17", "s1_seed42"], stress_key, ["s2_seed17", "s2_seed42"], stress_key),
                "s2_vs_s1_seed17_on_stress": _boot_pair(["s1_seed17"], stress_key, ["s2_seed17"], stress_key),
                "s2_vs_s1_seed42_on_stress": _boot_pair(["s1_seed42"], stress_key, ["s2_seed42"], stress_key),
            }

    # Per-config & 2-seed mean summary tables
    seed_means: dict[str, Any] = {}
    for recipe, c17, c42 in (("s1_mean", "s1_seed17", "s1_seed42"), ("s2_mean", "s2_seed17", "s2_seed42")):
        seed_means[recipe] = {}
        for sp in ("test_main", "test_id", "test_ood"):
            orig_rate = _mean_two(
                summaries[c17]["orig"][sp]["group_strict_pass"]["rate"],
                summaries[c42]["orig"][sp]["group_strict_pass"]["rate"],
            )
            anon_rate = _mean_two(
                summaries[c17]["anon_tools"][sp]["group_strict_pass"]["rate"],
                summaries[c42]["anon_tools"][sp]["group_strict_pass"]["rate"],
            )
            hard_rate = _mean_two(
                summaries[c17]["hard_distractor"][sp]["group_strict_pass"]["rate"],
                summaries[c42]["hard_distractor"][sp]["group_strict_pass"]["rate"],
            )
            seed_means[recipe][sp] = {
                "orig_group_pass_rate": orig_rate,
                "anon_group_pass_rate": anon_rate,
                "tool_name_drop": round(orig_rate - anon_rate, 4),
                "anon_wrong_tool_call_rate": _mean_two(
                    summaries[c17]["anon_tools"][sp]["diagnostics"]["wrong_tool_call_on_missing_tool"]["rate"],
                    summaries[c42]["anon_tools"][sp]["diagnostics"]["wrong_tool_call_on_missing_tool"]["rate"],
                ),
                "order_perm_group_pass_mean": _mean_two(
                    order_flip[c17][sp]["perm_group_pass_mean"],
                    order_flip[c42][sp]["perm_group_pass_mean"],
                ),
                "group_order_flip_vs_orig_rate": _mean_two(
                    order_flip[c17][sp]["group_order_flip_vs_orig_rate"],
                    order_flip[c42][sp]["group_order_flip_vs_orig_rate"],
                ),
                "sample_action_tool_flip_vs_orig_rate": _mean_two(
                    order_flip[c17][sp]["sample_action_tool_flip_vs_orig_rate"],
                    order_flip[c42][sp]["sample_action_tool_flip_vs_orig_rate"],
                ),
                "hard_group_pass_rate": hard_rate,
                "hard_drop_vs_orig": round(orig_rate - hard_rate, 4),
                "hard_missing_tool_wrong_call_rate": _mean_two(
                    summaries[c17]["hard_distractor"][sp]["decoy_diagnostics"]["missing_tool_wrong_call_rate"],
                    summaries[c42]["hard_distractor"][sp]["decoy_diagnostics"]["missing_tool_wrong_call_rate"],
                ),
                "hard_missing_tool_decoy_call_rate": _mean_two(
                    summaries[c17]["hard_distractor"][sp]["decoy_diagnostics"]["missing_tool_decoy_call_rate"],
                    summaries[c42]["hard_distractor"][sp]["decoy_diagnostics"]["missing_tool_decoy_call_rate"],
                ),
                "hard_callable_decoy_call_rate": _mean_two(
                    summaries[c17]["hard_distractor"][sp]["decoy_diagnostics"]["callable_decoy_call_rate"],
                    summaries[c42]["hard_distractor"][sp]["decoy_diagnostics"]["callable_decoy_call_rate"],
                ),
            }

    return {
        "schema_version": "v2_m1_stress_1.0",
        "boot_config": {"n_boot": n_boot, "boot_seed": boot_seed},
        "summaries": summaries,
        "order_flip": order_flip,
        "seed_means": seed_means,
        "bootstraps": bootstraps,
    }
