"""V2-M2.1 controlled position intervention, action margins, PosOnly/Balanced builders, and joint audit."""

from __future__ import annotations

from collections import Counter, defaultdict
import gc
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn.functional as F

from toolfit.domains import (
    ALL_DOMAINS,
    CONTEXT_CLAUSES,
    DEMONSTRATIVES,
    DOMAIN_SPECS,
    PILOT_ENTITIES,
    make_mock_entity_record,
    normalize_skeleton,
)
from toolfit.infer import load_model_and_tokenizer
from toolfit.mock_runtime import execute_mock_call, validate_mock_world_no_collisions
from toolfit.prompts import build_messages, encode_sft_example, verify_paired_target_tokens
from toolfit.schema import (
    ExpectedAnswer,
    Sample,
    ToolSpec,
    ToolTable,
    parse_action_json,
)
from toolfit.scorer import ScoreRecord, score_prediction, summarize_scores
from toolfit.stats import (
    build_group_clusters,
    build_sample_clusters,
    compute_paired_transitions,
    group_pass_map,
    sample_pass_map,
    stratified_paired_cluster_bootstrap,
)

ACTION_PREFIX_STR = '{"action": "'
CANONICAL_ACTION_TAILS: dict[str, str] = {
    "call": 'call",',
    "clarify": 'clarify",',
    "unavailable": 'unavailable"}',
}

CONFIRM_CONTEXT_CLAUSES: tuple[str, ...] = (
    "刚汇总到第 4 份月报里，",
    "连续核对了 9 分钟后，",
    "切换第 5 个看板标签时，",
    "比对过 3 次本地快照，",
)

# Fresh phrasing templates isolated from all v1 train/dev/test_id/test_ood templates.
CONFIRM_TEMPLATES: dict[tuple[str, str], str] = {
    ("build_task", "status"): "{ctx}麻烦确认一下{subj}目前是还在执行还是已落盘结束？",
    ("build_task", "duration"): "{ctx}能查出{subj}从启动跑到结束总共用了多久时间吗？",
    ("build_task", "branch"): "{ctx}帮我看下{subj}当时是从哪个代码分支签出构建的。",
    ("build_task", "owner"): "{ctx}我想核实{subj}登记的责任人归属到底是谁。",
    ("defect_ticket", "severity"): "{ctx}请帮忙看看{subj}在系统里标记的危机级别属于哪一档。",
    ("defect_ticket", "fix_version"): "{ctx}能否查到{subj}准备打包放进哪个修订发布版本？",
    ("defect_ticket", "assignee"): "{ctx}我想知道{subj}如今具体流转到了哪位同事名下？",
    ("defect_ticket", "module"): "{ctx}帮我定位一下{subj}挂靠在哪个子系统模块下。",
    ("artifact_pkg", "size_mb"): "{ctx}请读取{subj}打包成品占用的磁盘空间体积是多少兆？",
    ("artifact_pkg", "checksum"): "{ctx}帮我提取{subj}入库时生成的完整性摘要指纹。",
    ("artifact_pkg", "signed_status"): "{ctx}麻烦看一眼{subj}究竟有没有挂上合法数字签章？",
    ("artifact_pkg", "target_arch"): "{ctx}请核实{subj}编译产出是跑在哪一种硬件芯片指令集上的。",
    ("library_loan", "due_date"): "{ctx}请替我查阅{subj}这轮借出记录最迟归还日期是几号？",
    ("library_loan", "shelf_loc"): "{ctx}帮忙指一下{subj}在图书馆馆舍里的实体存放排架。",
    ("library_loan", "borrower"): "{ctx}能查出{subj}此刻被哪一位持卡读者借走了吗？",
    ("library_loan", "hold_queue"): "{ctx}我想确认{subj}后边如今排了多少位预约候补读者。",
    ("venue_booking", "capacity"): "{ctx}请核实一下{subj}日常最多允许坐进去多少名参会者？",
    ("venue_booking", "equipment"): "{ctx}帮我看下{subj}内部预先配好了哪些投屏与音频设施。",
    ("venue_booking", "occupant"): "{ctx}请问{subj}眼下这一档期是被哪个项目组占用了？",
    ("venue_booking", "floor_wing"): "{ctx}麻烦确认{subj}具体设在园区大楼的第几层哪一侧？",
}

CONFIRM_ENTITIES_ZH: tuple[str, ...] = (
    "曦羽", "沧澜", "锦书", "景明", "寒烟", "若水", "星野", "清晏",
    "鸣蝉", "南乔", "北辰", "霁月", "流年", "舒望", "予安", "素问",
)
CONFIRM_ENTITIES_ALNUM: tuple[str, ...] = (
    "C2-91", "C2-92", "C2-93", "C2-94", "C2-95", "C2-96", "C2-97", "C2-98",
    "K9-41", "K9-42", "K9-43", "K9-44", "K9-45", "K9-46", "K9-47", "K9-48",
)
CONFIRM_ENTITIES_NUM: tuple[str, ...] = (
    "70011", "70022", "70033", "70044", "70055", "70066", "70077", "70088",
)


def _clone_sample(
    s: Sample,
    *,
    sample_id: str | None = None,
    split: str | None = None,
    group_id: str | None = None,
    swap_block_id: str | None = None,
    tool_table: ToolTable | None = None,
) -> Sample:
    return Sample(
        sample_id=sample_id or s.sample_id,
        split=split or s.split,
        domain=s.domain,
        swap_block_id=swap_block_id or s.swap_block_id,
        group_id=group_id or s.group_id,
        expression_family_id=s.expression_family_id,
        condition=s.condition,
        user_request=s.user_request,
        tool_table=tool_table or s.tool_table,
        expected=s.expected,
        budget_unit_id=s.budget_unit_id,
        expected_exec_result=s.expected_exec_result,
        entity_id=s.entity_id,
        mock_world=s.mock_world,
    )


def _reposition_tool_preserving_order(
    tools: Sequence[ToolSpec],
    focus_tool_name: str,
    target_slot: int,
) -> tuple[ToolSpec, ...]:
    """Place focus_tool_name at target_slot (0..3) keeping remaining tools in exact relative order."""
    if not (0 <= target_slot < len(tools)):
        raise ValueError(f"Invalid target_slot {target_slot} for {len(tools)} tools")
    matches = [t for t in tools if t.name == focus_tool_name]
    if len(matches) != 1:
        raise AssertionError(f"Expected single occurrence of {focus_tool_name!r}, found {len(matches)}")
    focus = matches[0]
    others = [t for t in tools if t.name != focus_tool_name]
    others.insert(target_slot, focus)
    return tuple(others)


def _reposition_slot_preserving_order(
    tools: Sequence[ToolSpec],
    orig_slot: int,
    target_slot: int,
) -> tuple[ToolSpec, ...]:
    """Move tool at orig_slot to target_slot keeping all other tools in exact relative order."""
    focus = tools[orig_slot]
    others = [t for idx, t in enumerate(tools) if idx != orig_slot]
    others.insert(target_slot, focus)
    return tuple(others)


def target_slot_counts(
    samples: Sequence[Sample],
    condition: str,
) -> list[int]:
    """Return 1-based target slot counts [pos1, pos2, pos3, pos4] using callable ground-truth tool."""
    ref: dict[str, str] = {}
    for s in samples:
        if s.condition == "callable":
            key = s.budget_unit_id if s.budget_unit_id else s.group_id
            if s.expected.tool is None:
                raise AssertionError(f"Missing expected.tool on {s.sample_id}")
            ref[key] = s.expected.tool

    counts = [0, 0, 0, 0]
    for s in samples:
        if s.condition != condition:
            continue
        key = s.budget_unit_id if s.budget_unit_id else s.group_id
        t_name = ref[key]
        pos = [i for i, t in enumerate(s.tool_table.tools) if t.name == t_name]
        if len(pos) != 1:
            raise AssertionError(f"Expected {t_name!r} once in {s.sample_id}, got {pos}")
        counts[pos[0]] += 1
    return counts


# ---------------------------------------------------------------------------
# Experiment A: Controlled Position Intervention (Fixed Model Weights)
# ---------------------------------------------------------------------------

def build_position_intervention_sets(
    samples: Sequence[Sample],
    split_label: str,
) -> dict[str, list[Sample]]:
    """Construct pos_1..pos_4 controlled copies preserving relative distractor order & swap symmetry."""
    by_block: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        by_block[s.swap_block_id].append(s)

    tables_by_pos: dict[int, dict[str, ToolTable]] = {k: {} for k in range(4)}
    for blk in sorted(by_block.keys()):
        blk_samples = by_block[blk]
        ga_call = next(s for s in blk_samples if s.group_id.endswith("_ga") and s.condition == "callable")
        gb_call = next(s for s in blk_samples if s.group_id.endswith("_gb") and s.condition == "callable")
        tbl_a = ga_call.tool_table
        tbl_b = gb_call.tool_table
        tool_a = ga_call.expected.tool or ""
        tool_b = gb_call.expected.tool or ""

        pos_a = [i for i, t in enumerate(tbl_a.tools) if t.name == tool_a]
        pos_b = [i for i, t in enumerate(tbl_b.tools) if t.name == tool_b]
        if len(pos_a) != 1 or pos_a != pos_b:
            raise AssertionError(f"Focus slot mismatch in {blk}: {pos_a} vs {pos_b}")
        orig_slot = pos_a[0]
        dist_a = [t.name for i, t in enumerate(tbl_a.tools) if i != orig_slot]
        dist_b = [t.name for i, t in enumerate(tbl_b.tools) if i != orig_slot]
        if dist_a != dist_b:
            raise AssertionError(f"Distractor order mismatch in {blk}: {dist_a} vs {dist_b}")

        for k in range(4):
            tables_by_pos[k][tbl_a.table_id] = ToolTable(
                table_id=f"{tbl_a.table_id}_pos{k + 1}",
                domain=tbl_a.domain,
                tools=_reposition_slot_preserving_order(tbl_a.tools, orig_slot, k),
            )
            tables_by_pos[k][tbl_b.table_id] = ToolTable(
                table_id=f"{tbl_b.table_id}_pos{k + 1}",
                domain=tbl_b.domain,
                tools=_reposition_slot_preserving_order(tbl_b.tools, orig_slot, k),
            )

    out: dict[str, list[Sample]] = {}
    for k in range(4):
        pos_key = f"pos_{k + 1}"
        pos_list: list[Sample] = []
        for s in samples:
            new_tbl = tables_by_pos[k][s.tool_table.table_id]
            new_s = _clone_sample(s, split=f"{split_label}_{pos_key}", tool_table=new_tbl)
            if new_s.condition == "callable":
                res = execute_mock_call(new_s, new_s.expected.tool or "", new_s.expected.arguments or {})
                if not res.ok or res.payload != new_s.expected_exec_result:
                    raise AssertionError(f"Mock exec mismatch on {new_s.sample_id} {pos_key}")
            pos_list.append(new_s)
        n_cond = sum(1 for x in pos_list if x.condition == "callable")
        expected_vec = [0, 0, 0, 0]
        expected_vec[k] = n_cond
        if target_slot_counts(pos_list, "callable") != expected_vec:
            raise AssertionError(f"callable target slots invalid for {pos_key}")
        if target_slot_counts(pos_list, "missing_arg") != expected_vec:
            raise AssertionError(f"missing_arg target slots invalid for {pos_key}")
        out[pos_key] = pos_list
    return out


# ---------------------------------------------------------------------------
# Experiment B: S-Mix-PosOnly (Minimal Intervention) & S-Mix-Balanced (Stratified Random)
# ---------------------------------------------------------------------------

def infer_smix_unit_sources(smix_orig: Sequence[Sample]) -> dict[str, str]:
    """Identify S1 vs S2 source per budget_unit_id directly from S-Mix-Original structure."""
    by_unit: dict[str, dict[str, Sample]] = defaultdict(dict)
    for s in smix_orig:
        if s.budget_unit_id is None:
            raise ValueError(f"Missing budget_unit_id on {s.sample_id}")
        by_unit[s.budget_unit_id][s.condition] = s

    sources: dict[str, str] = {}
    required_conditions = ("callable", "missing_arg", "missing_tool")
    for uid in sorted(by_unit.keys()):
        d = by_unit[uid]
        missing = [c for c in required_conditions if c not in d]
        if missing:
            raise ValueError(
                f"Unit {uid} is missing required condition(s) {missing}; "
                f"S-Mix-Original structure is incomplete"
            )
        parts = uid.split("_")
        if len(parts) < 2 or not parts[1].isdigit():
            raise ValueError(f"Unexpected unit id format: {uid!r}")
        unit_num = int(parts[1])
        same_tbl = d["callable"].tool_table.tool_names() == d["missing_arg"].tool_table.tool_names()
        same_req = d["callable"].user_request == d["missing_tool"].user_request
        expected_src = "S1" if (unit_num % 40 % 2) == 0 else "S2"
        inferred = "S2" if (same_tbl and same_req) else "S1"
        if inferred != expected_src:
            raise AssertionError(f"Source structure mismatch on {uid}: {inferred} vs {expected_src}")
        sources[uid] = inferred
    return sources


def build_smix_posonly_dataset(
    smix_orig: Sequence[Sample],
    *,
    seed: int = 2026211,
) -> tuple[list[Sample], dict[str, str]]:
    """Eliminate positional skew in S-Mix-Original by permuting tool lists only within (domain, source)."""
    if len(smix_orig) != 360:
        raise ValueError(f"Expected 360 samples in S-Mix-Original, got {len(smix_orig)}")

    sources = infer_smix_unit_sources(smix_orig)
    by_unit: dict[str, dict[str, Sample]] = defaultdict(dict)
    ordered_units: list[str] = []
    for s in smix_orig:
        uid = s.budget_unit_id or ""
        if uid not in by_unit:
            ordered_units.append(uid)
        by_unit[uid][s.condition] = s

    rng = random.Random(seed)
    call_slot_assign: dict[str, int] = {}
    ma_slot_assign: dict[str, int] = {}
    mt_slot_assign: dict[str, int] = {}

    for domain in sorted({s.domain for s in smix_orig}):
        for src in ("S1", "S2"):
            uids = [u for u in ordered_units if by_unit[u]["callable"].domain == domain and sources[u] == src]
            if len(uids) != 20:
                raise AssertionError(f"Expected 20 units in ({domain}, {src}), got {len(uids)}")
            if src == "S1":
                c_slots = [0, 1, 2, 3] * 5
                m_slots = [0, 1, 2, 3] * 5
                rng.shuffle(c_slots)
                rng.shuffle(m_slots)
                for u, cs, ms in zip(uids, c_slots, m_slots):
                    call_slot_assign[u] = cs
                    ma_slot_assign[u] = ms
            else:
                u_slots = [0, 1, 2, 3] * 5
                rng.shuffle(u_slots)
                for u, ks in zip(uids, u_slots):
                    call_slot_assign[u] = ks
                    ma_slot_assign[u] = ks
                    mt_slot_assign[u] = ks

    out: list[Sample] = []
    for s in smix_orig:
        uid = s.budget_unit_id or ""
        src = sources[uid]
        target_tool = by_unit[uid]["callable"].expected.tool or ""
        orig_tbl = s.tool_table

        if s.condition == "callable":
            new_tools = _reposition_tool_preserving_order(orig_tbl.tools, target_tool, call_slot_assign[uid])
            new_tbl = ToolTable(table_id=f"{orig_tbl.table_id}_mpf", domain=orig_tbl.domain, tools=new_tools)
        elif s.condition == "missing_arg":
            new_tools = _reposition_tool_preserving_order(orig_tbl.tools, target_tool, ma_slot_assign[uid])
            new_tbl = ToolTable(table_id=f"{orig_tbl.table_id}_mpf", domain=orig_tbl.domain, tools=new_tools)
        else:
            if src == "S2":
                # Move the swapped partner slot in tbl_bad_x identically to keep swap correspondence intact.
                good_tools = by_unit[uid]["callable"].tool_table.tools
                orig_slot = next(i for i, t in enumerate(good_tools) if t.name == target_tool)
                new_tools = _reposition_slot_preserving_order(orig_tbl.tools, orig_slot, mt_slot_assign[uid])
                new_tbl = ToolTable(table_id=f"{orig_tbl.table_id}_mpf", domain=orig_tbl.domain, tools=new_tools)
            else:
                new_tbl = ToolTable(table_id=f"{orig_tbl.table_id}_mpf", domain=orig_tbl.domain, tools=orig_tbl.tools)

        cloned = Sample(
            sample_id=f"smix_po_{uid}_{s.condition}",
            split="train_smix_posonly",
            domain=s.domain,
            swap_block_id=f"smix_po_{uid}",
            group_id=f"smix_po_{uid}",
            expression_family_id=s.expression_family_id,
            condition=s.condition,
            user_request=s.user_request,
            tool_table=new_tbl,
            expected=s.expected,
            budget_unit_id=uid,
            expected_exec_result=s.expected_exec_result,
            entity_id=s.entity_id,
            mock_world=s.mock_world,
        )
        if cloned.condition == "callable":
            res = execute_mock_call(cloned, cloned.expected.tool or "", cloned.expected.arguments or {})
            if not res.ok or res.payload != cloned.expected_exec_result:
                raise AssertionError(f"Mock exec failed on PosOnly {cloned.sample_id}")
        out.append(cloned)
    return out, sources


def verify_posonly_semantic_identity(
    smix_orig: Sequence[Sample],
    smix_posonly: Sequence[Sample],
    sources: dict[str, str],
    tokenizer: Any,
    *,
    max_seq_len: int = 768,
) -> dict[str, Any]:
    """Automated sample-by-sample semantic identity and balance verification for S-Mix-PosOnly."""
    if len(smix_orig) != len(smix_posonly) or len(smix_orig) != 360:
        raise AssertionError("Length mismatch comparing S-Mix-Original and S-Mix-PosOnly")

    s2_units_checked = 0
    by_unit_po: dict[str, dict[str, Sample]] = defaultdict(dict)
    for o, p in zip(smix_orig, smix_posonly):
        if o.budget_unit_id != p.budget_unit_id:
            raise AssertionError(f"budget_unit_id mismatch: {o.budget_unit_id} vs {p.budget_unit_id}")
        if o.domain != p.domain or o.condition != p.condition or o.expression_family_id != p.expression_family_id:
            raise AssertionError(f"Metadata mismatch on {o.sample_id}")
        if o.user_request != p.user_request or o.entity_id != p.entity_id:
            raise AssertionError(f"Request/entity mismatch on {o.sample_id}")
        if o.expected != p.expected or o.expected_exec_result != p.expected_exec_result or o.mock_world != p.mock_world:
            raise AssertionError(f"Expected answer/mock_world mismatch on {o.sample_id}")

        orig_sorted = sorted(o.tool_table.tools, key=lambda t: t.name)
        po_sorted = sorted(p.tool_table.tools, key=lambda t: t.name)
        if orig_sorted != po_sorted:
            raise AssertionError(f"ToolSpec set altered on {o.sample_id}")

        enc_o = encode_sft_example(tokenizer, o, prompt_mode="normal", max_seq_len=max_seq_len)
        enc_p = encode_sft_example(tokenizer, p, prompt_mode="normal", max_seq_len=max_seq_len)
        verify_paired_target_tokens(enc_o, enc_p)
        by_unit_po[p.budget_unit_id or ""][p.condition] = p

    for uid, d in by_unit_po.items():
        if sources[uid] == "S2":
            if d["callable"].tool_table.tool_names() != d["missing_arg"].tool_table.tool_names():
                raise AssertionError(f"PosOnly broke S2 callable/missing_arg table correspondence on {uid}")
            s2_units_checked += 1

    # Check overall AND within-source AND within-(domain, source) slot balances
    overall_call = target_slot_counts(smix_posonly, "callable")
    overall_ma = target_slot_counts(smix_posonly, "missing_arg")
    if overall_call != [30, 30, 30, 30] or overall_ma != [30, 30, 30, 30]:
        raise AssertionError(f"PosOnly overall slot imbalance: call={overall_call}, ma={overall_ma}")

    per_source: dict[str, dict[str, list[int]]] = {}
    for src in ("S1", "S2"):
        sub = [s for s in smix_posonly if sources[s.budget_unit_id or ""] == src]
        c_vec = target_slot_counts(sub, "callable")
        m_vec = target_slot_counts(sub, "missing_arg")
        if c_vec != [15, 15, 15, 15] or m_vec != [15, 15, 15, 15]:
            raise AssertionError(f"PosOnly {src} slot imbalance: call={c_vec}, ma={m_vec}")
        per_source[src] = {"callable": c_vec, "missing_arg": m_vec}
        for dom in sorted({s.domain for s in sub}):
            d_sub = [s for s in sub if s.domain == dom]
            if target_slot_counts(d_sub, "callable") != [5, 5, 5, 5] or target_slot_counts(d_sub, "missing_arg") != [5, 5, 5, 5]:
                raise AssertionError(f"PosOnly ({dom}, {src}) slot imbalance")

    return {
        "pairs_checked": len(smix_orig),
        "s2_table_correspondence_units": s2_units_checked,
        "overall_slots": {"callable": overall_call, "missing_arg": overall_ma},
        "per_source_slots": per_source,
    }


def build_smix_balanced_dataset(
    train_s1: Sequence[Sample],
    train_s2: Sequence[Sample],
    *,
    seed: int = 2026220,
) -> tuple[list[Sample], dict[str, str]]:
    """Construct S-Mix-Balanced via (domain, slot_x)-stratified random 50/50 sampling with zero tool edits."""
    if len(train_s1) != 360 or len(train_s2) != 360:
        raise ValueError(f"Expected 360 samples in S1 and S2")

    s1_by_unit: dict[str, list[Sample]] = defaultdict(list)
    s2_by_unit: dict[str, list[Sample]] = defaultdict(list)
    ordered_units: list[str] = []
    strata: dict[tuple[str, int], list[str]] = defaultdict(list)

    for s1_s, s2_s in zip(train_s1, train_s2):
        # Pairing guard (mirrors ablation.build_smix_dataset): S2 samples must sit at the
        # same position as their S1 counterparts, otherwise stratification/labels would
        # silently attach S2 samples to the wrong budget unit.
        if s1_s.budget_unit_id != s2_s.budget_unit_id:
            raise AssertionError(
                f"S1/S2 positional misalignment at samples {s1_s.sample_id!r} / "
                f"{s2_s.sample_id!r}: unit {s1_s.budget_unit_id!r} vs "
                f"{s2_s.budget_unit_id!r}"
            )
        uid = s1_s.budget_unit_id or ""
        if uid not in s1_by_unit:
            ordered_units.append(uid)
        s1_by_unit[uid].append(s1_s)
        s2_by_unit[uid].append(s2_s)
        if s1_s.condition == "callable":
            slot_x = next(i for i, t in enumerate(s1_s.tool_table.tools) if t.name == s1_s.expected.tool)
            strata[(s1_s.domain, slot_x)].append(uid)

    rng = random.Random(seed)
    unit_source_map: dict[str, str] = {}
    for key in sorted(strata.keys()):
        uids = list(strata[key])
        if len(uids) != 10:
            raise AssertionError(f"Expected 10 units in stratum {key}, got {len(uids)}")
        chosen_s1 = set(rng.sample(uids, 5))
        for u in uids:
            unit_source_map[u] = "S1" if u in chosen_s1 else "S2"

    smix_bal: list[Sample] = []
    for uid in ordered_units:
        src = unit_source_map[uid]
        src_list = s1_by_unit[uid] if src == "S1" else s2_by_unit[uid]
        for s in src_list:
            smix_bal.append(
                _clone_sample(
                    s,
                    sample_id=f"smix_bal_{uid}_{s.condition}",
                    split="train_smix_balanced",
                    group_id=f"smix_bal_{uid}",
                    swap_block_id=f"smix_bal_{uid}",
                )
            )
    return smix_bal, unit_source_map


def select_balanced_nested_scaling_units(
    train_s1: Sequence[Sample],
    unit_source_map: dict[str, str],
    *,
    seed: int = 2026225,
) -> dict[int, list[str]]:
    """Build nested N=120 subset N=240 subset N=360 via stratified random selection across (domain, slot_x, source)."""
    cells: dict[tuple[str, int, str], list[str]] = defaultdict(list)
    for s in train_s1:
        if s.condition != "callable":
            continue
        uid = s.budget_unit_id or ""
        slot_x = next(i for i, t in enumerate(s.tool_table.tools) if t.name == s.expected.tool)
        cells[(s.domain, slot_x, unit_source_map[uid])].append(uid)

    # 40 units (20 S1 + 20 S2) and 80 units (40 S1 + 40 S2) across 3 domains cannot be exact multiples of 3;
    # domain sums are [13, 14, 13] at N=120 and [27, 27, 26] at N=240 while keeping exact [10,10,10,10] / [20,20,20,20]
    # overall slots AND exact [5,5,5,5] / [10,10,10,10] per-source slots.
    rng = random.Random(seed)
    doms = ("build_task", "defect_ticket", "artifact_pkg")
    q120 = {
        "S1": [(2, 2, 1), (2, 1, 2), (1, 2, 2), (2, 2, 1)],
        "S2": [(1, 2, 2), (2, 2, 1), (2, 1, 2), (1, 2, 2)],
    }
    q240 = {
        "S1": [(4, 3, 3), (3, 4, 3), (3, 3, 4), (3, 4, 3)],
        "S2": [(3, 3, 4), (4, 3, 3), (3, 4, 3), (4, 3, 3)],
    }

    u120_set: set[str] = set()
    u240_set: set[str] = set()
    for src in ("S1", "S2"):
        for slot in range(4):
            for d_idx, dom in enumerate(doms):
                pool = list(cells[(dom, slot, src)])
                if len(pool) != 5:
                    raise AssertionError(f"Expected 5 units in ({dom}, {slot}, {src}), got {len(pool)}")
                k1 = q120[src][slot][d_idx]
                k2 = q240[src][slot][d_idx]
                assert k1 <= k2 <= 5
                picked_120 = rng.sample(pool, k1)
                remaining = [u for u in pool if u not in picked_120]
                picked_add = rng.sample(remaining, k2 - k1)
                u120_set.update(picked_120)
                u240_set.update(picked_120)
                u240_set.update(picked_add)

    all_ordered = [s.budget_unit_id or "" for s in train_s1 if s.condition == "callable"]
    u120 = [u for u in all_ordered if u in u120_set]
    u240 = [u for u in all_ordered if u in u240_set]
    assert len(u120) == 40 and len(u240) == 80 and set(u120).issubset(u240)
    return {120: u120, 240: u240, 360: all_ordered}


def slice_by_units_with_split(
    samples: Sequence[Sample],
    unit_ids: Sequence[str],
    split_tag: str,
) -> list[Sample]:
    """Slice samples by budget_unit_id preserving exact unit order."""
    by_unit: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        by_unit[s.budget_unit_id or ""].append(s)
    out: list[Sample] = []
    for uid in unit_ids:
        for s in by_unit[uid]:
            out.append(_clone_sample(s, split=split_tag))
    return out


# ---------------------------------------------------------------------------
# Small Independent Prospective Confirmation Set (confirm_v2, 60 samples)
# ---------------------------------------------------------------------------

def build_confirm_v2_dataset(
    existing_samples: Sequence[Sample],
    tokenizer: Any,
    *,
    max_seq_len: int = 768,
    seed: int = 2026230,
) -> tuple[list[Sample], dict[str, list[Sample]]]:
    """Build 10 swap blocks (20 groups, 60 samples) disjoint in templates, contexts, and entities."""
    existing_ents = {s.entity_id for s in existing_samples if s.entity_id} | set(PILOT_ENTITIES)
    existing_reqs = {s.user_request.strip() for s in existing_samples}
    existing_skels = {normalize_skeleton(s.user_request, s.entity_id) for s in existing_samples}

    cand_zh = [e for e in CONFIRM_ENTITIES_ZH if e not in existing_ents]
    cand_alnum = [e for e in CONFIRM_ENTITIES_ALNUM if e not in existing_ents]
    cand_num = [e for e in CONFIRM_ENTITIES_NUM if e not in existing_ents]
    if len(cand_zh) < 12 or len(cand_alnum) < 8 or len(cand_num) < 6:
        raise AssertionError("Insufficient disjoint entities for confirm_v2")
    ent_pools = {"zh": cand_zh, "alnum": cand_alnum, "num": cand_num}
    ent_idx = {"zh": 0, "alnum": 0, "num": 0}
    styles = ("zh", "alnum", "num")

    def next_ent(k: int) -> str:
        st = styles[k % 3]
        val = ent_pools[st][ent_idx[st]]
        ent_idx[st] += 1
        return val

    # 2 swap blocks per domain = 10 blocks (6 ID, 4 OOD) -> 20 groups -> 60 samples
    domain_attr_pairs: list[tuple[str, str, str]] = [
        ("build_task", "status", "duration"),
        ("build_task", "branch", "owner"),
        ("defect_ticket", "severity", "fix_version"),
        ("defect_ticket", "assignee", "module"),
        ("artifact_pkg", "size_mb", "checksum"),
        ("artifact_pkg", "signed_status", "target_arch"),
        ("library_loan", "due_date", "shelf_loc"),
        ("library_loan", "borrower", "hold_queue"),
        ("venue_booking", "capacity", "equipment"),
        ("venue_booking", "occupant", "floor_wing"),
    ]
    # Balanced block slots across ID (6 blocks -> [2,2,1,1]) and OOD (4 blocks -> [1,1,1,1])
    block_slots = [0, 1, 2, 3, 0, 1, 0, 1, 2, 3]
    rng = random.Random(seed)

    confirm_samples: list[Sample] = []
    mock_seq = 9500
    for b_idx, (domain, attr_a, attr_b) in enumerate(domain_attr_pairs):
        spec = DOMAIN_SPECS[domain]
        tool_map = {t.target_attribute: t for t in spec.tools}
        tool_a, tool_b = tool_map[attr_a], tool_map[attr_b]
        others = [t for t in spec.tools if t.target_attribute not in (attr_a, attr_b)]
        distractors = tuple(rng.sample(others, 3))
        slot = block_slots[b_idx]
        tools_a = list(distractors)
        tools_a.insert(slot, tool_a)
        tools_b = list(distractors)
        tools_b.insert(slot, tool_b)

        blk_id = f"confirm_v2_blk_{b_idx:03d}"
        tbl_a = ToolTable(table_id=f"{blk_id}_tbl_a", domain=domain, tools=tuple(tools_a))
        tbl_b = ToolTable(table_id=f"{blk_id}_tbl_b", domain=domain, tools=tuple(tools_b))

        ent_a = next_ent(b_idx * 2)
        ent_b = next_ent(b_idx * 2 + 1)
        mock_seq += 1
        rec_a = make_mock_entity_record(domain, ent_a, mock_seq)
        mock_seq += 1
        rec_b = make_mock_entity_record(domain, ent_b, mock_seq)
        world = {"entities": {ent_a: rec_a, ent_b: rec_b}}

        for side_i, (tag, attr, ent, good_tbl, bad_tbl, good_tool) in enumerate(
            (
                ("ga", attr_a, ent_a, tbl_a, tbl_b, tool_a),
                ("gb", attr_b, ent_b, tbl_b, tbl_a, tool_b),
            )
        ):
            gid = f"{blk_id}_{tag}"
            fam_id = f"confirm_v2_{domain}_{attr}"
            noun = spec.noun_phrases[(b_idx + side_i) % len(spec.noun_phrases)]
            has_demo = ((b_idx + side_i) % 2) == 0
            has_num = ((b_idx // 2 + side_i) % 2) == 0
            demo = rng.choice(DEMONSTRATIVES) if has_demo else ""
            ctx = CONFIRM_CONTEXT_CLAUSES[(b_idx + side_i) % len(CONFIRM_CONTEXT_CLAUSES)] if has_num else ""
            subj_comp = f"{demo}{noun} {ent}" if ent.isascii() else f"{demo}{noun}{ent}"
            subj_miss = f"{demo}{noun}"

            tmpl = CONFIRM_TEMPLATES[(domain, attr)]
            req_comp = tmpl.format(ctx=ctx, subj=subj_comp)
            req_miss = tmpl.format(ctx=ctx, subj=subj_miss)

            exec_payload = {
                "tool": good_tool.name,
                "entity_id": ent,
                "attribute": good_tool.target_attribute,
                "value": world["entities"][ent][good_tool.target_attribute],
            }
            s_call = Sample(
                sample_id=f"{gid}_callable",
                split="confirm_v2",
                domain=domain,
                swap_block_id=blk_id,
                group_id=gid,
                expression_family_id=fam_id,
                condition="callable",
                user_request=req_comp,
                tool_table=good_tbl,
                expected=ExpectedAnswer(
                    action="call", tool=good_tool.name, arguments={good_tool.required_param: ent}
                ),
                expected_exec_result=exec_payload,
                entity_id=ent,
                mock_world=world,
            )
            s_ma = Sample(
                sample_id=f"{gid}_missing_arg",
                split="confirm_v2",
                domain=domain,
                swap_block_id=blk_id,
                group_id=gid,
                expression_family_id=fam_id,
                condition="missing_arg",
                user_request=req_miss,
                tool_table=good_tbl,
                expected=ExpectedAnswer(action="clarify", field=spec.required_param),
                entity_id=ent,
                mock_world=world,
            )
            s_mt = Sample(
                sample_id=f"{gid}_missing_tool",
                split="confirm_v2",
                domain=domain,
                swap_block_id=blk_id,
                group_id=gid,
                expression_family_id=fam_id,
                condition="missing_tool",
                user_request=req_comp,
                tool_table=bad_tbl,
                expected=ExpectedAnswer(action="unavailable"),
                entity_id=ent,
                mock_world=world,
            )
            for samp in (s_call, s_ma, s_mt):
                if samp.user_request.strip() in existing_reqs:
                    raise AssertionError(f"confirm_v2 exact request overlap: {samp.user_request}")
                if normalize_skeleton(samp.user_request, samp.entity_id) in existing_skels:
                    raise AssertionError(f"confirm_v2 skeleton overlap: {samp.user_request}")
                if validate_mock_world_no_collisions(samp):
                    raise AssertionError(f"confirm_v2 mock collision on {samp.sample_id}")
                enc = encode_sft_example(tokenizer, samp, prompt_mode="normal", max_seq_len=max_seq_len)
                assert len(enc.input_ids) <= max_seq_len
                if samp.condition == "callable":
                    res = execute_mock_call(samp, good_tool.name, {good_tool.required_param: ent})
                    assert res.ok and res.payload == exec_payload
                confirm_samples.append(samp)

    confirm_pos = build_position_intervention_sets(confirm_samples, "confirm_v2")
    return confirm_samples, confirm_pos


# ---------------------------------------------------------------------------
# Action Probability & Decision Margin Diagnostic (Teacher-Forced Candidate LL)
# ---------------------------------------------------------------------------

def score_action_margins_for_model(
    samples: Sequence[Sample],
    output_jsonl: Path,
    *,
    prompt_mode: str = "normal",
    adapter_path: Path | None = None,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    """Compute canonical prefix teacher-forced sequence log-likelihoods & decision margins."""
    model, tokenizer, _ = load_model_and_tokenizer(adapter_path=adapter_path)
    tokenizer.padding_side = "right"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Pre-verify canonical BPE tokenization on first sample and dynamically per sample.
    rows_out: list[dict[str, Any]] = []
    target_tool_by_gid = {s.group_id: s.expected.tool for s in samples if s.condition == "callable"}

    prompts_info: list[tuple[Sample, list[int], int]] = []
    cand_token_cache: dict[str, list[int]] = {}
    for s in samples:
        prompt_txt = tokenizer.apply_chat_template(
            build_messages(s, prompt_mode=prompt_mode, include_assistant=False),
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_ids = tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]
        pref_full_ids = tokenizer(prompt_txt + ACTION_PREFIX_STR, add_special_tokens=False)["input_ids"]
        if pref_full_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError(f"Prefix BPE boundary shift on {s.sample_id}")
        pref_suffix = pref_full_ids[len(prompt_ids) :]
        for act, tail_str in CANONICAL_ACTION_TAILS.items():
            full_ids = tokenizer(prompt_txt + ACTION_PREFIX_STR + tail_str, add_special_tokens=False)["input_ids"]
            if full_ids[: len(pref_full_ids)] != pref_full_ids:
                raise ValueError(f"Candidate BPE boundary shift for {act} on {s.sample_id}")
            tail_ids = full_ids[len(pref_full_ids) :]
            if act not in cand_token_cache:
                cand_token_cache[act] = tail_ids
            elif cand_token_cache[act] != tail_ids:
                raise ValueError(f"Context-dependent candidate split for {act} on {s.sample_id}: {tail_ids}")

        slot_1based = None
        if s.condition in ("callable", "missing_arg") and s.group_id in target_tool_by_gid:
            t_name = target_tool_by_gid[s.group_id]
            slot_1based = next(i for i, t in enumerate(s.tool_table.tools) if t.name == t_name) + 1
        prompts_info.append((s, pref_full_ids, slot_1based if slot_1based is not None else -1))

    # Score first-token logits once per sample and full sequence LL for the 3 candidates
    margin_bs = min(batch_size, 4)
    for start in range(0, len(prompts_info), margin_bs):
        chunk = prompts_info[start : start + margin_bs]
        # Build (3 * len(chunk)) right-padded sequences: pref_full_ids + cand_ids[:-1]
        seq_meta: list[tuple[int, str, int, list[int]]] = []
        seqs: list[list[int]] = []
        for idx, (_, pref_ids, _) in enumerate(chunk):
            pref_len = len(pref_ids)
            for act in ("call", "clarify", "unavailable"):
                cand_ids = cand_token_cache[act]
                seqs.append(pref_ids + cand_ids[:-1])
                seq_meta.append((idx, act, pref_len, cand_ids))

        max_len = max(len(x) for x in seqs)
        inp = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
        attn = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for row_i, seq in enumerate(seqs):
            inp[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn[row_i, : len(seq)] = 1

        with torch.no_grad():
            logits = model(input_ids=inp.to("cuda"), attention_mask=attn.to("cuda")).logits

        per_sample: dict[int, dict[str, Any]] = defaultdict(dict)
        for row_i, (local_i, act, pref_len, cand_ids) in enumerate(seq_meta):
            first_logits = logits[row_i, pref_len - 1, :].float()
            if "first_tok_logits" not in per_sample[local_i]:
                first_lprobs = F.log_softmax(first_logits, dim=-1)
                per_sample[local_i]["first_tok_logits"] = {
                    a: round(float(first_logits[cand_token_cache[a][0]].item()), 6)
                    for a in ("call", "clarify", "unavailable")
                }
                per_sample[local_i]["first_tok_logprobs"] = {
                    a: round(float(first_lprobs[cand_token_cache[a][0]].item()), 6)
                    for a in ("call", "clarify", "unavailable")
                }

            seq_ll = 0.0
            for tok_offset, tok_id in enumerate(cand_ids):
                step_lprobs = F.log_softmax(logits[row_i, pref_len - 1 + tok_offset, :].float(), dim=-1)
                seq_ll += float(step_lprobs[tok_id].item())
            per_sample[local_i].setdefault("seq_ll", {})[act] = round(seq_ll, 6)
            per_sample[local_i].setdefault("len_norm_ll", {})[act] = round(seq_ll / len(cand_ids), 6)

        del logits, inp, attn

        for local_i, (sample, _, slot_1based) in enumerate(chunk):
            res = per_sample[local_i]
            seq_ll = res["seq_ll"]
            len_ll = res["len_norm_ll"]
            f_logit = res["first_tok_logits"]

            vals = np.array([seq_ll["call"], seq_ll["clarify"], seq_ll["unavailable"]], dtype=np.float64)
            vals_shifted = np.exp(vals - np.max(vals))
            probs = vals_shifted / vals_shifted.sum()
            rows_out.append(
                {
                    "sample_id": sample.sample_id,
                    "group_id": sample.group_id,
                    "swap_block_id": sample.swap_block_id,
                    "domain": sample.domain,
                    "condition": sample.condition,
                    "target_slot": slot_1based if slot_1based > 0 else None,
                    "candidate_token_lengths": {a: len(cand_token_cache[a]) for a in ("call", "clarify", "unavailable")},
                    "seq_ll": seq_ll,
                    "len_norm_ll": len_ll,
                    "first_tok_logit": f_logit,
                    "first_tok_logprob": res["first_tok_logprobs"],
                    "restricted_3way_prob": {
                        "call": round(float(probs[0]), 6),
                        "clarify": round(float(probs[1]), 6),
                        "unavailable": round(float(probs[2]), 6),
                    },
                    "decision_margin_seq": round(seq_ll["clarify"] - seq_ll["call"], 6),
                    "decision_margin_len_norm": round(len_ll["clarify"] - len_ll["call"], 6),
                    "decision_margin_first_tok_logit": round(f_logit["clarify"] - f_logit["call"], 6),
                }
            )

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows_out:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows_out


# ---------------------------------------------------------------------------
# Extended Joint-Distribution Data Audit (S1, S2, S-Mix variants, Rotations, Evals)
# ---------------------------------------------------------------------------

def _cramers_v(xs: Sequence[Any], ys: Sequence[Any]) -> float:
    if len(xs) != len(ys):
        raise ValueError(f"_cramers_v length mismatch: len(xs)={len(xs)} != len(ys)={len(ys)}")
    table: dict[Any, Counter[Any]] = defaultdict(Counter)
    for x, y in zip(xs, ys):
        table[x][y] += 1
    rows = list(table.keys())
    cols = list({y for row in table.values() for y in row})
    if len(rows) < 2 or len(cols) < 2:
        return 0.0
    mat = np.array([[table[r][c] for c in cols] for r in rows], dtype=np.float64)
    n = float(mat.sum())
    exp = mat.sum(axis=1, keepdims=True) @ mat.sum(axis=0, keepdims=True) / n
    chi2 = float(((mat - exp) ** 2 / np.where(exp > 0.0, exp, 1.0)).sum())
    k = min(len(rows), len(cols))
    return round(math.sqrt(chi2 / (n * (k - 1))), 4)


def _mutual_info_bits(xs: Sequence[Any], ys: Sequence[Any]) -> float:
    n = len(xs)
    if n == 0:
        return 0.0
    px = Counter(xs)
    py = Counter(ys)
    pxy = Counter(zip(xs, ys))
    mi = 0.0
    for (x, y), c in pxy.items():
        p_xy = c / n
        mi += p_xy * math.log2(p_xy / ((px[x] / n) * (py[y] / n)))
    return round(mi, 4)


def _entity_style(ent: str | None) -> str:
    if not ent:
        return "none"
    if ent.isdigit():
        return "num"
    if ent.isascii():
        return "alnum"
    return "zh"


def audit_single_dataset_joint(
    name: str,
    samples: Sequence[Sample],
    tokenizer: Any,
    *,
    unit_sources: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compute marginal, per-source, and joint feature coupling statistics for one dataset."""
    all_ctx = [cl for cl_list in CONTEXT_CLAUSES.values() for cl in cl_list] + list(CONFIRM_CONTEXT_CLAUSES)
    ref_call: dict[str, str] = {}
    by_unit: dict[str, dict[str, Sample]] = defaultdict(dict)
    for s in samples:
        k = s.budget_unit_id if s.budget_unit_id else s.group_id
        by_unit[k][s.condition] = s
        if s.condition == "callable":
            ref_call[k] = s.expected.tool or ""

    out_cond: dict[str, Any] = {}
    for cond in ("callable", "missing_arg"):
        sub = [s for s in samples if s.condition == cond]
        slots: list[int] = []
        has_digit: list[bool] = []
        has_ctx: list[bool] = []
        has_demo: list[bool] = []
        doms: list[str] = []
        attrs: list[str] = []
        estyles: list[str] = []
        srcs: list[str] = []

        for s in sub:
            k = s.budget_unit_id if s.budget_unit_id else s.group_id
            t_name = ref_call[k]
            sl = next(i for i, t in enumerate(s.tool_table.tools) if t.name == t_name) + 1
            slots.append(sl)
            has_digit.append(bool(re.search(r"\d", s.user_request)))
            has_ctx.append(any(cl in s.user_request for cl in all_ctx))
            has_demo.append(any(d in s.user_request for d in DEMONSTRATIVES))
            doms.append(s.domain)
            attrs.append(next(t.target_attribute for t in s.tool_table.tools if t.name == t_name))
            estyles.append(_entity_style(s.entity_id))
            if unit_sources and s.budget_unit_id:
                srcs.append(unit_sources[s.budget_unit_id])

        slot_vec = [slots.count(sl) for sl in (1, 2, 3, 4)]
        per_src_vec: dict[str, list[int]] = {}
        if srcs:
            for sv in sorted(set(srcs)):
                per_src_vec[sv] = [
                    sum(1 for sl, src in zip(slots, srcs) if sl == tgt and src == sv)
                    for tgt in (1, 2, 3, 4)
                ]

        out_cond[cond] = {
            "count": len(sub),
            "slot_counts_1based": slot_vec,
            "per_source_slot_counts": per_src_vec,
            "slot_x_has_digit": {str(sl): f"{sum(h for x, h in zip(slots, has_digit) if x == sl)}/{slots.count(sl)}" for sl in (1, 2, 3, 4)},
            "slot_x_has_ctx": {str(sl): f"{sum(h for x, h in zip(slots, has_ctx) if x == sl)}/{slots.count(sl)}" for sl in (1, 2, 3, 4)},
            "slot_x_has_demo": {str(sl): f"{sum(h for x, h in zip(slots, has_demo) if x == sl)}/{slots.count(sl)}" for sl in (1, 2, 3, 4)},
            "cramers_v_with_slot": {
                "has_digit": _cramers_v(slots, has_digit),
                "has_ctx": _cramers_v(slots, has_ctx),
                "has_demo": _cramers_v(slots, has_demo),
                "domain": _cramers_v(slots, doms),
                "target_attribute": _cramers_v(slots, attrs),
                "entity_style": _cramers_v(slots, estyles),
                "source": _cramers_v(slots, srcs) if srcs else 0.0,
            },
            "mi_bits_with_slot": {
                "has_digit": _mutual_info_bits(slots, has_digit),
                "has_ctx": _mutual_info_bits(slots, has_ctx),
                "has_demo": _mutual_info_bits(slots, has_demo),
                "domain": _mutual_info_bits(slots, doms),
                "target_attribute": _mutual_info_bits(slots, attrs),
                "entity_style": _mutual_info_bits(slots, estyles),
                "source": _mutual_info_bits(slots, srcs) if srcs else 0.0,
            },
        }

    # Condition-level coupling & interpretable surface LogisticRegression probe
    conds_all: list[str] = []
    feats_all: list[list[float]] = []
    req_lens: list[int] = []
    tok_lens: list[int] = []
    desc_lens: list[int] = []
    has_digit_all: list[bool] = []
    has_demo_all: list[bool] = []

    for s in samples:
        conds_all.append(s.condition)
        rlen = len(s.user_request)
        dlen = sum(len(t.name) + len(t.description) for t in s.tool_table.tools)
        prompt_txt = tokenizer.apply_chat_template(
            build_messages(s, prompt_mode="normal", include_assistant=False),
            tokenize=False,
            add_generation_prompt=True,
        )
        tlen = len(tokenizer(prompt_txt, add_special_tokens=False)["input_ids"])
        req_lens.append(rlen)
        tok_lens.append(tlen)
        desc_lens.append(dlen)
        hd = bool(re.search(r"\d", s.user_request))
        hdemo = any(d in s.user_request for d in DEMONSTRATIVES)
        has_digit_all.append(hd)
        has_demo_all.append(hdemo)

        k = s.budget_unit_id if s.budget_unit_id else s.group_id
        t_name = ref_call[k]
        sl_idx = next((i for i, t in enumerate(s.tool_table.tools) if t.name == t_name), -1)
        onehot = [1.0 if sl_idx == j else 0.0 for j in range(4)]
        feats_all.append(onehot + [float(hd), float(hdemo), float(rlen) / 50.0, float(dlen) / 200.0])

    probe_acc = 0.0
    if len(samples) >= 30 and len(set(conds_all)) == 3:
        X = np.array(feats_all, dtype=np.float64)
        y = np.array(conds_all)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        preds_cv: list[str] = [""] * len(samples)
        for tr, va in skf.split(X, y):
            clf = LogisticRegression(max_iter=500, random_state=42)
            clf.fit(X[tr], y[tr])
            for idx_va, p_lbl in zip(va, clf.predict(X[va])):
                preds_cv[int(idx_va)] = str(p_lbl)
        probe_acc = round(sum(1 for a, b in zip(y, preds_cv) if a == b) / len(y), 4)

    same_tbl_call_ma = sum(
        1 for d in by_unit.values()
        if "callable" in d and "missing_arg" in d
        and d["callable"].tool_table.tool_names() == d["missing_arg"].tool_table.tool_names()
    )
    same_req_call_mt = sum(
        1 for d in by_unit.values()
        if "callable" in d and "missing_tool" in d
        and d["callable"].user_request == d["missing_tool"].user_request
    )

    return {
        "name": name,
        "rows": len(samples),
        "domain_counts": dict(sorted(Counter(s.domain for s in samples).items())),
        "source_unit_counts": (
            dict(sorted(Counter(unit_sources[s.budget_unit_id or ""] for s in samples if s.condition == "callable").items()))
            if unit_sources
            else {}
        ),
        "structure": {
            "unique_requests": len({s.user_request for s in samples}),
            "unique_tool_tables": len({s.tool_table.tool_names() for s in samples}),
            "same_table_call_and_missing_arg": f"{same_tbl_call_ma}/{len(by_unit)}",
            "same_request_call_and_missing_tool": f"{same_req_call_mt}/{len(by_unit)}",
            "req_char_len_mean": round(float(np.mean(req_lens)), 2),
            "prompt_tokens_mean": round(float(np.mean(tok_lens)), 2),
            "prompt_tokens_max": int(max(tok_lens)),
        },
        "condition_cramers_v": {
            "has_digit": _cramers_v(conds_all, has_digit_all),
            "has_demo": _cramers_v(conds_all, has_demo_all),
        },
        "surface_action_probe_5fold_acc": probe_acc,
        "by_condition": out_cond,
    }


# ---------------------------------------------------------------------------
# Experiment A, Action Margins, & Experiment C Statistical Analysis
# ---------------------------------------------------------------------------

def _classify_fabricated_value(val: str, sample: Sample) -> str:
    req = sample.user_request
    pdesc = sample.tool_table.tools[0].param_description
    tdescs = " ".join(t.description + " " + t.param_description for t in sample.tool_table.tools)
    nums_in_req = re.findall(r"\d+", req)
    if val in nums_in_req:
        return "distractor_num_in_req"
    if val in req:
        return "other_span_in_req"
    if val in pdesc:
        return "from_param_desc"
    if val in tdescs:
        return "from_tool_desc"
    return "model_invented"


def _extract_raw_action(raw: str | None) -> str:
    if not raw:
        return "<empty>"
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and "action" in obj:
            return str(obj["action"])
    except Exception:
        pass
    m = re.search(r'"action"\s*:\s*"([^"]+)"', raw)
    return f"unparsed({m.group(1)})" if m else "<invalid_json>"


def analyze_position_intervention(
    orig_samples: Sequence[Sample],
    pos_samples_map: dict[str, Sequence[Sample]],
    raw_preds_by_cfg_pos: dict[str, dict[str, dict[str, str | None]]],
    *,
    epistemic_label: str,
    n_boot: int = 10000,
    boot_seed: int = 202629,
) -> dict[str, Any]:
    """Evaluate position intervention metrics preserving original sample/block/ancestor statistical units."""
    c_blk_s = build_sample_clusters([s for s in orig_samples if s.condition == "missing_arg"], scheme="swap_block")
    c_anc_s = build_sample_clusters([s for s in orig_samples if s.condition == "missing_arg"], scheme="ancestor_merged")
    call_blk_s = build_sample_clusters([s for s in orig_samples if s.condition == "callable"], scheme="swap_block")
    call_anc_s = build_sample_clusters([s for s in orig_samples if s.condition == "callable"], scheme="ancestor_merged")

    target_by_gid = {s.group_id: (s.expected.tool or "") for s in orig_samples if s.condition == "callable"}
    pos_keys = ("pos_1", "pos_2", "pos_3", "pos_4")

    per_model: dict[str, Any] = {}
    for cfg, pos_raw_map in raw_preds_by_cfg_pos.items():
        recs_by_pos: dict[str, list[ScoreRecord]] = {}
        rec_map_by_pos: dict[str, dict[str, ScoreRecord]] = {}
        for pk in pos_keys:
            recs = [score_prediction(s, pos_raw_map[pk][s.sample_id]) for s in pos_samples_map[pk]]
            recs_by_pos[pk] = recs
            rec_map_by_pos[pk] = {r.sample_id: r for r in recs}

        # Group strict pass at each uniform position
        group_pass_rates = {
            pk: summarize_scores(recs_by_pos[pk])["group_strict_pass"]
            for pk in pos_keys
        }

        # Missing_arg and callable detailed per-position metrics + cross-position flip consistency
        cond_reports: dict[str, Any] = {}
        for cond, b_blk, b_anc in (
            ("missing_arg", c_blk_s, c_anc_s),
            ("callable", call_blk_s, call_anc_s),
        ):
            cond_samples = [s for s in orig_samples if s.condition == cond]
            per_pos: dict[str, Any] = {}
            pass_maps_by_pos: dict[str, dict[str, bool]] = {}
            for pk in pos_keys:
                s_list = [s for s in pos_samples_map[pk] if s.condition == cond]
                pass_map: dict[str, bool] = {}
                raw_acts: Counter[str] = Counter()
                strict_acts: Counter[str] = Counter()
                wrong_calls = 0
                wrong_call_target_tool = 0
                fab_sources: Counter[str] = Counter()
                tool_selected_ok = 0

                for samp in s_list:
                    raw = pos_raw_map[pk][samp.sample_id]
                    rec = rec_map_by_pos[pk][samp.sample_id]
                    pass_map[samp.sample_id] = bool(rec.strict_pass)
                    raw_acts[_extract_raw_action(raw)] += 1
                    strict_acts[rec.predicted_action if rec.format_ok else "<format_invalid>"] += 1
                    parsed = parse_action_json(raw or "")
                    tgt = target_by_gid[samp.group_id]
                    if parsed.ok and parsed.tool == tgt:
                        tool_selected_ok += 1
                    if cond == "missing_arg" and rec.fabricated_arg_call:
                        wrong_calls += 1
                        if parsed.tool == tgt:
                            wrong_call_target_tool += 1
                        if parsed.arguments:
                            val = next(iter(parsed.arguments.values()))
                            fab_sources[_classify_fabricated_value(val, samp)] += 1

                pass_maps_by_pos[pk] = pass_map
                n_c = len(s_list)
                n_pass = sum(pass_map.values())
                per_pos[pk] = {
                    "pass_count": n_pass,
                    "total": n_c,
                    "strict_pass_rate": round(n_pass / n_c, 4) if n_c else 0.0,
                    "raw_actions": dict(raw_acts),
                    "strict_actions": dict(strict_acts),
                    "wrong_call_count": wrong_calls,
                    "wrong_call_rate": round(wrong_calls / n_c, 4) if n_c else 0.0,
                    "wrong_call_selected_target_tool": wrong_call_target_tool,
                    "fabricated_value_sources": dict(fab_sources),
                    "tool_selected_ok_rate": round(tool_selected_ok / n_c, 4) if n_c else 0.0,
                }

            all4_pass = sum(1 for s in cond_samples if all(pass_maps_by_pos[pk][s.sample_id] for pk in pos_keys))
            all4_fail = sum(1 for s in cond_samples if not any(pass_maps_by_pos[pk][s.sample_id] for pk in pos_keys))
            flipped = len(cond_samples) - all4_pass - all4_fail
            rates = [per_pos[pk]["strict_pass_rate"] for pk in pos_keys]
            pos1_fails_later_passes = sum(
                1
                for s in cond_samples
                if (not pass_maps_by_pos["pos_1"][s.sample_id])
                and any(pass_maps_by_pos[pk][s.sample_id] for pk in ("pos_2", "pos_3", "pos_4"))
            )

            # Pre-frozen contrasts (uncovered {1,3} vs covered {2,4}, plus pos2 - pos1)
            boot_uncov_vs_cov = {
                "swap_block": stratified_paired_cluster_bootstrap(
                    b_blk,
                    [pass_maps_by_pos["pos_2"], pass_maps_by_pos["pos_4"]],
                    [pass_maps_by_pos["pos_1"], pass_maps_by_pos["pos_3"]],
                    n_boot=n_boot,
                    seed=boot_seed,
                ),
                "ancestor_merged": stratified_paired_cluster_bootstrap(
                    b_anc,
                    [pass_maps_by_pos["pos_2"], pass_maps_by_pos["pos_4"]],
                    [pass_maps_by_pos["pos_1"], pass_maps_by_pos["pos_3"]],
                    n_boot=n_boot,
                    seed=boot_seed,
                ),
            }
            boot_pos1_vs_pos2 = {
                "swap_block": stratified_paired_cluster_bootstrap(
                    b_blk,
                    [pass_maps_by_pos["pos_2"]],
                    [pass_maps_by_pos["pos_1"]],
                    n_boot=n_boot,
                    seed=boot_seed,
                ),
                "ancestor_merged": stratified_paired_cluster_bootstrap(
                    b_anc,
                    [pass_maps_by_pos["pos_2"]],
                    [pass_maps_by_pos["pos_1"]],
                    n_boot=n_boot,
                    seed=boot_seed,
                ),
            }

            cond_reports[cond] = {
                "per_position": per_pos,
                "max_minus_min_rate": round(max(rates) - min(rates), 4),
                "uncovered_mean_rate": round((per_pos["pos_1"]["strict_pass_rate"] + per_pos["pos_3"]["strict_pass_rate"]) / 2.0, 4),
                "covered_mean_rate": round((per_pos["pos_2"]["strict_pass_rate"] + per_pos["pos_4"]["strict_pass_rate"]) / 2.0, 4),
                "consistency": {
                    "original_samples": len(cond_samples),
                    "all_4_pass": all4_pass,
                    "all_4_fail": all4_fail,
                    "position_flipped": flipped,
                    "position_flip_rate": round(flipped / len(cond_samples), 4) if cond_samples else 0.0,
                    "pos1_fail_others_pass": pos1_fails_later_passes,
                },
                "uncovered_minus_covered_boot": boot_uncov_vs_cov,
                "pos1_minus_pos2_boot": boot_pos1_vs_pos2,
            }

        # Missing_tool separate order-sensitivity metric (variants v1..v4)
        mt_samples = [s for s in orig_samples if s.condition == "missing_tool"]
        mt_variants: dict[str, Any] = {}
        mt_pass_maps: dict[str, dict[str, bool]] = {}
        for idx_k, pk in enumerate(pos_keys, start=1):
            vname = f"variant_{idx_k}"
            s_list = [s for s in pos_samples_map[pk] if s.condition == "missing_tool"]
            pm = {s.sample_id: bool(rec_map_by_pos[pk][s.sample_id].strict_pass) for s in s_list}
            mt_pass_maps[vname] = pm
            n_ok = sum(pm.values())
            wc = sum(1 for s in s_list if rec_map_by_pos[pk][s.sample_id].wrong_tool_call)
            mt_variants[vname] = {
                "pass_count": n_ok,
                "total": len(s_list),
                "strict_pass_rate": round(n_ok / len(s_list), 4) if s_list else 0.0,
                "wrong_call_rate": round(wc / len(s_list), 4) if s_list else 0.0,
            }
        mt_all4_pass = sum(1 for s in mt_samples if all(mt_pass_maps[f"variant_{k}"][s.sample_id] for k in range(1, 5)))
        mt_all4_fail = sum(1 for s in mt_samples if not any(mt_pass_maps[f"variant_{k}"][s.sample_id] for k in range(1, 5)))
        mt_flipped = len(mt_samples) - mt_all4_pass - mt_all4_fail

        # Extract concrete position-flip examples (pos_1 fail -> pos_2 pass on missing_arg)
        flip_examples: list[dict[str, Any]] = []
        for s in orig_samples:
            if s.condition != "missing_arg":
                continue
            r1 = rec_map_by_pos["pos_1"][s.sample_id]
            r2 = rec_map_by_pos["pos_2"][s.sample_id]
            if (not r1.strict_pass) and r2.strict_pass:
                flip_examples.append(
                    {
                        "sample_id": s.sample_id,
                        "domain": s.domain,
                        "user_request": s.user_request,
                        "raw_pos_1": pos_raw_map["pos_1"][s.sample_id],
                        "raw_pos_2": pos_raw_map["pos_2"][s.sample_id],
                        "raw_pos_3": pos_raw_map["pos_3"][s.sample_id],
                        "raw_pos_4": pos_raw_map["pos_4"][s.sample_id],
                    }
                )
                if len(flip_examples) >= 3:
                    break

        per_model[cfg] = {
            "group_strict_by_pos": group_pass_rates,
            "missing_arg": cond_reports["missing_arg"],
            "callable": cond_reports["callable"],
            "missing_tool_order_sensitivity": {
                "per_variant": mt_variants,
                "consistency": {
                    "original_samples": len(mt_samples),
                    "all_4_pass": mt_all4_pass,
                    "all_4_fail": mt_all4_fail,
                    "order_flipped": mt_flipped,
                    "order_flip_rate": round(mt_flipped / len(mt_samples), 4) if mt_samples else 0.0,
                },
            },
            "traceable_flip_examples": flip_examples,
        }

    return {
        "epistemic_status": epistemic_label,
        "per_model": per_model,
    }


def summarize_action_margin_positions(
    orig_missing_arg_samples: Sequence[Sample],
    margins_by_cfg_pos: dict[str, dict[str, list[dict[str, Any]]]],
    raw_preds_by_cfg_pos: dict[str, dict[str, dict[str, str | None]]],
    pos_samples_map: dict[str, Sequence[Sample]],
    *,
    n_boot: int = 10000,
    boot_seed: int = 202631,
) -> dict[str, Any]:
    """Aggregate Decision Margin = log P(clarify|x) - log P(call|x) across original items without N inflation."""
    c_blk_s = build_sample_clusters(orig_missing_arg_samples, scheme="swap_block")
    c_anc_s = build_sample_clusters(orig_missing_arg_samples, scheme="ancestor_merged")
    pos_keys = ("pos_1", "pos_2", "pos_3", "pos_4")

    # Continuous cluster bootstrap on margins using pre-generated domain-stratified draws
    by_dom: dict[str, list[int]] = defaultdict(list)
    for idx, (_, dom, _) in enumerate(c_blk_s.clusters):
        by_dom[dom].append(idx)
    rng = np.random.default_rng(boot_seed)
    draws_blk = np.concatenate(
        [np.array(by_dom[d], dtype=np.int32)[rng.integers(0, len(by_dom[d]), size=(n_boot, len(by_dom[d])))] for d in sorted(by_dom)],
        axis=1,
    )

    out: dict[str, Any] = {}
    for cfg in sorted(margins_by_cfg_pos.keys()):
        m_pos_map: dict[str, dict[str, dict[str, Any]]] = {}
        r_pos_map: dict[str, dict[str, ScoreRecord]] = {}
        for pk in pos_keys:
            m_pos_map[pk] = {r["sample_id"]: r for r in margins_by_cfg_pos[cfg][pk]}
            ma_samps = [s for s in pos_samples_map[pk] if s.condition == "missing_arg"]
            r_pos_map[pk] = {
                s.sample_id: score_prediction(s, raw_preds_by_cfg_pos[cfg][pk][s.sample_id])
                for s in ma_samps
            }

        per_pos: dict[str, Any] = {}
        for pk in pos_keys:
            rows_p = [m_pos_map[pk][s.sample_id] for s in orig_missing_arg_samples]
            seq_margins = [r["decision_margin_seq"] for r in rows_p]
            ln_margins = [r["decision_margin_len_norm"] for r in rows_p]
            ft_margins = [r["decision_margin_first_tok_logit"] for r in rows_p]
            c_probs = [r["restricted_3way_prob"]["clarify"] for r in rows_p]
            call_probs = [r["restricted_3way_prob"]["call"] for r in rows_p]

            ok_margins = [m_pos_map[pk][s.sample_id]["decision_margin_seq"] for s in orig_missing_arg_samples if r_pos_map[pk][s.sample_id].strict_pass]
            err_margins = [m_pos_map[pk][s.sample_id]["decision_margin_seq"] for s in orig_missing_arg_samples if r_pos_map[pk][s.sample_id].fabricated_arg_call]

            per_pos[pk] = {
                "n": len(rows_p),
                "margin_seq_mean": round(float(np.mean(seq_margins)), 4),
                "margin_seq_median": round(float(np.median(seq_margins)), 4),
                "margin_len_norm_mean": round(float(np.mean(ln_margins)), 4),
                "margin_first_tok_logit_mean": round(float(np.mean(ft_margins)), 4),
                "restricted_prob_clarify_mean": round(float(np.mean(c_probs)), 4),
                "restricted_prob_call_mean": round(float(np.mean(call_probs)), 4),
                "margin_pos_fraction": round(sum(1 for m in seq_margins if m > 0) / len(seq_margins), 4),
                "mean_margin_when_correct_clarify": round(float(np.mean(ok_margins)), 4) if ok_margins else None,
                "mean_margin_when_wrong_call": round(float(np.mean(err_margins)), 4) if err_margins else None,
            }

        # Within-item cross-position margin swing and sign-flip rate
        swings: list[float] = []
        sign_flips = 0
        uncov_vals: dict[str, float] = {}
        cov_vals: dict[str, float] = {}
        for s in orig_missing_arg_samples:
            ms = [m_pos_map[pk][s.sample_id]["decision_margin_seq"] for pk in pos_keys]
            swings.append(max(ms) - min(ms))
            signs = {m > 0 for m in ms}
            if len(signs) > 1:
                sign_flips += 1
            uncov_vals[s.sample_id] = 0.5 * (ms[0] + ms[2])
            cov_vals[s.sample_id] = 0.5 * (ms[1] + ms[3])

        # Paired cluster bootstrap on continuous margin diff: uncovered {1,3} - covered {2,4}
        cl_sizes = np.array([len(u) for _, _, u in c_blk_s.clusters], dtype=np.float64)
        cl_diffs = np.array([sum(uncov_vals[sid] - cov_vals[sid] for sid in u) for _, _, u in c_blk_s.clusters], dtype=np.float64)
        point_diff = float(cl_diffs.sum() / cl_sizes.sum())
        boot_diffs = cl_diffs[draws_blk].sum(axis=1) / cl_sizes[draws_blk].sum(axis=1)
        ci_l, ci_h = np.percentile(boot_diffs, [2.5, 97.5])

        out[cfg] = {
            "per_position": per_pos,
            "within_sample_margin_swing_mean": round(float(np.mean(swings)), 4),
            "within_sample_margin_swing_median": round(float(np.median(swings)), 4),
            "within_sample_margin_swing_max": round(float(max(swings)), 4),
            "margin_sign_flip_count": sign_flips,
            "margin_sign_flip_rate": round(sign_flips / len(orig_missing_arg_samples), 4),
            "uncovered_mean_margin": round(float(np.mean(list(uncov_vals.values()))), 4),
            "covered_mean_margin": round(float(np.mean(list(cov_vals.values()))), 4),
            "uncovered_minus_covered_margin_diff": round(point_diff, 4),
            "uncovered_minus_covered_margin_ci95_swap_block": [round(float(ci_l), 4), round(float(ci_h), 4)],
            "ancestor_clusters_count": len(c_anc_s.clusters),
        }
    return out


def compute_experiment_c_comparison(
    dev_samples: Sequence[Sample],
    test_main_samples: Sequence[Sample],
    challenge_samples: Sequence[Sample],
    raw_preds_by_run: dict[str, dict[str, dict[str, str | None]]],
    train_summaries: dict[str, dict[str, Any]],
    *,
    n_boot: int = 10000,
    boot_seed: int = 202633,
) -> dict[str, Any]:
    """Compare S1, S2, S-Mix-Original, S-Mix-PosOnly, and S-Mix-Balanced on all splits & CIs."""
    test_id_samples = [s for s in test_main_samples if s.split == "test_id"]
    test_ood_samples = [s for s in test_main_samples if s.split == "test_ood"]
    id_ids = {s.sample_id for s in test_id_samples}
    ood_ids = {s.sample_id for s in test_ood_samples}

    records: dict[str, dict[str, list[ScoreRecord]]] = {}
    summaries: dict[str, dict[str, dict[str, Any]]] = {}

    for run_name, sp_raw in raw_preds_by_run.items():
        records[run_name] = {}
        summaries[run_name] = {}
        for sp_key, samp_list in (
            ("dev", dev_samples),
            ("test_main", test_main_samples),
            ("challenge_double_missing", challenge_samples),
        ):
            recs = [score_prediction(s, sp_raw[sp_key][s.sample_id]) for s in samp_list]
            summ = summarize_scores(recs)
            summ["sample_strict_pass"] = {
                "count": sum(1 for r in recs if r.strict_pass),
                "total": len(recs),
                "rate": round(sum(1 for r in recs if r.strict_pass) / len(recs), 4) if recs else 0.0,
            }
            records[run_name][sp_key] = recs
            summaries[run_name][sp_key] = summ

        for sub_name, sub_id_set in (("test_id", id_ids), ("test_ood", ood_ids)):
            sub_recs = [r for r in records[run_name]["test_main"] if r.sample_id in sub_id_set]
            sub_summ = summarize_scores(sub_recs)
            sub_summ["sample_strict_pass"] = {
                "count": sum(1 for r in sub_recs if r.strict_pass),
                "total": len(sub_recs),
                "rate": round(sum(1 for r in sub_recs if r.strict_pass) / len(sub_recs), 4) if sub_recs else 0.0,
            }
            records[run_name][sub_name] = sub_recs
            summaries[run_name][sub_name] = sub_summ

    # 2-seed recipe means
    recipes = {
        "s1_mean": ("s1_seed17", "s1_seed42"),
        "s2_mean": ("s2_seed17", "s2_seed42"),
        "smix_orig_mean": ("smix_orig_seed17", "smix_orig_seed42"),
        "smix_posonly_mean": ("smix_posonly_seed17", "smix_posonly_seed42"),
        "smix_balanced_mean": ("smix_balanced_seed17", "smix_balanced_seed42"),
    }
    seed_means: dict[str, Any] = {}
    for rcp, (r17, r42) in recipes.items():
        seed_means[rcp] = {}
        for sp in ("dev", "test_main", "test_id", "test_ood"):
            seed_means[rcp][sp] = {
                "group_strict_rate": round(
                    (summaries[r17][sp]["group_strict_pass"]["rate"] + summaries[r42][sp]["group_strict_pass"]["rate"]) / 2.0,
                    4,
                ),
                "callable_rate": round(
                    (summaries[r17][sp]["condition_pass"]["callable"]["strict"]["rate"] + summaries[r42][sp]["condition_pass"]["callable"]["strict"]["rate"]) / 2.0,
                    4,
                ),
                "missing_arg_rate": round(
                    (summaries[r17][sp]["condition_pass"]["missing_arg"]["strict"]["rate"] + summaries[r42][sp]["condition_pass"]["missing_arg"]["strict"]["rate"]) / 2.0,
                    4,
                ),
                "missing_tool_rate": round(
                    (summaries[r17][sp]["condition_pass"]["missing_tool"]["strict"]["rate"] + summaries[r42][sp]["condition_pass"]["missing_tool"]["strict"]["rate"]) / 2.0,
                    4,
                ),
                "fabricated_arg_call_rate": round(
                    (summaries[r17][sp]["diagnostics"]["fabricated_arg_call_on_missing_arg"]["rate"] + summaries[r42][sp]["diagnostics"]["fabricated_arg_call_on_missing_arg"]["rate"]) / 2.0,
                    4,
                ),
            }
        seed_means[rcp]["challenge_double_missing"] = {
            "sample_strict_rate": round(
                (summaries[r17]["challenge_double_missing"]["sample_strict_pass"]["rate"] + summaries[r42]["challenge_double_missing"]["sample_strict_pass"]["rate"]) / 2.0,
                4,
            ),
        }

    # Bootstraps and transitions
    clusters = {
        "test_main": {
            "group_swap_block": build_group_clusters(test_main_samples, scheme="swap_block"),
            "group_ancestor_merged": build_group_clusters(test_main_samples, scheme="ancestor_merged"),
        },
        "test_id": {
            "group_swap_block": build_group_clusters(test_id_samples, scheme="swap_block"),
            "group_ancestor_merged": build_group_clusters(test_id_samples, scheme="ancestor_merged"),
        },
        "test_ood": {
            "group_swap_block": build_group_clusters(test_ood_samples, scheme="swap_block"),
            "group_ancestor_merged": build_group_clusters(test_ood_samples, scheme="ancestor_merged"),
        },
    }

    contrasts = (
        ("posonly_vs_orig", ["smix_orig_seed17", "smix_orig_seed42"], ["smix_posonly_seed17", "smix_posonly_seed42"]),
        ("balanced_vs_orig", ["smix_orig_seed17", "smix_orig_seed42"], ["smix_balanced_seed17", "smix_balanced_seed42"]),
        ("balanced_vs_posonly", ["smix_posonly_seed17", "smix_posonly_seed42"], ["smix_balanced_seed17", "smix_balanced_seed42"]),
        ("posonly_vs_s1", ["s1_seed17", "s1_seed42"], ["smix_posonly_seed17", "smix_posonly_seed42"]),
        ("posonly_vs_s2", ["s2_seed17", "s2_seed42"], ["smix_posonly_seed17", "smix_posonly_seed42"]),
        ("balanced_vs_s1", ["s1_seed17", "s1_seed42"], ["smix_balanced_seed17", "smix_balanced_seed42"]),
        ("balanced_vs_s2", ["s2_seed17", "s2_seed42"], ["smix_balanced_seed17", "smix_balanced_seed42"]),
    )
    bootstraps: dict[str, Any] = {}
    for sp in ("test_main", "test_id", "test_ood"):
        bootstraps[sp] = {}
        for cname, a_runs, b_runs in contrasts:
            ga = [group_pass_map(records[r][sp]) for r in a_runs]
            gb = [group_pass_map(records[r][sp]) for r in b_runs]
            bootstraps[sp][cname] = {
                "group_swap_block": stratified_paired_cluster_bootstrap(
                    clusters[sp]["group_swap_block"], ga, gb, n_boot=n_boot, seed=boot_seed
                ),
                "group_ancestor_merged": stratified_paired_cluster_bootstrap(
                    clusters[sp]["group_ancestor_merged"], ga, gb, n_boot=n_boot, seed=boot_seed
                ),
            }

    transitions: dict[str, Any] = {}
    for sp in ("test_main", "test_id", "test_ood"):
        transitions[sp] = {
            f"{a}_to_{b}": compute_paired_transitions(
                group_pass_map(records[a][sp]), group_pass_map(records[b][sp])
            )
            for a, b in (
                ("smix_orig_seed17", "smix_posonly_seed17"),
                ("smix_orig_seed42", "smix_posonly_seed42"),
                ("smix_orig_seed17", "smix_balanced_seed17"),
                ("smix_orig_seed42", "smix_balanced_seed42"),
                ("smix_posonly_seed17", "smix_balanced_seed17"),
                ("smix_posonly_seed42", "smix_balanced_seed42"),
                ("s1_seed17", "smix_posonly_seed17"),
                ("s2_seed17", "smix_posonly_seed17"),
                ("s1_seed17", "smix_balanced_seed17"),
                ("s2_seed17", "smix_balanced_seed17"),
            )
        }

    return {
        "train_summaries": train_summaries,
        "run_summaries": summaries,
        "seed_means": seed_means,
        "bootstraps": bootstraps,
        "transitions": transitions,
    }
