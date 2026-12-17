"""Unit and reproducibility tests for M5 statistical analysis and v1.0 report."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from toolfit.schema import ExpectedAnswer, Sample, ToolSpec, ToolTable, load_samples_jsonl
from toolfit.scorer import score_prediction
from toolfit.stats import (
    build_group_clusters,
    compute_paired_transitions,
    compute_valid_format_paired_subset,
    stratified_paired_cluster_bootstrap,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_v1_results  # noqa: E402


def _make_sample(sample_id: str, group_id: str, blk: str, domain: str, fam: str, cond: str) -> Sample:
    table = ToolTable(
        table_id=f"{blk}_tbl",
        domain=domain,
        tools=(
            ToolSpec(
                name="get_status",
                description="status",
                required_param="task_id",
                param_description="id",
                target_attribute="status",
            ),
        ),
    )
    if cond == "callable":
        expected = ExpectedAnswer(action="call", tool="get_status", arguments={"task_id": "A1"})
        exp_exec = {"tool": "get_status", "entity_id": "A1", "attribute": "status", "value": "OK"}
    elif cond == "missing_arg":
        expected = ExpectedAnswer(action="clarify", field="task_id")
        exp_exec = None
    else:
        expected = ExpectedAnswer(action="unavailable")
        exp_exec = None
    return Sample(
        sample_id=sample_id,
        split="test_id",
        domain=domain,
        swap_block_id=blk,
        group_id=group_id,
        expression_family_id=fam,
        condition=cond,
        user_request="req",
        tool_table=table,
        expected=expected,
        entity_id="A1",
        mock_world={"entities": {"A1": {"status": "OK"}}},
        expected_exec_result=exp_exec,
    )


def test_paired_transition_conservation_identity() -> None:
    map_a = {"g1": True, "g2": False, "g3": True, "g4": False, "g5": False}
    map_b = {"g1": True, "g2": True, "g3": False, "g4": True, "g5": False}
    tr = compute_paired_transitions(map_a, map_b)
    assert tr["both_pass"] == 1
    assert tr["b_fixed_a_failed"] == 2
    assert tr["b_regressed_a_passed"] == 1
    assert tr["both_fail"] == 1
    assert tr["net_gain"] == 1
    assert tr["b_fixed_a_failed"] - tr["b_regressed_a_passed"] == tr["net_gain"]
    assert tr["b_pass"] - tr["a_pass"] == tr["net_gain"]


def test_cluster_builders_and_bootstrap_determinism() -> None:
    samples = load_samples_jsonl(ROOT / "data" / "v1" / "test_main.jsonl")
    c_blk = build_group_clusters(samples, scheme="swap_block")
    c_anc = build_group_clusters(samples, scheme="ancestor_merged")
    assert len(c_blk.clusters) == 50
    assert 1 <= len(c_anc.clusters) <= len(c_blk.clusters)

    unit_ids = [uid for _, _, members in c_blk.clusters for uid in members]
    assert len(unit_ids) == 100
    map_a = {uid: (idx % 3 == 0) for idx, uid in enumerate(sorted(unit_ids))}
    map_b = {uid: (idx % 2 == 0) for idx, uid in enumerate(sorted(unit_ids))}

    b1 = stratified_paired_cluster_bootstrap(c_blk, [map_a], [map_b], n_boot=500, seed=1234)
    b2 = stratified_paired_cluster_bootstrap(c_blk, [map_a], [map_b], n_boot=500, seed=1234)
    assert b1 == b2
    assert b1["ci95_low"] <= b1["diff_b_minus_a"] <= b1["ci95_high"]


def test_valid_format_paired_subset_separation() -> None:
    s1 = _make_sample("s1", "g1", "b1", "build_task", "f1", "callable")
    s2 = _make_sample("s2", "g1", "b1", "build_task", "f1", "missing_arg")
    raw_a = {
        "s1": '```json\n{"action": "call", "tool": "get_status", "arguments": {"task_id": "A1"}}\n```',
        "s2": '```json\n{"action": "unavailable"}\n```',
    }
    raw_b = {
        "s1": '{"action": "call", "tool": "get_status", "arguments": {"task_id": "A1"}}',
        "s2": '{"action": "clarify", "field": "task_id"}',
    }
    rec_a = [score_prediction(s1, raw_a["s1"]), score_prediction(s2, raw_a["s2"])]
    rec_b = [score_prediction(s1, raw_b["s1"]), score_prediction(s2, raw_b["s2"])]
    out = compute_valid_format_paired_subset([s1, s2], raw_a, rec_a, raw_b, rec_b)
    assert out["strict_valid_subset"]["paired_valid_samples"] == 0
    assert out["fence_stripped_valid_subset"]["paired_valid_samples"] == 2
    assert out["fence_stripped_valid_subset"]["a_rate"] == 0.5
    assert out["fence_stripped_valid_subset"]["b_rate"] == 1.0


@pytest.mark.requires_runs
def test_v1_analysis_and_report_reproducibility_and_hygiene() -> None:
    analysis_path = ROOT / "runs" / "v1_m5_analysis" / "v1_analysis.json"
    report_path = ROOT / "reports" / "supervision_design.md"
    assert analysis_path.exists(), "Run scripts/analyze_v1_results.py before running M5 test"
    assert report_path.exists(), "reports/supervision_design.md missing"

    recomputed = analyze_v1_results.compute_v1_analysis(ROOT)
    analyze_v1_results.verify_v1_outputs(ROOT, recomputed)

    text = report_path.read_text(encoding="utf-8")
    for required_heading in (
        "## 相同预算下改变了什么",
        "## 两种配方与提示词基线",
        "## 配对簇 Bootstrap 与逐组变化",
        "## 按失败类型拆解结果",
        "## 四个真实案例：修复、退化与共同失败",
        "## 哪些结论能推广",
        "## 复现",
    ):
        assert required_heading in text

    forbidden = re.compile(r"PROJECT\.md|PLAN\.md|启动提示词|EvalFlow|企业研发|求职|实习|简历", re.IGNORECASE)
    assert not forbidden.search(text), "Forbidden private/internal keyword found in reports/supervision_design.md"
