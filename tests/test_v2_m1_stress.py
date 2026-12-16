"""Tests for ToolFit v2-M1 anti-memorization and stress-test suite."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
import pytest

from pathlib import Path

from toolfit.domains import DOMAIN_SPECS
from toolfit.mock_runtime import execute_mock_call
from toolfit.schema import load_samples_jsonl
from toolfit.stress import (
    DECOY_TOOL_NAMES,
    NEAR_SYNONYM_DECOYS,
    NEURAL_CONFIGS,
    STRESS_DATASETS,
    build_anonymized_tool_copy,
    build_hard_distractor_copy,
    build_order_permuted_copies,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_v2_m1_stress  # noqa: E402


def test_v1_frozen_data_unchanged() -> None:
    shas = run_v2_m1_stress.verify_v1_frozen_invariant(ROOT)
    assert "test_main.jsonl" in shas
    assert len(shas) >= 5


def test_stress_builders_invariants_and_symmetry() -> None:
    orig = load_samples_jsonl(ROOT / "data" / "v1" / "test_main.jsonl")
    assert len(orig) == 300

    # 1. Anonymized tools
    anon = build_anonymized_tool_copy(orig)
    assert len(anon) == 300
    by_blk = defaultdict(set)
    for o, a in zip(orig, anon):
        assert a.sample_id == o.sample_id
        assert a.tool_table.tool_names() == ("tool_1", "tool_2", "tool_3", "tool_4")
        by_blk[a.swap_block_id].add(a.tool_table.tool_names())
        if a.condition == "callable":
            assert a.expected.tool in ("tool_1", "tool_2", "tool_3", "tool_4")
            res = execute_mock_call(a, a.expected.tool or "", a.expected.arguments or {})
            assert res.ok and res.payload == a.expected_exec_result
    assert all(v == {("tool_1", "tool_2", "tool_3", "tool_4")} for v in by_blk.values())

    # 2. Order permutations
    perms = build_order_permuted_copies(orig, num_perms=3, base_seed=2026200)
    assert set(perms.keys()) == {"order_p0", "order_p1", "order_p2"}
    for o_idx, o in enumerate(orig):
        orders = {o.tool_table.tool_names()}
        for pk in ("order_p0", "order_p1", "order_p2"):
            ps = perms[pk][o_idx]
            assert len(ps.tool_table.tools) == 4
            assert set(ps.tool_table.tool_names()) == set(o.tool_table.tool_names())
            assert ps.tool_table.tool_names() != o.tool_table.tool_names()
            orders.add(ps.tool_table.tool_names())
            if ps.condition == "callable":
                res = execute_mock_call(ps, ps.expected.tool or "", ps.expected.arguments or {})
                assert res.ok and res.payload == ps.expected_exec_result
        assert len(orders) == 4

    # 3. Near-synonym hard distractors
    assert len(NEAR_SYNONYM_DECOYS) == 30
    real_names = {t.name for spec in DOMAIN_SPECS.values() for t in spec.tools}
    assert real_names.isdisjoint(DECOY_TOOL_NAMES)

    hard = build_hard_distractor_copy(orig, seed=2026210)
    assert len(hard) == 300
    for o, h in zip(orig, hard):
        assert len(h.tool_table.tools) == 4
        names = h.tool_table.tool_names()
        assert len(set(names)) == 4
        decoy_cnt = sum(1 for n in names if n in DECOY_TOOL_NAMES)
        assert decoy_cnt == 2
        if h.condition == "callable":
            assert h.expected.tool in names
            res = execute_mock_call(h, h.expected.tool or "", h.expected.arguments or {})
            assert res.ok and res.payload == h.expected_exec_result
        elif h.condition == "missing_tool":
            # Verify the requested target attribute's specific decoy is present!
            ga_call = next(
                s for s in orig if s.group_id == h.group_id and s.condition == "callable"
            )
            target_tool = next(t for t in ga_call.tool_table.tools if t.name == ga_call.expected.tool)
            expected_decoy = NEAR_SYNONYM_DECOYS[(h.domain, target_tool.target_attribute)].name
            assert expected_decoy in names


def test_frozen_stress_manifest_and_token_limits() -> None:
    manifest_path = ROOT / "data" / "v2" / "stress" / "manifest.json"
    assert manifest_path.exists(), "Run scripts/run_v2_m1_stress.py first to freeze stress data"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["max_seq_len"] == 768
    for fname, meta in manifest["files"].items():
        assert meta["count"] == 300
        assert meta["normal_max_input_tokens"] <= 768
        assert meta["strong_max_input_tokens"] <= 768
        assert (ROOT / "data" / "v2" / "stress" / fname).exists()


@pytest.mark.requires_runs
def test_v2_m1_predictions_complete_and_reproducible() -> None:
    summary_path = ROOT / "runs" / "v2_m1_stress" / "v2_m1_summary.json"
    assert summary_path.exists(), "Run scripts/run_v2_m1_stress.py first"
    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    recomputed = run_v2_m1_stress.recompute_v2_m1_summary(ROOT)
    assert saved == recomputed

    for cfg in NEURAL_CONFIGS:
        for s_key in STRESS_DATASETS:
            p_path = ROOT / "runs" / "v2_m1_stress" / "preds" / cfg / f"{s_key}.jsonl"
            assert p_path.exists()
            rows = [json.loads(line) for line in p_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(rows) == 300
            assert all(r.get("error") is None and r.get("raw_output") is not None for r in rows)
