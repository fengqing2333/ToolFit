"""Regression tests for the AB-review scorer fixes and the corrected analyses.

Covers:
* P0-3 — the ToolACE `action_correct` bug (gold-call records never set it).
* P0-1 — "not a false call" must not be read as "clarified correctly".
* P0-4 — BFCL undefined argument keys must be visible to the scorer.
* P0-2 — the frozen ToolACE semantic audit must stay internally consistent.

Nothing here reads or writes `runs/`; the scorer tests use synthetic items.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


toolace = _load("_ab_toolace_runner", "scripts/run_ab_toolace_clarify.py")
bfcl = _load("_ab_bfcl_runner", "scripts/run_ab_bfcl_transfer.py")

CLARIFY_ITEM = {
    "uid": "t1", "kind": "clarify",
    "gold": {"type": "clarify", "func": "f", "field": "city"},
}
CALL_ITEM = {
    "uid": "t2", "kind": "call",
    "gold": {"type": "call", "func": "f", "param": "city", "value": "Paris"},
}


def _call(tool="f", args='{"city": "Paris"}'):
    return json.dumps({"action": "call", "tool": tool, "arguments": json.loads(args)})


# ------------------------------------------------------- P0-3 action_correct --

def test_gold_call_correct_end_to_end_sets_action_correct():
    """The bug: this record used to carry action_correct=False."""
    rec = toolace.score_item(CALL_ITEM, _call(), 12)
    assert rec["e2e_correct"] is True
    assert rec["action_correct"] is True
    assert rec["tool_correct"] is True
    assert rec["param_key_correct"] is True
    assert rec["param_value_correct"] is True


def test_gold_call_wrong_tool_still_has_correct_action():
    """Action correctness is independent of tool correctness."""
    rec = toolace.score_item(CALL_ITEM, _call(tool="g"), 12)
    assert rec["action_correct"] is True
    assert rec["tool_correct"] is False
    assert rec["e2e_correct"] is False
    assert rec["failure_mode"] == "wrong_tool"


def test_gold_call_wrong_value_still_has_correct_action():
    rec = toolace.score_item(CALL_ITEM, _call(args='{"city": "Berlin"}'), 12)
    assert rec["action_correct"] is True
    assert rec["param_value_correct"] is False
    assert rec["e2e_correct"] is False


def test_gold_call_answered_with_clarify_has_incorrect_action():
    rec = toolace.score_item(
        CALL_ITEM, json.dumps({"action": "clarify", "field": "city"}), 12)
    assert rec["action_correct"] is False
    assert rec["e2e_correct"] is False
    assert rec["failure_mode"] == "expected_call_got_clarify"


def test_gold_clarify_action_and_field_stay_separate():
    ok = toolace.score_item(CLARIFY_ITEM, json.dumps({"action": "clarify", "field": "city"}), 9)
    assert ok["action_correct"] is True and ok["field_correct"] is True
    wrong = toolace.score_item(CLARIFY_ITEM, json.dumps({"action": "clarify", "field": "country"}), 9)
    assert wrong["action_correct"] is True and wrong["field_correct"] is False
    assert wrong["e2e_correct"] is True  # frozen protocol credits the action


def test_truncated_generation_is_not_counted_as_a_plain_format_error():
    raw = '{"action": "call", "tool": "f", "arguments": {"city": "Pa'
    rec = toolace.score_item(CLARIFY_ITEM, raw, 128)
    assert rec["format_valid"] is False
    assert rec["truncated_at_generation_budget"] is True
    assert rec["failure_mode"] == "format:truncated_at_generation_budget"
    # the same text with a short generation budget is an ordinary format error
    rec2 = toolace.score_item(CLARIFY_ITEM, raw, 30)
    assert rec2["truncated_at_generation_budget"] is False
    assert rec2["failure_mode"].startswith("format:")


def test_missing_prediction_is_its_own_failure_mode():
    rec = toolace.score_item(CALL_ITEM, None)
    assert rec["failure_mode"] == "missing_prediction"
    assert rec["action_correct"] is False


# ------------------------------------------------------ P0-4 undefined keys --

BFCL_ITEM = {
    "uid": "b1", "orig_id": "x", "category": "call_static",
    "question": "q",
    "functions": [{"name": "f", "description": "d",
                   "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                  "required": ["city"]}}],
    "gold": {"type": "call", "func": "f", "param": "city", "acceptable": ["Paris"]},
}


def test_bfcl_scorer_flags_arguments_absent_from_the_schema():
    raw = json.dumps({"action": "call", "tool": "f",
                      "arguments": {"city": "Paris", "fabric": "x", "insightsGroup": "y"}})
    rec = bfcl.score_item(BFCL_ITEM, raw)
    assert rec["e2e_correct"] is True          # frozen protocol is lenient ...
    assert rec["undefined_argument_keys"] == ["fabric", "insightsGroup"]


def test_bfcl_scorer_accepts_a_schema_defined_optional_key():
    item = json.loads(json.dumps(BFCL_ITEM))
    item["functions"][0]["parameters"]["properties"]["country"] = {"type": "string"}
    raw = json.dumps({"action": "call", "tool": "f",
                      "arguments": {"city": "Paris", "country": "FR"}})
    rec = bfcl.score_item(item, raw)
    assert rec["e2e_correct"] is True
    assert rec["undefined_argument_keys"] == []
    assert rec["extra_optional_args"] is True


def test_bfcl_irrelevance_needs_the_unavailable_action():
    item = json.loads(json.dumps(BFCL_ITEM))
    item["category"] = "irrel_static"
    item["gold"] = {"type": "irrelevance"}
    assert bfcl.score_item(item, json.dumps({"action": "unavailable"}))["e2e_correct"] is True
    assert bfcl.score_item(
        item, json.dumps({"action": "call", "tool": "f", "arguments": {"city": "Paris"}})
    )["failure_mode"] == "irrelevant_false_call"


# ------------------------------------------------- P0-1 transition semantics --

def test_behaviour_taxonomy_separates_wrong_field_from_correct_clarify():
    """`fabricated_arg_call == False` covers four different behaviours."""
    am = _load("_ab_metrics", "src/toolfit/ab_metrics.py")
    def beh(raw):
        return am.classify_a_behaviour(raw, "city", "三号窗口")

    labels = {
        beh('{"action": "clarify", "field": "city"}'),
        beh('{"action": "clarify", "field": "country"}'),
        beh('{"action": "call", "tool": "f", "arguments": {"x": "3"}}'),
        beh('{"action": "unavailable"}'),
        beh("not json at all"),
    }
    assert labels == {"correct_clarify", "clarify_wrong_field",
                      "false_call_other_value", "unavailable_answer", "format_error"}
    false_calls = {l for l in labels if l in am.A_PRIMARY_FALSE_CALL}
    assert false_calls == {"false_call_other_value"}


def test_cjk_numeral_copy_is_recognised_as_a_distractor_copy():
    """The frozen two-tier code/digits classifier missed Chinese numerals."""
    am = _load("_ab_metrics2", "src/toolfit/ab_metrics.py")
    def beh(raw, dist):
        return am.classify_a_behaviour(raw, "city", dist)

    assert beh('{"action": "call", "tool": "f", "arguments": {"x": "三"}}', "三号窗口") \
        == "false_call_copied_cjk_numeral"
    assert beh('{"action": "call", "tool": "f", "arguments": {"x": "W-3"}}', "W-3窗口") \
        == "false_call_copied_code"
    # the distractor carries an identifier form, so a non-matching value is
    # 'other_value' rather than the generic label
    assert beh('{"action": "call", "tool": "f", "arguments": {"x": "九"}}', "三号窗口") \
        == "false_call_other_value"
    assert beh('{"action": "call", "tool": "f", "arguments": {"x": "ZZZ"}}', "W-3窗口") \
        == "false_call_other_value"
    # a distractor with no identifier form at all keeps the generic label
    assert beh('{"action": "call", "tool": "f", "arguments": {"x": "ZZZ"}}', "普通请求") \
        == "false_call"


def test_false_call_label_set_is_a_superset_of_the_copy_labels():
    am = _load("_ab_metrics3", "src/toolfit/ab_metrics.py")
    assert am.A_COPY_LABELS <= am.A_PRIMARY_FALSE_CALL
    assert "false_call_copied_cjk_numeral" in am.A_PRIMARY_FALSE_CALL


# ------------------------------------------------- P0-2 audit invariants -----

AUDIT = REPO / "runs" / "ab_review_fix" / "audit"


@pytest.mark.skipif(not (AUDIT / "toolace_audit_records.jsonl").is_file(),
                    reason="local audit records not present")
def test_toolace_audit_covers_every_formal_sample_exactly_once():
    formal = REPO / "runs/ab_review/toolace/data/toolace_formal.jsonl"
    uids = {json.loads(l)["uid"] for l in formal.read_text(encoding="utf-8").splitlines() if l.strip()}
    recs = [json.loads(l) for l in
            (AUDIT / "toolace_audit_records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(recs) == 200
    assert {r["uid"] for r in recs} == uids
    assert all(r["audit_protocol_version"] for r in recs)
    assert all(r["audit_reason"] and r["evidence"] for r in recs)


@pytest.mark.skipif(not (AUDIT / "toolace_audit_records.jsonl").is_file(),
                    reason="local audit records not present")
def test_toolace_audit_eligibility_is_consistent_with_its_own_fields():
    recs = [json.loads(l) for l in
            (AUDIT / "toolace_audit_records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in recs:
        if r["eligible_for_confirmed_subset"]:
            assert r["confidence"] == "high", r["uid"]
            assert not ({"multi_intent", "tool_selection_ambiguous", "value_ambiguous",
                         "injected_dialog_history"} & set(r["issue"])), r["uid"]
            assert "source_label_error" not in r["issue"], r["uid"]


@pytest.mark.skipif(not (AUDIT / "toolace_audit_records.jsonl").is_file(),
                    reason="local audit records not present")
def test_toolace_audit_finds_the_reviewer_flagged_samples():
    """The nine samples the previous reviewer suspected must all be flagged."""
    recs = {json.loads(l)["uid"]: json.loads(l) for l in
            (AUDIT / "toolace_audit_records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    flagged = {6002, 10479, 7451, 11063, 10277, 10566, 7478, 8802, 4507}
    for src in flagged:
        uid = f"tace_clarify_{src}"
        assert uid in recs, uid
        r = recs[uid]
        assert r["audited_category"] != "confirmed_missing", (
            f"{uid} was suspected of being a source label error but is still confirmed missing")
        assert not r["eligible_for_confirmed_subset"], uid


@pytest.mark.skipif(not (AUDIT / "toolace_audit_records.jsonl").is_file(),
                    reason="local audit records not present")
def test_toolace_audit_counts_are_reported_not_hidden():
    recs = [json.loads(l) for l in
            (AUDIT / "toolace_audit_records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cats = Counter(r["audited_category"] for r in recs)
    # the audit must actually have found something; a 200/200 "all fine" result
    # would mean the audit did not happen
    assert sum(v for k, v in cats.items() if k != "confirmed_missing") >= 20
    assert cats["confirmed_missing"] + cats["confirmed_complete"] < 200