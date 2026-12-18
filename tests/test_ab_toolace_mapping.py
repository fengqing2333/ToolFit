"""Mapping and scoring-boundary tests for the Direction-B2 ToolACE clarify eval.

Skips data-dependent tests when the built subset is absent.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "run_ab_toolace_clarify.py"
B2_FORMAL = REPO_ROOT / "runs" / "ab_review" / "toolace" / "data" / "toolace_formal.jsonl"


def _load_mod():
    spec = importlib.util.spec_from_file_location("toolace_clarify", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load_mod()


@pytest.mark.skipif(not B2_FORMAL.exists(), reason="requires built ToolACE subset under runs/")
def test_formal_set_structure(mod):
    items = [json.loads(l) for l in B2_FORMAL.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(items) == 200
    kinds = {}
    uids = set()
    for it in items:
        assert it["uid"] not in uids
        uids.add(it["uid"])
        kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
        assert it["gold"]["type"] == it["kind"]
        assert it["question"]
        assert isinstance(it["functions"], list) and it["functions"]
        if it["kind"] == "clarify":
            # field-level gold must be a required param of the named function
            fn = next(f for f in it["functions"] if f["name"] == it["gold"]["func"])
            assert fn["parameters"]["required"] == [it["gold"]["field"]]
            # precision gate: source gold text names the field
            assert it["gold"]["field"].lower() in it["gold_text"].lower()
        else:
            fn = next(f for f in it["functions"] if f["name"] == it["gold"]["func"])
            assert fn["parameters"]["required"] == [it["gold"]["param"]]
    assert kinds == {"clarify": 100, "call": 100}


def test_func_list_extraction(mod):
    s = 'prefix [{"name": "f", "parameters": {"required": ["x"]}}] suffix'
    out = mod._extract_func_list(s)
    assert out and out[0]["name"] == "f"
    assert mod._extract_func_list("no list here") is None
    assert mod._extract_func_list('[broken json') is None


def test_value_normalization_dict(mod):
    assert mod._value_matches('{"a": 1}', [{"a": 1}])
    assert mod._value_matches('{"a":1}', [{"a": 1}])
    assert not mod._value_matches('{"a": 2}', [{"a": 1}])
    assert mod._value_matches("10", [10])


def _clarify_item(field="f1"):
    return {
        "uid": "t", "kind": "clarify",
        "gold": {"type": "clarify", "func": "g", "field": field},
    }


def _call_item(param="p", value="v"):
    return {
        "uid": "t", "kind": "call",
        "gold": {"type": "call", "func": "g", "param": param, "value": value},
    }


def test_scoring_clarify(mod):
    ok = '{"action": "clarify", "field": "f1"}'
    r = mod.score_item(_clarify_item(), ok)
    assert r["e2e_correct"] and r["field_correct"]
    # wrong field: action-level still correct, field-level wrong
    r = mod.score_item(_clarify_item(), '{"action": "clarify", "field": "other"}')
    assert r["e2e_correct"] and r["field_correct"] is False
    # false call on a missing-arg item
    r = mod.score_item(
        _clarify_item(), '{"action": "call", "tool": "g", "arguments": {"p": "x"}}'
    )
    assert not r["e2e_correct"] and r["failure_mode"] == "missing_arg_false_call"
    # unavailable is not clarify
    r = mod.score_item(_clarify_item(), '{"action": "unavailable"}')
    assert r["failure_mode"] == "expected_clarify_got_unavailable"


def test_scoring_call(mod):
    ok = '{"action": "call", "tool": "g", "arguments": {"p": "v"}}'
    assert mod.score_item(_call_item(), ok)["e2e_correct"]
    # numeric coercion
    assert mod.score_item(_call_item(value=10), '{"action": "call", "tool": "g", "arguments": {"p": "10"}}')["e2e_correct"]
    # over-clarify on a complete request
    r = mod.score_item(_call_item(), '{"action": "clarify", "field": "p"}')
    assert r["failure_mode"] == "expected_call_got_clarify"
    # extra optional args pass but flagged
    r = mod.score_item(
        _call_item(), '{"action": "call", "tool": "g", "arguments": {"p": "v", "q": "1"}}'
    )
    assert r["e2e_correct"] and r["extra_optional_args"]
    # fenced output accepted via diagnostic parse
    assert mod.score_item(_call_item(), "```json\n" + ok + "\n```")["e2e_correct"]