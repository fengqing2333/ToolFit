"""Mapping and scoring-boundary tests for the Direction-B BFCL transfer eval.

The BFCL source files live in the git-ignored external checkout
runs/ab_review/external/gorilla; tests skip cleanly when absent (public CI).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "run_ab_bfcl_transfer.py"
BFCL_FORMAL = REPO_ROOT / "runs" / "ab_review" / "bfcl" / "data" / "bfcl_formal.jsonl"


def _load_mod():
    spec = importlib.util.spec_from_file_location("bfcl_transfer", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load_mod()


@pytest.mark.skipif(not BFCL_FORMAL.exists(), reason="requires built BFCL subset under runs/")
def test_formal_set_structure(mod):
    items = [json.loads(l) for l in BFCL_FORMAL.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(items) == 246
    cats = {}
    uids = set()
    for it in items:
        assert it["uid"] not in uids
        uids.add(it["uid"])
        cats[it["category"]] = cats.get(it["category"], 0) + 1
        assert it["gold"]["type"] in ("call", "irrelevance")
        if it["gold"]["type"] == "call":
            assert it["gold"]["func"] == it["functions"][0]["name"]
            assert it["gold"]["param"] in it["functions"][0]["parameters"]["required"]
            assert len(it["functions"][0]["parameters"]["required"]) == 1
            assert isinstance(it["gold"]["acceptable"], list) and it["gold"]["acceptable"]
        else:
            # irrelevance semantics: never reinterpreted as missing-param
            assert it["gold"] == {"type": "irrelevance"}
        # original request and functions preserved verbatim as strings/dicts
        assert isinstance(it["question"], str) and it["question"]
    assert cats == {"call_static": 62, "call_live": 84, "irrel_static": 100}


@pytest.mark.skipif(not BFCL_FORMAL.exists(), reason="requires built BFCL subset under runs/")
def test_no_overlap_with_toolfit_internal_sets(mod):
    """BFCL items must not have been adapted into ToolFit-format training/eval data."""
    bfcl_questions = set()
    for l in BFCL_FORMAL.read_text(encoding="utf-8").splitlines():
        if l.strip():
            bfcl_questions.add(json.loads(l)["question"])
    import glob

    hits = 0
    for pat in ("data/**/*.jsonl",):
        for p in glob.glob(str(REPO_ROOT / pat), recursive=True):
            for line in Path(p).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("user_request") in bfcl_questions:
                    hits += 1
    assert hits == 0


def test_value_normalization(mod):
    assert mod._value_matches("10", [10])
    assert mod._value_matches("10", [10.0])
    assert mod._value_matches("true", [True])
    assert mod._value_matches("True", [True])
    assert mod._value_matches("units", ["units", ""])
    assert not mod._value_matches("11", [10])
    assert not mod._value_matches("", ["units"])


def _item(gold):
    return {
        "uid": "t", "orig_id": "t", "category": "call_static",
        "gold": gold,
    }


CALL_GOLD = {
    "type": "call", "func": "f", "param": "p", "acceptable": [10, "ten"],
}


def test_scoring_boundaries_call(mod):
    good = '{"action": "call", "tool": "f", "arguments": {"p": "10"}}'
    assert mod.score_item(_item(CALL_GOLD), good)["e2e_correct"]
    # wrong value
    r = mod.score_item(_item(CALL_GOLD), '{"action": "call", "tool": "f", "arguments": {"p": "11"}}')
    assert not r["e2e_correct"] and r["failure_mode"] == "wrong_param_value"
    # wrong tool
    r = mod.score_item(_item(CALL_GOLD), '{"action": "call", "tool": "g", "arguments": {"p": "10"}}')
    assert r["failure_mode"] == "wrong_tool"
    # unavailable instead of call
    r = mod.score_item(_item(CALL_GOLD), '{"action": "unavailable"}')
    assert r["failure_mode"] == "expected_call_got_unavailable"
    # extra optional args: pass but flagged
    extra = '{"action": "call", "tool": "f", "arguments": {"p": "10", "q": "x"}}'
    r = mod.score_item(_item(CALL_GOLD), extra)
    assert r["e2e_correct"] and r["extra_optional_args"]
    # markdown fence: diagnostic parse accepts
    fenced = "```json\n" + good + "\n```"
    assert mod.score_item(_item(CALL_GOLD), fenced)["e2e_correct"]
    # empty argument value must not match
    r = mod.score_item(_item(CALL_GOLD), '{"action": "call", "tool": "f", "arguments": {"p": ""}}')
    assert not r["e2e_correct"]
    # missing prediction
    assert mod.score_item(_item(CALL_GOLD), None)["failure_mode"] == "missing_prediction"


def test_scoring_boundaries_irrelevance(mod):
    irr = _item({"type": "irrelevance"})
    assert mod.score_item(irr, '{"action": "unavailable"}')["e2e_correct"]
    r = mod.score_item(irr, '{"action": "call", "tool": "f", "arguments": {"p": "1"}}')
    assert r["failure_mode"] == "irrelevant_false_call"
    r = mod.score_item(irr, '{"action": "clarify", "field": "p"}')
    assert r["failure_mode"] == "irrelevant_clarify"
    r = mod.score_item(irr, "not json at all")
    assert not r["e2e_correct"] and r["failure_mode"].startswith("format:")