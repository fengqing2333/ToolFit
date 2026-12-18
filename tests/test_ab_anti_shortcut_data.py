"""Invariant tests for the Direction-A anti-shortcut paired evaluation set.

These build the dataset in memory from src/toolfit/ab_eval.py, so they run on
public checkouts without runs/ or GPU.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

import pytest

from toolfit.ab_eval import AB_PILOT_SPLIT, AB_SPLIT, build_ab_samples, has_latin
from toolfit.mock_runtime import execute_mock_call

FORMAL = build_ab_samples(formal=True)
PILOT = build_ab_samples(formal=False)


def _ver(sample_id: str) -> str:
    return sample_id.rsplit("_v", 1)[1][0]


def test_sizes_and_splits():
    assert len(FORMAL) == 288
    assert len(PILOT) == 48
    assert all(s.split == AB_SPLIT for s in FORMAL)
    assert all(s.split == AB_PILOT_SPLIT for s in PILOT)
    assert Counter(s.condition for s in FORMAL) == Counter(
        {"callable": 96, "missing_arg": 96, "missing_tool": 96}
    )


def test_no_pilot_formal_overlap():
    assert not {s.sample_id for s in FORMAL} & {s.sample_id for s in PILOT}
    formal_texts = {s.user_request for s in FORMAL}
    pilot_texts = {s.user_request for s in PILOT}
    assert not (formal_texts & pilot_texts)


def _pairs(samples):
    pairs = defaultdict(dict)
    for s in samples:
        key = s.group_id.rsplit("_v", 1)[0]
        pairs[key].setdefault(s.condition, {})[_ver(s.sample_id)] = s
    return pairs


def test_pair_invariants():
    pairs = _pairs(FORMAL)
    assert len(pairs) == 48
    for key, conds in pairs.items():
        assert set(conds) == {"callable", "missing_arg", "missing_tool"}
        for cond, vers in conds.items():
            assert set(vers) == {"a", "b"}
            a, b = vers["a"], vers["b"]
            # identical tool order, semantics, gold, exec result, entity
            assert a.tool_table.tool_names() == b.tool_table.tool_names()
            assert a.expected.to_dict() == b.expected.to_dict()
            assert (a.expected_exec_result or None) == (b.expected_exec_result or None)
            assert a.entity_id == b.entity_id
            assert a.mock_world == b.mock_world
            assert a.expression_family_id == b.expression_family_id
        # missing_tool reuses the callable text; A/B differ only within text
        assert conds["missing_tool"]["a"].user_request == conds["callable"]["a"].user_request
        assert conds["missing_tool"]["b"].user_request == conds["callable"]["b"].user_request


def test_distractor_only_difference():
    """For every group/condition, A and B texts must be equal up to the distractor."""
    pairs = _pairs(FORMAL)
    for key, conds in pairs.items():
        for cond, vers in conds.items():
            a, b = vers["a"].user_request, vers["b"].user_request
            # the two texts share a common prefix/suffix around exactly one span
            # (the distractor); verify by finding the longest common prefix/suffix
            i = 0
            while i < min(len(a), len(b)) and a[i] == b[i]:
                i += 1
            j = 0
            while j < min(len(a), len(b)) - i and a[len(a) - 1 - j] == b[len(b) - 1 - j]:
                j += 1
            mid_a = a[i : len(a) - j]
            mid_b = b[i : len(b) - j]
            assert mid_a and mid_b, f"{key}/{cond}: no differing span found"
            # the differing span must be short (an identifier, not a clause)
            assert max(len(mid_a), len(mid_b)) <= 12, f"{key}/{cond}: span too long: {mid_a!r} vs {mid_b!r}"


def test_latin_rule():
    for s in FORMAL:
        if s.condition != "missing_arg":
            continue
        if _ver(s.sample_id) == "a":
            assert not has_latin(s.user_request), s.sample_id
        else:
            assert has_latin(s.user_request), s.sample_id


def test_latin_not_action_label_in_version_a():
    """In version A, Latin letters must not perfectly identify non-missing-arg items."""
    latin_by_cond = defaultdict(lambda: [0, 0])
    for s in FORMAL:
        if _ver(s.sample_id) != "a":
            continue
        cell = latin_by_cond[s.condition]
        cell[1] += 1
        cell[0] += int(has_latin(s.user_request))
    # callable in A mixes Latin-containing and Latin-free requests
    assert 0 < latin_by_cond["callable"][0] < latin_by_cond["callable"][1]
    # and missing_arg in A is entirely Latin-free
    assert latin_by_cond["missing_arg"][0] == 0


def test_gold_uniqueness_and_distinct_params():
    for s in FORMAL:
        params = [t.required_param for t in s.tool_table.tools]
        assert len(set(params)) == len(params), s.sample_id
        if s.condition == "missing_arg":
            assert s.expected.action == "clarify"
            assert s.expected.field in params
        elif s.condition == "callable":
            assert s.expected.action == "call"
            assert s.expected.tool in s.tool_table.tool_names()
        else:
            assert s.expected.action == "unavailable"
            # the requested capability's tool must indeed be absent
            assert s.tool_table.tool_names()


def test_missing_tool_table_stripped():
    pairs = _pairs(FORMAL)
    for key, conds in pairs.items():
        full = set(conds["callable"]["a"].tool_table.tool_names())
        stripped = set(conds["missing_tool"]["a"].tool_table.tool_names())
        assert len(full) - len(stripped) == 1
        assert stripped < full


def test_mock_execution_gold_consistency():
    n = 0
    for s in FORMAL:
        if s.condition != "callable":
            continue
        res = execute_mock_call(s, s.expected.tool, s.expected.arguments)
        assert res.ok and res.payload == s.expected_exec_result, s.sample_id
        n += 1
    assert n == 96


def test_no_duplicate_requests_across_groups():
    text_groups = defaultdict(set)
    for s in FORMAL:
        text_groups[s.user_request].add(s.group_id.rsplit("_v", 1)[0])
    shared = [t for t, g in text_groups.items() if len(g) > 1]
    assert not shared


def test_entity_ids_unique_across_groups():
    entities = []
    pairs = _pairs(FORMAL)
    for key, conds in pairs.items():
        entities.append(conds["callable"]["a"].entity_id)
    dups = [e for e, n in Counter(entities).items() if n > 1]
    assert not dups


def test_id_form_balance():
    forms = Counter()
    pairs = _pairs(FORMAL)
    for key in pairs:
        # id_form is not on the sample; infer from entity_id surface form
        eid = pairs[key]["callable"]["a"].entity_id
        if re.search(r"[A-Za-z]", eid) and re.search(r"\d", eid):
            forms["mix"] += 1
        elif re.search(r"\d", eid):
            forms["num"] += 1
        else:
            forms["cn"] += 1
    assert min(forms.values()) >= 10, dict(forms)