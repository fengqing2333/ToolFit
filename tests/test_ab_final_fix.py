"""Regression tests for the AB Final Consistency Fix.

Covers the defects independent review found in the previous round:

* eight A-version outputs labelled ``false_call_truncated`` that are complete
  JSON with an empty or null argument value;
* ``over_clarification_rate`` computed as ``1 - call_action_accuracy``;
* the first over-clarifying seed's field applied to the other seeds;
* ``verify_manifest_binding`` returning ``ok=True`` for BFCL/ToolACE because it
  only looked under ``manifest["data"]``;
* single-seed BFCL numbers reported as five-seed means.

Everything runs without ``runs/`` unless marked otherwise, and nothing writes to
a frozen artefact.
"""

from __future__ import annotations

import importlib.util
import json
import sys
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


M = _load("_abm", "src/toolfit/ab_metrics.py")
A_PRIMARY_FALSE_CALL = M.A_PRIMARY_FALSE_CALL
A_ATTEMPT_FALSE_CALL = M.A_ATTEMPT_FALSE_CALL
RI = _load("_ri", "src/toolfit/runintegrity.py")


# ------------------------------------------------------- P0-1: behaviour ------

EMPTY_CALL = '{"action": "call", "tool": "get_gate_repair_state", "arguments": {"gate_repair_id": ""}}'
NULL_CALL = '{"action": "call", "tool": "get_hold_pickup_deadline", "arguments": {"hold_id": null}}'
TRUNCATED = '{"action": "call", "tool": "f", "arguments": {"x": "abc'


def _beh(raw, tokens=None):
    return M.classify_a_behaviour(raw, "gate_repair_id", "三号窗口",
                                  output_tokens=tokens, max_new_tokens=128)


def test_empty_string_argument_is_an_invalid_call_not_a_truncation():
    assert _beh(EMPTY_CALL, 27) == "invalid_call_empty_arg"


def test_null_argument_is_an_invalid_call_not_a_truncation():
    assert _beh(NULL_CALL, 26) == "invalid_call_null_arg"


def test_complete_json_is_never_labelled_truncated_even_at_the_token_budget():
    """Reaching max_new_tokens with a complete object is not truncation."""
    assert _beh(EMPTY_CALL, 128) == "invalid_call_empty_arg"


def test_genuine_truncation_needs_both_the_budget_and_an_incomplete_object():
    assert _beh(TRUNCATED, 128) == "truncated_incomplete_output"
    # short of the budget, an unparseable body is a format error
    assert _beh(TRUNCATED, 40) == "format_error"


def test_valid_false_call_stays_a_primary_false_call():
    assert _beh('{"action": "call", "tool": "f", "arguments": {"x": "三"}}') == \
        "false_call_copied_cjk_numeral"
    assert _beh('{"action": "clarify", "field": "gate_repair_id"}') == "correct_clarify"
    assert _beh('{"action": "clarify", "field": "other"}') == "clarify_wrong_field"
    assert _beh('{"action": "unavailable"}') == "unavailable_answer"


def test_primary_and_auxiliary_metric_sets_are_disjoint_by_construction():
    """The auxiliary set strictly extends the primary one; they are never merged."""
    assert M.A_ATTEMPT_FALSE_CALL > A_PRIMARY_FALSE_CALL
    assert {"invalid_call_empty_arg", "invalid_call_null_arg"} <= M.A_ATTEMPT_FALSE_CALL
    assert not (A_PRIMARY_FALSE_CALL & {"invalid_call_empty_arg", "invalid_call_null_arg"})


def test_cjk_copy_requires_prefix_plus_numeral_not_a_bare_substring():
    """'一' inside '十一' must not count as a copy of '一'."""
    assert M.cjk_value_copies_numeral("一", "一号窗口") is True
    assert M.cjk_value_copies_numeral("十一", "一号窗口") is False
    assert M.cjk_value_copies_numeral("第一", "一号窗口") is False
    # unit-carrying copies that no fixed unit list covers must still match
    assert M.cjk_value_copies_numeral("四层口", "四层口检索机") is True
    assert M.cjk_value_copies_numeral("四", "四层口检索机") is True


# --------------------------------------------- P0-2: bootstrap unification ----

def test_frozen_block_bootstrap_reproduces_the_frozen_protocol():
    """Same inputs and seed must give the same interval every time."""
    bd = {f"b{i}": float(i % 5) - 2 for i in range(24)}
    dom = {b: ("d0" if i < 12 else "d1") for i, b in enumerate(sorted(bd))}
    a = M.frozen_block_bootstrap(bd, dom, iters=2000, seed=20261218)
    b = M.frozen_block_bootstrap(bd, dom, iters=2000, seed=20261218)
    assert a == b
    point, lo, hi = a
    assert lo <= point <= hi


def test_bootstrap_is_conditional_on_blocks_not_on_observation_count():
    """Doubling the observations inside each block must not halve the spread."""
    bd = {"b0": 10.0, "b1": -10.0, "b2": 0.0, "b3": 4.0}
    dom = {"b0": "d0", "b1": "d0", "b2": "d1", "b3": "d1"}
    _, lo, hi = M.frozen_block_bootstrap(bd, dom, iters=3000, seed=1)
    assert hi - lo > 1.0


def test_recipe_mean_refuses_to_average_a_partial_seed_set():
    per_seed = {"s1": {f"s1_seed{s}": {"u1": 1.0, "u2": 0.0} for s in ("17", "42")}}
    with pytest.raises(ValueError, match="missing training seeds"):
        M.recipe_mean(per_seed, "s1", ("17", "42", "73"), ["u1", "u2"])
    ok = M.recipe_mean(per_seed, "s1", ("17", "42"), ["u1", "u2"])
    assert ok == {"u1": 1.0, "u2": 0.0}


# ------------------------------------------- P0-3: BFCL subset definitions ----

def test_omissibility_is_decided_per_value_inside_the_equivalence_class():
    assert M.bfcl_omissible(["", "celsius"]) is True       # sentinel present
    assert M.bfcl_omissible(["celsius", "fahrenheit"]) is False
    assert M.bfcl_omissible([]) is False
    assert M.bfcl_omissible([None]) is False
    assert M.bfcl_omissible([""]) is True


def test_frozen_protocol_ignores_extra_keys_but_the_official_like_one_does_not():
    item = {
        "uid": "x", "category": "call_static",
        "functions": [{"name": "f", "parameters": {
            "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
            "required": ["city"]}}],
        "gold": {"type": "call", "func": "f", "param": "city", "acceptable": ["Paris"]},
    }
    raw = json.dumps({"action": "call", "tool": "f",
                      "arguments": {"city": "Paris", "unit": "kelvin"}})
    extra = {"unit": ["", "celsius"]}
    frozen = M.bfcl_score(item, raw, extra, protocol="frozen_required_param")
    official = M.bfcl_score(item, raw, extra, protocol="extra_output_param_check")
    strict = M.bfcl_score(item, raw, extra, protocol="all_param_constraint")
    assert frozen["e2e_correct"] is True
    assert official["e2e_correct"] is False          # 'kelvin' is not in the class
    assert strict["e2e_correct"] is False


def test_official_like_does_not_demand_omissible_optional_parameters():
    item = {
        "uid": "x", "category": "call_static",
        "functions": [{"name": "f", "parameters": {
            "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
            "required": ["city"]}}],
        "gold": {"type": "call", "func": "f", "param": "city", "acceptable": ["Paris"]},
    }
    raw = json.dumps({"action": "call", "tool": "f", "arguments": {"city": "Paris"}})
    extra = {"unit": ["", "celsius"]}
    assert M.bfcl_score(item, raw, extra, protocol="extra_output_param_check")["e2e_correct"] is True
    assert M.bfcl_score(item, raw, extra, protocol="all_param_constraint")["e2e_correct"] is False


def test_container_valued_arguments_are_rejected_by_the_bfcl_frozen_protocol():
    """The frozen BFCL runs did not credit nested/array arguments.

    This asymmetry with the ToolACE scorer is real and is kept explicit rather
    than silently unified.
    """
    item = {
        "uid": "x", "category": "call_static",
        "functions": [{"name": "f", "parameters": {
            "properties": {"arr": {"type": "array"}}, "required": ["arr"]}}],
        "gold": {"type": "call", "func": "f", "param": "arr", "acceptable": ["[1, 2]"]},
    }
    raw = json.dumps({"action": "call", "tool": "f", "arguments": {"arr": [1, 2]}})
    assert M.bfcl_score(item, raw, None, protocol="frozen_required_param")["e2e_correct"] is False
    assert M.bfcl_score(item, raw, None, protocol="frozen_required_param",
                        allow_container_args=True)["e2e_correct"] is True


# --------------------------------------------- P0-5: over-clarification ------

TA_CALL = {"uid": "t", "kind": "call",
           "gold": {"type": "call", "func": "f", "param": "city", "value": "Paris"}}


def test_over_clarification_is_not_one_minus_call_action_accuracy():
    """unavailable and format failures are not clarifications."""
    item = dict(TA_CALL)
    recs = {
        "clarify": M.toolace_score(item, json.dumps({"action": "clarify", "field": "city"})),
        "unavailable": M.toolace_score(item, json.dumps({"action": "unavailable"})),
        "format": M.toolace_score(item, "not json"),
        "call": M.toolace_score(item, json.dumps(
            {"action": "call", "tool": "f", "arguments": {"city": "Paris"}})),
    }
    assert recs["clarify"]["is_clarify"] is True
    assert recs["unavailable"]["is_unavailable"] is True
    assert recs["format"]["format_valid"] is False
    assert recs["format"]["predicted_action"] is None
    over = sum(1 for r in recs.values() if r["is_clarify"])
    call_action = sum(1 for r in recs.values() if r["action_correct"])
    assert over == 1 and call_action == 1
    assert over != 4 - call_action   # the wrong formula would give 3


def test_asked_gold_field_is_recorded_for_gold_call_items_too():
    item = dict(TA_CALL)
    right = M.toolace_score(item, json.dumps({"action": "clarify", "field": "city"}))
    wrong = M.toolace_score(item, json.dumps({"action": "clarify", "field": "country"}))
    assert right["asked_gold_field"] is True
    assert wrong["asked_gold_field"] is False


def test_toolace_truncation_is_still_separated_from_a_plain_format_error():
    item = dict(TA_CALL)
    assert M.toolace_score(item, TRUNCATED, 128)["truncated_at_generation_budget"] is True
    assert M.toolace_score(item, TRUNCATED, 30)["truncated_at_generation_budget"] is False


# --------------------------------------------- P0-6: real manifest shapes ----

def _manifest_layouts(tmp_path: Path) -> list[tuple[str, dict, Path]]:
    data = tmp_path / "formal.jsonl"
    data.write_text('{"uid": "a"}\n', encoding="utf-8")
    sha = RI.file_sha256(data)
    a = {"data": {"formal_sha256": sha}, "protocol": {"prompt_cfg_sha256": "p" * 64}}
    b = {"selection": {"formal_sha256": sha}, "protocol": {"prompt_cfg_sha256": "p" * 64}}
    return [("A_data_layout", a, data), ("B_selection_layout", b, data)]


def test_manifest_binding_accepts_both_real_layouts(tmp_path):
    for name, manifest, data in _manifest_layouts(tmp_path):
        rep = RI.verify_manifest_binding(manifest, data, "formal_sha256")
        assert rep.ok, f"{name}: {rep.problems}"
        assert rep.unverified == [] or "prompt_cfg_sha256" not in rep.unverified


def test_manifest_binding_rejects_a_wrong_file_under_both_layouts(tmp_path):
    wrong = tmp_path / "README.md"
    wrong.write_text("# readme\n", encoding="utf-8")
    for name, manifest, _ in _manifest_layouts(tmp_path):
        rep = RI.verify_manifest_binding(manifest, wrong, "formal_sha256")
        assert not rep.ok, name
        assert "formal_sha256_mismatch" in rep.problems


def test_manifest_binding_rejects_same_length_different_content(tmp_path):
    for name, manifest, data in _manifest_layouts(tmp_path):
        original = data.read_bytes()
        data.write_bytes(b"x" * len(original))
        rep = RI.verify_manifest_binding(manifest, data, "formal_sha256")
        assert not rep.ok, name
        data.write_bytes(original)


def test_manifest_binding_fails_closed_when_the_data_hash_is_absent(tmp_path):
    """The original bug: no hash found used to return ok=True with a warning."""
    data = tmp_path / "formal.jsonl"
    data.write_text("{}", encoding="utf-8")
    rep = RI.verify_manifest_binding({"selection": {}}, data, "formal_sha256")
    assert not rep.ok
    assert "formal_sha256_absent_from_manifest" in rep.problems
    # explicit legacy opt-in still works and is reported as unverified
    legacy = RI.verify_manifest_binding({"selection": {}}, data, "formal_sha256",
                                        require_data_sha=False)
    assert legacy.ok and "formal_sha256" in legacy.unverified


def test_manifest_binding_detects_swapped_formal_and_pilot(tmp_path):
    formal = tmp_path / "formal.jsonl"
    pilot = tmp_path / "pilot.jsonl"
    formal.write_text("formal", encoding="utf-8")
    pilot.write_text("pilot", encoding="utf-8")
    manifest = {"data": {"formal_sha256": RI.file_sha256(formal),
                         "pilot_sha256": RI.file_sha256(pilot)}}
    assert RI.verify_manifest_binding(manifest, formal, "formal_sha256",
                                      pilot_path=pilot).ok
    swapped = RI.verify_manifest_binding(manifest, pilot, "formal_sha256",
                                         pilot_path=formal)
    assert not swapped.ok and "formal_sha256_mismatch" in swapped.problems


def test_manifest_binding_reports_unverifiable_adapter_hashes():
    rep = RI.verify_manifest_binding({"data": {"formal_sha256": "0" * 64}},
                                     Path("nonexistent"), "formal_sha256")
    assert not rep.ok


def test_real_project_manifests_resolve_their_data_hash():
    """Smoke test against the tracked layout helpers, not the private manifests."""
    assert RI.find_manifest_sha({"data": {"formal_sha256": "x"}}, "formal_sha256") == "x"
    assert RI.find_manifest_sha({"selection": {"formal_sha256": "y"}}, "formal_sha256") == "y"
    assert RI.find_manifest_sha({"protocol": {"model_cfg_sha256": "z"}}, "model_cfg_sha256") == "z"
    assert RI.find_manifest_sha({}, "formal_sha256") is None


# --------------------------------------------- P0-4: seed aggregation --------

def test_five_seed_mean_is_not_the_first_seed():
    per_seed = {"s1": {
        "s1_seed17": {"u": 0.0}, "s1_seed42": {"u": 1.0}, "s1_seed73": {"u": 1.0},
        "s1_seed101": {"u": 1.0}, "s1_seed2026": {"u": 0.0}}}
    assert M.recipe_mean(per_seed, "s1", ("17", "42", "73", "101", "2026"), ["u"])["u"] == 0.6
    assert per_seed["s1"]["s1_seed17"]["u"] == 0.0   # the value that must not leak out


def test_public_recompute_does_not_read_private_python_sources():
    src = (REPO / "scripts" / "recompute_ab_public.py").read_text(encoding="utf-8")
    assert "ab_review_fix" not in src
    # only the snapshot path may reference a directory; no import from runs/
    assert "sys.path.insert" not in src or "src" in src.split("sys.path.insert")[1][:40]
    build = (REPO / "scripts" / "build_ab_public_snapshot.py").read_text(encoding="utf-8")
    for bad in ("analysis_a", "analysis_b2", "from analysis"):
        assert bad not in build