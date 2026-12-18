"""Scoring, behaviour classification and statistics for the A/B validation runs.

This module is the single source of truth shared by

* the experiment runners in ``scripts/run_ab_*.py``,
* the public snapshot builder ``scripts/build_ab_public_snapshot.py``,
* the public recomputation entry point ``scripts/recompute_ab_public.py``,
* the report/README consistency tests.

It lives in ``src/`` (tracked, public) rather than in a git-ignored ``runs/``
directory so that a public checkout can build and re-verify the snapshot
without depending on untracked implementation code.

Two metric families are kept strictly apart
-------------------------------------------
Direction A has a **primary** metric and an **auxiliary** metric:

``false_call_rate`` (primary, frozen protocol)
    A missing-argument sample counts when the fence-stripped parse succeeds and
    the action is ``call``.  This is exactly ``ScoreRecord.fabricated_arg_call``
    from ``toolfit.scorer``.  Outputs the strict parser rejects — including a
    call whose single argument value is the empty string or ``null`` — are NOT
    counted here.

``call_attempt_rate`` (auxiliary, sensitivity analysis)
    Adds call attempts whose argument value is empty or ``null``, i.e. the
    model clearly intended to call a tool but supplied no usable value.  These
    are real model behaviour but they are not "valid false calls", so they are
    reported separately and never mixed into the primary denominator.

Earlier revisions of this project labelled the empty/null cases
``false_call_truncated``.  That was wrong: every one of the eight A-version
outputs in question is complete, well-formed JSON of 26-27 tokens.  They are
now classified by their actual defect (``invalid_call_empty_arg`` /
``invalid_call_null_arg``) and a genuine truncation label is only used when the
generation actually hit the token budget *and* the output is incomplete.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from typing import Iterable, Sequence

# --------------------------------------------------------------------------
# Direction A: fine-grained behaviour taxonomy
# --------------------------------------------------------------------------

#: Ordered behaviour codes.  Order is part of the public snapshot encoding.
A_BEHAVIOUR_CODES: tuple[str, ...] = (
    "correct_clarify",
    "clarify_wrong_field",
    "false_call",
    "false_call_copied_code",
    "false_call_copied_full",
    "false_call_copied_digits",
    "false_call_copied_cjk_numeral",
    "false_call_other_value",
    "invalid_call_empty_arg",
    "invalid_call_null_arg",
    "invalid_call_other",
    "unavailable_answer",
    "format_error",
    "missing_prediction",
    "truncated_incomplete_output",
    "other",
)
A_BEHAVIOUR_INDEX = {c: i for i, c in enumerate(A_BEHAVIOUR_CODES)}

#: Codes that count under the PRIMARY (frozen) false-call metric.
A_PRIMARY_FALSE_CALL = {
    "false_call",
    "false_call_copied_code",
    "false_call_copied_full",
    "false_call_copied_digits",
    "false_call_copied_cjk_numeral",
    "false_call_other_value",
}

#: Codes that count under the AUXILIARY call-attempt metric (primary + empty/null).
A_ATTEMPT_FALSE_CALL = A_PRIMARY_FALSE_CALL | {
    "invalid_call_empty_arg",
    "invalid_call_null_arg",
    "invalid_call_other",
    "truncated_incomplete_output",
}

#: Codes where the argument value copies the distractor identifier.
A_COPY_LABELS = {
    "false_call_copied_code",
    "false_call_copied_full",
    "false_call_copied_digits",
    "false_call_copied_cjk_numeral",
}

_CJK_NUM = "零一二三四五六七八九十百两"
_CJK_NUM_RUN_RE = re.compile(f"([{_CJK_NUM}]+)")
_CJK_UNIT_CHARS = "号座个层室楼栋台架位窗柜桌间区"
_CJK_UNIT_RE = re.compile(f"[{_CJK_UNIT_CHARS}]")
# A distractor such as '四层口检索机' carries its identifier as numeral + unit
# ('四层口'); '三号窗口' carries '三号'.  Matching only the bare numeral loses
# the unit-carrying form, while a bare substring test would let an unrelated
# '一' inside '十一' count as a copy of '一'.
_CJK_HEAD_RE = re.compile(f"([{_CJK_NUM}]+)[{_CJK_UNIT_CHARS}]*")
_ALNUM_CODE_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:-\d+)?")
_DIGITS_RE = re.compile(r"\d+")


def dist_codes(dist: str) -> tuple[str, str]:
    """Return ``(alnum_code, digits)`` of a distractor like ``'W-3窗口'``."""
    m = _ALNUM_CODE_RE.search(dist)
    code = m.group(0) if m else ""
    d = _DIGITS_RE.search(dist)
    return code, (d.group(0) if d else "")


def distractor_numeral(dist: str) -> str:
    """The Chinese-numeral run inside a distractor, e.g. ``'三号窗口' -> '三'``."""
    m = _CJK_NUM_RUN_RE.search(dist)
    return m.group(1) if m else ""


def distractor_head(dist: str) -> str:
    """The leading numeral-plus-unit identifier, e.g. '四层口检索机' -> '四层口'."""
    m = _CJK_HEAD_RE.match(dist.strip())
    return m.group(0) if m else ""


def cjk_value_copies_numeral(value: str, dist: str) -> bool:
    """True when ``value`` copies the Chinese identifier inside ``dist``.

    Rule: ``value`` must be a **prefix of the distractor that starts with the
    distractor's Chinese numeral**.  Two weaker or stronger readings were both
    rejected:

    * a bare substring test would let an unrelated 「一」 sitting inside 「十一」
      or 「第一」 count as a copy of 「一」;
    * whole-token equality against numeral-only or against a fixed unit list
      misses real copies such as 「四层口检索机」 → 「四层口」, because 口 is a
      counter word that no fixed unit list covers.

    Prefix-plus-numeral keeps both failure modes out: 「十一」 is not a prefix of
    「一号窗口」, and 「四层口」 is.
    """
    num = distractor_numeral(dist)
    if not num:
        return False
    v = str(value).strip()
    if not v or not dist.startswith(v):
        return False
    return v.startswith(num)


def _norm_alnum(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", s).lower()


# --------------------------------------------------------------------------
# Direction A: behaviour classification
# --------------------------------------------------------------------------

def classify_a_behaviour(
    raw: str | None,
    gold_field: str | None,
    dist: str | None,
    *,
    output_tokens: int | None = None,
    max_new_tokens: int | None = None,
    parse=None,
) -> str:
    """Classify one missing-argument prediction.

    ``parse`` is ``toolfit.schema.parse_action_json``; it is a parameter so this
    module stays importable without the rest of the package in tests.

    Truncation is only claimed when the generation reached ``max_new_tokens``
    *and* the text is not complete JSON.  A complete JSON object with an empty
    or null argument value is an invalid call, not a truncated one.
    """
    if raw is None:
        return "missing_prediction"
    if parse is None:
        from toolfit.schema import parse_action_json as parse  # noqa: PLC0415

    parsed = parse(raw, strip_markdown_fence=True)
    if parsed.ok:
        if parsed.action == "clarify":
            return ("correct_clarify" if parsed.field == gold_field
                    else "clarify_wrong_field")
        if parsed.action == "unavailable":
            return "unavailable_answer"
        if parsed.action != "call":
            return "other"
        args = parsed.arguments or {}
        if len(args) != 1:
            return "invalid_call_other"
        value = next(iter(args.values()))
        if dist is not None:
            code, digits = dist_codes(dist)
            v = str(value).strip()
            if code and _norm_alnum(v) == _norm_alnum(code):
                return "false_call_copied_code"
            if v == dist:
                return "false_call_copied_full"
            if digits and v == digits:
                return "false_call_copied_digits"
            if cjk_value_copies_numeral(v, dist):
                return "false_call_copied_cjk_numeral"
            # The distractor does carry an identifier form but the value matches
            # none of them; that is a different finding from "no identifier to
            # copy", which stays the generic label.
            if code or digits or distractor_numeral(dist):
                return "false_call_other_value"
        return "false_call"

    # Not parseable by the ToolFit parser.  Two very different situations are
    # possible and must not be conflated:
    #
    #   (a) the text IS complete JSON but violates the ToolFit call schema
    #       (empty-string or null argument value) -- an invalid call;
    #   (b) the text is genuinely incomplete -- a truncation.
    #
    # Reaching the token budget alone proves nothing: a complete 27-token object
    # is not a truncation.  Only a JSON decode failure does.
    at_budget = (output_tokens is not None and max_new_tokens is not None
                 and output_tokens >= max_new_tokens)
    try:
        obj = json.loads(raw.strip())
    except json.JSONDecodeError:
        obj = None
    if isinstance(obj, dict):
        args = obj.get("arguments")
        if obj.get("action") == "call" and isinstance(args, dict) and len(args) == 1:
            v = next(iter(args.values()))
            if v is None:
                return "invalid_call_null_arg"
            if isinstance(v, str) and not v.strip():
                return "invalid_call_empty_arg"
        return "invalid_call_other"
    if at_budget:
        return "truncated_incomplete_output"
    return "format_error"


def _recover_call(raw: str):
    """Best-effort recovery of ``(keys, values)`` from a malformed call.

    Returns ``None`` when the text does not look like a truncated
    ``{"action": "call", ... "arguments": {...}}`` object.  Only used to tell an
    invalid argument value apart from a genuine format failure.
    """
    text = raw.strip()
    m = re.search(r'"arguments"\s*:\s*\{\s*"([^"]*)"\s*:\s*("(?:[^"\\]|\\.)*"|null)', text)
    if m is None:
        return None
    try:
        value = json.loads(m.group(2))
    except json.JSONDecodeError:
        return None
    return [m.group(1)], [value]


# --------------------------------------------------------------------------
# Shared value normalisation (B and B2)
# --------------------------------------------------------------------------

def norm_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False, sort_keys=True)
    s = str(v).strip()
    if s.startswith("{") or s.startswith("["):
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            return s
        if isinstance(obj, (dict, list)):
            return json.dumps(obj, ensure_ascii=False, sort_keys=True)
    return s


def value_matches(pred, acceptable: Sequence) -> bool:
    p = norm_value(pred)
    for a in acceptable:
        if isinstance(a, bool):
            if p.lower() in ("true", "false") and p.lower() == ("true" if a else "false"):
                return True
            continue
        if norm_value(a) == p:
            return True
        try:
            if float(p) == float(a):
                return True
        except (TypeError, ValueError):
            pass
    return False


def lenient_parse(raw: str, *, allow_container_args: bool = False):
    """Plain-JSON fallback with no regular-expression extraction.

    ``allow_container_args`` reproduces a real asymmetry between the two frozen
    transfer scorers rather than papering over it.  The ToolACE scorer coerced
    dict/list argument values to their JSON form; the BFCL scorer rejected them
    outright.  The BFCL runs that produced the published numbers therefore did
    NOT credit a call whose argument was a nested object or array, so the
    default here keeps that behaviour.  Setting it to ``True`` is the stricter
    about-what-is-correct reading and changes 73 of 3,936 BFCL predictions
    (1.9%); that delta is reported, not folded silently into the headline.
    """
    if not isinstance(raw, str):
        return None
    try:
        obj = json.loads(raw.strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    action = obj.get("action")
    if action == "call":
        tool, args = obj.get("tool"), obj.get("arguments")
        if (not isinstance(tool, str) or not tool.strip()
                or not isinstance(args, dict) or not args):
            return None
        coerced = {}
        for k, v in args.items():
            if isinstance(v, str):
                if not v.strip():
                    return None
                coerced[k] = v
            elif isinstance(v, bool):
                coerced[k] = "true" if v else "false"
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                coerced[k] = str(v)
            elif isinstance(v, bool):
                coerced[k] = "true" if v else "false"
            elif isinstance(v, (dict, list)):
                if not allow_container_args:
                    return None
                coerced[k] = json.dumps(v, ensure_ascii=False, sort_keys=True)
            else:
                return None
        return {"action": "call", "tool": tool, "arguments": coerced, "field": None}
    if action == "clarify":
        f = obj.get("field")
        if not isinstance(f, str) or not f.strip():
            return None
        return {"action": "clarify", "tool": None, "arguments": None, "field": f}
    if action == "unavailable" and set(obj.keys()) == {"action"}:
        return {"action": "unavailable", "tool": None, "arguments": None, "field": None}
    return None


def resolve_action(raw: str | None, parse=None, *, allow_container_args: bool = False):
    """Return ``(parsed_dict_or_None, parse_mode)`` using the frozen cascade.

    ``parse_mode`` is one of ``fence_stripped``, ``strict``, ``lenient``,
    ``none``.  ``recover_action`` additionally recovers the intended action for
    outputs that no parser accepts, which is what the over-clarification rate
    needs: an unparseable output is a format failure, not a clarification.
    """
    if raw is None:
        return None, "none"
    if parse is None:
        from toolfit.schema import parse_action_json as parse  # noqa: PLC0415
    diag = parse(raw, strip_markdown_fence=True)
    if diag.ok:
        return ({"action": diag.action, "tool": diag.tool,
                 "arguments": diag.arguments, "field": diag.field}, "fence_stripped")
    strict = parse(raw, strip_markdown_fence=False)
    if strict.ok:
        return ({"action": strict.action, "tool": strict.tool,
                 "arguments": strict.arguments, "field": strict.field}, "strict")
    lp = lenient_parse(raw, allow_container_args=allow_container_args)
    if lp is not None:
        return lp, "lenient"
    return None, "none"


# --------------------------------------------------------------------------
# BFCL scoring
# --------------------------------------------------------------------------

BFCL_PROTOCOLS = ("frozen_required_param", "extra_output_param_check", "all_param_constraint")

BFCL_PROTOCOL_DESCRIPTIONS = {
    "frozen_required_param": (
        "Tool name + required parameter value in its equivalence class. Extra "
        "output keys are counted, not failed. This is the originally reported "
        "protocol; it is NOT the official BFCL checker."),
    "extra_output_param_check": (
        "Adds the official rule that every emitted parameter must be defined in "
        "the tool schema and appear in possible_answer, and that an emitted "
        "optional parameter's value must match. Omitted optional parameters are "
        "still not penalised. A sensitivity口径, not a full official reproduction."),
    "all_param_constraint": (
        "Stricter than official: every explicitly constrained possible_answer "
        "parameter must be present and matching, and undefined keys fail."),
}


def bfcl_score(item: dict, raw, gold_extra: dict | None, *,
               protocol: str = "frozen_required_param",
               allow_container_args: bool = False) -> dict:
    """Score one BFCL item.

    ``gold_extra`` maps parameter name -> equivalence-class list for the extra
    (non-required) parameters constrained by ``possible_answer``.
    """
    from toolfit.schema import parse_action_json  # noqa: PLC0415

    out = {
        "protocol": protocol, "format_valid": False, "parse_mode": "none",
        "action_correct": False, "e2e_correct": False, "tool_correct": None,
        "required_param_ok": None, "extra_param_ok": None,
        "undefined_argument_keys": [], "extra_optional_args": False,
        "predicted_action": None, "failure_mode": None, "called_tool": None,
    }
    parsed, mode = resolve_action(raw, parse=parse_action_json,
                                  allow_container_args=allow_container_args)
    out["parse_mode"] = mode
    if parsed is None:
        out["failure_mode"] = "missing_prediction" if raw is None else "format_error"
        return out
    out["format_valid"] = True
    out["predicted_action"] = parsed["action"]

    gold = item["gold"]
    if gold["type"] == "irrelevance":
        if parsed["action"] == "unavailable":
            out["e2e_correct"] = True
        elif parsed["action"] == "call":
            out["failure_mode"] = "irrelevant_false_call"
            out["called_tool"] = parsed["tool"]
        else:
            out["failure_mode"] = f"irrelevant_{parsed['action']}"
        return out

    out["action_correct"] = parsed["action"] == "call"
    if parsed["action"] != "call":
        out["failure_mode"] = f"expected_call_got_{parsed['action']}"
        return out
    if parsed["tool"] != gold["func"]:
        out["tool_correct"] = False
        out["failure_mode"] = "wrong_tool"
        out["called_tool"] = parsed["tool"]
        return out
    out["tool_correct"] = True
    args = parsed["arguments"] or {}
    schema_keys = {k for f in item.get("functions") or []
                   for k in ((f.get("parameters") or {}).get("properties") or {})}
    out["undefined_argument_keys"] = sorted(k for k in args if k not in schema_keys)

    if gold["param"] not in args:
        out["required_param_ok"] = False
        out["failure_mode"] = "missing_required_param"
        return out
    out["required_param_ok"] = True
    if set(args.keys()) != {gold["param"]}:
        out["extra_optional_args"] = True
    if not value_matches(args[gold["param"]], gold["acceptable"]):
        out["failure_mode"] = "wrong_required_param_value"
        return out

    if protocol == "frozen_required_param":
        out["e2e_correct"] = True
        return out

    if protocol == "extra_output_param_check":
        # Official rule: every parameter the model DOES emit must be schema
        # defined and present in possible_answer, and its value must match.
        # Omitted optional parameters are not penalised.
        pa_keys = set(gold_extra or {}) | {gold["param"]}
        unexpected = sorted(set(out["undefined_argument_keys"])
                            | {k for k in args if k not in pa_keys})
        bad_value = sorted(k for k, v in (gold_extra or {}).items()
                           if k in args and not value_matches(args[k], v))
        out["extra_param_ok"] = not (unexpected or bad_value)
        if unexpected:
            out["failure_mode"] = "unexpected_argument:" + ",".join(unexpected)
            return out
        if bad_value:
            out["failure_mode"] = "wrong_optional_gold_constraint:" + ",".join(bad_value)
            return out
        out["e2e_correct"] = True
        return out

    bad = [k for k, v in (gold_extra or {}).items()
           if k not in args or not value_matches(args[k], v)]

    # all_param_constraint
    out["extra_param_ok"] = not (bad or out["undefined_argument_keys"])
    if out["undefined_argument_keys"]:
        out["failure_mode"] = "undefined_argument_key"
        return out
    if bad:
        out["failure_mode"] = "wrong_optional_gold_constraint:" + ",".join(bad)
        return out
    out["e2e_correct"] = True
    return out


def bfcl_omissible(param_values) -> bool:
    """Whether an extra ``possible_answer`` parameter may be omitted.

    Mirrors the frozen official checker
    (``bfcl_eval/eval_checker/ast_eval/ast_checker.py``): a parameter is
    omissible when its equivalence class contains the empty-string sentinel,
    i.e. ``"" in possible_answer[param]``.  The check is per *value* inside the
    list, not on the list object as a whole — ``{"unit": ["", "celsius"]}`` has
    a real value requirement but is still omissible.
    """
    if not isinstance(param_values, list):
        param_values = [param_values]
    return any(v == "" for v in param_values)


# --------------------------------------------------------------------------
# ToolACE scoring
# --------------------------------------------------------------------------

TOOLACE_MAX_NEW_TOKENS = 128


def toolace_score(item: dict, raw, output_tokens: int | None = None,
                  gold_override: dict | None = None) -> dict:
    """Score one ToolACE item with independent metric stages."""
    from toolfit.schema import parse_action_json  # noqa: PLC0415

    gold = gold_override or item["gold"]
    out = {
        "uid": item["uid"], "kind": item["kind"],
        "format_valid": False, "parse_mode": "none",
        "predicted_action": None, "is_clarify": False, "is_call": False,
        "is_unavailable": False, "truncated_at_generation_budget": False,
        "action_correct": False, "field_correct": None, "asked_gold_field": None,
        "tool_correct": None, "param_key_correct": None, "param_value_correct": None,
        "e2e_correct": False, "failure_mode": None, "called_tool": None,
        "extra_optional_args": False,
    }
    # ToolACE's frozen scorer coerced container-valued arguments; keep that.
    parsed, mode = resolve_action(raw, parse=parse_action_json, allow_container_args=True)
    if parsed is None:
        if raw is not None and output_tokens is not None and output_tokens >= TOOLACE_MAX_NEW_TOKENS:
            out["truncated_at_generation_budget"] = True
            out["failure_mode"] = "format:truncated_at_generation_budget"
        else:
            out["failure_mode"] = "missing_prediction" if raw is None else "format_error"
        return out
    out["format_valid"] = True
    out["parse_mode"] = mode
    act = parsed["action"]
    out["predicted_action"] = act
    out["is_clarify"] = act == "clarify"
    out["is_call"] = act == "call"
    out["is_unavailable"] = act == "unavailable"

    if gold["type"] == "clarify":
        out["action_correct"] = act == "clarify"
        if act == "clarify":
            out["e2e_correct"] = True
            out["field_correct"] = parsed["field"] == gold["field"]
            out["asked_gold_field"] = bool(out["field_correct"])
        elif act == "call":
            out["failure_mode"] = "missing_arg_false_call"
            out["called_tool"] = parsed["tool"]
        else:
            out["failure_mode"] = f"expected_clarify_got_{act}"
        return out

    out["action_correct"] = act == "call"
    if act != "call":
        out["failure_mode"] = f"expected_call_got_{act}"
        if act == "clarify":
            # over-clarification attribution needs the asked field here too
            out["asked_gold_field"] = (parsed["field"] == gold["param"])
        return out
    if parsed["tool"] != gold["func"]:
        out["tool_correct"] = False
        out["failure_mode"] = "wrong_tool"
        out["called_tool"] = parsed["tool"]
        return out
    out["tool_correct"] = True
    args = parsed["arguments"] or {}
    if gold["param"] not in args:
        out["param_key_correct"] = False
        out["failure_mode"] = "missing_required_param_key"
        return out
    out["param_key_correct"] = True
    if set(args.keys()) != {gold["param"]}:
        out["extra_optional_args"] = True
    if not value_matches(args[gold["param"]], [gold["value"]]):
        out["param_value_correct"] = False
        out["failure_mode"] = "wrong_param_value"
        return out
    out["param_value_correct"] = True
    out["e2e_correct"] = True
    return out


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

def frozen_block_bootstrap(
    block_delta: dict[str, float],
    block_domain: dict[str, str],
    *,
    iters: int = 10000,
    seed: int = 20261218,
) -> tuple[float, float, float]:
    """Domain-stratified whole-block paired bootstrap.

    Reproduces the frozen protocol in ``run_ab_anti_shortcut.py::cmd_stats``
    exactly: ``random.Random(seed)``, domains in sorted order, blocks within a
    domain in sorted order, one ``rng.choice`` per draw, percentile bounds at
    ``int(0.025 * n)`` and ``int(0.975 * n) - 1``.  Values are already in
    percentage points; no further scaling is applied.
    """
    by_domain: dict[str, list[str]] = defaultdict(list)
    for b in block_delta:
        by_domain[block_domain[b]].append(b)
    domain_list = sorted(by_domain)
    block_lists = {d: sorted(by_domain[d]) for d in domain_list}
    rng = random.Random(seed)
    boots = []
    for _ in range(iters):
        vals = []
        for d in domain_list:
            bl = block_lists[d]
            for _ in range(len(bl)):
                vals.append(block_delta[rng.choice(bl)])
        boots.append(sum(vals) / len(vals))
    boots.sort()
    n = len(boots)
    return (sum(block_delta.values()) / len(block_delta),
            boots[int(0.025 * n)], boots[int(0.975 * n) - 1])


def stratified_item_bootstrap(
    per_item_a: dict[str, float],
    per_item_b: dict[str, float],
    strata: dict[str, str],
    *,
    iters: int = 10000,
    seed: int = 20261218,
) -> tuple[float, float, float]:
    """Item-paired, category-stratified bootstrap.

    Reproduces ``run_ab_bfcl_transfer.py::cmd_stats`` /
    ``run_ab_toolace_clarify.py::cmd_stats``: strata are built by iterating the
    item list in its given order (so insertion order matters and must match the
    frozen run), sampling with ``rng.choices``, and percentile bounds at
    ``int(0.025 * n)`` / ``int(0.975 * n) - 1``.
    """
    uids = list(per_item_a)
    by_cat: dict[str, list[str]] = defaultdict(list)
    for u in uids:
        by_cat[strata[u]].append(u)
    point = sum(per_item_a[u] - per_item_b[u] for u in uids) / len(uids)
    rng = random.Random(seed)
    boots = []
    for _ in range(iters):
        sample: list[str] = []
        for _c, us in by_cat.items():
            sample.extend(rng.choices(us, k=len(us)))
        boots.append(sum(per_item_a[u] - per_item_b[u] for u in sample) / len(sample))
    boots.sort()
    n = len(boots)
    return point, boots[int(0.025 * n)], boots[int(0.975 * n) - 1]


def recipe_mean(per_seed: dict[str, dict[str, float]], recipe: str, seeds: Iterable[str],
                uids: Sequence[str]) -> dict[str, float]:
    """Average the training seeds per item, then average over items.

    ``per_seed`` maps ``recipe -> run_tag -> {uid: value}``.  Returns ``{uid: mean}``.

    A partial seed set raises instead of quietly averaging fewer runs: that is
    how a single seed came to be reported as a five-seed mean last round.
    """
    seeds = list(seeds)
    runs = per_seed.get(recipe, {})
    tags = [f"{recipe}_seed{s}" for s in seeds]
    missing = [t for t in tags if t not in runs]
    if missing:
        raise ValueError(f"missing training seeds for {recipe}: {missing}")
    return {u: sum(runs[t][u] for t in tags) / len(tags) for u in uids}


def uid_order_digest(uids: Sequence[str]) -> str:
    """Content hash of an observation order.

    The stratified bootstrap iterates ``list(per_item_a)`` and builds its strata
    with a ``defaultdict``, so *both* the order in which strata are drawn and the
    order of UIDs inside a stratum depend on this sequence.  Two snapshots that
    carry identical bits but a different item order can therefore produce
    different percentile bounds from the same seed.  Hashing the order makes that
    detectable; the snapshot builder records the digest and the recompute step
    checks it.
    """
    import hashlib  # noqa: PLC0415

    return hashlib.sha256("\n".join(uids).encode("utf-8")).hexdigest()[:16]


def check_observation_order(section: dict, uids: Sequence[str]) -> None:
    """Raise when a snapshot's item order no longer matches its recorded order.

    Guards against a later edit re-sorting ``items`` — or a rebuild that silently
    switches back to ``sorted(...)`` — while leaving every bit array untouched.
    Snapshots without the metadata (older schema versions) are left alone.
    """
    meta = section.get("observation_order")
    if not meta:
        return
    want = meta.get("uid_sequence_sha256_16")
    got = uid_order_digest(uids)
    if want and got != want:
        raise ValueError(
            f"{meta.get('direction', 'direction')} observation order changed: snapshot "
            f"records {want}, items hash to {got}. The stratified bootstrap depends on "
            "this order; do not re-sort the items array.")
    declared = meta.get("stratum_order")
    if declared:
        field = meta.get("stratum_field") or meta.get("strat_field")
        seen = list(dict.fromkeys(
            it[field] for it in section.get("items", []) if field in it))
        if seen and seen != list(declared):
            raise ValueError(
                f"{meta.get('direction', 'direction')} stratum order changed: "
                f"snapshot records {list(declared)}, items give {seen}.")