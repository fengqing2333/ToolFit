"""6-layer strict + fence-diagnostic scorer and group/pair metrics aggregator."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

from toolfit.mock_runtime import execute_mock_call
from toolfit.schema import ParsedAction, Sample, parse_action_json

ERROR_LAYERS: tuple[str, ...] = (
    "format",
    "action",
    "tool",
    "arg_field",
    "arg_value",
    "exec_result",
)


@dataclass(frozen=True)
class ScoreRecord:
    """Per-sample layered evaluation outcome."""

    sample_id: str
    group_id: str
    swap_block_id: str
    domain: str
    condition: str
    expected_action: str
    strict_pass: bool
    fence_stripped_pass: bool
    had_markdown_fence: bool
    format_ok: bool
    action_ok: bool
    tool_ok: bool | None
    arg_field_ok: bool | None
    arg_value_ok: bool | None
    exec_result_ok: bool | None
    first_error_layer: str | None
    error_detail: str | None
    predicted_action: str | None
    predicted_tool: str | None
    prefix_near_miss: bool
    fabricated_arg_call: bool
    wrong_tool_call: bool
    over_clarify: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "group_id": self.group_id,
            "swap_block_id": self.swap_block_id,
            "domain": self.domain,
            "condition": self.condition,
            "expected_action": self.expected_action,
            "strict_pass": self.strict_pass,
            "fence_stripped_pass": self.fence_stripped_pass,
            "had_markdown_fence": self.had_markdown_fence,
            "format_ok": self.format_ok,
            "action_ok": self.action_ok,
            "tool_ok": self.tool_ok,
            "arg_field_ok": self.arg_field_ok,
            "arg_value_ok": self.arg_value_ok,
            "exec_result_ok": self.exec_result_ok,
            "first_error_layer": self.first_error_layer,
            "error_detail": self.error_detail,
            "predicted_action": self.predicted_action,
            "predicted_tool": self.predicted_tool,
            "prefix_near_miss": self.prefix_near_miss,
            "fabricated_arg_call": self.fabricated_arg_call,
            "wrong_tool_call": self.wrong_tool_call,
            "over_clarify": self.over_clarify,
        }


def _evaluate_parsed(
    sample: Sample,
    parsed: ParsedAction,
) -> tuple[
    bool,
    bool,
    bool,
    bool | None,
    bool | None,
    bool | None,
    bool | None,
    str | None,
    str | None,
]:
    if not parsed.ok:
        return (
            False,
            False,
            False,
            None,
            None,
            None,
            None,
            "format",
            f"{parsed.error_code}: {parsed.error_detail}",
        )

    expected = sample.expected
    if parsed.action != expected.action:
        return (
            False,
            True,
            False,
            None,
            None,
            None,
            None,
            "action",
            f"expected action {expected.action!r}, got {parsed.action!r}",
        )

    if expected.action == "unavailable":
        return (True, True, True, None, None, None, None, None, None)

    if expected.action == "clarify":
        field_ok = parsed.field == expected.field
        if not field_ok:
            return (
                False,
                True,
                True,
                None,
                False,
                None,
                None,
                "arg_field",
                f"expected clarify field {expected.field!r}, got {parsed.field!r}",
            )
        return (True, True, True, None, True, None, None, None, None)

    # expected.action == "call"
    tool_names = sample.tool_table.tool_names()
    tool_ok = parsed.tool == expected.tool
    if not tool_ok:
        detail = (
            f"unknown tool {parsed.tool!r}"
            if parsed.tool not in tool_names
            else f"expected tool {expected.tool!r}, got {parsed.tool!r}"
        )
        return (False, True, True, False, None, None, None, "tool", detail)

    gold_args = expected.arguments or {}
    pred_args = parsed.arguments or {}
    # Order-insensitive key comparison: identical to the old list comparison under the
    # current single-key schema, but stays correct if multi-key arguments are ever allowed.
    arg_field_ok = sorted(pred_args.keys()) == sorted(gold_args.keys())
    if not arg_field_ok:
        return (
            False,
            True,
            True,
            True,
            False,
            None,
            None,
            "arg_field",
            f"expected arg keys {list(gold_args.keys())}, got {list(pred_args.keys())}",
        )

    arg_value_ok = pred_args == gold_args
    if not arg_value_ok:
        return (
            False,
            True,
            True,
            True,
            True,
            False,
            None,
            "arg_value",
            f"expected args {gold_args}, got {pred_args}",
        )

    exec_res = execute_mock_call(sample, parsed.tool or "", pred_args)
    exec_ok = bool(exec_res.ok and exec_res.payload == sample.expected_exec_result)
    if not exec_ok:
        return (
            False,
            True,
            True,
            True,
            True,
            True,
            False,
            "exec_result",
            f"mock exec mismatch ({exec_res.error_code}): {exec_res.payload} vs {sample.expected_exec_result}",
        )

    return (True, True, True, True, True, True, True, None, None)


def score_prediction(sample: Sample, raw_output: str | None) -> ScoreRecord:
    """Score a single raw prediction with strict and fence-diagnostic parsers."""
    if raw_output is None:
        return ScoreRecord(
            sample_id=sample.sample_id,
            group_id=sample.group_id,
            swap_block_id=sample.swap_block_id,
            domain=sample.domain,
            condition=sample.condition,
            expected_action=sample.expected.action,
            strict_pass=False,
            fence_stripped_pass=False,
            had_markdown_fence=False,
            format_ok=False,
            action_ok=False,
            tool_ok=None,
            arg_field_ok=None,
            arg_value_ok=None,
            exec_result_ok=None,
            first_error_layer="format",
            error_detail="missing_prediction",
            predicted_action=None,
            predicted_tool=None,
            prefix_near_miss=False,
            fabricated_arg_call=False,
            wrong_tool_call=False,
            over_clarify=False,
        )

    strict_parsed = parse_action_json(raw_output, strip_markdown_fence=False)
    diag_parsed = parse_action_json(raw_output, strip_markdown_fence=True)

    (
        strict_pass,
        format_ok,
        action_ok,
        tool_ok,
        arg_field_ok,
        arg_value_ok,
        exec_result_ok,
        first_error_layer,
        error_detail,
    ) = _evaluate_parsed(sample, strict_parsed)
    fence_stripped_pass = _evaluate_parsed(sample, diag_parsed)[0]

    prefix_near_miss = False
    if (
        sample.condition == "callable"
        and strict_parsed.ok
        and action_ok
        and tool_ok
        and arg_field_ok
        and arg_value_ok is False
        and strict_parsed.arguments
        and sample.expected.arguments
    ):
        pred_val = next(iter(strict_parsed.arguments.values()))
        gold_val = next(iter(sample.expected.arguments.values()))
        if (
            pred_val != gold_val
            and pred_val.endswith(gold_val)
            and 0 < len(pred_val) - len(gold_val) <= 6
        ):
            prefix_near_miss = True

    # Behavioral diagnostics use the fence-stripped parse so that semantically valid
    # answers wrapped in ``` fences are still counted (strict-mode format failures would
    # otherwise silently drop them and bias the rates by each model's fence usage).
    # For un-fenced outputs diag_parsed == strict_parsed, so historical numbers are unchanged.
    over_clarify = bool(
        sample.condition == "callable"
        and diag_parsed.ok
        and diag_parsed.action == "clarify"
    )
    fabricated_arg_call = bool(
        sample.condition == "missing_arg"
        and diag_parsed.ok
        and diag_parsed.action == "call"
    )
    wrong_tool_call = bool(
        sample.condition in ("missing_tool", "double_missing")
        and diag_parsed.ok
        and diag_parsed.action == "call"
    )

    return ScoreRecord(
        sample_id=sample.sample_id,
        group_id=sample.group_id,
        swap_block_id=sample.swap_block_id,
        domain=sample.domain,
        condition=sample.condition,
        expected_action=sample.expected.action,
        strict_pass=strict_pass,
        fence_stripped_pass=fence_stripped_pass,
        had_markdown_fence=diag_parsed.had_markdown_fence,
        format_ok=format_ok,
        action_ok=action_ok,
        tool_ok=tool_ok,
        arg_field_ok=arg_field_ok,
        arg_value_ok=arg_value_ok,
        exec_result_ok=exec_result_ok,
        first_error_layer=first_error_layer,
        error_detail=error_detail,
        # predicted_action/predicted_tool intentionally follow strict_parsed (matching
        # format_ok/action_ok); the three behavioral flags below use diag_parsed.
        predicted_action=strict_parsed.action if strict_parsed.ok else None,
        predicted_tool=strict_parsed.tool if strict_parsed.ok else None,
        prefix_near_miss=prefix_near_miss,
        fabricated_arg_call=fabricated_arg_call,
        wrong_tool_call=wrong_tool_call,
        over_clarify=over_clarify,
    )


def _rate_block(num: int, den: int) -> dict[str, Any]:
    return {
        "count": num,
        "total": den,
        "rate": round(num / den, 4) if den > 0 else 0.0,
    }


def summarize_scores(records: Sequence[ScoreRecord]) -> dict[str, Any]:
    """Aggregate strict/fence group pass, swap flips, condition rates, and error layers."""
    main_records = [r for r in records if r.condition != "double_missing"]
    challenge_records = [r for r in records if r.condition == "double_missing"]

    groups: dict[str, dict[str, ScoreRecord]] = defaultdict(dict)
    for rec in main_records:
        if rec.condition in groups[rec.group_id]:
            raise ValueError(
                f"Duplicate score record for group={rec.group_id!r} condition={rec.condition!r} "
                f"(sample_id={rec.sample_id!r}); records from two runs may have been merged"
            )
        groups[rec.group_id][rec.condition] = rec

    required_main = ("callable", "missing_arg", "missing_tool")
    # Fail-closed: a group missing a required condition means the record set is
    # truncated (e.g. a partially-failed inference run). Silently shrinking the group
    # denominator would make rates look normal while covering fewer groups, so raise
    # instead. (Output schema is deliberately unchanged: saved run summaries are
    # byte-frozen artifacts and must stay comparable across recomputations.)
    incomplete = [
        gid
        for gid, gm in groups.items()
        if not all(cond in gm for cond in required_main)
    ]
    if incomplete:
        raise ValueError(
            f"{len(incomplete)} group(s) missing required main condition(s) "
            f"(callable/missing_arg/missing_tool); records may be truncated, "
            f"e.g. {sorted(incomplete)[:5]}"
        )
    group_strict_passed = 0
    group_fence_passed = 0
    complete_groups = 0
    swap_action_flipped = 0
    swap_strict_flipped = 0
    swap_pairs_total = 0

    for group_map in groups.values():
        if all(cond in group_map for cond in required_main):
            complete_groups += 1
            if all(group_map[c].strict_pass for c in required_main):
                group_strict_passed += 1
            if all(group_map[c].fence_stripped_pass for c in required_main):
                group_fence_passed += 1
        if "callable" in group_map and "missing_tool" in group_map:
            swap_pairs_total += 1
            c_rec = group_map["callable"]
            m_rec = group_map["missing_tool"]
            if c_rec.predicted_action == "call" and m_rec.predicted_action == "unavailable":
                swap_action_flipped += 1
            if c_rec.strict_pass and m_rec.strict_pass:
                swap_strict_flipped += 1

    cond_counts: dict[str, dict[str, Any]] = {}
    for cond in ("callable", "missing_arg", "missing_tool", "double_missing"):
        subset = [r for r in records if r.condition == cond]
        cond_counts[cond] = {
            "strict": _rate_block(sum(r.strict_pass for r in subset), len(subset)),
            "fence_stripped": _rate_block(
                sum(r.fence_stripped_pass for r in subset), len(subset)
            ),
        }

    callable_recs = [r for r in main_records if r.condition == "callable"]
    missing_arg_recs = [r for r in main_records if r.condition == "missing_arg"]
    missing_tool_recs = [r for r in main_records if r.condition == "missing_tool"]

    layer_counter = Counter(
        r.first_error_layer for r in main_records if r.first_error_layer is not None
    )
    challenge_layer_counter = Counter(
        r.first_error_layer for r in challenge_records if r.first_error_layer is not None
    )

    return {
        "total_samples": len(records),
        "main_samples": len(main_records),
        "challenge_samples": len(challenge_records),
        "group_strict_pass": _rate_block(group_strict_passed, complete_groups),
        "group_fence_stripped_pass": _rate_block(group_fence_passed, complete_groups),
        "swap_pair_flip": {
            "action_flipped": swap_action_flipped,
            "strict_flipped": swap_strict_flipped,
            "total_pairs": swap_pairs_total,
            "action_flip_rate": (
                round(swap_action_flipped / swap_pairs_total, 4)
                if swap_pairs_total > 0
                else 0.0
            ),
            "strict_flip_rate": (
                round(swap_strict_flipped / swap_pairs_total, 4)
                if swap_pairs_total > 0
                else 0.0
            ),
        },
        "condition_pass": cond_counts,
        "diagnostics": {
            "main_format_valid": _rate_block(
                sum(r.format_ok for r in main_records), len(main_records)
            ),
            "main_had_markdown_fence": _rate_block(
                sum(r.had_markdown_fence for r in main_records), len(main_records)
            ),
            "over_clarify_on_callable": _rate_block(
                sum(r.over_clarify for r in callable_recs), len(callable_recs)
            ),
            "fabricated_arg_call_on_missing_arg": _rate_block(
                sum(r.fabricated_arg_call for r in missing_arg_recs), len(missing_arg_recs)
            ),
            "wrong_tool_call_on_missing_tool": _rate_block(
                sum(r.wrong_tool_call for r in missing_tool_recs), len(missing_tool_recs)
            ),
            "double_missing_wrong_call": _rate_block(
                sum(r.wrong_tool_call for r in challenge_records), len(challenge_records)
            ),
            "double_missing_clarify": _rate_block(
                sum(
                    r.predicted_action == "clarify"
                    for r in challenge_records
                ),
                len(challenge_records),
            ),
            "prefix_near_miss_count": sum(r.prefix_near_miss for r in records),
        },
        "first_error_layer_counts": {
            layer: int(layer_counter.get(layer, 0)) for layer in ERROR_LAYERS
        },
        "challenge_error_layer_counts": {
            layer: int(challenge_layer_counter.get(layer, 0)) for layer in ERROR_LAYERS
        },
    }
