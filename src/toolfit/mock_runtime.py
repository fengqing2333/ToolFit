"""Deterministic read-only mock runtime and return-value collision validator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from toolfit.schema import Sample


@dataclass(frozen=True)
class MockExecResult:
    """Result of executing a predicted read-only tool call against a sample's mock world."""

    ok: bool
    tool_found: bool
    param_matched: bool
    entity_found: bool
    attribute: str | None = None
    value: str | None = None
    payload: dict[str, Any] | None = None
    error_code: str | None = None


def execute_mock_call(
    sample: Sample,
    tool_name: str,
    arguments: dict[str, str],
) -> MockExecResult:
    """Execute a single read-only tool call deterministically against sample.mock_world."""
    tool_map = {t.name: t for t in sample.tool_table.tools}
    tool_spec = tool_map.get(tool_name)
    if tool_spec is None:
        return MockExecResult(
            ok=False,
            tool_found=False,
            param_matched=False,
            entity_found=False,
            error_code="unknown_tool",
        )

    if (
        not isinstance(arguments, dict)
        or len(arguments) != 1
        or tool_spec.required_param not in arguments
    ):
        return MockExecResult(
            ok=False,
            tool_found=True,
            param_matched=False,
            entity_found=False,
            attribute=tool_spec.target_attribute,
            error_code="wrong_param_field",
        )

    entity_val = arguments[tool_spec.required_param]
    world = sample.mock_world or {}
    entities = world.get("entities") or {}
    entity_record = entities.get(entity_val)
    if not isinstance(entity_record, dict):
        return MockExecResult(
            ok=False,
            tool_found=True,
            param_matched=True,
            entity_found=False,
            attribute=tool_spec.target_attribute,
            error_code="unknown_entity",
        )

    if tool_spec.target_attribute not in entity_record:
        return MockExecResult(
            ok=False,
            tool_found=True,
            param_matched=True,
            entity_found=True,
            attribute=tool_spec.target_attribute,
            error_code="missing_attribute",
        )

    val = str(entity_record[tool_spec.target_attribute])
    payload = {
        "tool": tool_name,
        "entity_id": entity_val,
        "attribute": tool_spec.target_attribute,
        "value": val,
    }
    return MockExecResult(
        ok=True,
        tool_found=True,
        param_matched=True,
        entity_found=True,
        attribute=tool_spec.target_attribute,
        value=val,
        payload=payload,
    )


def validate_mock_world_no_collisions(sample: Sample) -> list[str]:
    """Check that mock_world has no intra-entity or cross-entity attribute value collisions."""
    violations: list[str] = []
    world = sample.mock_world
    if not isinstance(world, dict):
        violations.append(f"{sample.sample_id}: missing mock_world")
        return violations

    entities = world.get("entities")
    if not isinstance(entities, dict) or not entities:
        violations.append(f"{sample.sample_id}: mock_world.entities must be non-empty")
        return violations

    # 1. Intra-entity uniqueness: all attribute values on one entity must be distinct.
    for entity_id, attrs in entities.items():
        if not isinstance(attrs, dict) or not attrs:
            violations.append(f"{sample.sample_id}: entity {entity_id!r} has empty attributes")
            continue
        seen_vals: dict[str, str] = {}
        for attr_name, raw_val in attrs.items():
            val_str = str(raw_val)
            if val_str in seen_vals:
                violations.append(
                    f"{sample.sample_id}: intra-entity collision on {entity_id!r} "
                    f"between {seen_vals[val_str]!r} and {attr_name!r} (value={val_str!r})"
                )
            else:
                seen_vals[val_str] = attr_name

    # 2. Cross-entity uniqueness: for each attribute, values across entities must be distinct.
    attr_values_by_entity: dict[str, dict[str, str]] = {}
    for entity_id, attrs in entities.items():
        if not isinstance(attrs, dict):
            continue
        for attr_name, raw_val in attrs.items():
            val_str = str(raw_val)
            seen = attr_values_by_entity.setdefault(attr_name, {})
            if val_str in seen:
                violations.append(
                    f"{sample.sample_id}: cross-entity collision on attribute {attr_name!r} "
                    f"between {seen[val_str]!r} and {entity_id!r} (value={val_str!r})"
                )
            else:
                seen[val_str] = entity_id

    # 3. Callable gold call must execute cleanly and match expected_exec_result.
    if sample.condition == "callable":
        # Explicit raise (not assert): must not be skipped under `python -O`.
        if sample.expected.tool is None or sample.expected.arguments is None:
            violations.append(
                f"{sample.sample_id}: callable sample missing expected tool/arguments"
            )
            return violations
        exec_res = execute_mock_call(sample, sample.expected.tool, sample.expected.arguments)
        if not exec_res.ok:
            violations.append(
                f"{sample.sample_id}: gold call execution failed ({exec_res.error_code})"
            )
        elif exec_res.payload != sample.expected_exec_result:
            violations.append(
                f"{sample.sample_id}: gold exec payload {exec_res.payload} != "
                f"expected_exec_result {sample.expected_exec_result}"
            )

    return violations
