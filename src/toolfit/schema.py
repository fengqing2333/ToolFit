"""Data contracts and strict JSON action parser for ToolFit."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Sequence

VALID_ACTIONS: tuple[str, ...] = ("call", "clarify", "unavailable")
VALID_CONDITIONS: tuple[str, ...] = (
    "callable",
    "missing_arg",
    "missing_tool",
    "double_missing",
)

_FENCE_RE = re.compile(
    r"^```(?:json)?[ \t]*\r?\n(.*?)\r?\n```[ \t]*$",
    re.DOTALL | re.IGNORECASE,
)


class _DuplicateKeyError(ValueError):
    """Raised when a JSON object contains duplicate keys."""


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise _DuplicateKeyError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or value.strip() == "":
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


@dataclass(frozen=True)
class ToolSpec:
    """Specification for a single read-only tool with one required parameter."""

    name: str
    description: str
    required_param: str
    param_description: str
    target_attribute: str

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, "ToolSpec.name")
        _require_non_empty_str(self.description, "ToolSpec.description")
        _require_non_empty_str(self.required_param, "ToolSpec.required_param")
        _require_non_empty_str(self.param_description, "ToolSpec.param_description")
        _require_non_empty_str(self.target_attribute, "ToolSpec.target_attribute")

    def to_prompt_dict(self) -> dict[str, Any]:
        """Render tool schema visible to the model without internal metadata."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {
                    self.required_param: {
                        "type": "string",
                        "description": self.param_description,
                    }
                },
                "required": [self.required_param],
                "additionalProperties": False,
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "required_param": self.required_param,
            "param_description": self.param_description,
            "target_attribute": self.target_attribute,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolSpec:
        return cls(
            name=data["name"],
            description=data["description"],
            required_param=data["required_param"],
            param_description=data["param_description"],
            target_attribute=data["target_attribute"],
        )


@dataclass(frozen=True)
class ToolTable:
    """A set of tools presented to the model for one sample."""

    table_id: str
    domain: str
    tools: tuple[ToolSpec, ...]

    def __post_init__(self) -> None:
        _require_non_empty_str(self.table_id, "ToolTable.table_id")
        _require_non_empty_str(self.domain, "ToolTable.domain")
        if not self.tools:
            raise ValueError("ToolTable.tools must not be empty")
        names = [tool.name for tool in self.tools]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate tool names in ToolTable {self.table_id!r}: {names}")

    def tool_names(self) -> tuple[str, ...]:
        return tuple(tool.name for tool in self.tools)

    def to_prompt_list(self) -> list[dict[str, Any]]:
        return [tool.to_prompt_dict() for tool in self.tools]

    def to_dict(self) -> dict[str, Any]:
        return {
            "table_id": self.table_id,
            "domain": self.domain,
            "tools": [tool.to_dict() for tool in self.tools],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolTable:
        return cls(
            table_id=data["table_id"],
            domain=data["domain"],
            tools=tuple(ToolSpec.from_dict(t) for t in data["tools"]),
        )


@dataclass(frozen=True)
class ExpectedAnswer:
    """Gold structured decision for a single sample."""

    action: str
    tool: str | None = None
    arguments: dict[str, str] | None = None
    field: str | None = None

    def __post_init__(self) -> None:
        if self.action not in VALID_ACTIONS:
            raise ValueError(f"Invalid action {self.action!r}; expected one of {VALID_ACTIONS}")

        if self.action == "call":
            _require_non_empty_str(self.tool, "ExpectedAnswer.tool")
            if self.field is not None:
                raise ValueError("ExpectedAnswer.field must be None when action == 'call'")
            if not isinstance(self.arguments, dict) or len(self.arguments) != 1:
                raise ValueError("ExpectedAnswer.arguments must have exactly 1 entry for 'call'")
            for k, v in self.arguments.items():
                _require_non_empty_str(k, "ExpectedAnswer.arguments key")
                _require_non_empty_str(v, "ExpectedAnswer.arguments value")
        elif self.action == "clarify":
            _require_non_empty_str(self.field, "ExpectedAnswer.field")
            if self.tool is not None or self.arguments is not None:
                raise ValueError("tool and arguments must be None when action == 'clarify'")
        elif self.action == "unavailable":
            if self.tool is not None or self.arguments is not None or self.field is not None:
                raise ValueError("tool, arguments, and field must be None when action == 'unavailable'")

    def to_canonical_dict(self) -> dict[str, Any]:
        if self.action == "call":
            return {
                "action": "call",
                "tool": self.tool,
                "arguments": dict(self.arguments or {}),
            }
        if self.action == "clarify":
            return {
                "action": "clarify",
                "field": self.field,
            }
        return {"action": "unavailable"}

    def to_canonical_json(self) -> str:
        """Serialize in canonical key order without ASCII escaping."""
        return json.dumps(self.to_canonical_dict(), ensure_ascii=False)

    def to_dict(self) -> dict[str, Any]:
        return self.to_canonical_dict()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExpectedAnswer:
        return cls(
            action=data["action"],
            tool=data.get("tool"),
            arguments=data.get("arguments"),
            field=data.get("field"),
        )


@dataclass(frozen=True)
class Sample:
    """A single ToolFit evaluation or training example."""

    sample_id: str
    split: str
    domain: str
    swap_block_id: str
    group_id: str
    expression_family_id: str
    condition: str
    user_request: str
    tool_table: ToolTable
    expected: ExpectedAnswer
    budget_unit_id: str | None = None
    expected_exec_result: dict[str, Any] | None = None
    entity_id: str | None = None
    mock_world: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.sample_id, "Sample.sample_id")
        _require_non_empty_str(self.split, "Sample.split")
        _require_non_empty_str(self.domain, "Sample.domain")
        _require_non_empty_str(self.swap_block_id, "Sample.swap_block_id")
        _require_non_empty_str(self.group_id, "Sample.group_id")
        _require_non_empty_str(self.expression_family_id, "Sample.expression_family_id")
        _require_non_empty_str(self.user_request, "Sample.user_request")
        if self.condition not in VALID_CONDITIONS:
            raise ValueError(
                f"Invalid condition {self.condition!r}; expected one of {VALID_CONDITIONS}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "split": self.split,
            "domain": self.domain,
            "swap_block_id": self.swap_block_id,
            "group_id": self.group_id,
            "expression_family_id": self.expression_family_id,
            "condition": self.condition,
            "user_request": self.user_request,
            "tool_table": self.tool_table.to_dict(),
            "expected": self.expected.to_dict(),
            "budget_unit_id": self.budget_unit_id,
            "expected_exec_result": self.expected_exec_result,
            "entity_id": self.entity_id,
            "mock_world": self.mock_world,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Sample:
        return cls(
            sample_id=data["sample_id"],
            split=data["split"],
            domain=data["domain"],
            swap_block_id=data["swap_block_id"],
            group_id=data["group_id"],
            expression_family_id=data["expression_family_id"],
            condition=data["condition"],
            user_request=data["user_request"],
            tool_table=ToolTable.from_dict(data["tool_table"]),
            expected=ExpectedAnswer.from_dict(data["expected"]),
            budget_unit_id=data.get("budget_unit_id"),
            expected_exec_result=data.get("expected_exec_result"),
            entity_id=data.get("entity_id"),
            mock_world=data.get("mock_world"),
        )


def save_samples_jsonl(samples: Sequence[Sample], path: Path) -> None:
    """Write samples to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for sample in samples:
            f.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")


def load_samples_jsonl(path: Path) -> list[Sample]:
    """Load samples from a UTF-8 JSONL file."""
    samples: list[Sample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            samples.append(Sample.from_dict(json.loads(stripped)))
    return samples


def compute_file_sha256(path: Path) -> str:
    """Compute SHA256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class ParsedAction:
    """Result of parsing model output against the ToolFit JSON schema."""

    ok: bool
    action: str | None = None
    tool: str | None = None
    arguments: dict[str, str] | None = None
    field: str | None = None
    error_code: str | None = None
    error_detail: str | None = None
    had_markdown_fence: bool = False


def parse_action_json(raw_text: str, strip_markdown_fence: bool = False) -> ParsedAction:
    """Parse raw model output into a validated ToolFit action.

    In strict mode (strip_markdown_fence=False), Markdown code fences and any
    extra text are rejected. In diagnostic mode (strip_markdown_fence=True), a
    single full-string outer ```/```json fence is unwrapped while still rejecting
    extra text outside the fence, duplicate keys, or schema violations.
    """
    if not isinstance(raw_text, str):
        return ParsedAction(
            ok=False,
            error_code="invalid_type",
            error_detail="raw_text must be a string",
        )

    text = raw_text.strip()
    if text == "":
        return ParsedAction(
            ok=False,
            error_code="empty_output",
            error_detail="Model output is empty",
        )

    had_markdown_fence = False
    if text.startswith("```"):
        if not strip_markdown_fence:
            return ParsedAction(
                ok=False,
                error_code="markdown_fence",
                error_detail="Markdown code fence is disallowed in strict mode",
                had_markdown_fence=True,
            )
        match = _FENCE_RE.match(text)
        if match is None:
            return ParsedAction(
                ok=False,
                error_code="invalid_json",
                error_detail="Unclosed or malformed markdown fence or trailing text",
                had_markdown_fence=True,
            )
        had_markdown_fence = True
        text = match.group(1).strip()
        if text == "":
            return ParsedAction(
                ok=False,
                error_code="empty_output",
                error_detail="Empty content inside markdown fence",
                had_markdown_fence=True,
            )

    try:
        parsed = json.loads(text, object_pairs_hook=_no_duplicate_keys_hook)
    except _DuplicateKeyError as exc:
        return ParsedAction(
            ok=False,
            error_code="duplicate_key",
            error_detail=str(exc),
            had_markdown_fence=had_markdown_fence,
        )
    except json.JSONDecodeError as exc:
        return ParsedAction(
            ok=False,
            error_code="invalid_json",
            error_detail=f"JSONDecodeError: {exc}",
            had_markdown_fence=had_markdown_fence,
        )

    if not isinstance(parsed, dict):
        return ParsedAction(
            ok=False,
            error_code="not_object",
            error_detail=f"Expected JSON object, got {type(parsed).__name__}",
            had_markdown_fence=had_markdown_fence,
        )

    action = parsed.get("action")
    if not isinstance(action, str) or action not in VALID_ACTIONS:
        return ParsedAction(
            ok=False,
            error_code="invalid_action",
            error_detail=f"Invalid or missing action: {action!r}",
            had_markdown_fence=had_markdown_fence,
        )

    keys = set(parsed.keys())

    if action == "call":
        expected_keys = {"action", "tool", "arguments"}
        if keys != expected_keys:
            return ParsedAction(
                ok=False,
                error_code="invalid_keys",
                error_detail=f"call requires keys {sorted(expected_keys)}, got {sorted(keys)}",
                had_markdown_fence=had_markdown_fence,
            )
        tool = parsed["tool"]
        arguments = parsed["arguments"]
        if not isinstance(tool, str) or tool.strip() == "":
            return ParsedAction(
                ok=False,
                error_code="invalid_tool_field",
                error_detail=f"tool must be a non-empty string, got {tool!r}",
                had_markdown_fence=had_markdown_fence,
            )
        if not isinstance(arguments, dict) or len(arguments) != 1:
            # CALIBER NOTE: extra or missing argument keys are a strict-spec violation
            # and land in the "format" error layer downstream (scorer maps every parse
            # failure there), NOT in "arg_field". When reporting error-layer statistics,
            # "format" therefore mixes true JSON crashes with parameter hallucination
            # (extra/missing keys); "arg_field" only catches wrong key names on an
            # otherwise well-formed 1-key call.
            return ParsedAction(
                ok=False,
                error_code="invalid_arguments",
                error_detail=f"arguments must be a 1-key dict, got {arguments!r}",
                had_markdown_fence=had_markdown_fence,
            )
        clean_args: dict[str, str] = {}
        for k, v in arguments.items():
            if not isinstance(k, str) or k.strip() == "":
                return ParsedAction(
                    ok=False,
                    error_code="invalid_arguments",
                    error_detail=f"argument key must be a non-empty string, got {k!r}",
                    had_markdown_fence=had_markdown_fence,
                )
            if not isinstance(v, str) or v.strip() == "":
                return ParsedAction(
                    ok=False,
                    error_code="invalid_arguments",
                    error_detail=f"argument value must be a non-empty string, got {v!r}",
                    had_markdown_fence=had_markdown_fence,
                )
            clean_args[k] = v
        return ParsedAction(
            ok=True,
            action="call",
            tool=tool,
            arguments=clean_args,
            had_markdown_fence=had_markdown_fence,
        )

    if action == "clarify":
        expected_keys = {"action", "field"}
        if keys != expected_keys:
            return ParsedAction(
                ok=False,
                error_code="invalid_keys",
                error_detail=f"clarify requires keys {sorted(expected_keys)}, got {sorted(keys)}",
                had_markdown_fence=had_markdown_fence,
            )
        field = parsed["field"]
        if not isinstance(field, str) or field.strip() == "":
            return ParsedAction(
                ok=False,
                error_code="invalid_field",
                error_detail=f"field must be a non-empty string, got {field!r}",
                had_markdown_fence=had_markdown_fence,
            )
        return ParsedAction(
            ok=True,
            action="clarify",
            field=field,
            had_markdown_fence=had_markdown_fence,
        )

    # action == "unavailable"
    expected_keys = {"action"}
    if keys != expected_keys:
        return ParsedAction(
            ok=False,
            error_code="invalid_keys",
            error_detail=f"unavailable requires keys {sorted(expected_keys)}, got {sorted(keys)}",
            had_markdown_fence=had_markdown_fence,
        )
    return ParsedAction(
        ok=True,
        action="unavailable",
        had_markdown_fence=had_markdown_fence,
    )
