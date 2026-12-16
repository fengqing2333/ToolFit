"""Prompt rendering, Qwen2.5 chat-template encoding, and SFT label masking."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any
import yaml

from toolfit.schema import Sample

DEFAULT_PROMPT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "prompts_v1.yaml"


def load_prompt_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load prompt configuration YAML."""
    path = config_path or DEFAULT_PROMPT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Prompt config at {path} must be a YAML mapping")
    for key in ("schema_version", "normal", "strong", "user_template"):
        if key not in cfg or not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ValueError(f"Prompt config at {path} missing valid key {key!r}")
    return cfg


def compute_prompt_sha256(config_path: Path | None = None) -> str:
    """Compute a line-ending-independent SHA256 digest of the prompt config."""
    cfg = load_prompt_config(config_path)
    canonical = json.dumps(cfg, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_messages(
    sample: Sample,
    prompt_mode: str = "normal",
    include_assistant: bool = False,
    config_path: Path | None = None,
) -> list[dict[str, str]]:
    """Render clean chat messages without exposing internal dataset metadata."""
    if prompt_mode not in ("normal", "strong"):
        raise ValueError(f"Unsupported prompt_mode: {prompt_mode!r}")

    cfg = load_prompt_config(config_path)
    system_prompt = cfg[prompt_mode].strip()
    tools_json = (
        "[\n"
        + ",\n".join(
            json.dumps(tool, ensure_ascii=False)
            for tool in sample.tool_table.to_prompt_list()
        )
        + "\n]"
    )
    user_prompt = cfg["user_template"].format(
        user_request=sample.user_request,
        tools_json=tools_json,
    ).strip()

    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if include_assistant:
        messages.append(
            {"role": "assistant", "content": sample.expected.to_canonical_json()}
        )
    return messages


@dataclass(frozen=True)
class EncodedSFTExample:
    """Tokenized SFT example with exact prompt masking and action-token indices."""

    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    prompt_len: int
    supervised_token_count: int
    action_token_indices: list[int]
    eos_token_id: int


def _locate_action_value_span(assistant_json: str, action: str) -> tuple[int, int]:
    """Return character offsets (start, end) of the action string value in canonical JSON."""
    marker = f'"action": "{action}"'
    marker_idx = assistant_json.find(marker)
    if marker_idx == -1:
        raise ValueError(f"Could not locate {marker!r} inside {assistant_json!r}")
    start = marker_idx + len('"action": "')
    end = start + len(action)
    if assistant_json[start:end] != action:
        raise ValueError("Action span verification failed")
    return start, end


def encode_sft_example(
    tokenizer: Any,
    sample: Sample,
    prompt_mode: str = "normal",
    max_seq_len: int = 768,
    config_path: Path | None = None,
) -> EncodedSFTExample:
    """Tokenize a sample with Qwen2.5 chat template and strict SFT label masking.

    - Never calls apply_chat_template(..., tools=...), avoiding <tool_call> injection.
    - Supervises strictly the assistant JSON answer plus <|im_end|>, trimming any
      trailing newline emitted by the chat template after <|im_end|>.
    - Raises ValueError if total length exceeds max_seq_len (no silent truncation).
    """
    prompt_messages = build_messages(
        sample,
        prompt_mode=prompt_mode,
        include_assistant=False,
        config_path=config_path,
    )
    full_messages = build_messages(
        sample,
        prompt_mode=prompt_mode,
        include_assistant=True,
        config_path=config_path,
    )

    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    if not full_text.startswith(prompt_text):
        raise ValueError(
            "Chat template mismatch: full_text does not start with prompt_text"
        )

    prompt_ids: list[int] = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids: list[int] = tokenizer(full_text, add_special_tokens=False)["input_ids"]

    prompt_len = len(prompt_ids)
    if full_ids[:prompt_len] != prompt_ids:
        raise ValueError(
            "BPE boundary mismatch: full_ids prefix does not equal prompt_ids"
        )

    eos_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    # Guard both negative sentinel ids and unk_token_id (some tokenizers return unk
    # instead of None/-1 for unknown tokens; Qwen2.5 itself has unk_token=None).
    unk_token_id = tokenizer.convert_tokens_to_ids(tokenizer.unk_token) if tokenizer.unk_token else None
    if (
        not isinstance(eos_token_id, int)
        or eos_token_id < 0
        or (unk_token_id is not None and eos_token_id == unk_token_id)
    ):
        raise ValueError(f"Invalid <|im_end|> token id: {eos_token_id!r}")

    try:
        rel_eos = full_ids[prompt_len:].index(eos_token_id)
    except ValueError as exc:
        raise ValueError("Missing <|im_end|> token in assistant turn") from exc

    trimmed_ids = full_ids[: prompt_len + rel_eos + 1]
    if len(trimmed_ids) > max_seq_len:
        raise ValueError(
            f"Sequence length {len(trimmed_ids)} exceeds max_seq_len={max_seq_len} "
            f"for sample {sample.sample_id!r}"
        )

    assistant_ids = trimmed_ids[prompt_len:]
    labels = [-100] * prompt_len + assistant_ids
    attention_mask = [1] * len(trimmed_ids)

    assistant_json = sample.expected.to_canonical_json()
    ans_enc = tokenizer(
        assistant_json,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    if ans_enc["input_ids"] != assistant_ids[:-1]:
        raise ValueError(
            "Assistant JSON tokenization differs inside chat template vs standalone"
        )

    val_start, val_end = _locate_action_value_span(
        assistant_json, sample.expected.action
    )
    action_token_indices: list[int] = []
    for idx, (tok_start, tok_end) in enumerate(ans_enc["offset_mapping"]):
        if tok_end > tok_start and tok_end > val_start and tok_start < val_end:
            action_token_indices.append(prompt_len + idx)
    if not action_token_indices:
        raise ValueError("Failed to locate action_token_indices")

    return EncodedSFTExample(
        input_ids=trimmed_ids,
        attention_mask=attention_mask,
        labels=labels,
        prompt_len=prompt_len,
        supervised_token_count=len(assistant_ids),
        action_token_indices=action_token_indices,
        eos_token_id=eos_token_id,
    )


def get_shifted_supervised_targets(encoded: EncodedSFTExample) -> list[int]:
    """Return causal-shifted target token IDs (labels[1:] excluding -100)."""
    return [lbl for lbl in encoded.labels[1:] if lbl != -100]


def verify_paired_target_tokens(
    enc_s1: EncodedSFTExample,
    enc_s2: EncodedSFTExample,
) -> None:
    """Assert two paired examples supervise the exact same target token IDs."""
    t1 = get_shifted_supervised_targets(enc_s1)
    t2 = get_shifted_supervised_targets(enc_s2)
    if t1 != t2:
        raise AssertionError(
            f"Paired target token mismatch: len(s1)={len(t1)} vs len(s2)={len(t2)}, "
            f"s1={t1}, s2={t2}"
        )
