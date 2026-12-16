"""Batched offline greedy inference for Qwen2.5-1.5B-Instruct (and LoRA adapters)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from toolfit.prompts import build_messages, compute_prompt_sha256
from toolfit.schema import Sample

DEFAULT_MODEL_CFG_PATH = Path(__file__).resolve().parents[2] / "configs" / "model_v1.yaml"


def load_model_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or DEFAULT_MODEL_CFG_PATH
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid model config at {path}")
    return cfg


def load_model_and_tokenizer(
    model_cfg_path: Path | None = None,
    adapter_path: Path | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load pinned base model offline in BF16 on CUDA with optional LoRA adapter."""
    cfg = load_model_config(model_cfg_path)
    model_id: str = cfg["model_id"]
    revision: str = (cfg.get("revision") or "").strip()
    if len(revision) != 40:
        raise ValueError(f"Expected pinned 40-char revision in model config, got {revision!r}")

    dtype_name = cfg.get("dtype", "bfloat16")
    torch_dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=True,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch_dtype,
        device_map="cuda",
        local_files_only=True,
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path))

    # Clear sampling parameters on generation_config to keep greedy decoding silent & deterministic.
    if hasattr(model, "generation_config"):
        model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)

    model.eval()
    return model, tokenizer, cfg


def run_inference(
    samples: Sequence[Sample],
    output_jsonl: Path,
    prompt_mode: str = "normal",
    model_cfg_path: Path | None = None,
    adapter_path: Path | None = None,
    batch_size: int = 4,
    prompt_cfg_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run offline greedy inference on all samples and persist raw responses to JSONL."""
    model, tokenizer, cfg = load_model_and_tokenizer(
        model_cfg_path=model_cfg_path,
        adapter_path=adapter_path,
    )
    eos_token_id = tokenizer.convert_tokens_to_ids(cfg.get("eos_token", "<|im_end|>"))
    max_new_tokens = int(cfg.get("max_new_tokens", 128))
    prompt_sha256 = compute_prompt_sha256(prompt_cfg_path)

    rows: list[dict[str, Any]] = []
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    failed_batches = 0

    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        prompt_texts = [
            tokenizer.apply_chat_template(
                build_messages(
                    s,
                    prompt_mode=prompt_mode,
                    include_assistant=False,
                    config_path=prompt_cfg_path,
                ),
                tokenize=False,
                add_generation_prompt=True,
            )
            for s in batch
        ]
        encoded = tokenizer(
            prompt_texts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to("cuda")
        padded_input_len = int(encoded["input_ids"].shape[1])

        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
            torch.cuda.synchronize()
            batch_elapsed = time.perf_counter() - t0
            per_item_latency = round(batch_elapsed / max(len(batch), 1), 4)

            for idx, sample in enumerate(batch):
                input_tokens = int(encoded["attention_mask"][idx].sum().item())
                gen_ids = generated[idx][padded_input_len:]
                # Stop decoding at first eos_token_id if pad/extra appeared.
                gen_list = gen_ids.tolist()
                if eos_token_id in gen_list:
                    gen_list = gen_list[: gen_list.index(eos_token_id)]
                raw_output = tokenizer.decode(gen_list, skip_special_tokens=True).strip()
                rows.append(
                    {
                        "sample_id": sample.sample_id,
                        "group_id": sample.group_id,
                        "swap_block_id": sample.swap_block_id,
                        "domain": sample.domain,
                        "condition": sample.condition,
                        "prompt_mode": prompt_mode,
                        "prompt_sha256": prompt_sha256,
                        "model_id": cfg["model_id"],
                        "revision": cfg["revision"],
                        "adapter_path": str(adapter_path) if adapter_path else None,
                        "raw_output": raw_output,
                        "input_tokens": input_tokens,
                        "output_tokens": len(gen_list),
                        "latency_sec": per_item_latency,
                        "error": None,
                    }
                )
        except Exception as exc:  # noqa: BLE001
            failed_batches += 1
            batch_elapsed = time.perf_counter() - t0
            for idx, sample in enumerate(batch):
                input_tokens = int(encoded["attention_mask"][idx].sum().item())
                rows.append(
                    {
                        "sample_id": sample.sample_id,
                        "group_id": sample.group_id,
                        "swap_block_id": sample.swap_block_id,
                        "domain": sample.domain,
                        "condition": sample.condition,
                        "prompt_mode": prompt_mode,
                        "prompt_sha256": prompt_sha256,
                        "model_id": cfg["model_id"],
                        "revision": cfg["revision"],
                        "adapter_path": str(adapter_path) if adapter_path else None,
                        "raw_output": None,
                        "input_tokens": input_tokens,
                        "output_tokens": 0,
                        "latency_sec": round(batch_elapsed / max(len(batch), 1), 4),
                        "error": repr(exc),
                    }
                )

    with output_jsonl.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Make batch-level inference failures loud: error rows are scored as model failures
    # downstream, so a silently all-error prediction file would corrupt reported metrics.
    # Consumers must additionally check "error" rows and re-run on failure.
    if failed_batches:
        n_err = sum(1 for r in rows if r.get("error") is not None)
        print(
            f"WARNING: {failed_batches} inference batch(es) failed; "
            f"{n_err}/{len(rows)} rows are failure records (raw_output=null, error set). "
            f"They are scored downstream as model failures — fix the cause and re-run; "
            f"do not reuse this prediction file as-is.",
            file=sys.stderr,
        )

    del model
    torch.cuda.empty_cache()
    return rows
