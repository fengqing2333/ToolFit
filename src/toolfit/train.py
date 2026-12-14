"""Explicit PyTorch + PEFT LoRA training loop with token-sum normalization."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import subprocess
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from toolfit.prompts import EncodedSFTExample, compute_prompt_sha256, encode_sft_example
from toolfit.schema import Sample, compute_file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_CFG_PATH = REPO_ROOT / "configs" / "train_v1.yaml"


@dataclass(frozen=True)
class TrainConfig:
    """Frozen LoRA SFT hyperparameters."""

    model_config: str
    prompt_config: str
    prompt_mode: str
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: tuple[str, ...]
    bias: str
    learning_rate: float
    weight_decay: float
    warmup_steps: int
    max_grad_norm: float
    epochs: int
    effective_batch_size: int
    micro_batch_size: int
    gradient_checkpointing: bool
    action_loss_weight: float
    seeds: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.effective_batch_size <= 0 or self.micro_batch_size <= 0:
            raise ValueError("Batch sizes must be positive")
        if self.effective_batch_size % self.micro_batch_size != 0:
            raise ValueError(
                f"effective_batch_size ({self.effective_batch_size}) must be divisible "
                f"by micro_batch_size ({self.micro_batch_size})"
            )

    @property
    def grad_accum_steps(self) -> int:
        return self.effective_batch_size // self.micro_batch_size

    @classmethod
    def from_yaml(cls, path: Path | None = None) -> TrainConfig:
        cfg_path = path or DEFAULT_TRAIN_CFG_PATH
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        lora = raw["lora"]
        opt = raw["optimization"]
        return cls(
            model_config=str(raw["model_config"]),
            prompt_config=str(raw["prompt_config"]),
            prompt_mode=str(raw["prompt_mode"]),
            lora_r=int(lora["r"]),
            lora_alpha=int(lora["lora_alpha"]),
            lora_dropout=float(lora["lora_dropout"]),
            target_modules=tuple(str(m) for m in lora["target_modules"]),
            bias=str(lora["bias"]),
            learning_rate=float(opt["learning_rate"]),
            weight_decay=float(opt["weight_decay"]),
            warmup_steps=int(opt["warmup_steps"]),
            max_grad_norm=float(opt["max_grad_norm"]),
            epochs=int(opt["epochs"]),
            effective_batch_size=int(opt["effective_batch_size"]),
            micro_batch_size=int(opt["micro_batch_size"]),
            gradient_checkpointing=bool(opt["gradient_checkpointing"]),
            action_loss_weight=float(opt.get("action_loss_weight", 1.0)),
            seeds=tuple(int(s) for s in raw["seeds"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_config": self.model_config,
            "prompt_config": self.prompt_config,
            "prompt_mode": self.prompt_mode,
            "lora": {
                "r": self.lora_r,
                "lora_alpha": self.lora_alpha,
                "lora_dropout": self.lora_dropout,
                "target_modules": list(self.target_modules),
                "bias": self.bias,
            },
            "optimization": {
                "learning_rate": self.learning_rate,
                "weight_decay": self.weight_decay,
                "warmup_steps": self.warmup_steps,
                "max_grad_norm": self.max_grad_norm,
                "epochs": self.epochs,
                "effective_batch_size": self.effective_batch_size,
                "micro_batch_size": self.micro_batch_size,
                "grad_accum_steps": self.grad_accum_steps,
                "gradient_checkpointing": self.gradient_checkpointing,
                "action_loss_weight": self.action_loss_weight,
            },
            "seeds": list(self.seeds),
        }


def set_all_seeds(seed: int) -> None:
    """Set Python, NumPy, and PyTorch CPU/CUDA RNG seeds deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_epoch_order(n_samples: int, seed: int, epoch: int) -> list[int]:
    """Generate deterministic paired index permutation shared by S1 and S2."""
    indices = list(range(n_samples))
    rng = random.Random(seed * 1000 + epoch)
    rng.shuffle(indices)
    return indices


def collate_encoded_batch(
    examples: Sequence[EncodedSFTExample],
    pad_token_id: int,
) -> dict[str, Any]:
    """Right-pad encoded SFT examples and construct boolean action-token mask."""
    if not examples:
        raise ValueError("Cannot collate empty batch")
    max_len = max(len(ex.input_ids) for ex in examples)
    batch_size = len(examples)

    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
    action_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)

    real_tokens = 0
    for row_i, ex in enumerate(examples):
        seq_len = len(ex.input_ids)
        real_tokens += seq_len
        input_ids[row_i, :seq_len] = torch.tensor(ex.input_ids, dtype=torch.long)
        attention_mask[row_i, :seq_len] = torch.tensor(ex.attention_mask, dtype=torch.long)
        labels[row_i, :seq_len] = torch.tensor(ex.labels, dtype=torch.long)
        for act_pos in ex.action_token_indices:
            action_mask[row_i, act_pos] = True

    padded_tokens = batch_size * max_len
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "action_mask": action_mask,
        "padded_tokens": padded_tokens,
        "real_tokens": real_tokens,
        "fill_ratio": round(real_tokens / max(padded_tokens, 1), 4),
    }


def compute_microbatch_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    action_mask: torch.Tensor,
    step_denom: float,
    action_loss_weight: float = 1.0,
) -> tuple[torch.Tensor, float, int, float, int]:
    """Compute memory-efficient active-token FP32 cross-entropy normalized by step_denom."""
    if step_denom <= 0:
        raise ValueError(f"step_denom must be positive, got {step_denom}")

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    shift_action = action_mask[:, 1:]

    active = shift_labels != -100
    valid_tok_count = int(active.sum().item())
    if valid_tok_count == 0:
        zero = logits.sum() * 0.0
        return zero, 0.0, 0, 0.0, 0

    per_tok_loss = F.cross_entropy(
        shift_logits[active].float(),
        shift_labels[active],
        reduction="none",
    )
    active_action = shift_action[active]
    action_tok_count = int(active_action.sum().item())

    raw_loss_sum = float(per_tok_loss.sum().item())
    action_loss_sum = (
        float(per_tok_loss[active_action].sum().item()) if action_tok_count > 0 else 0.0
    )

    if action_loss_weight == 1.0:
        scaled_loss = per_tok_loss.sum() / float(step_denom)
    else:
        weights = torch.where(
            active_action,
            torch.tensor(
                float(action_loss_weight),
                device=per_tok_loss.device,
                dtype=per_tok_loss.dtype,
            ),
            torch.ones_like(per_tok_loss),
        )
        scaled_loss = (per_tok_loss * weights).sum() / float(step_denom)

    return scaled_loss, raw_loss_sum, valid_tok_count, action_loss_sum, action_tok_count


def _compute_step_denom(
    step_examples: Sequence[EncodedSFTExample],
    action_loss_weight: float,
) -> tuple[int, float]:
    valid_tokens = sum(
        sum(1 for lbl in ex.labels[1:] if lbl != -100) for ex in step_examples
    )
    if action_loss_weight == 1.0:
        return valid_tokens, float(valid_tokens)
    action_tokens = sum(
        sum(1 for pos in ex.action_token_indices if pos >= 1 and ex.labels[pos] != -100)
        for ex in step_examples
    )
    normal_tokens = valid_tokens - action_tokens
    denom = float(normal_tokens) + float(action_loss_weight) * float(action_tokens)
    return valid_tokens, denom


def _resolve_repo_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (REPO_ROOT / p)


def build_lora_model(
    train_cfg: TrainConfig,
    seed: int,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load pinned base model offline in BF16 and wrap with deterministic LoRA init."""
    model_cfg_path = _resolve_repo_path(train_cfg.model_config)
    with model_cfg_path.open("r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    model_id: str = model_cfg["model_id"]
    revision: str = (model_cfg.get("revision") or "").strip()
    if len(revision) != 40:
        raise ValueError(f"Expected pinned 40-char revision, got {revision!r}")

    set_all_seeds(seed)
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=True,
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    torch_dtype = (
        torch.bfloat16 if model_cfg.get("dtype", "bfloat16") == "bfloat16" else torch.float16
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch_dtype,
        device_map="cuda",
        local_files_only=True,
    )
    if train_cfg.gradient_checkpointing:
        base_model.config.use_cache = False
        base_model.gradient_checkpointing_enable()
        base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=train_cfg.lora_r,
        lora_alpha=train_cfg.lora_alpha,
        lora_dropout=train_cfg.lora_dropout,
        target_modules=list(train_cfg.target_modules),
        bias=train_cfg.bias,
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(base_model, lora_cfg)
    return model, tokenizer, model_cfg


def _get_git_sha() -> str:
    try:
        res = subprocess.run(
            ["git", "-c", f"safe.directory={REPO_ROOT.as_posix()}", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return "unknown"


def _build_linear_warmup_decay_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        remaining = max(0, total_steps - current_step)
        decay_span = max(1, total_steps - warmup_steps)
        return float(remaining) / float(decay_span)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_lora_run(
    train_samples: Sequence[Sample],
    output_dir: Path,
    train_cfg: TrainConfig,
    seed: int,
    max_steps: int | None = None,
    data_sha256: str | None = None,
    override_lr: float | None = None,
    override_epochs: int | None = None,
    override_warmup: int | None = None,
    save_adapter: bool = True,
) -> dict[str, Any]:
    """Run explicit BF16 LoRA SFT training and persist step logs + adapter."""
    t_run_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model, tokenizer, model_cfg = build_lora_model(train_cfg, seed=seed)
    prompt_cfg_path = _resolve_repo_path(train_cfg.prompt_config)
    max_seq_len = int(model_cfg["max_seq_len"])

    encoded_examples = [
        encode_sft_example(
            tokenizer,
            s,
            prompt_mode=train_cfg.prompt_mode,
            max_seq_len=max_seq_len,
            config_path=prompt_cfg_path,
        )
        for s in train_samples
    ]

    eff_bs = train_cfg.effective_batch_size
    micro_bs = train_cfg.micro_batch_size
    epochs = override_epochs if override_epochs is not None else train_cfg.epochs
    lr = override_lr if override_lr is not None else train_cfg.learning_rate
    warmup = override_warmup if override_warmup is not None else train_cfg.warmup_steps

    steps_per_epoch = len(encoded_examples) // eff_bs
    if steps_per_epoch <= 0:
        raise ValueError(
            f"Need at least effective_batch_size={eff_bs} samples, got {len(encoded_examples)}"
        )
    planned_steps = steps_per_epoch * epochs
    total_steps = min(planned_steps, max_steps) if max_steps is not None else planned_steps

    trainable_params_list = [p for p in model.parameters() if p.requires_grad]
    trainable_param_count = sum(p.numel() for p in trainable_params_list)
    total_param_count = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(
        trainable_params_list,
        lr=lr,
        weight_decay=train_cfg.weight_decay,
    )
    scheduler = _build_linear_warmup_decay_scheduler(
        optimizer, warmup_steps=warmup, total_steps=total_steps
    )

    model.train()
    step_logs: list[dict[str, Any]] = []
    global_step = 0
    total_supervised_tokens = 0

    for epoch_idx in range(epochs):
        if global_step >= total_steps:
            break
        order = build_epoch_order(len(encoded_examples), seed=seed, epoch=epoch_idx)
        usable = steps_per_epoch * eff_bs
        for step_start in range(0, usable, eff_bs):
            if global_step >= total_steps:
                break
            t_step = time.perf_counter()
            step_indices = order[step_start : step_start + eff_bs]
            step_examples = [encoded_examples[i] for i in step_indices]
            step_valid_tokens, step_denom = _compute_step_denom(
                step_examples, train_cfg.action_loss_weight
            )
            total_supervised_tokens += step_valid_tokens

            optimizer.zero_grad(set_to_none=True)
            step_loss_sum = 0.0
            step_action_loss_sum = 0.0
            step_action_tokens = 0
            step_padded_tokens = 0
            step_real_tokens = 0

            for mb_start in range(0, eff_bs, micro_bs):
                mb_examples = step_examples[mb_start : mb_start + micro_bs]
                batch = collate_encoded_batch(mb_examples, pad_token_id=tokenizer.pad_token_id)
                step_padded_tokens += int(batch["padded_tokens"])
                step_real_tokens += int(batch["real_tokens"])

                input_ids = batch["input_ids"].to("cuda")
                attention_mask = batch["attention_mask"].to("cuda")
                labels = batch["labels"].to("cuda")
                action_mask = batch["action_mask"].to("cuda")

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                mb_loss, raw_sum, _, act_sum, act_cnt = compute_microbatch_loss(
                    logits=outputs.logits,
                    labels=labels,
                    action_mask=action_mask,
                    step_denom=step_denom,
                    action_loss_weight=train_cfg.action_loss_weight,
                )
                mb_loss.backward()
                step_loss_sum += raw_sum
                step_action_loss_sum += act_sum
                step_action_tokens += act_cnt

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    trainable_params_list, train_cfg.max_grad_norm
                ).item()
            )
            current_lr = float(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            step_elapsed = time.perf_counter() - t_step
            global_step += 1

            peak_vram = (
                round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
                if torch.cuda.is_available()
                else 0.0
            )
            step_logs.append(
                {
                    "step": global_step,
                    "epoch": epoch_idx + 1,
                    "lr": round(current_lr, 8),
                    "loss": round(step_loss_sum / max(step_valid_tokens, 1), 6),
                    "action_token_loss": round(
                        step_action_loss_sum / max(step_action_tokens, 1), 6
                    ),
                    "grad_norm": round(grad_norm, 6),
                    "valid_tokens": step_valid_tokens,
                    "action_tokens": step_action_tokens,
                    "padded_tokens": step_padded_tokens,
                    "real_tokens": step_real_tokens,
                    "fill_ratio": round(
                        step_real_tokens / max(step_padded_tokens, 1), 4
                    ),
                    "step_time_sec": round(step_elapsed, 4),
                    "peak_vram_mib": peak_vram,
                }
            )

    steps_path = output_dir / "train_steps.jsonl"
    with steps_path.open("w", encoding="utf-8", newline="\n") as f:
        for entry in step_logs:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    adapter_sha256: str | None = None
    adapter_dir = output_dir / "adapter"
    if save_adapter:
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir))
        safetensors_path = adapter_dir / "adapter_model.safetensors"
        if safetensors_path.exists():
            adapter_sha256 = compute_file_sha256(safetensors_path)

    total_time_sec = round(time.perf_counter() - t_run_start, 3)
    peak_vram_final = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    summary = {
        "git_sha": _get_git_sha(),
        "model_id": model_cfg["model_id"],
        "revision": model_cfg["revision"],
        "prompt_mode": train_cfg.prompt_mode,
        "prompt_sha256": compute_prompt_sha256(prompt_cfg_path),
        "data_sha256": data_sha256,
        "seed": seed,
        "train_samples": len(train_samples),
        "steps_completed": global_step,
        "total_supervised_tokens": total_supervised_tokens,
        "trainable_params": trainable_param_count,
        "total_params": total_param_count,
        "peak_vram_mib": peak_vram_final,
        "total_time_sec": total_time_sec,
        "initial_loss": step_logs[0]["loss"] if step_logs else None,
        "final_loss": step_logs[-1]["loss"] if step_logs else None,
        "initial_action_loss": step_logs[0]["action_token_loss"] if step_logs else None,
        "final_action_loss": step_logs[-1]["action_token_loss"] if step_logs else None,
        "adapter_dir": str(adapter_dir) if save_adapter else None,
        "adapter_sha256": adapter_sha256,
        "train_config": train_cfg.to_dict(),
    }
    with (output_dir / "train_summary.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    del optimizer
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary
