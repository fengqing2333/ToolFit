"""Run v1-M3 trainer numerical checks, small-subset overfit, and RTX 4070 benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from toolfit.infer import run_inference
from toolfit.prompts import build_messages, encode_sft_example
from toolfit.schema import compute_file_sha256, load_samples_jsonl
from toolfit.scorer import score_prediction, summarize_scores
from toolfit.train import (
    TrainConfig,
    build_lora_model,
    collate_encoded_batch,
    compute_microbatch_loss,
    train_lora_run,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "v1"
RUN_DIR = REPO_ROOT / "runs" / "v1_m3_verify"


def _score_rows(samples: list[Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    row_map = {r["sample_id"]: r for r in rows}
    recs = [
        score_prediction(s, row_map[s.sample_id]["raw_output"] if s.sample_id in row_map else None)
        for s in samples
    ]
    return summarize_scores(recs)


def _probe_logits_and_gen(
    model: Any,
    tokenizer: Any,
    probe_samples: list[Any],
    max_new_tokens: int,
    eos_token_id: int,
) -> tuple[list[torch.Tensor], list[str]]:
    was_training = model.training
    model.eval()
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    logits_list: list[torch.Tensor] = []
    texts_out: list[str] = []
    with torch.no_grad():
        for s in probe_samples:
            prompt_text = tokenizer.apply_chat_template(
                build_messages(s, prompt_mode="normal", include_assistant=False),
                tokenize=False,
                add_generation_prompt=True,
            )
            enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to("cuda")
            out = model(**enc)
            logits_list.append(out.logits[:, -1, :].detach().float().cpu())

            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            gen_ids = gen[0][enc["input_ids"].shape[1] :].tolist()
            if eos_token_id in gen_ids:
                gen_ids = gen_ids[: gen_ids.index(eos_token_id)]
            texts_out.append(tokenizer.decode(gen_ids, skip_special_tokens=True).strip())

    tokenizer.padding_side = prev_side
    if was_training:
        model.train()
    return logits_list, texts_out


def _run_gate1_probe(train_s2: list[Any], train_cfg: TrainConfig) -> dict[str, Any]:
    """Check gradients, frozen weight immutability, LoRA delta, disable_adapter, and reload."""
    probe_samples = train_s2[:2]
    subset = train_s2[:24]

    model, tokenizer, model_cfg = build_lora_model(train_cfg, seed=17)
    if hasattr(model, "generation_config"):
        model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)
    eos_id = tokenizer.convert_tokens_to_ids(model_cfg["eos_token"])
    max_new = int(model_cfg["max_new_tokens"])

    with model.disable_adapter():
        base_logits, _ = _probe_logits_and_gen(model, tokenizer, probe_samples, max_new, eos_id)

    frozen_snapshots: list[tuple[str, torch.Tensor]] = []
    for name, param in model.named_parameters():
        if not param.requires_grad and (
            "embed_tokens" in name
            or "layers.0." in name
            or "layers.14." in name
            or "lm_head" in name
        ):
            frozen_snapshots.append((name, param.detach().clone().cpu()))
            if len(frozen_snapshots) >= 6:
                break

    lora_init = {
        name: param.detach().clone().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    encoded = [
        encode_sft_example(
            tokenizer, s, prompt_mode=train_cfg.prompt_mode, max_seq_len=int(model_cfg["max_seq_len"])
        )
        for s in subset
    ]
    optimizer = torch.optim.AdamW(trainable_params, lr=2e-4)
    model.train()
    eff_bs = train_cfg.effective_batch_size
    micro_bs = train_cfg.micro_batch_size

    step1_grad_norm = 0.0
    step_count = 0
    for epoch in range(2):
        for s_idx in range(0, len(encoded), eff_bs):
            step_ex = encoded[s_idx : s_idx + eff_bs]
            valid_toks = sum(sum(1 for l in ex.labels[1:] if l != -100) for ex in step_ex)
            optimizer.zero_grad(set_to_none=True)
            for mb_i in range(0, eff_bs, micro_bs):
                batch = collate_encoded_batch(
                    step_ex[mb_i : mb_i + micro_bs], pad_token_id=tokenizer.pad_token_id
                )
                out = model(
                    input_ids=batch["input_ids"].to("cuda"),
                    attention_mask=batch["attention_mask"].to("cuda"),
                )
                loss, *_ = compute_microbatch_loss(
                    out.logits,
                    batch["labels"].to("cuda"),
                    batch["action_mask"].to("cuda"),
                    step_denom=float(valid_toks),
                )
                loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            if step_count == 0:
                step1_grad_norm = grad_norm
            optimizer.step()
            step_count += 1

    frozen_max_abs_diff = max(
        float((param.detach().cpu() - snap).abs().max().item())
        for name, snap in frozen_snapshots
        for pname, param in model.named_parameters()
        if pname == name
    )
    lora_delta_sq = sum(
        float((param.detach().cpu() - lora_init[name]).float().pow(2).sum().item())
        for name, param in model.named_parameters()
        if param.requires_grad
    )
    lora_delta_l2_norm = round(lora_delta_sq**0.5, 6)

    with model.disable_adapter():
        disabled_logits, _ = _probe_logits_and_gen(model, tokenizer, probe_samples, max_new, eos_id)
    disable_adapter_max_abs_diff = max(
        float((a - b).abs().max().item()) for a, b in zip(base_logits, disabled_logits)
    )

    trained_logits, trained_gen = _probe_logits_and_gen(model, tokenizer, probe_samples, max_new, eos_id)
    probe_adapter_dir = RUN_DIR / "probe_adapter"
    probe_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(probe_adapter_dir))

    del optimizer
    del model
    torch.cuda.empty_cache()

    base_reloaded = AutoModelForCausalLM.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        dtype=torch.bfloat16,
        device_map="cuda",
        local_files_only=True,
    )
    reloaded = PeftModel.from_pretrained(base_reloaded, str(probe_adapter_dir))
    if hasattr(reloaded, "generation_config"):
        reloaded.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(reloaded.generation_config, attr):
                setattr(reloaded.generation_config, attr, None)

    reloaded_logits, reloaded_gen = _probe_logits_and_gen(
        reloaded, tokenizer, probe_samples, max_new, eos_id
    )
    reload_logits_max_abs_diff = max(
        float((a - b).abs().max().item()) for a, b in zip(trained_logits, reloaded_logits)
    )
    reload_generation_exact_match = trained_gen == reloaded_gen

    del reloaded
    del base_reloaded
    torch.cuda.empty_cache()

    return {
        "steps_run": step_count,
        "step1_grad_norm": round(step1_grad_norm, 6),
        "step1_grad_finite_nonzero": bool(torch.isfinite(torch.tensor(step1_grad_norm)) and step1_grad_norm > 0.0),
        "frozen_tensors_checked": len(frozen_snapshots),
        "frozen_max_abs_diff": frozen_max_abs_diff,
        "lora_delta_l2_norm": lora_delta_l2_norm,
        "disable_adapter_max_abs_diff": round(disable_adapter_max_abs_diff, 8),
        "reload_logits_max_abs_diff": round(reload_logits_max_abs_diff, 8),
        "reload_generation_exact_match": reload_generation_exact_match,
    }


def _run_gate2_overfit(train_s2: list[Any], train_cfg: TrainConfig) -> dict[str, Any]:
    """Verify small-subset (12 samples, 25 steps) overfit convergence."""
    subset = train_s2[:12]
    overfit_dir = RUN_DIR / "overfit_run"
    summary = train_lora_run(
        train_samples=subset,
        output_dir=overfit_dir,
        train_cfg=train_cfg,
        seed=17,
        max_steps=30,
        override_lr=3e-4,
        override_epochs=30,
        override_warmup=2,
        save_adapter=True,
    )
    preds = run_inference(
        subset,
        output_jsonl=overfit_dir / "overfit_preds.jsonl",
        prompt_mode="normal",
        adapter_path=overfit_dir / "adapter",
        batch_size=4,
    )
    scored = _score_rows(subset, preds)
    init_loss = float(summary["initial_loss"])
    final_loss = float(summary["final_loss"])
    strict_rate = float(scored["condition_pass"]["callable"]["strict"]["count"] + scored["condition_pass"]["missing_arg"]["strict"]["count"] + scored["condition_pass"]["missing_tool"]["strict"]["count"]) / 12.0
    return {
        "initial_loss": init_loss,
        "final_loss": final_loss,
        "overfit_loss_ratio": round(final_loss / max(init_loss, 1e-8), 4),
        "initial_action_loss": summary["initial_action_loss"],
        "final_action_loss": summary["final_action_loss"],
        "overfit_strict_pass_rate": round(strict_rate, 4),
        "group_strict_pass": scored["group_strict_pass"],
        "peak_vram_mib": summary["peak_vram_mib"],
    }


def _benchmark_10_steps(
    samples: list[Any],
    tag: str,
    train_cfg: TrainConfig,
    data_sha: str,
) -> dict[str, Any]:
    """Run 1 warmup step + 10 timed steps (11 steps total) on full 360-sample dataset."""
    bench_dir = RUN_DIR / f"bench_{tag}"
    summary = train_lora_run(
        train_samples=samples,
        output_dir=bench_dir,
        train_cfg=train_cfg,
        seed=17,
        max_steps=11,
        data_sha256=data_sha,
        save_adapter=False,
    )
    with (bench_dir / "train_steps.jsonl").open("r", encoding="utf-8") as f:
        steps = [json.loads(line) for line in f if line.strip()]
    measured = steps[1:11]  # skip warmup step 1
    sec_per_step = sum(s["step_time_sec"] for s in measured) / len(measured)
    avg_valid_tok = sum(s["valid_tokens"] for s in measured) / len(measured)
    avg_padded_tok = sum(s["padded_tokens"] for s in measured) / len(measured)
    avg_fill = sum(s["fill_ratio"] for s in measured) / len(measured)
    planned_steps = (len(samples) // train_cfg.effective_batch_size) * train_cfg.epochs
    est_full_sec = sec_per_step * planned_steps + 12.0
    return {
        "measured_steps": len(measured),
        "planned_steps": planned_steps,
        "sec_per_step": round(sec_per_step, 4),
        "avg_valid_tokens_per_step": round(avg_valid_tok, 2),
        "avg_padded_tokens_per_step": round(avg_padded_tok, 2),
        "avg_fill_ratio": round(avg_fill, 4),
        "peak_vram_mib": summary["peak_vram_mib"],
        "est_full_run_sec": round(est_full_sec, 1),
        "est_full_run_min": round(est_full_sec / 60.0, 2),
    }


def _benchmark_dev_inference(dev_samples: list[Any]) -> dict[str, Any]:
    sub_norm = dev_samples[:25]
    sub_strong = dev_samples[25:50]
    t0 = time.perf_counter()
    run_inference(
        sub_norm,
        output_jsonl=RUN_DIR / "bench_infer_normal.jsonl",
        prompt_mode="normal",
        batch_size=4,
    )
    t_norm = time.perf_counter() - t0

    t1 = time.perf_counter()
    run_inference(
        sub_strong,
        output_jsonl=RUN_DIR / "bench_infer_strong.jsonl",
        prompt_mode="strong",
        batch_size=4,
    )
    t_strong = time.perf_counter() - t1

    sec_norm = t_norm / 25.0
    sec_strong = t_strong / 25.0
    avg_sec = (t_norm + t_strong) / 50.0
    return {
        "normal_25_sec": round(t_norm, 2),
        "strong_25_sec": round(t_strong, 2),
        "sec_per_item_normal": round(sec_norm, 4),
        "sec_per_item_strong": round(sec_strong, 4),
        "est_3120_items_min": round((avg_sec * 3120) / 60.0, 2),
    }


def _run_dev_pilot_90_steps(
    train_s2: list[Any],
    dev_samples: list[Any],
    train_cfg: TrainConfig,
    s2_sha: str,
) -> dict[str, Any]:
    """Run one 90-step S2 seed=17 training and compare against Base normal on Dev only."""
    base_dev_rows = run_inference(
        dev_samples,
        output_jsonl=RUN_DIR / "dev_base_normal.jsonl",
        prompt_mode="normal",
        batch_size=4,
    )
    base_dev_score = _score_rows(dev_samples, base_dev_rows)

    pilot_dir = RUN_DIR / "dev_pilot_s2_seed17"
    train_summary = train_lora_run(
        train_samples=train_s2,
        output_dir=pilot_dir,
        train_cfg=train_cfg,
        seed=17,
        data_sha256=s2_sha,
        save_adapter=True,
    )
    s2_dev_rows = run_inference(
        dev_samples,
        output_jsonl=pilot_dir / "dev_preds.jsonl",
        prompt_mode="normal",
        adapter_path=pilot_dir / "adapter",
        batch_size=4,
    )
    s2_dev_score = _score_rows(dev_samples, s2_dev_rows)
    return {
        "train_summary": train_summary,
        "base_normal_dev": base_dev_score,
        "s2_seed17_dev": s2_dev_score,
    }


def main() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    train_cfg = TrainConfig.from_yaml()
    train_s1 = load_samples_jsonl(DATA_DIR / "train_s1.jsonl")
    train_s2 = load_samples_jsonl(DATA_DIR / "train_s2.jsonl")
    dev_samples = load_samples_jsonl(DATA_DIR / "dev.jsonl")
    s1_sha = compute_file_sha256(DATA_DIR / "train_s1.jsonl")
    s2_sha = compute_file_sha256(DATA_DIR / "train_s2.jsonl")

    gate1 = _run_gate1_probe(train_s2, train_cfg)
    gate2 = _run_gate2_overfit(train_s2, train_cfg)
    s1_bench = _benchmark_10_steps(train_s1, "s1", train_cfg, s1_sha)
    s2_bench = _benchmark_10_steps(train_s2, "s2", train_cfg, s2_sha)
    infer_bench = _benchmark_dev_inference(dev_samples)
    dev_pilot = _run_dev_pilot_90_steps(train_s2, dev_samples, train_cfg, s2_sha)

    verify_summary = {
        "gate1_numerical_reload": gate1,
        "gate2_overfit": gate2,
        "gate3_profiling": {
            "s1_bench": s1_bench,
            "s2_bench": s2_bench,
            "dev_infer_50": infer_bench,
        },
        "dev_pilot_convergence": dev_pilot,
    }
    with (RUN_DIR / "verify_summary.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(verify_summary, f, ensure_ascii=False, indent=2)

    print("=== v1-M3 Verification & Profiling Summary ===")
    print(f"Gate 1 numerical/reload: {gate1}")
    print(f"Gate 2 overfit         : {gate2}")
    print(f"Gate 3 S1 10-step bench: {s1_bench}")
    print(f"Gate 3 S2 10-step bench: {s2_bench}")
    print(f"Gate 3 Dev 50 infer    : {infer_bench}")
    print(
        f"Dev convergence        : Base normal={dev_pilot['base_normal_dev']['group_strict_pass']} "
        f"-> S2(seed17, {dev_pilot['train_summary']['steps_completed']} steps)={dev_pilot['s2_seed17_dev']['group_strict_pass']} "
        f"| loss {dev_pilot['train_summary']['initial_loss']} -> {dev_pilot['train_summary']['final_loss']} "
        f"| action_loss {dev_pilot['train_summary']['initial_action_loss']} -> {dev_pilot['train_summary']['final_action_loss']} "
        f"| wall={dev_pilot['train_summary']['total_time_sec']}s | peak_vram={dev_pilot['train_summary']['peak_vram_mib']} MiB"
    )


if __name__ == "__main__":
    main()
