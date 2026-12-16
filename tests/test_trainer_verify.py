"""Unit and gate verification tests for the explicit PyTorch + PEFT LoRA trainer."""

from __future__ import annotations

import json
import pytest

from pathlib import Path
import torch
import torch.nn as nn
import yaml
from transformers import AutoTokenizer

from toolfit.prompts import EncodedSFTExample, encode_sft_example
from toolfit.schema import load_samples_jsonl
from toolfit.train import (
    TrainConfig,
    build_epoch_order,
    collate_encoded_batch,
    compute_microbatch_loss,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "v1"
MODEL_CFG_PATH = REPO_ROOT / "configs" / "model_v1.yaml"
VERIFY_SUMMARY_PATH = REPO_ROOT / "runs" / "v1_m3_verify" / "verify_summary.json"


@pytest.mark.requires_tokenizer
def test_paired_epoch_order_and_step_valid_tokens_equal() -> None:
    with MODEL_CFG_PATH.open("r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        local_files_only=True,
    )
    train_s1 = load_samples_jsonl(DATA_DIR / "train_s1.jsonl")
    train_s2 = load_samples_jsonl(DATA_DIR / "train_s2.jsonl")
    max_len = int(model_cfg["max_seq_len"])

    enc_s1 = [encode_sft_example(tokenizer, s, "normal", max_len) for s in train_s1]
    enc_s2 = [encode_sft_example(tokenizer, s, "normal", max_len) for s in train_s2]

    for seed in (17, 42):
        order_1 = build_epoch_order(len(enc_s1), seed=seed, epoch=0)
        order_2 = build_epoch_order(len(enc_s2), seed=seed, epoch=0)
        assert order_1 == order_2
        for start in range(0, 360, 12):
            step_idx = order_1[start : start + 12]
            toks_1 = sum(sum(1 for l in enc_s1[i].labels[1:] if l != -100) for i in step_idx)
            toks_2 = sum(sum(1 for l in enc_s2[i].labels[1:] if l != -100) for i in step_idx)
            assert toks_1 == toks_2


def test_exact_token_sum_grad_accum_equivalence() -> None:
    torch.manual_seed(0)
    vocab_size = 16
    hidden_dim = 8
    emb = nn.Embedding(vocab_size, hidden_dim)
    head = nn.Linear(hidden_dim, vocab_size, bias=False)
    init_emb = emb.weight.detach().clone()
    init_head = head.weight.detach().clone()

    examples = [
        EncodedSFTExample(
            input_ids=[1, 2, 3, 4, 5],
            attention_mask=[1, 1, 1, 1, 1],
            labels=[-100, -100, 3, 4, 5],
            prompt_len=2,
            supervised_token_count=3,
            action_token_indices=[2],
            eos_token_id=5,
        ),
        EncodedSFTExample(
            input_ids=[2, 4, 6, 8, 10, 12],
            attention_mask=[1, 1, 1, 1, 1, 1],
            labels=[-100, -100, -100, 8, 10, 12],
            prompt_len=3,
            supervised_token_count=3,
            action_token_indices=[3],
            eos_token_id=12,
        ),
        EncodedSFTExample(
            input_ids=[3, 5, 7, 9],
            attention_mask=[1, 1, 1, 1],
            labels=[-100, -100, 7, 9],
            prompt_len=2,
            supervised_token_count=2,
            action_token_indices=[2],
            eos_token_id=9,
        ),
        EncodedSFTExample(
            input_ids=[1, 3, 5, 7, 9, 11, 13],
            attention_mask=[1, 1, 1, 1, 1, 1, 1],
            labels=[-100, -100, -100, -100, 9, 11, 13],
            prompt_len=4,
            supervised_token_count=3,
            action_token_indices=[4],
            eos_token_id=13,
        ),
    ]
    step_valid_tokens = sum(sum(1 for l in ex.labels[1:] if l != -100) for ex in examples)
    assert step_valid_tokens == 11

    grads_by_mb: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for micro_bs in (1, 2, 4):
        with torch.no_grad():
            emb.weight.copy_(init_emb)
            head.weight.copy_(init_head)
        emb.zero_grad()
        head.zero_grad()
        for start in range(0, len(examples), micro_bs):
            batch = collate_encoded_batch(examples[start : start + micro_bs], pad_token_id=0)
            logits = head(emb(batch["input_ids"]))
            loss, *_ = compute_microbatch_loss(
                logits,
                batch["labels"],
                batch["action_mask"],
                step_denom=float(step_valid_tokens),
                action_loss_weight=1.0,
            )
            loss.backward()
        grads_by_mb[micro_bs] = (
            emb.weight.grad.detach().clone(),
            head.weight.grad.detach().clone(),
        )

    for mb in (1, 2):
        assert (grads_by_mb[mb][0] - grads_by_mb[4][0]).abs().max().item() < 1e-5
        assert (grads_by_mb[mb][1] - grads_by_mb[4][1]).abs().max().item() < 1e-5


def test_train_config_loads_cleanly() -> None:
    cfg = TrainConfig.from_yaml()
    assert cfg.grad_accum_steps == 6
    assert cfg.effective_batch_size == 12
    assert cfg.seeds == (17, 42)


@pytest.mark.requires_runs
def test_m3_verify_summary_passes_all_gates() -> None:
    assert VERIFY_SUMMARY_PATH.exists(), f"Missing {VERIFY_SUMMARY_PATH}; run scripts/verify_m3_trainer.py"
    with VERIFY_SUMMARY_PATH.open("r", encoding="utf-8") as f:
        s = json.load(f)

    g1 = s["gate1_numerical_reload"]
    assert g1["step1_grad_finite_nonzero"] is True
    assert g1["frozen_max_abs_diff"] == 0.0
    assert g1["lora_delta_l2_norm"] > 0.0
    assert g1["disable_adapter_max_abs_diff"] < 1e-5
    assert g1["reload_logits_max_abs_diff"] < 1e-4
    assert g1["reload_generation_exact_match"] is True

    g2 = s["gate2_overfit"]
    assert g2["overfit_loss_ratio"] < 0.2
    assert g2["overfit_strict_pass_rate"] >= 0.90

    g3 = s["gate3_profiling"]
    assert g3["s1_bench"]["peak_vram_mib"] < 8500.0
    assert g3["s2_bench"]["peak_vram_mib"] < 8500.0
