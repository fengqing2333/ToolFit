"""Unit verification and reproducibility tests for v2-P2 decision-token weighted SFT loss."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import torch
import torch.nn as nn
from transformers import AutoTokenizer

from toolfit.infer import load_model_config
from toolfit.prompts import EncodedSFTExample, encode_sft_example
from toolfit.schema import load_samples_jsonl
from toolfit.train import (
    ACTION_WEIGHT_MODES,
    build_example_token_weights,
    collate_encoded_batch,
    compute_step_weight_denom,
    compute_weighted_microbatch_loss,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_v2_p2_action_weighted_loss as p2_runner  # noqa: E402


def _synthetic_examples() -> list[EncodedSFTExample]:
    return [
        # 1-token action (call-like)
        EncodedSFTExample(
            input_ids=[1, 2, 3, 4, 5, 6],
            attention_mask=[1, 1, 1, 1, 1, 1],
            labels=[-100, -100, 3, 4, 5, 6],
            prompt_len=2,
            supervised_token_count=4,
            action_token_indices=[3],
            eos_token_id=6,
        ),
        # 2-token action (clarify-like)
        EncodedSFTExample(
            input_ids=[2, 4, 6, 8, 10, 12, 14],
            attention_mask=[1, 1, 1, 1, 1, 1, 1],
            labels=[-100, -100, -100, 8, 10, 12, 14],
            prompt_len=3,
            supervised_token_count=4,
            action_token_indices=[3, 4],
            eos_token_id=14,
        ),
        # 2-token action (unavailable-like)
        EncodedSFTExample(
            input_ids=[3, 5, 7, 9, 11],
            attention_mask=[1, 1, 1, 1, 1],
            labels=[-100, -100, 7, 9, 11],
            prompt_len=2,
            supervised_token_count=3,
            action_token_indices=[2, 3],
            eos_token_id=11,
        ),
        # 1-token action longer prompt
        EncodedSFTExample(
            input_ids=[1, 3, 5, 7, 9, 11, 13, 15],
            attention_mask=[1, 1, 1, 1, 1, 1, 1, 1],
            labels=[-100, -100, -100, -100, 9, 11, 13, 15],
            prompt_len=4,
            supervised_token_count=4,
            action_token_indices=[5],
            eos_token_id=15,
        ),
    ]


@pytest.mark.requires_tokenizer
def test_p2_qwen_action_token_boundaries_all_360() -> None:
    mcfg = load_model_config(ROOT / "configs" / "model_v1.yaml")
    tok = AutoTokenizer.from_pretrained(mcfg["model_id"], revision=mcfg["revision"], local_files_only=True)
    samps = load_samples_jsonl(ROOT / "data" / "v2" / "m2_1_pos" / "train_smix_balanced.jsonl")
    assert len(samps) == 360

    expected_ids = {
        "call": [6659],
        "clarify": [12821, 1437],
        "unavailable": [359, 10334],
    }
    for s in samps:
        ex = encode_sft_example(tok, s, prompt_mode="normal", max_seq_len=int(mcfg["max_seq_len"]))
        act_toks = [ex.labels[i] for i in ex.action_token_indices]
        assert act_toks == expected_ids[s.expected.action]
        assert all(i >= 1 and ex.labels[i] != -100 for i in ex.action_token_indices)

        batch = collate_encoded_batch([ex], pad_token_id=tok.pad_token_id, action_weight_mode="first_divergent", action_loss_weight=4.0)
        assert int(batch["first_action_mask"].sum().item()) == 1
        first_pos = int(batch["first_action_mask"][0].nonzero(as_tuple=False)[0].item())
        assert first_pos == ex.action_token_indices[0]
        assert ex.labels[first_pos] == expected_ids[s.expected.action][0]


def test_p2_weight_one_exact_equivalence_to_uniform() -> None:
    torch.manual_seed(7)
    examples = _synthetic_examples()
    emb = nn.Embedding(16, 8)
    head = nn.Linear(8, 16, bias=False)
    init_emb = emb.weight.detach().clone()
    init_head = head.weight.detach().clone()

    results: dict[str, tuple[float, torch.Tensor, torch.Tensor]] = {}
    for mode in ("uniform", "full_action", "first_divergent"):
        with torch.no_grad():
            emb.weight.copy_(init_emb)
            head.weight.copy_(init_head)
        emb.zero_grad()
        head.zero_grad()
        _, denom, _ = compute_step_weight_denom(examples, action_weight_mode=mode, action_loss_weight=1.0)
        batch = collate_encoded_batch(examples, pad_token_id=0, action_weight_mode=mode, action_loss_weight=1.0)
        logits = head(emb(batch["input_ids"]))
        stats = compute_weighted_microbatch_loss(
            logits, batch["labels"], batch["token_weights"], batch["action_mask"], batch["first_action_mask"], denom
        )
        stats["scaled_loss"].backward()
        results[mode] = (
            float(stats["scaled_loss"].item()),
            emb.weight.grad.detach().clone(),
            head.weight.grad.detach().clone(),
        )

    base_loss, base_eg, base_hg = results["uniform"]
    for mode in ("full_action", "first_divergent"):
        l_val, eg, hg = results[mode]
        assert abs(l_val - base_loss) < 1e-7
        assert (eg - base_eg).abs().max().item() < 1e-6
        assert (hg - base_hg).abs().max().item() < 1e-6


def test_p2_length_norm_action_equal_span_budget() -> None:
    examples = _synthetic_examples()
    for w in (2.0, 4.0, 8.0):
        for ex in examples:
            w_vec = build_example_token_weights(ex, mode="length_norm_action", weight=w)
            act_sum = sum(w_vec[pos] for pos in ex.action_token_indices)
            assert abs(act_sum - w) < 1e-6
            non_act = [w_vec[i] for i in range(1, len(ex.labels)) if ex.labels[i] != -100 and i not in ex.action_token_indices]
            assert all(abs(v - 1.0) < 1e-6 for v in non_act)
            prompt_w = [w_vec[i] for i in range(len(ex.labels)) if i == 0 or ex.labels[i] == -100]
            assert all(v == 0.0 for v in prompt_w)


def test_p2_weighted_grad_accum_exact_equivalence() -> None:
    torch.manual_seed(11)
    examples = _synthetic_examples()
    emb = nn.Embedding(16, 8)
    head = nn.Linear(8, 16, bias=False)
    init_emb = emb.weight.detach().clone()
    init_head = head.weight.detach().clone()

    for mode in ACTION_WEIGHT_MODES:
        w = 1.0 if mode == "uniform" else 4.0
        valid_tot, step_denom, exp_act_w = compute_step_weight_denom(
            examples, action_weight_mode=mode, action_loss_weight=w
        )
        grads: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for mb in (1, 2, 4):
            with torch.no_grad():
                emb.weight.copy_(init_emb)
                head.weight.copy_(init_head)
            emb.zero_grad()
            head.zero_grad()
            tot_raw = 0.0
            tot_act = 0.0
            tot_non_act = 0.0
            tot_wsum = 0.0
            tot_act_w = 0.0
            tot_valid = 0
            for start in range(0, len(examples), mb):
                batch = collate_encoded_batch(
                    examples[start : start + mb],
                    pad_token_id=0,
                    action_weight_mode=mode,
                    action_loss_weight=w,
                )
                logits = head(emb(batch["input_ids"]))
                st = compute_weighted_microbatch_loss(
                    logits,
                    batch["labels"],
                    batch["token_weights"],
                    batch["action_mask"],
                    batch["first_action_mask"],
                    step_denom,
                )
                st["scaled_loss"].backward()
                tot_raw += st["raw_loss_sum"]
                tot_act += st["action_loss_sum"]
                tot_non_act += st["non_action_loss_sum"]
                tot_wsum += st["weight_sum"]
                tot_act_w += st["action_weight_sum"]
                tot_valid += st["valid_tok_count"]

            assert tot_valid == valid_tot
            assert abs(tot_wsum - step_denom) < 1e-4
            assert abs(tot_act_w - exp_act_w) < 1e-4
            assert abs((tot_act + tot_non_act) - tot_raw) < 1e-4
            grads[mb] = (emb.weight.grad.detach().clone(), head.weight.grad.detach().clone())

        for mb in (1, 2):
            assert (grads[mb][0] - grads[4][0]).abs().max().item() < 1e-5
            assert (grads[mb][1] - grads[4][1]).abs().max().item() < 1e-5


def test_p2_lora_adapter_updates_under_weighted_loss() -> None:
    torch.manual_seed(23)
    examples = _synthetic_examples()

    class TinyLoraLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(16, 8)
            self.base = nn.Linear(8, 16, bias=False)
            self.lora_A = nn.Parameter(torch.randn(2, 8) * 0.05)
            self.lora_B = nn.Parameter(torch.zeros(16, 2))
            self.emb.weight.requires_grad_(False)
            self.base.weight.requires_grad_(False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.emb(x)
            return self.base(h) + (h @ self.lora_A.t()) @ self.lora_B.t()

    model = TinyLoraLM()
    base_before = model.base.weight.detach().clone()
    lora_b_before = model.lora_B.detach().clone()
    opt = torch.optim.AdamW([model.lora_A, model.lora_B], lr=1e-2)

    _, denom, _ = compute_step_weight_denom(examples, action_weight_mode="full_action", action_loss_weight=4.0)
    batch = collate_encoded_batch(examples, pad_token_id=0, action_weight_mode="full_action", action_loss_weight=4.0)
    opt.zero_grad()
    st = compute_weighted_microbatch_loss(
        model(batch["input_ids"]),
        batch["labels"],
        batch["token_weights"],
        batch["action_mask"],
        batch["first_action_mask"],
        denom,
    )
    st["scaled_loss"].backward()

    assert model.base.weight.grad is None
    assert model.lora_B.grad is not None and torch.isfinite(model.lora_B.grad).all()
    assert model.lora_B.grad.norm().item() > 0.0
    opt.step()

    assert (model.base.weight - base_before).abs().max().item() == 0.0
    assert (model.lora_B - lora_b_before).norm().item() > 0.0


@pytest.mark.requires_runs
def test_p2_runs_and_reproducibility() -> None:
    summary_path = ROOT / "runs" / "v2_p2" / "v2_p2_summary.json"
    assert summary_path.exists(), "Run scripts/run_v2_p2_action_weighted_loss.py --phase all first"

    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    recomputed = p2_runner.recompute_v2_p2_summary(ROOT)
    assert saved == recomputed
    assert len(saved["dev_screening"]["rows"]) == 10
    for run_key, ts in saved["train_summaries"].items():
        assert ts["steps_completed"] == 150
        assert ts["total_supervised_tokens"] == 30875
        if "__uniform_w1__" not in run_key:
            assert (ts["lora_b_l2_norm"] or 0.0) > 0.0
