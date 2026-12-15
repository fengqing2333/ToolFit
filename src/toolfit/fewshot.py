"""Balanced few-shot (training-source exemplars) prompting baseline for the base model."""

from __future__ import annotations

import json
from pathlib import Path
import random
import time
from typing import Any, Sequence

import torch

from toolfit.domains import OOD_DOMAINS, TRAIN_DOMAINS, normalize_skeleton
from toolfit.infer import load_model_and_tokenizer
from toolfit.prompts import build_messages, compute_prompt_sha256
from toolfit.schema import Sample

FEWSHOT_SELECTION_SEED = 2026300


def _entity_style(ent: str | None) -> str:
    if not ent:
        return "none"
    if ent.isdigit():
        return "num"
    return "alnum" if ent.isascii() else "zh"


def _target_slot(s: Sample, target_tool: str) -> int:
    # missing_tool tables intentionally omit the target tool -> slot 0 (not applicable)
    return next((i for i, t in enumerate(s.tool_table.tools) if t.name == target_tool), -1) + 1


def select_fewshot_exemplars(
    train_s1: Sequence[Sample],
    eval_samples: Sequence[Sample],
) -> dict[str, list[Sample]]:
    """Pick balanced 3-shot and 6-shot exemplars from train_s1 with zero leakage into eval sets."""
    eval_reqs = {s.user_request.strip() for s in eval_samples}
    eval_ents = {s.entity_id for s in eval_samples if s.entity_id}
    eval_skels = {normalize_skeleton(s.user_request, s.entity_id) for s in eval_samples}
    eval_fams = {s.expression_family_id for s in eval_samples}
    eval_tools = {t.name for s in eval_samples for t in s.tool_table.tools}

    callable_tool = {
        s.budget_unit_id: s.expected.tool for s in train_s1 if s.condition == "callable"
    }

    def eligible(s: Sample) -> bool:
        if s.domain not in TRAIN_DOMAINS or s.domain in OOD_DOMAINS:
            return False
        if s.user_request.strip() in eval_reqs:
            return False
        if s.entity_id in eval_ents:
            return False
        if normalize_skeleton(s.user_request, s.entity_id) in eval_skels:
            return False
        if s.expression_family_id in eval_fams:
            return False
        # OOD tool names never appear in train domains; this guards against accidental reuse.
        return not ({t.name for t in s.tool_table.tools} & {
            n for n in eval_tools if n.startswith(("get_book_", "get_room_"))
        })

    pool: dict[tuple[str, str], list[Sample]] = {}
    for s in train_s1:
        if eligible(s):
            pool.setdefault((s.condition, s.domain), []).append(s)

    rng = random.Random(FEWSHOT_SELECTION_SEED)

    def pick(cond: str, dom: str, used_slots: set[int], used_styles: set[str]) -> Sample:
        cands = sorted(pool[(cond, dom)], key=lambda x: x.sample_id)
        rng.shuffle(cands)
        best = None
        best_score = -1
        for c in cands:
            slot = _target_slot(c, callable_tool[c.budget_unit_id])
            score = int(slot not in used_slots) * 2 + int(_entity_style(c.entity_id) not in used_styles)
            if score > best_score:
                best, best_score = c, score
        assert best is not None
        used_slots.add(_target_slot(best, callable_tool[best.budget_unit_id]))
        used_styles.add(_entity_style(best.entity_id))
        return best

    three_plan = [("callable", "build_task"), ("missing_arg", "defect_ticket"), ("missing_tool", "artifact_pkg")]
    six_plan = [
        ("callable", "build_task"),
        ("missing_arg", "defect_ticket"),
        ("missing_tool", "artifact_pkg"),
        ("callable", "defect_ticket"),
        ("missing_arg", "artifact_pkg"),
        ("missing_tool", "build_task"),
    ]
    slots_by_cond: dict[str, set[int]] = {}
    styles_by_cond: dict[str, set[str]] = {}
    out: dict[str, list[Sample]] = {}
    for label, plan in (("3shot", three_plan), ("6shot", six_plan)):
        chosen: list[Sample] = []
        slots_by_cond = {}
        styles_by_cond = {}
        for cond, dom in plan:
            chosen.append(
                pick(cond, dom, slots_by_cond.setdefault(cond, set()), styles_by_cond.setdefault(cond, set()))
            )
        out[label] = chosen
    return out


def fewshot_leakage_report(
    exemplars: Sequence[Sample], eval_samples: Sequence[Sample]
) -> dict[str, int]:
    reqs = {s.user_request.strip() for s in exemplars}
    ents = {s.entity_id for s in exemplars if s.entity_id}
    skels = {normalize_skeleton(s.user_request, s.entity_id) for s in exemplars}
    fams = {s.expression_family_id for s in exemplars}
    return {
        "exact_request": len(reqs & {s.user_request.strip() for s in eval_samples}),
        "entity": len(ents & {s.entity_id for s in eval_samples if s.entity_id}),
        "skeleton": len(skels & {normalize_skeleton(s.user_request, s.entity_id) for s in eval_samples}),
        "expression_family": len(fams & {s.expression_family_id for s in eval_samples}),
        "ood_domain_exemplars": sum(1 for s in exemplars if s.domain in OOD_DOMAINS),
    }


def build_fewshot_messages(
    sample: Sample,
    exemplars: Sequence[Sample],
    prompt_mode: str = "normal",
    config_path: Path | None = None,
) -> list[dict[str, str]]:
    """Frozen system prompt + (user, assistant) exemplar turns + target user turn."""
    base = build_messages(sample, prompt_mode=prompt_mode, include_assistant=False, config_path=config_path)
    msgs: list[dict[str, str]] = [base[0]]
    for ex in exemplars:
        ex_msgs = build_messages(ex, prompt_mode=prompt_mode, include_assistant=True, config_path=config_path)
        msgs.append(ex_msgs[1])
        msgs.append(ex_msgs[2])
    msgs.append(base[1])
    return msgs


def run_fewshot_inference(
    samples: Sequence[Sample],
    exemplars: Sequence[Sample],
    output_jsonl: Path,
    *,
    shot_label: str,
    batch_size: int = 4,
    max_context_tokens: int = 8192,
    model_cfg_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Greedy few-shot generation with explicit context budget check and zero truncation."""
    model, tokenizer, cfg = load_model_and_tokenizer(model_cfg_path=model_cfg_path)
    eos_id = tokenizer.convert_tokens_to_ids(cfg.get("eos_token", "<|im_end|>"))
    max_new = int(cfg.get("max_new_tokens", 128))
    prompt_sha = compute_prompt_sha256()

    texts = [
        tokenizer.apply_chat_template(
            build_fewshot_messages(s, exemplars), tokenize=False, add_generation_prompt=True
        )
        for s in samples
    ]
    lens = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts]
    if max(lens) > max_context_tokens:
        raise ValueError(f"Few-shot prompt {max(lens)} tokens exceeds budget {max_context_tokens}")

    rows: list[dict[str, Any]] = []
    cur_bs = batch_size
    start = 0
    while start < len(samples):
        batch_idx = list(range(start, min(start + cur_bs, len(samples))))
        enc = tokenizer(
            [texts[i] for i in batch_idx], return_tensors="pt", padding=True, add_special_tokens=False
        ).to("cuda")
        padded_len = int(enc["input_ids"].shape[1])
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    eos_token_id=eos_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
            torch.cuda.synchronize()
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            if cur_bs == 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            continue
        per_item = round((time.perf_counter() - t0) / len(batch_idx), 4)
        for local, i in enumerate(batch_idx):
            ids = gen[local][padded_len:].tolist()
            if eos_id in ids:
                ids = ids[: ids.index(eos_id)]
            s = samples[i]
            rows.append(
                {
                    "sample_id": s.sample_id,
                    "group_id": s.group_id,
                    "swap_block_id": s.swap_block_id,
                    "domain": s.domain,
                    "condition": s.condition,
                    "prompt_mode": "normal",
                    "fewshot_mode": shot_label,
                    "exemplar_ids": [e.sample_id for e in exemplars],
                    "prompt_sha256": prompt_sha,
                    "model_id": cfg["model_id"],
                    "revision": cfg["revision"],
                    "adapter_path": None,
                    "raw_output": tokenizer.decode(ids, skip_special_tokens=True).strip(),
                    "input_tokens": lens[i],
                    "output_tokens": len(ids),
                    "latency_sec": per_item,
                    "error": None,
                }
            )
        start += len(batch_idx)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    del model
    torch.cuda.empty_cache()
    return rows


def fewshot_token_audit(
    tokenizer: Any, samples: Sequence[Sample], exemplars: Sequence[Sample]
) -> dict[str, int | float]:
    lens = [
        len(
            tokenizer(
                tokenizer.apply_chat_template(
                    build_fewshot_messages(s, exemplars), tokenize=False, add_generation_prompt=True
                ),
                add_special_tokens=False,
            )["input_ids"]
        )
        for s in samples
    ]
    return {"min": min(lens), "mean": round(sum(lens) / len(lens), 2), "max": max(lens)}


__all__ = [
    "select_fewshot_exemplars",
    "fewshot_leakage_report",
    "build_fewshot_messages",
    "run_fewshot_inference",
    "fewshot_token_audit",
]
