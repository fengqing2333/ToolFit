"""Strictly nested positional bias strength ladder, linkage audit, and single-load margin scorer for v2-P1."""

from __future__ import annotations

from collections import defaultdict
import gc
import json
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from toolfit.infer import load_model_and_tokenizer
from toolfit.mock_runtime import execute_mock_call
from toolfit.position_study import (
    ACTION_PREFIX_STR,
    CANONICAL_ACTION_TAILS,
    _clone_sample,
    _extract_raw_action,
    _reposition_slot_preserving_order,
    _reposition_tool_preserving_order,
    audit_single_dataset_joint,
    target_slot_counts,
)
from toolfit.prompts import build_messages, encode_sft_example, verify_paired_target_tokens
from toolfit.schema import Sample, ToolTable
from toolfit.scorer import score_prediction

BIAS_LADDER_LEVELS: tuple[str, ...] = (
    "bias_0",
    "bias_20",
    "bias_40",
    "bias_60",
    "bias_80",
    "bias_100",
    "reverse_bias",
)

FORWARD_NESTED_LEVELS: tuple[str, ...] = (
    "bias_0",
    "bias_20",
    "bias_40",
    "bias_60",
    "bias_80",
    "bias_100",
)

BIAS_LADDER_SEED = 2026310

EXPECTED_MISSING_ARG_SLOTS: dict[str, list[int]] = {
    "bias_0": [30, 30, 30, 30],
    "bias_20": [24, 36, 24, 36],
    "bias_40": [18, 42, 18, 42],
    "bias_60": [12, 48, 12, 48],
    "bias_80": [6, 54, 6, 54],
    "bias_100": [0, 60, 0, 60],
    "reverse_bias": [60, 0, 60, 0],
}

LEVEL_TO_STEP_M: dict[str, int] = {
    "bias_0": 0,
    "bias_20": 1,
    "bias_40": 2,
    "bias_60": 3,
    "bias_80": 4,
    "bias_100": 5,
    "reverse_bias": -5,
}


def build_bias_ladder_datasets(
    smix_balanced: Sequence[Sample],
    unit_sources: dict[str, str],
    *,
    seed: int = BIAS_LADDER_SEED,
) -> tuple[dict[str, list[Sample]], dict[str, Any]]:
    """Build strictly nested Bias-0..Bias-100 + Reverse-Bias datasets from S-Mix-Balanced."""
    if len(smix_balanced) != 360:
        raise ValueError(f"Expected 360 samples in S-Mix-Balanced, got {len(smix_balanced)}")

    by_unit: dict[str, dict[str, Sample]] = defaultdict(dict)
    for s in smix_balanced:
        uid = s.budget_unit_id or ""
        by_unit[uid][s.condition] = s

    call_tool_by_unit = {uid: (d["callable"].expected.tool or "") for uid, d in by_unit.items()}
    domains = sorted({s.domain for s in smix_balanced})

    s2_buckets: dict[tuple[str, int], list[str]] = defaultdict(list)
    s1_ma_buckets: dict[tuple[str, int], list[str]] = defaultdict(list)
    s1_call_buckets: dict[tuple[str, int], list[str]] = defaultdict(list)

    for uid in sorted(by_unit.keys()):
        d = by_unit[uid]
        dom = d["callable"].domain
        tgt = call_tool_by_unit[uid]
        c_slot = next(i for i, t in enumerate(d["callable"].tool_table.tools) if t.name == tgt)
        m_slot = next(i for i, t in enumerate(d["missing_arg"].tool_table.tools) if t.name == tgt)
        if unit_sources[uid] == "S2":
            if c_slot != m_slot:
                raise AssertionError(f"S2 unit {uid} has mismatched callable/missing_arg slots: {c_slot} vs {m_slot}")
            s2_buckets[(dom, c_slot)].append(uid)
        else:
            s1_call_buckets[(dom, c_slot)].append(uid)
            s1_ma_buckets[(dom, m_slot)].append(uid)

    rng = random.Random(seed)
    for bmap in (s2_buckets, s1_ma_buckets, s1_call_buckets):
        for key in sorted(bmap.keys()):
            if len(bmap[key]) != 5:
                raise AssertionError(f"Expected 5 units in bucket {key}, got {len(bmap[key])}")
            rng.shuffle(bmap[key])

    def _build_one(level: str) -> list[Sample]:
        if level == "bias_0":
            return list(smix_balanced)

        m = LEVEL_TO_STEP_M[level]
        s2_moves: dict[str, tuple[int, int]] = {}
        s1_ma_moves: dict[str, tuple[int, int]] = {}
        s1_call_moves: dict[str, tuple[int, int]] = {}

        if m > 0:
            for dom in domains:
                for orig_s, tgt_s in ((0, 1), (2, 3)):
                    for u in s2_buckets[(dom, orig_s)][:m]:
                        s2_moves[u] = (orig_s, tgt_s)
                    for u in s1_ma_buckets[(dom, orig_s)][:m]:
                        s1_ma_moves[u] = (orig_s, tgt_s)
                for orig_s, tgt_s in ((1, 0), (3, 2)):
                    for u in s1_call_buckets[(dom, orig_s)][:m]:
                        s1_call_moves[u] = (orig_s, tgt_s)
        else:
            # reverse_bias: exact mirror of bias_100 (missing_arg -> [60, 0, 60, 0], callable -> [30, 30, 30, 30])
            for dom in domains:
                for orig_s, tgt_s in ((1, 0), (3, 2)):
                    for u in s2_buckets[(dom, orig_s)]:
                        s2_moves[u] = (orig_s, tgt_s)
                    for u in s1_ma_buckets[(dom, orig_s)]:
                        s1_ma_moves[u] = (orig_s, tgt_s)
                for orig_s, tgt_s in ((0, 1), (2, 3)):
                    for u in s1_call_buckets[(dom, orig_s)]:
                        s1_call_moves[u] = (orig_s, tgt_s)

        out: list[Sample] = []
        for s in smix_balanced:
            uid = s.budget_unit_id or ""
            tgt_tool = call_tool_by_unit[uid]
            orig_tbl = s.tool_table
            new_tbl: ToolTable | None = None

            if uid in s2_moves:
                orig_slot, target_slot = s2_moves[uid]
                if s.condition in ("callable", "missing_arg"):
                    new_tools = _reposition_tool_preserving_order(orig_tbl.tools, tgt_tool, target_slot)
                else:
                    new_tools = _reposition_slot_preserving_order(orig_tbl.tools, orig_slot, target_slot)
                new_tbl = ToolTable(
                    table_id=f"{orig_tbl.table_id}_{level}",
                    domain=orig_tbl.domain,
                    tools=new_tools,
                )
            elif s.condition == "missing_arg" and uid in s1_ma_moves:
                _, target_slot = s1_ma_moves[uid]
                new_tools = _reposition_tool_preserving_order(orig_tbl.tools, tgt_tool, target_slot)
                new_tbl = ToolTable(
                    table_id=f"{orig_tbl.table_id}_{level}",
                    domain=orig_tbl.domain,
                    tools=new_tools,
                )
            elif s.condition == "callable" and uid in s1_call_moves:
                _, target_slot = s1_call_moves[uid]
                new_tools = _reposition_tool_preserving_order(orig_tbl.tools, tgt_tool, target_slot)
                new_tbl = ToolTable(
                    table_id=f"{orig_tbl.table_id}_{level}",
                    domain=orig_tbl.domain,
                    tools=new_tools,
                )

            cloned = _clone_sample(s, split=f"train_{level}", tool_table=new_tbl)
            if cloned.condition == "callable":
                res = execute_mock_call(cloned, cloned.expected.tool or "", cloned.expected.arguments or {})
                if not res.ok or res.payload != cloned.expected_exec_result:
                    raise AssertionError(f"Mock exec failed on {level} {cloned.sample_id}: {res}")
            out.append(cloned)
        return out

    datasets_by_level = {lvl: _build_one(lvl) for lvl in BIAS_LADDER_LEVELS}
    bucket_plan = {
        "seed": seed,
        "s2_bucket_order": {f"{dom}_slot{sl + 1}": list(uids) for (dom, sl), uids in sorted(s2_buckets.items())},
        "s1_ma_bucket_order": {f"{dom}_slot{sl + 1}": list(uids) for (dom, sl), uids in sorted(s1_ma_buckets.items())},
        "s1_call_bucket_order": {f"{dom}_slot{sl + 1}": list(uids) for (dom, sl), uids in sorted(s1_call_buckets.items())},
    }
    return datasets_by_level, bucket_plan


def verify_bias_ladder_invariants(
    smix_balanced: Sequence[Sample],
    datasets_by_level: dict[str, list[Sample]],
    unit_sources: dict[str, str],
    tokenizer: Any,
    *,
    max_seq_len: int = 768,
) -> dict[str, Any]:
    """Assert semantic/token identity, slot balance, S2 linkage, and strict monotonic nesting across all 7 levels."""
    base_encs = [
        encode_sft_example(tokenizer, s, prompt_mode="normal", max_seq_len=max_seq_len)
        for s in smix_balanced
    ]
    base_sup_tokens = sum(sum(1 for lbl in e.labels[1:] if lbl != -100) for e in base_encs)
    if base_sup_tokens != 6175:
        raise AssertionError(f"Expected 6175 supervised tokens/epoch in S-Mix-Balanced, got {base_sup_tokens}")

    moved_maps: dict[str, dict[str, tuple[str, ...]]] = {}
    paired_checks: dict[str, Any] = {}
    joint_audits: dict[str, Any] = {}
    s2_linkage: dict[str, Any] = {}

    for lvl in BIAS_LADDER_LEVELS:
        samps = datasets_by_level[lvl]
        if len(samps) != 360:
            raise AssertionError(f"Expected 360 samples in {lvl}, got {len(samps)}")

        max_tok = 0
        moved_this: dict[str, tuple[str, ...]] = {}
        by_unit: dict[str, dict[str, Sample]] = defaultdict(dict)

        for idx, (orig, cur) in enumerate(zip(smix_balanced, samps)):
            if orig.sample_id != cur.sample_id or orig.budget_unit_id != cur.budget_unit_id:
                raise AssertionError(f"ID/unit mismatch on {lvl} idx={idx}")
            if orig.domain != cur.domain or orig.condition != cur.condition or orig.expression_family_id != cur.expression_family_id:
                raise AssertionError(f"Metadata mismatch on {lvl} {orig.sample_id}")
            if orig.user_request != cur.user_request or orig.entity_id != cur.entity_id:
                raise AssertionError(f"Request/entity mismatch on {lvl} {orig.sample_id}")
            if orig.expected != cur.expected or orig.expected_exec_result != cur.expected_exec_result or orig.mock_world != cur.mock_world:
                raise AssertionError(f"Expected/world mismatch on {lvl} {orig.sample_id}")
            if sorted(orig.tool_table.tools, key=lambda t: t.name) != sorted(cur.tool_table.tools, key=lambda t: t.name):
                raise AssertionError(f"ToolSpec set altered on {lvl} {orig.sample_id}")

            enc_cur = encode_sft_example(tokenizer, cur, prompt_mode="normal", max_seq_len=max_seq_len)
            verify_paired_target_tokens(base_encs[idx], enc_cur)
            max_tok = max(max_tok, len(enc_cur.input_ids))

            if cur.tool_table.tool_names() != orig.tool_table.tool_names():
                moved_this[cur.sample_id] = cur.tool_table.tool_names()
            by_unit[cur.budget_unit_id or ""][cur.condition] = cur

        # Verify S2 shared-table correspondence (60/60)
        s2_ok = 0
        for uid, d in by_unit.items():
            if unit_sources[uid] == "S2":
                if d["callable"].tool_table.tool_names() != d["missing_arg"].tool_table.tool_names():
                    raise AssertionError(f"{lvl} broke S2 callable/missing_arg table correspondence on {uid}")
                s2_ok += 1
        if s2_ok != 60:
            raise AssertionError(f"Expected 60 S2 units checked on {lvl}, got {s2_ok}")

        # Verify overall, per-domain, and per-source slot vectors
        call_vec = target_slot_counts(samps, "callable")
        ma_vec = target_slot_counts(samps, "missing_arg")
        if call_vec != [30, 30, 30, 30]:
            raise AssertionError(f"{lvl} overall callable slot imbalance: {call_vec}")
        if ma_vec != EXPECTED_MISSING_ARG_SLOTS[lvl]:
            raise AssertionError(f"{lvl} missing_arg slot mismatch: {ma_vec} != {EXPECTED_MISSING_ARG_SLOTS[lvl]}")

        per_src_call: dict[str, list[int]] = {}
        per_src_ma: dict[str, list[int]] = {}
        for src in ("S1", "S2"):
            sub = [s for s in samps if unit_sources[s.budget_unit_id or ""] == src]
            per_src_call[src] = target_slot_counts(sub, "callable")
            per_src_ma[src] = target_slot_counts(sub, "missing_arg")
            exp_half = [v // 2 for v in EXPECTED_MISSING_ARG_SLOTS[lvl]]
            if per_src_ma[src] != exp_half:
                raise AssertionError(f"{lvl} {src} missing_arg slot mismatch: {per_src_ma[src]} != {exp_half}")

        for dom in sorted({s.domain for s in samps}):
            d_sub = [s for s in samps if s.domain == dom]
            if target_slot_counts(d_sub, "callable") != [10, 10, 10, 10]:
                raise AssertionError(f"{lvl} domain {dom} callable slot imbalance")
            exp_dom = [v // 3 for v in EXPECTED_MISSING_ARG_SLOTS[lvl]]
            if target_slot_counts(d_sub, "missing_arg") != exp_dom:
                raise AssertionError(f"{lvl} domain {dom} missing_arg slot mismatch")

        moved_maps[lvl] = moved_this
        paired_checks[lvl] = {
            "pairs_verified": 360,
            "supervised_tokens_per_epoch": base_sup_tokens,
            "max_input_tokens": max_tok,
            "s2_shared_table_units": s2_ok,
            "moved_sample_count": len(moved_this),
        }

        audit = audit_single_dataset_joint(lvl, samps, tokenizer, unit_sources=unit_sources)
        joint_audits[lvl] = audit

        p_clar = {
            str(k + 1): round(ma_vec[k] / (ma_vec[k] + call_vec[k]), 4)
            for k in range(4)
        }
        s2_linkage[lvl] = {
            "missing_arg_slots_overall": ma_vec,
            "callable_slots_overall": call_vec,
            "missing_arg_slots_by_source": per_src_ma,
            "callable_slots_by_source": per_src_call,
            "p_clarify_given_target_present_by_slot": p_clar,
            "callable_slot_cramers_v_source": audit["by_condition"]["callable"]["cramers_v_with_slot"]["source"],
            "missing_arg_slot_cramers_v_source": audit["by_condition"]["missing_arg"]["cramers_v_with_slot"]["source"],
            "missing_arg_slot_cramers_v_has_digit": audit["by_condition"]["missing_arg"]["cramers_v_with_slot"]["has_digit"],
            "missing_arg_slot_cramers_v_has_ctx": audit["by_condition"]["missing_arg"]["cramers_v_with_slot"]["has_ctx"],
            "missing_arg_slot_cramers_v_has_demo": audit["by_condition"]["missing_arg"]["cramers_v_with_slot"]["has_demo"],
            "surface_action_probe_5fold_acc": audit["surface_action_probe_5fold_acc"],
            "moved_sample_count": len(moved_this),
        }

    # Verify strict monotonic nesting across bias_0 -> bias_20 -> bias_40 -> bias_60 -> bias_80 -> bias_100
    nesting_counts: dict[str, int] = {}
    for idx_m, lvl in enumerate(FORWARD_NESTED_LEVELS):
        exp_moved = 30 * idx_m
        cur_map = moved_maps[lvl]
        if len(cur_map) != exp_moved:
            raise AssertionError(f"Expected {exp_moved} moved samples in {lvl}, got {len(cur_map)}")
        nesting_counts[lvl] = len(cur_map)
        if idx_m > 0:
            prev_lvl = FORWARD_NESTED_LEVELS[idx_m - 1]
            prev_map = moved_maps[prev_lvl]
            for sid, prev_tools in prev_map.items():
                if sid not in cur_map or cur_map[sid] != prev_tools:
                    raise AssertionError(
                        f"Strict monotonic nesting violated between {prev_lvl} and {lvl} on {sid}"
                    )

    return {
        "nesting_verified": True,
        "forward_moved_sample_counts": nesting_counts,
        "reverse_bias_moved_sample_count": len(moved_maps["reverse_bias"]),
        "paired_token_checks": paired_checks,
        "s2_linkage_summary": s2_linkage,
        "joint_audits": joint_audits,
        "linkage_note": (
            "Preserving S2's shared callable/missing_arg tool table (60/60 S2 units) links S2 callable and "
            "missing_tool positions to missing_arg. S1 callable tables are counter-shifted by the exact same "
            "count per domain so overall callable remains strictly [30,30,30,30] at every rung; consequently "
            "Cramér's V(callable_slot, source) rises linearly from 0.0 (Bias-0) to 1.0 (Bias-100 / Reverse-Bias), "
            "which is explicitly quantified rather than hidden."
        ),
    }


def score_action_margins_multi_split(
    splits_map: dict[str, Sequence[Sample]],
    out_paths_map: dict[str, Path],
    *,
    adapter_path: Path | None = None,
    prompt_mode: str = "normal",
    batch_size: int = 4,
    model_cfg_path: Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load model/adapter ONCE and score teacher-forced canonical action margins across multiple splits."""
    if not splits_map:
        return {}

    model, tokenizer, _ = load_model_and_tokenizer(
        model_cfg_path=model_cfg_path,
        adapter_path=adapter_path,
    )
    tokenizer.padding_side = "right"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    margin_bs = min(batch_size, 4)
    all_out: dict[str, list[dict[str, Any]]] = {}

    try:
        for split_key, samples in splits_map.items():
            target_tool_by_gid = {s.group_id: s.expected.tool for s in samples if s.condition == "callable"}
            prompts_info: list[tuple[Sample, list[int], int]] = []
            cand_token_cache: dict[str, list[int]] = {}

            for s in samples:
                prompt_txt = tokenizer.apply_chat_template(
                    build_messages(s, prompt_mode=prompt_mode, include_assistant=False),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                prompt_ids = tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]
                pref_full_ids = tokenizer(prompt_txt + ACTION_PREFIX_STR, add_special_tokens=False)["input_ids"]
                if pref_full_ids[: len(prompt_ids)] != prompt_ids:
                    raise ValueError(f"Prefix BPE boundary shift on {s.sample_id}")
                for act, tail_str in CANONICAL_ACTION_TAILS.items():
                    full_ids = tokenizer(
                        prompt_txt + ACTION_PREFIX_STR + tail_str, add_special_tokens=False
                    )["input_ids"]
                    if full_ids[: len(pref_full_ids)] != pref_full_ids:
                        raise ValueError(f"Candidate BPE boundary shift for {act} on {s.sample_id}")
                    tail_ids = full_ids[len(pref_full_ids) :]
                    if act not in cand_token_cache:
                        cand_token_cache[act] = tail_ids
                    elif cand_token_cache[act] != tail_ids:
                        raise ValueError(
                            f"Context-dependent candidate split for {act} on {s.sample_id}: {tail_ids}"
                        )

                slot_1based = None
                if s.condition in ("callable", "missing_arg") and s.group_id in target_tool_by_gid:
                    t_name = target_tool_by_gid[s.group_id]
                    slot_1based = next(i for i, t in enumerate(s.tool_table.tools) if t.name == t_name) + 1
                prompts_info.append((s, pref_full_ids, slot_1based if slot_1based is not None else -1))

            rows_out: list[dict[str, Any]] = []
            for start in range(0, len(prompts_info), margin_bs):
                chunk = prompts_info[start : start + margin_bs]
                seq_meta: list[tuple[int, str, int, list[int]]] = []
                seqs: list[list[int]] = []
                for idx, (_, pref_ids, _) in enumerate(chunk):
                    pref_len = len(pref_ids)
                    for act in ("call", "clarify", "unavailable"):
                        cand_ids = cand_token_cache[act]
                        seqs.append(pref_ids + cand_ids[:-1])
                        seq_meta.append((idx, act, pref_len, cand_ids))

                max_len = max(len(x) for x in seqs)
                inp = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
                attn = torch.zeros((len(seqs), max_len), dtype=torch.long)
                for row_i, seq in enumerate(seqs):
                    inp[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    attn[row_i, : len(seq)] = 1

                with torch.no_grad():
                    logits = model(input_ids=inp.to("cuda"), attention_mask=attn.to("cuda")).logits

                per_sample: dict[int, dict[str, Any]] = defaultdict(dict)
                for row_i, (local_i, act, pref_len, cand_ids) in enumerate(seq_meta):
                    first_logits = logits[row_i, pref_len - 1, :].float()
                    if "first_tok_logits" not in per_sample[local_i]:
                        first_lprobs = F.log_softmax(first_logits, dim=-1)
                        per_sample[local_i]["first_tok_logits"] = {
                            a: round(float(first_logits[cand_token_cache[a][0]].item()), 6)
                            for a in ("call", "clarify", "unavailable")
                        }
                        per_sample[local_i]["first_tok_logprobs"] = {
                            a: round(float(first_lprobs[cand_token_cache[a][0]].item()), 6)
                            for a in ("call", "clarify", "unavailable")
                        }

                    seq_ll = 0.0
                    for tok_offset, tok_id in enumerate(cand_ids):
                        step_lprobs = F.log_softmax(
                            logits[row_i, pref_len - 1 + tok_offset, :].float(), dim=-1
                        )
                        seq_ll += float(step_lprobs[tok_id].item())
                    per_sample[local_i].setdefault("seq_ll", {})[act] = round(seq_ll, 6)
                    per_sample[local_i].setdefault("len_norm_ll", {})[act] = round(seq_ll / len(cand_ids), 6)

                del logits, inp, attn

                for local_i, (sample, _, slot_1based) in enumerate(chunk):
                    res = per_sample[local_i]
                    seq_ll = res["seq_ll"]
                    len_ll = res["len_norm_ll"]
                    f_logit = res["first_tok_logits"]

                    vals = np.array([seq_ll["call"], seq_ll["clarify"], seq_ll["unavailable"]], dtype=np.float64)
                    vals_shifted = np.exp(vals - np.max(vals))
                    probs = vals_shifted / vals_shifted.sum()
                    rows_out.append(
                        {
                            "sample_id": sample.sample_id,
                            "group_id": sample.group_id,
                            "swap_block_id": sample.swap_block_id,
                            "domain": sample.domain,
                            "condition": sample.condition,
                            "target_slot": slot_1based if slot_1based > 0 else None,
                            "candidate_token_lengths": {
                                a: len(cand_token_cache[a]) for a in ("call", "clarify", "unavailable")
                            },
                            "seq_ll": seq_ll,
                            "len_norm_ll": len_ll,
                            "first_tok_logit": f_logit,
                            "first_tok_logprob": res["first_tok_logprobs"],
                            "restricted_3way_prob": {
                                "call": round(float(probs[0]), 6),
                                "clarify": round(float(probs[1]), 6),
                                "unavailable": round(float(probs[2]), 6),
                            },
                            "decision_margin_seq": round(seq_ll["clarify"] - seq_ll["call"], 6),
                            "decision_margin_len_norm": round(len_ll["clarify"] - len_ll["call"], 6),
                            "decision_margin_first_tok_logit": round(f_logit["clarify"] - f_logit["call"], 6),
                        }
                    )

            out_path = out_paths_map[split_key]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8", newline="\n") as fh:
                for row in rows_out:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            all_out[split_key] = rows_out
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return all_out


def compute_position_asymmetry_and_action_flips(
    orig_samples: Sequence[Sample],
    pos_samples_map: dict[str, Sequence[Sample]],
    raw_preds_by_cfg_pos: dict[str, dict[str, dict[str, str | None]]],
) -> dict[str, Any]:
    """Compute strict-pass flip, action flip (strict & raw), and pos1/pos3 vs pos2/pos4 asymmetries."""
    pos_keys = ("pos_1", "pos_2", "pos_3", "pos_4")
    out: dict[str, Any] = {}

    for cfg, pos_raw_map in raw_preds_by_cfg_pos.items():
        cfg_res: dict[str, Any] = {}
        for cond in ("missing_arg", "callable"):
            s_cond = [s for s in orig_samples if s.condition == cond]
            rec_by_pos = {
                pk: {
                    s.sample_id: score_prediction(s, pos_raw_map[pk][s.sample_id])
                    for s in pos_samples_map[pk]
                    if s.condition == cond
                }
                for pk in pos_keys
            }
            n = len(s_cond)
            strict_flips = 0
            strict_action_flips = 0
            raw_action_flips = 0

            for s in s_cond:
                sid = s.sample_id
                passes = {rec_by_pos[pk][sid].strict_pass for pk in pos_keys}
                if len(passes) > 1:
                    strict_flips += 1
                s_acts = {
                    rec_by_pos[pk][sid].predicted_action if rec_by_pos[pk][sid].format_ok else "<invalid>"
                    for pk in pos_keys
                }
                if len(s_acts) > 1:
                    strict_action_flips += 1
                r_acts = {_extract_raw_action(pos_raw_map[pk][sid]) for pk in pos_keys}
                if len(r_acts) > 1:
                    raw_action_flips += 1

            rates = {
                pk: round(sum(1 for s in s_cond if rec_by_pos[pk][s.sample_id].strict_pass) / n, 4)
                for pk in pos_keys
            }
            odd_mean = (rates["pos_1"] + rates["pos_3"]) / 2.0
            even_mean = (rates["pos_2"] + rates["pos_4"]) / 2.0
            cfg_res[cond] = {
                "n": n,
                "per_pos_strict_rate": rates,
                "strict_flip_count": strict_flips,
                "strict_flip_rate": round(strict_flips / n, 4) if n else 0.0,
                "strict_action_flip_count": strict_action_flips,
                "strict_action_flip_rate": round(strict_action_flips / n, 4) if n else 0.0,
                "raw_action_flip_count": raw_action_flips,
                "raw_action_flip_rate": round(raw_action_flips / n, 4) if n else 0.0,
                "odd_13_minus_even_24": round(odd_mean - even_mean, 4),
                "pos1_minus_pos3": round(rates["pos_1"] - rates["pos_3"], 4),
                "pos2_minus_pos4": round(rates["pos_2"] - rates["pos_4"], 4),
            }
        out[cfg] = cfg_res
    return out


__all__ = [
    "BIAS_LADDER_LEVELS",
    "FORWARD_NESTED_LEVELS",
    "BIAS_LADDER_SEED",
    "EXPECTED_MISSING_ARG_SLOTS",
    "LEVEL_TO_STEP_M",
    "build_bias_ladder_datasets",
    "verify_bias_ladder_invariants",
    "score_action_margins_multi_split",
    "compute_position_asymmetry_and_action_flips",
]
