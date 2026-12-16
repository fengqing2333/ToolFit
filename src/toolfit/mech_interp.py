"""Exploratory mechanistic interpretability diagnostics: Attention, 28-Layer Logit Lens, Activation Patching."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from toolfit.infer import load_model_config
from toolfit.position_study import ACTION_PREFIX_STR
from toolfit.prompts import build_messages
from toolfit.schema import Sample

CALL_FIRST_TOK = 6659       # 'call'
CLARIFY_FIRST_TOK = 12821   # 'clar'
UNAVAIL_FIRST_TOK = 359     # 'un'

REGION_KEYS: tuple[str, ...] = (
    "system_prompt",
    "user_request_non_num",
    "distractor_number",
    "real_entity",
    "target_tool_name",
    "target_tool_desc",
    "distractor_tools",
    "action_prefix",
)

SLOT_KEYS: tuple[str, ...] = (
    "slot_1_tool",
    "slot_2_tool",
    "slot_3_tool",
    "slot_4_tool",
)

LAYER_BANDS: dict[str, tuple[int, int]] = {
    "early": (0, 9),   # layers 0..8
    "mid": (9, 19),    # layers 9..18
    "late": (19, 28),  # layers 19..27
    "all": (0, 28),    # layers 0..27
}


def _tokens_overlapping_span(
    offsets: Sequence[tuple[int, int]],
    start_char: int,
    end_char: int,
) -> list[int]:
    return [
        idx
        for idx, (a, b) in enumerate(offsets)
        if b > a and b > start_char and a < end_char
    ]


def locate_prompt_region_spans(
    tokenizer: Any,
    sample: Sample,
    target_tool_name: str,
    *,
    prompt_mode: str = "normal",
) -> dict[str, Any]:
    """Map semantic prompt regions and tool slots to exact token indices via offset_mapping."""
    prompt_txt = tokenizer.apply_chat_template(
        build_messages(sample, prompt_mode=prompt_mode, include_assistant=False),
        tokenize=False,
        add_generation_prompt=True,
    )
    full_txt = prompt_txt + ACTION_PREFIX_STR
    enc = tokenizer(full_txt, add_special_tokens=False, return_offsets_mapping=True)
    input_ids: list[int] = list(enc["input_ids"])
    offsets: list[tuple[int, int]] = [tuple(x) for x in enc["offset_mapping"]]
    dec_pos = len(input_ids) - 1

    user_marker = "<|im_start|>user\n"
    asst_marker = "<|im_start|>assistant\n"
    user_start = full_txt.find(user_marker)
    asst_start = full_txt.rfind(asst_marker)
    if user_start == -1 or asst_start == -1:
        raise ValueError(f"Chat markers not found on {sample.sample_id}")

    # 1. System prompt
    sys_toks = _tokens_overlapping_span(offsets, 0, user_start)

    # 2. User request (split into real_entity, distractor_number, user_request_non_num)
    req_char_start = full_txt.find(sample.user_request, user_start, asst_start)
    if req_char_start == -1:
        raise ValueError(f"user_request not found inside prompt for {sample.sample_id}")
    req_char_end = req_char_start + len(sample.user_request)
    req_all_toks = _tokens_overlapping_span(offsets, req_char_start, req_char_end)

    real_ent_toks: list[int] = []
    ent_char_span: tuple[int, int] | None = None
    if sample.condition == "callable" and sample.entity_id:
        e_idx = sample.user_request.find(sample.entity_id)
        if e_idx != -1:
            ent_char_span = (req_char_start + e_idx, req_char_start + e_idx + len(sample.entity_id))
            real_ent_toks = _tokens_overlapping_span(offsets, ent_char_span[0], ent_char_span[1])

    dist_num_toks_set: set[int] = set()
    for m in re.finditer(r"\d+", sample.user_request):
        ms, me = req_char_start + m.start(), req_char_start + m.end()
        if ent_char_span is not None and (me > ent_char_span[0] and ms < ent_char_span[1]):
            continue
        dist_num_toks_set.update(_tokens_overlapping_span(offsets, ms, me))
    dist_num_toks = sorted(dist_num_toks_set)

    special_req = set(real_ent_toks) | dist_num_toks_set
    req_non_num_toks = [t for t in req_all_toks if t not in special_req]

    # 3. 4 Tool JSON lines (slots 1..4, target_tool_name, target_tool_desc, distractor_tools)
    tool_dicts = sample.tool_table.to_prompt_list()
    slot_spans: dict[str, list[int]] = {}
    target_name_toks: list[int] = []
    target_desc_toks: list[int] = []
    distractor_toks: list[int] = []

    search_cursor = req_char_end
    for idx, t_dict in enumerate(tool_dicts):
        line_str = json.dumps(t_dict, ensure_ascii=False)
        t_start = full_txt.find(line_str, search_cursor, asst_start)
        if t_start == -1:
            raise ValueError(f"Tool line {t_dict['name']!r} not found on {sample.sample_id}")
        t_end = t_start + len(line_str)
        search_cursor = t_end

        t_all = _tokens_overlapping_span(offsets, t_start, t_end)
        slot_spans[f"slot_{idx + 1}_tool"] = t_all

        if t_dict["name"] == target_tool_name:
            name_frag = f'"name": "{t_dict["name"]}"'
            n_start = full_txt.find(name_frag, t_start, t_end)
            if n_start == -1:
                raise ValueError(f"Tool name fragment not found on {sample.sample_id}")
            n_end = n_start + len(name_frag)
            target_name_toks = _tokens_overlapping_span(offsets, n_start, n_end)
            name_set = set(target_name_toks)
            target_desc_toks = [t for t in t_all if t not in name_set]
        else:
            distractor_toks.extend(t_all)

    # 4. Action prefix (assistant turn header + '{"action": "')
    action_pref_toks = _tokens_overlapping_span(offsets, asst_start, len(full_txt))

    regions = {
        "system_prompt": sys_toks,
        "user_request_non_num": req_non_num_toks,
        "distractor_number": dist_num_toks,
        "real_entity": real_ent_toks,
        "target_tool_name": target_name_toks,
        "target_tool_desc": target_desc_toks,
        "distractor_tools": sorted(set(distractor_toks)),
        "action_prefix": action_pref_toks,
    }
    for req_k in ("system_prompt", "user_request_non_num", "target_tool_name", "target_tool_desc", "distractor_tools", "action_prefix"):
        if not regions[req_k]:
            raise AssertionError(f"Empty required region {req_k!r} on {sample.sample_id}")
    for sk in SLOT_KEYS:
        if not slot_spans[sk]:
            raise AssertionError(f"Empty slot span {sk!r} on {sample.sample_id}")

    return {
        "input_ids": input_ids,
        "dec_pos": dec_pos,
        "regions": regions,
        "slots": slot_spans,
        "has_distractor_num": len(dist_num_toks) > 0,
        "has_real_entity": len(real_ent_toks) > 0,
    }


def load_eager_model_for_interp(
    adapter_path: Path | None = None,
    model_cfg_path: Path | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load pinned Qwen2.5 model offline in BF16 with eager attention for attention & hook inspection."""
    cfg = load_model_config(model_cfg_path)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_id"], revision=cfg["revision"], local_files_only=True
    )
    base = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"],
        revision=cfg["revision"],
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="cuda",
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, str(adapter_path)) if adapter_path is not None else base
    model.eval()
    return model, tokenizer, cfg


def _get_transformer_parts(model: Any) -> tuple[Any, Any, Any]:
    inner = model.base_model.model if hasattr(model, "base_model") and hasattr(model.base_model, "model") else model
    return inner.model.layers, inner.model.norm, inner.lm_head


def _analyze_single_forward(
    model: Any,
    final_norm: Any,
    lm_head: Any,
    span_info: dict[str, Any],
) -> dict[str, Any]:
    """Run one eager forward pass to extract dec_pos region/slot attention + 29-layer Logit Lens."""
    inp = torch.tensor([span_info["input_ids"]], dtype=torch.long, device="cuda")
    dec_pos = int(span_info["dec_pos"])

    with torch.no_grad():
        outputs = model(
            input_ids=inp,
            use_cache=False,
            output_attentions=True,
            output_hidden_states=True,
        )

    # 1. Attention at dec_pos averaged across heads per layer -> [28, seq_len]
    # outputs.attentions is tuple of 28 tensors of shape [1, num_heads, seq_len, seq_len]
    layer_attn_vecs = [
        att[0, :, dec_pos, :].float().mean(dim=0).cpu().numpy()
        for att in outputs.attentions
    ]
    attn_mat = np.stack(layer_attn_vecs, axis=0)  # (28, seq_len)

    region_attn: dict[str, dict[str, float]] = {}
    for band_name, (l0, l1) in LAYER_BANDS.items():
        band_vec = attn_mat[l0:l1].mean(axis=0)
        b_dict: dict[str, float] = {}
        for rk in REGION_KEYS:
            idxs = span_info["regions"][rk]
            b_dict[rk] = round(float(band_vec[idxs].sum()), 6) if idxs else 0.0
        for sk in SLOT_KEYS:
            idxs = span_info["slots"][sk]
            b_dict[sk] = round(float(band_vec[idxs].sum()), 6) if idxs else 0.0
        region_attn[band_name] = b_dict

    # 2. 29-layer Logit Lens (0 = embedding output, 1..27 = pre-norm decoder layers 0..26, 28 = post-norm final)
    ll_margins: list[float] = []
    ll_call: list[float] = []
    ll_clarify: list[float] = []
    ll_unavail: list[float] = []
    last_idx = len(outputs.hidden_states) - 1
    with torch.no_grad():
        for idx_h, h_layer in enumerate(outputs.hidden_states):
            h_vec = h_layer[0, dec_pos, :]
            normed = h_vec if idx_h == last_idx else final_norm(h_vec)
            proj = lm_head(normed).float()
            zc = float(proj[CALL_FIRST_TOK].item())
            zcl = float(proj[CLARIFY_FIRST_TOK].item())
            zu = float(proj[UNAVAIL_FIRST_TOK].item())
            ll_call.append(round(zc, 5))
            ll_clarify.append(round(zcl, 5))
            ll_unavail.append(round(zu, 5))
            ll_margins.append(round(zcl - zc, 5))

    final_logits = outputs.logits[0, dec_pos, :].float()
    final_margin = round(
        float(final_logits[CLARIFY_FIRST_TOK].item() - final_logits[CALL_FIRST_TOK].item()), 5
    )
    if abs(ll_margins[-1] - final_margin) > 1e-2:
        raise AssertionError(
            f"Final Logit Lens mismatch vs model logits: {ll_margins[-1]} vs {final_margin}"
        )

    del outputs, inp
    return {
        "dec_pos": dec_pos,
        "region_attn": region_attn,
        "logit_lens_margin": ll_margins,
        "logit_lens_call": ll_call,
        "logit_lens_clarify": ll_clarify,
        "logit_lens_unavail": ll_unavail,
        "final_model_margin": final_margin,
    }


def extract_attention_and_logit_lens(
    adapter_path: Path | None,
    samples_pos1: Sequence[Sample],
    samples_pos2: Sequence[Sample],
    target_tool_by_gid: dict[str, str],
    out_jsonl: Path,
) -> list[dict[str, Any]]:
    """Load model once and extract paired (pos_1, pos_2) Attention + 28-layer Logit Lens."""
    model, tokenizer, _ = load_eager_model_for_interp(adapter_path=adapter_path)
    _, final_norm, lm_head = _get_transformer_parts(model)
    rows: list[dict[str, Any]] = []
    try:
        for s1, s2 in zip(samples_pos1, samples_pos2):
            assert s1.sample_id == s2.sample_id
            tgt = target_tool_by_gid[s1.group_id]
            sp1 = locate_prompt_region_spans(tokenizer, s1, tgt)
            sp2 = locate_prompt_region_spans(tokenizer, s2, tgt)
            res1 = _analyze_single_forward(model, final_norm, lm_head, sp1)
            res2 = _analyze_single_forward(model, final_norm, lm_head, sp2)
            rows.append(
                {
                    "sample_id": s1.sample_id,
                    "group_id": s1.group_id,
                    "domain": s1.domain,
                    "condition": s1.condition,
                    "target_tool": tgt,
                    "has_distractor_num": sp1["has_distractor_num"],
                    "has_real_entity": sp1["has_real_entity"],
                    "pos_1": res1,
                    "pos_2": res2,
                }
            )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def run_residual_activation_patching(
    adapter_path: Path | None,
    samples_pos1: Sequence[Sample],
    samples_pos2: Sequence[Sample],
    target_tool_by_gid: dict[str, str],
    out_jsonl: Path,
    *,
    seed: int = 2026350,
) -> list[dict[str, Any]]:
    """Run targeted dec_pos residual-stream patching (pos_2 -> pos_1) across all 28 layers + 2 controls."""
    model, tokenizer, _ = load_eager_model_for_interp(adapter_path=adapter_path)
    layers, _, _ = _get_transformer_parts(model)
    num_layers = len(layers)
    n = len(samples_pos1)

    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)

    def _margin_from_logits(logits: torch.Tensor, dec_pos: int) -> float:
        fl = logits[0, dec_pos, :].float()
        return float((fl[CLARIFY_FIRST_TOK] - fl[CALL_FIRST_TOK]).item())

    def _make_patch_hook(dec_pos_tgt: int, patch_vec: torch.Tensor):
        def _hook(_mod: Any, _inp: Any, output: Any) -> Any:
            if isinstance(output, tuple):
                h = output[0].clone()
                h[:, dec_pos_tgt, :] = patch_vec.to(dtype=h.dtype, device=h.device)
                return (h, *output[1:])
            h = output.clone()
            h[:, dec_pos_tgt, :] = patch_vec.to(dtype=h.dtype, device=h.device)
            return h

        return _hook

    rows: list[dict[str, Any]] = []
    try:
        # Step 1: Precompute clean (pos_2) residual vectors & margins and corrupted (pos_1) inputs & margins
        clean_res_all: list[list[torch.Tensor]] = []
        clean_margins: list[float] = []
        corr_inps: list[torch.Tensor] = []
        corr_dec_pos: list[int] = []
        corr_margins: list[float] = []

        for s1, s2 in zip(samples_pos1, samples_pos2):
            tgt = target_tool_by_gid[s1.group_id]
            sp1 = locate_prompt_region_spans(tokenizer, s1, tgt)
            sp2 = locate_prompt_region_spans(tokenizer, s2, tgt)

            inp2 = torch.tensor([sp2["input_ids"]], dtype=torch.long, device="cuda")
            dec2 = int(sp2["dec_pos"])
            res_vecs: list[torch.Tensor | None] = [None] * num_layers

            def _make_capture_hook(layer_idx: int):
                def _cap(_mod: Any, _inp: Any, output: Any) -> None:
                    h_out = output[0] if isinstance(output, tuple) else output
                    res_vecs[layer_idx] = h_out[0, dec2, :].detach().clone()

                return _cap

            cap_handles = [
                layers[ell].register_forward_hook(_make_capture_hook(ell))
                for ell in range(num_layers)
            ]
            try:
                with torch.no_grad():
                    out2 = model(input_ids=inp2, use_cache=False)
                m_clean = _margin_from_logits(out2.logits, dec2)
                del out2
            finally:
                for h in cap_handles:
                    h.remove()
            del inp2
            clean_res_all.append([v for v in res_vecs if v is not None])
            assert len(clean_res_all[-1]) == num_layers
            clean_margins.append(m_clean)

            inp1 = torch.tensor([sp1["input_ids"]], dtype=torch.long, device="cuda")
            dec1 = int(sp1["dec_pos"])
            with torch.no_grad():
                out1 = model(input_ids=inp1, use_cache=False)
            m_corr = _margin_from_logits(out1.logits, dec1)
            corr_inps.append(inp1)
            corr_dec_pos.append(dec1)
            corr_margins.append(m_corr)
            del out1

        # Step 2: Patch every single layer 0..27 + 3 cumulative blocks (early/mid/late)
        block_ranges = (("early", range(0, 9)), ("mid", range(9, 19)), ("late", range(19, 28)))

        for i in range(n):
            s1 = samples_pos1[i]
            inp1 = corr_inps[i]
            dec1 = corr_dec_pos[i]
            m_clean = clean_margins[i]
            m_corr = corr_margins[i]
            denom = m_clean - m_corr
            other_i = (i + 1) % n

            def _run_patched_layers(layer_vecs: list[tuple[int, torch.Tensor]]) -> tuple[float, float | None, bool]:
                handles = [
                    layers[ell].register_forward_hook(_make_patch_hook(dec1, vec))
                    for ell, vec in layer_vecs
                ]
                try:
                    with torch.no_grad():
                        out_p = model(input_ids=inp1, use_cache=False)
                    m_p = _margin_from_logits(out_p.logits, dec1)
                    del out_p
                finally:
                    for h in handles:
                        h.remove()
                re_val = round((m_p - m_corr) / denom, 5) if abs(denom) > 1e-4 else None
                return round(m_p, 5), re_val, bool(m_p > 0.0)

            per_layer: dict[str, list[dict[str, Any]]] = {
                "paired_pos2_patch": [],
                "cross_sample_pos2_control": [],
                "random_norm_matched_control": [],
            }
            for ell in range(num_layers):
                v_clean = clean_res_all[i][ell]
                v_other = clean_res_all[other_i][ell]
                v_rand = torch.randn(v_clean.shape, generator=gen, device="cuda", dtype=torch.float32)
                v_rand = (v_rand / v_rand.norm().clamp_min(1e-8)) * v_clean.float().norm()
                v_rand = v_rand.to(dtype=v_clean.dtype)

                for cname, vec in (
                    ("paired_pos2_patch", v_clean),
                    ("cross_sample_pos2_control", v_other),
                    ("random_norm_matched_control", v_rand),
                ):
                    mp, re_v, flip_ok = _run_patched_layers([(ell, vec)])
                    per_layer[cname].append(
                        {"layer": ell, "patched_margin": mp, "restoration_effect": re_v, "flipped_to_clarify": flip_ok}
                    )

            blocks: dict[str, dict[str, Any]] = {"paired_pos2_patch": {}, "cross_sample_pos2_control": {}}
            for bname, l_rng in block_ranges:
                mp, re_v, flip_ok = _run_patched_layers([(ell, clean_res_all[i][ell]) for ell in l_rng])
                blocks["paired_pos2_patch"][bname] = {
                    "patched_margin": mp, "restoration_effect": re_v, "flipped_to_clarify": flip_ok
                }
                mp_o, re_o, flip_o = _run_patched_layers([(ell, clean_res_all[other_i][ell]) for ell in l_rng])
                blocks["cross_sample_pos2_control"][bname] = {
                    "patched_margin": mp_o, "restoration_effect": re_o, "flipped_to_clarify": flip_o
                }

            rows.append(
                {
                    "sample_id": s1.sample_id,
                    "group_id": s1.group_id,
                    "domain": s1.domain,
                    "m_clean_pos2": round(m_clean, 5),
                    "m_corr_pos1": round(m_corr, 5),
                    "margin_gap_pos2_minus_pos1": round(denom, 5),
                    "per_layer": per_layer,
                    "blocks": blocks,
                }
            )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


__all__ = [
    "CALL_FIRST_TOK",
    "CLARIFY_FIRST_TOK",
    "UNAVAIL_FIRST_TOK",
    "REGION_KEYS",
    "SLOT_KEYS",
    "LAYER_BANDS",
    "locate_prompt_region_spans",
    "load_eager_model_for_interp",
    "extract_attention_and_logit_lens",
    "run_residual_activation_patching",
]
