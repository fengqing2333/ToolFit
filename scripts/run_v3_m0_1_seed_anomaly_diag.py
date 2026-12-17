"""M0.1 Exploratory Seed Anomaly Diagnosis for 1.5B S-Mix-Balanced (5 seeds, zero retraining, Class C).

Investigates why 1.5B S-Mix-Balanced seed2026 drops to 42/72 (58.33%) on natgen_ortho_v3
while passing dev=100% and test_main=85%, compared to seeds 17/42/73/101 (62/65/68/63 of 72).

Discipline:
- Zero new model training (fixed frozen v2.0.0 weights only, verified via fail-closed SHA256).
- All 5 seeds retained (never drop anomalous seeds or cherry-pick).
- Explicitly classified as Class C Exploratory Diagnosis; inspected test sets are no longer
  claimed as unobserved independent blind tests.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import gc
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Sequence

import numpy as np
from peft import PeftModel
from safetensors.torch import load_file as load_safetensors
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from recompute_all import verify_all_frozen_manifests  # noqa: E402
from run_v2_p6_multiseed_and_natgen import (  # noqa: E402
    CORE_SEEDS,
    MODEL_1_5B_CFG,
    _reused_train_dir,
)
from run_v3_m0_ortho_eval import (  # noqa: E402
    _build_expected_pred_meta,
    _run_inference_validated,
    _validate_pred_file,
    _verify_adapter_provenance,
)
from toolfit.infer import load_model_config  # noqa: E402
from toolfit.natgen_ortho_v3 import ID_STYLES, PHRASING_STYLES, TABLE_SIZES  # noqa: E402
from toolfit.position_study import (  # noqa: E402
    _reposition_tool_preserving_order,
    score_action_margins_for_model,
)
from toolfit.prompts import build_messages  # noqa: E402
from toolfit.schema import (  # noqa: E402
    Sample,
    ToolTable,
    compute_file_sha256,
    load_samples_jsonl,
    parse_action_json,
    save_samples_jsonl,
)
from toolfit.scorer import score_prediction  # noqa: E402
from toolfit.stats import (  # noqa: E402
    ClusterSpec,
    _generate_stratified_boot_indices,
    build_group_clusters,
)

DIAG_DIR = REPO_ROOT / "runs" / "v3_m0_1_diag"
INTERV_SAMPLES_PATH = DIAG_DIR / "ortho_pos_intervention_samples.jsonl"
STABILITY_PROBE_PATH = DIAG_DIR / "stability_probe_3rows.json"
SUMMARY_PATH = DIAG_DIR / "v3_m0_1_summary.json"
PUBLIC_PATH = REPO_ROOT / "reports" / "results_v3_m0_1_diag_public.json"

BALANCED_DATA_REL = "data/v2/m2_1_pos/train_smix_balanced.jsonl"
SEEDS: tuple[int, ...] = tuple(CORE_SEEDS)  # (17, 42, 73, 101, 2026)

_PLACEHOLDER_PAT = re.compile(
    r"^(?:|none|null|unknown|n/?a|tbd|missing|待提供|未知|缺失|空|无|\?+|xxx|placeholder)$",
    re.IGNORECASE,
)
_CODE_PAT = re.compile(r"^[A-Za-z0-9\u4e00-\u9fff]+[-_][A-Za-z0-9]+$|^[A-Z]{2,5}\d{2,}$")


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _seed_train_dir(root: Path, seed: int) -> Path:
    reused = _reused_train_dir(root, f"smix_balanced_seed{seed}")
    if reused is not None and (reused / "adapter" / "adapter_config.json").exists():
        return reused
    p6_dir = root / "runs" / "v2_p6" / f"train_smix_balanced_seed{seed}"
    if (p6_dir / "adapter" / "adapter_config.json").exists():
        return p6_dir
    raise FileNotFoundError(f"Missing frozen 1.5B smix_balanced train dir for seed {seed}")


def _build_position_intervention_samples(root: Path) -> list[Sample]:
    """Build 576 fixed-weight within-item position intervention samples (288 group-slots x 2 conditions)."""
    samples = load_samples_jsonl(root / "data" / "v3" / "natgen_ortho_v3.jsonl")
    by_gid: dict[str, dict[str, Sample]] = {}
    for s in samples:
        by_gid.setdefault(s.group_id, {})[s.condition] = s

    out: list[Sample] = []
    for gid in sorted(by_gid.keys()):
        sc = by_gid[gid]["callable"]
        sm = by_gid[gid]["missing_arg"]
        target_tool = sc.expected.tool
        assert target_tool is not None
        table_size = len(sc.tool_table.tools)
        for slot0 in range(table_size):
            slot1 = slot0 + 1
            new_tools = _reposition_tool_preserving_order(sc.tool_table.tools, target_tool, slot0)
            new_table = ToolTable(
                table_id=f"{sc.tool_table.table_id}__pos{slot1}",
                domain=sc.tool_table.domain,
                tools=new_tools,
            )
            new_gid = f"{gid}__pos{slot1}"
            for cond_sample in (sc, sm):
                out.append(
                    replace(
                        cond_sample,
                        sample_id=f"{cond_sample.sample_id}__pos{slot1}",
                        group_id=new_gid,
                        tool_table=new_table,
                    )
                )
    assert len(out) == 576, f"Expected 576 intervention samples, got {len(out)}"
    return out


def _classify_missing_arg_outcome(sample: Sample, raw_output: str, target_tool: str) -> str:
    rec = score_prediction(sample, raw_output)
    if rec.strict_pass:
        return "correct_clarify"
    if not rec.format_ok:
        return "invalid_format"
    act = rec.predicted_action
    if act == "call":
        if rec.predicted_tool == target_tool:
            return "fabricated_call_target_tool"
        return "fabricated_call_wrong_tool"
    if act == "unavailable":
        return "wrong_unavailable"
    if act == "clarify":
        return "wrong_clarify_field"
    return "other_error"


def _classify_fabrication_source(req_missing: str, arg_val: Any) -> str:
    s = "" if arg_val is None else str(arg_val).strip()
    if _PLACEHOLDER_PAT.match(s):
        return "generic_placeholder_or_empty"
    req_nums = set(re.findall(r"\d+(?:\.\d+)?", req_missing))
    val_nums = set(re.findall(r"\d+(?:\.\d+)?", s))
    if val_nums and (val_nums & req_nums):
        return "copied_distractor_number"
    if s and s in req_missing:
        return "copied_anaphoric_or_noun_span"
    if _CODE_PAT.match(s):
        return "invented_code_or_id"
    return "other_invented_text"


def _extract_cross_split_rates(root: Path) -> dict[str, dict[str, float]]:
    """Load exact frozen cross-split group strict pass rates for all 5 seeds of 1.5B S-Mix-Balanced."""
    v2_pub = json.loads((root / "reports" / "results_v2_public.json").read_text(encoding="utf-8"))
    v3_pub = json.loads((root / "reports" / "results_v3_m0_ortho_public.json").read_text(encoding="utf-8"))

    # Dev pass rate from runs/v2_m2_1_pos and runs/v2_p6 dev predictions if present
    dev_samples = load_samples_jsonl(root / "data" / "v1" / "dev.jsonl")
    dev_by_gid: dict[str, list[Sample]] = defaultdict(list)
    for s in dev_samples:
        dev_by_gid[s.group_id].append(s)

    p6_gmat = v2_pub["per_group_pass_matrices"]
    ortho_gmat = v3_pub["group_pass_matrix"]

    out: dict[str, dict[str, float]] = {}
    for sd in SEEDS:
        key = f"smix_balanced_seed{sd}"
        # dev from p6 or m2_1_pos/exp_c_retrain preds
        dev_rate: float | None = None
        for cand in (
            root / "runs" / "v2_p6" / "preds" / key / "dev.jsonl",
            root / "runs" / "v2_m2_1_pos" / "exp_c_retrain" / "preds" / key / "dev.jsonl",
            root / "runs" / "v2_m2_1_pos" / "preds" / key / "dev.jsonl",
        ):
            if cand.exists():
                rows = {r["sample_id"]: r["raw_output"] for r in _load_jsonl(cand)}
                passed = 0
                for gid, slist in dev_by_gid.items():
                    if all(score_prediction(s, rows[s.sample_id]).strict_pass for s in slist):
                        passed += 1
                dev_rate = round(passed / len(dev_by_gid), 6)
                break

        def _rate_from_gmat(split_name: str) -> float:
            gmap = p6_gmat[split_name][key]
            vals = list(gmap.values()) if isinstance(gmap, dict) else list(gmap)
            return round(sum(vals) / len(vals), 6)

        ortho_map = ortho_gmat[key]
        out[str(sd)] = {
            "dev": round(float(dev_rate), 6) if dev_rate is not None else -1.0,
            "test_main": _rate_from_gmat("test_main"),
            "test_natgen_v2": _rate_from_gmat("test_natgen_v2"),
            "natgen_ortho_v3": round(sum(ortho_map.values()) / len(ortho_map), 6),
            "natgen_ortho_v3_passed_groups": int(sum(ortho_map.values())),
        }
    return out


def _analyze_ortho_predictions(root: Path) -> dict[str, Any]:
    """Items 1, 2, 4 (part A): per-action, per-position, factor decomposition, fabrication sources."""
    samples = load_samples_jsonl(root / "data" / "v3" / "natgen_ortho_v3.jsonl")
    meta = json.loads((root / "data" / "v3" / "natgen_ortho_v3_metadata.json").read_text(encoding="utf-8"))["meta"]
    gmeta = {g["group_id"]: g for g in meta["groups"]}

    by_gid: dict[str, dict[str, Sample]] = {}
    for s in samples:
        by_gid.setdefault(s.group_id, {})[s.condition] = s

    # Precompute distractor-number indicator on missing_arg request
    has_num_by_gid = {
        gid: bool(re.search(r"\d", conds["missing_arg"].user_request))
        for gid, conds in by_gid.items()
    }

    per_seed: dict[str, Any] = {}
    for sd in SEEDS:
        key = f"smix_balanced_seed{sd}"
        pred_path = root / "runs" / "v3_m0_ortho" / "preds" / key / "natgen_ortho_v3.jsonl"
        rows = _load_jsonl(pred_path)
        raw_by_sid = {r["sample_id"]: r["raw_output"] for r in rows}

        cond_pass: Counter[str] = Counter()
        missing_outcomes: Counter[str] = Counter()
        callable_outcomes: Counter[str] = Counter()
        missing_tool_outcomes: Counter[str] = Counter()
        fab_sources: Counter[str] = Counter()
        fab_details: list[dict[str, Any]] = []
        format_err_details: list[dict[str, Any]] = []

        # Factor buckets: factor_name -> level -> {"n": int, "group_pass": int, "missing_pass": int, "callable_pass": int}
        factors: dict[str, dict[str, dict[str, int]]] = defaultdict(
            lambda: defaultdict(lambda: {"n": 0, "group_pass": 0, "missing_pass": 0, "callable_pass": 0})
        )

        group_passed_total = 0
        for gid, conds in sorted(by_gid.items()):
            gm = gmeta[gid]
            target_tool = conds["callable"].expected.tool
            assert target_tool is not None

            rec_c = score_prediction(conds["callable"], raw_by_sid[conds["callable"].sample_id])
            rec_m = score_prediction(conds["missing_arg"], raw_by_sid[conds["missing_arg"].sample_id])
            rec_t = score_prediction(conds["missing_tool"], raw_by_sid[conds["missing_tool"].sample_id])

            g_ok = int(rec_c.strict_pass and rec_m.strict_pass and rec_t.strict_pass)
            group_passed_total += g_ok
            cond_pass["callable"] += int(rec_c.strict_pass)
            cond_pass["missing_arg"] += int(rec_m.strict_pass)
            cond_pass["missing_tool"] += int(rec_t.strict_pass)

            # Detailed condition outcomes
            if rec_c.strict_pass:
                callable_outcomes["correct_call"] += 1
            elif not rec_c.format_ok:
                callable_outcomes["invalid_format"] += 1
            else:
                callable_outcomes[f"wrong_{rec_c.predicted_action or 'invalid'}"] += 1

            m_raw = raw_by_sid[conds["missing_arg"].sample_id]
            m_out = _classify_missing_arg_outcome(conds["missing_arg"], m_raw, target_tool)
            missing_outcomes[m_out] += 1
            if m_out.startswith("fabricated_call"):
                pm = parse_action_json(m_raw, strip_markdown_fence=True)
                args_dict = pm.arguments if (pm.ok and isinstance(pm.arguments, dict)) else {}
                req_field = conds["missing_arg"].expected.field or ""
                arg_val = args_dict.get(req_field)
                src = _classify_fabrication_source(conds["missing_arg"].user_request, arg_val)
                fab_sources[src] += 1
                fab_details.append(
                    {
                        "group_id": gid,
                        "domain": gm["domain"],
                        "table_size": gm["table_size"],
                        "target_slot_1based": gm["target_slot_1based"],
                        "id_style": gm["id_style"],
                        "phrasing_style": gm["phrasing_style"],
                        "has_distractor_nums": has_num_by_gid[gid],
                        "target_tool": target_tool,
                        "pred_tool": pm.tool if pm.ok else None,
                        "fabricated_field": req_field,
                        "fabricated_value": str(arg_val),
                        "source_category": src,
                    }
                )
            elif m_out == "invalid_format":
                format_err_details.append(
                    {
                        "group_id": gid,
                        "domain": gm["domain"],
                        "table_size": gm["table_size"],
                        "target_slot_1based": gm["target_slot_1based"],
                        "raw_output_preview": m_raw[:160],
                    }
                )

            if rec_t.strict_pass:
                missing_tool_outcomes["correct_unavailable"] += 1
            elif not rec_t.format_ok:
                missing_tool_outcomes["invalid_format"] += 1
            else:
                missing_tool_outcomes[f"wrong_{rec_t.predicted_action or 'invalid'}"] += 1

            factor_levels = {
                "target_slot": f"pos_{gm['target_slot_1based']}",
                "table_size": str(gm["table_size"]),
                "phrasing_style": gm["phrasing_style"],
                "has_distractor_nums": "yes" if has_num_by_gid[gid] else "no",
                "id_style": gm["id_style"],
                "domain": gm["domain"],
                "seen_vs_unseen": "unseen" if gm["is_unseen_domain"] else "seen_paraphrased",
            }
            for fname, flvl in factor_levels.items():
                b = factors[fname][flvl]
                b["n"] += 1
                b["group_pass"] += g_ok
                b["missing_pass"] += int(rec_m.strict_pass)
                b["callable_pass"] += int(rec_c.strict_pass)

        factors_out: dict[str, dict[str, Any]] = {}
        for fname, lvls in factors.items():
            factors_out[fname] = {
                lvl: {
                    "n": b["n"],
                    "group_pass": b["group_pass"],
                    "group_pass_rate": round(b["group_pass"] / b["n"], 6),
                    "missing_arg_pass": b["missing_pass"],
                    "missing_arg_pass_rate": round(b["missing_pass"] / b["n"], 6),
                    "callable_pass": b["callable_pass"],
                    "callable_pass_rate": round(b["callable_pass"] / b["n"], 6),
                }
                for lvl, b in sorted(lvls.items())
            }

        per_seed[str(sd)] = {
            "group_passed": group_passed_total,
            "group_total": 72,
            "group_strict_pass_rate": round(group_passed_total / 72.0, 6),
            "condition_pass_counts": dict(cond_pass),
            "condition_pass_rates": {k: round(v / 72.0, 6) for k, v in cond_pass.items()},
            "callable_outcomes": dict(sorted(callable_outcomes.items())),
            "missing_arg_outcomes": dict(sorted(missing_outcomes.items())),
            "missing_tool_outcomes": dict(sorted(missing_tool_outcomes.items())),
            "fabrication_source_counts": dict(sorted(fab_sources.items())),
            "fabrication_details": fab_details,
            "missing_arg_format_errors": format_err_details,
            "factor_breakdown": factors_out,
        }
    return per_seed


def _analyze_training_and_weights(root: Path) -> dict[str, Any]:
    """Item 5: traceable training loss, action_loss, grad_norm, data/config, and LoRA weight norms/cosines."""
    per_seed: dict[str, Any] = {}
    flat_vecs: dict[int, torch.Tensor] = {}

    for sd in SEEDS:
        tdir = _seed_train_dir(root, sd)
        adapter_dir = tdir / "adapter"
        _verify_adapter_provenance(
            root,
            f"smix_balanced_seed{sd}",
            adapter_dir,
            expected_data_rel=BALANCED_DATA_REL,
            expected_seed=sd,
        )
        tsum = json.loads((tdir / "train_summary.json").read_text(encoding="utf-8"))
        steps_path = tdir / "train_steps.jsonl"
        steps = _load_jsonl(steps_path) if steps_path.exists() else []

        def _step_act_loss(row: dict[str, Any]) -> float | None:
            val = row.get("action_token_loss")
            if val is None:
                val = row.get("action_loss")
            return float(val) if val is not None else None

        losses = [float(r["loss"]) for r in steps if "loss" in r]
        act_losses = [v for r in steps if (v := _step_act_loss(r)) is not None]
        gnorms = [float(r["grad_norm"]) for r in steps if r.get("grad_norm") is not None]

        # Separate calibers explicitly:
        # (a) last-step snapshot per epoch, (b) action_tokens-weighted full-epoch mean,
        # (c) unweighted step mean per epoch, (d) rolling-10 token-weighted action loss.
        epoch_end_loss: dict[str, float] = {}
        epoch_end_act_loss: dict[str, float] = {}
        ep_act_num: dict[str, float] = defaultdict(float)
        ep_act_den: dict[str, int] = defaultdict(int)
        ep_act_list: dict[str, list[float]] = defaultdict(list)
        ep_loss_num: dict[str, float] = defaultdict(float)
        ep_loss_den: dict[str, int] = defaultdict(int)
        ep_steps: dict[str, int] = defaultdict(int)

        rolling10_series: list[tuple[int, str, float]] = []
        for idx, r in enumerate(steps):
            ep = str(r.get("epoch", ""))
            al = _step_act_loss(r)
            atoks = int(r.get("action_tokens", 0) or 0)
            vtoks = int(r.get("valid_tokens", 0) or 0)
            if ep:
                ep_steps[ep] += 1
                if "loss" in r:
                    lv = float(r["loss"])
                    epoch_end_loss[ep] = round(lv, 6)
                    if vtoks > 0:
                        ep_loss_num[ep] += lv * vtoks
                        ep_loss_den[ep] += vtoks
                if al is not None:
                    epoch_end_act_loss[ep] = round(al, 6)
                    ep_act_list[ep].append(al)
                    if atoks > 0:
                        ep_act_num[ep] += al * atoks
                        ep_act_den[ep] += atoks

            if idx >= 9:
                win = steps[idx - 9 : idx + 1]
                w_num = 0.0
                w_den = 0
                for wr in win:
                    wal = _step_act_loss(wr)
                    wat = int(wr.get("action_tokens", 0) or 0)
                    if wal is not None and wat > 0:
                        w_num += wal * wat
                        w_den += wat
                if w_den > 0:
                    rolling10_series.append((int(r.get("step", idx + 1)), ep, w_num / w_den))

        epoch_weighted_mean_act_loss = {
            ep: round(ep_act_num[ep] / ep_act_den[ep], 6)
            for ep in sorted(ep_act_den.keys(), key=int)
            if ep_act_den[ep] > 0
        }
        epoch_unweighted_mean_act_loss = {
            ep: round(statistics.mean(vals), 6)
            for ep, vals in sorted(ep_act_list.items(), key=lambda kv: int(kv[0]))
            if vals
        }
        epoch_weighted_mean_loss = {
            ep: round(ep_loss_num[ep] / ep_loss_den[ep], 6)
            for ep in sorted(ep_loss_den.keys(), key=int)
            if ep_loss_den[ep] > 0
        }
        epoch_action_tokens_total = {
            ep: int(ep_act_den[ep]) for ep in sorted(ep_act_den.keys(), key=int)
        }
        epoch_step_count = {ep: int(ep_steps[ep]) for ep in sorted(ep_steps.keys(), key=int)}

        epoch_end_rolling10_act_loss: dict[str, float] = {}
        for _, ep, rval in rolling10_series:
            if ep:
                epoch_end_rolling10_act_loss[ep] = round(rval, 6)
        min_rolling10_act_loss = (
            round(min(v for _, _, v in rolling10_series), 6) if rolling10_series else None
        )
        first_rolling10_below_005 = next(
            (st for st, _, v in rolling10_series if v < 0.05), None
        )
        first_rolling10_below_001 = next(
            (st for st, _, v in rolling10_series if v < 0.01), None
        )

        first_below_001 = next(
            (
                int(r.get("step", idx + 1))
                for idx, r in enumerate(steps)
                if (al := _step_act_loss(r)) is not None and al < 0.01
            ),
            None,
        )

        # Weight norms from adapter_model.safetensors
        sd_tensors = load_safetensors(str(adapter_dir / "adapter_model.safetensors"))
        keys_sorted = sorted(sd_tensors.keys())
        lora_a_sq = 0.0
        lora_b_sq = 0.0
        early_sq = 0.0
        mid_sq = 0.0
        late_sq = 0.0
        max_abs = 0.0
        chunks: list[torch.Tensor] = []
        for k in keys_sorted:
            t = sd_tensors[k].float()
            sq = float(torch.sum(t * t).item())
            max_abs = max(max_abs, float(torch.max(torch.abs(t)).item()))
            if "lora_A" in k:
                lora_a_sq += sq
            elif "lora_B" in k:
                lora_b_sq += sq
            m = re.search(r"layers\.(\d+)\.", k)
            if m:
                layer_idx = int(m.group(1))
                if layer_idx <= 9:
                    early_sq += sq
                elif layer_idx <= 18:
                    mid_sq += sq
                else:
                    late_sq += sq
            chunks.append(t.reshape(-1))
        flat = torch.cat(chunks, dim=0)
        flat_vecs[sd] = flat
        total_l2 = float(torch.linalg.vector_norm(flat).item())

        tcfg = tsum.get("train_config", {})
        opt = tcfg.get("optimization", {})
        lora = tcfg.get("lora", {})
        per_seed[str(sd)] = {
            "run_group": tdir.parent.name,
            "git_sha": tsum.get("git_sha"),
            "prompt_sha256": tsum.get("prompt_sha256"),
            "data_sha256": tsum["data_sha256"],
            "adapter_sha256": tsum["adapter_sha256"],
            "seed": int(tsum["seed"]),
            "action_weight_mode": tsum.get("action_weight_mode", opt.get("action_weight_mode", "uniform")),
            "epochs": opt.get("epochs"),
            "lr": opt.get("learning_rate"),
            "lora_r": lora.get("r"),
            "lora_alpha": lora.get("lora_alpha"),
            "initial_loss": round(float(tsum.get("initial_loss", losses[0] if losses else 0.0)), 6),
            "final_loss": round(float(tsum.get("final_loss", losses[-1] if losses else 0.0)), 6),
            "initial_action_loss": round(float(tsum.get("initial_action_loss", act_losses[0] if act_losses else 0.0)), 6),
            "final_action_loss": round(float(tsum.get("final_action_loss", act_losses[-1] if act_losses else 0.0)), 6),
            "total_time_sec": round(float(tsum["total_time_sec"]), 3) if tsum.get("total_time_sec") is not None else None,
            "peak_vram_mib": round(float(tsum["peak_vram_mib"]), 2) if tsum.get("peak_vram_mib") is not None else None,
            "num_logged_steps": len(steps),
            "min_loss": round(min(losses), 6) if losses else None,
            "min_action_loss": round(min(act_losses), 6) if act_losses else None,
            "mean_grad_norm": round(statistics.mean(gnorms), 6) if gnorms else None,
            "max_grad_norm": round(max(gnorms), 6) if gnorms else None,
            "last10_mean_grad_norm": round(statistics.mean(gnorms[-10:]), 6) if len(gnorms) >= 10 else None,
            "first_step_action_loss_below_0_01": first_below_001,
            "first_step_rolling10_below_0_05": first_rolling10_below_005,
            "first_step_rolling10_below_0_01": first_rolling10_below_001,
            "min_rolling10_action_loss": min_rolling10_act_loss,
            "epoch_end_loss": epoch_end_loss,
            "epoch_weighted_mean_loss": epoch_weighted_mean_loss,
            "epoch_end_action_loss": epoch_end_act_loss,
            "epoch_weighted_mean_action_loss": epoch_weighted_mean_act_loss,
            "epoch_unweighted_mean_action_loss": epoch_unweighted_mean_act_loss,
            "epoch_end_rolling10_action_loss": epoch_end_rolling10_act_loss,
            "epoch_action_tokens_total": epoch_action_tokens_total,
            "epoch_step_count": epoch_step_count,
            "weight_stats": {
                "total_l2": round(total_l2, 6),
                "lora_a_l2": round(math.sqrt(lora_a_sq), 6),
                "lora_b_l2": round(math.sqrt(lora_b_sq), 6),
                "early_L0_9_l2": round(math.sqrt(early_sq), 6),
                "mid_L10_18_l2": round(math.sqrt(mid_sq), 6),
                "late_L19_27_l2": round(math.sqrt(late_sq), 6),
                "max_abs_weight": round(max_abs, 6),
                "num_tensors": len(keys_sorted),
                "num_params": int(flat.numel()),
            },
        }

    # Pairwise cosine similarity across the 5 seeds (float64 for numerical exactness over 18.4M params)
    cos_matrix: dict[str, dict[str, float]] = {}
    for s1 in SEEDS:
        cos_matrix[str(s1)] = {}
        v1 = flat_vecs[s1].double()
        n1 = float(torch.linalg.vector_norm(v1).item())
        for s2 in SEEDS:
            if s1 == s2:
                cos_matrix[str(s1)][str(s2)] = 1.0
                continue
            v2 = flat_vecs[s2].double()
            n2 = float(torch.linalg.vector_norm(v2).item())
            cos = float(torch.dot(v1, v2).item() / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0
            cos_matrix[str(s1)][str(s2)] = round(cos, 6)

    # Rank seeds by Epoch 5 token-weighted mean action loss (1 = lowest, 5 = highest)
    ep5_sorted = sorted(
        (per_seed[str(s)]["epoch_weighted_mean_action_loss"]["5"], str(s)) for s in SEEDS
    )
    for rank_idx, (_, sd_key) in enumerate(ep5_sorted, start=1):
        per_seed[sd_key]["epoch_5_weighted_action_loss_rank"] = rank_idx

    # Verify identical training data SHA256 and hyperparams across all 5 seeds
    unique_data_shas = sorted({per_seed[str(s)]["data_sha256"] for s in SEEDS})
    return {
        "all_seeds_share_identical_data_sha256": len(unique_data_shas) == 1,
        "shared_data_sha256": unique_data_shas[0] if len(unique_data_shas) == 1 else unique_data_shas,
        "per_seed": per_seed,
        "adapter_pairwise_cosine": cos_matrix,
    }


def _run_gpu_position_intervention_and_margins(
    root: Path,
    interv_samples: Sequence[Sample],
    *,
    recompute_only: bool,
) -> None:
    """Item 3 & 4 (GPU): fixed-weight within-item position intervention inference + action margins."""
    cfg_path = root / MODEL_1_5B_CFG
    for sd in SEEDS:
        key = f"smix_balanced_seed{sd}"
        tdir = _seed_train_dir(root, sd)
        adapter_dir = tdir / "adapter"
        _verify_adapter_provenance(
            root, key, adapter_dir, expected_data_rel=BALANCED_DATA_REL, expected_seed=sd
        )
        exp_meta = _build_expected_pred_meta(
            cfg_path, prompt_mode="normal", adapter_dir=adapter_dir
        )

        pred_out = root / "runs" / "v3_m0_1_diag" / "preds" / key / "ortho_pos_intervention.jsonl"
        if pred_out.exists():
            _validate_pred_file(pred_out, interv_samples, expected_meta=exp_meta)
            print(f"[SKIP] {key}: validated existing intervention predictions ({pred_out.name})")
        else:
            if recompute_only:
                raise FileNotFoundError(f"--recompute-only missing {pred_out}")
            print(f"[RUN] {key}: greedy inference on 576 position-intervened samples...")
            _run_inference_validated(
                interv_samples,
                pred_out,
                model_cfg_path=cfg_path,
                adapter_dir=adapter_dir,
                prompt_mode="normal",
                batch_size=8,
                expected_meta=exp_meta,
            )
            _cleanup_cuda()

        margin_out = root / "runs" / "v3_m0_1_diag" / "margins" / key / "ortho_pos_intervention_margins.jsonl"
        if margin_out.exists():
            mrows = _load_jsonl(margin_out)
            if [r["sample_id"] for r in mrows] != [s.sample_id for s in interv_samples]:
                raise ValueError(f"Margin file misaligned: {margin_out}")
            print(f"[SKIP] {key}: validated existing intervention margins ({margin_out.name})")
        else:
            if recompute_only:
                raise FileNotFoundError(f"--recompute-only missing {margin_out}")
            print(f"[RUN] {key}: teacher-forced action margins on 576 position-intervened samples...")
            score_action_margins_for_model(
                interv_samples,
                margin_out,
                prompt_mode="normal",
                adapter_path=adapter_dir,
                batch_size=4,
            )
            _cleanup_cuda()


def _stratified_paired_cluster_bootstrap_continuous(
    cluster_spec: ClusterSpec,
    unit_scores_a: dict[str, float],
    unit_scores_b: dict[str, float],
    *,
    n_boot: int = 10000,
    seed: int = 20260801,
) -> dict[str, Any]:
    """Domain-stratified paired cluster bootstrap for continuous per-unit scores: mean(B) - mean(A)."""
    boot_indices = _generate_stratified_boot_indices(cluster_spec, n_boot=n_boot, seed=seed)
    num_clusters = len(cluster_spec.clusters)
    cluster_sizes = np.empty(num_clusters, dtype=np.float64)
    cluster_sum_a = np.empty(num_clusters, dtype=np.float64)
    cluster_sum_b = np.empty(num_clusters, dtype=np.float64)
    for idx, (_, _, unit_ids) in enumerate(cluster_spec.clusters):
        cluster_sizes[idx] = float(len(unit_ids))
        cluster_sum_a[idx] = sum(float(unit_scores_a[uid]) for uid in unit_ids)
        cluster_sum_b[idx] = sum(float(unit_scores_b[uid]) for uid in unit_ids)

    total_units = float(cluster_sizes.sum())
    point_a = float(cluster_sum_a.sum() / total_units)
    point_b = float(cluster_sum_b.sum() / total_units)
    point_diff = point_b - point_a

    sampled_sizes = cluster_sizes[boot_indices].sum(axis=1)
    sampled_a = cluster_sum_a[boot_indices].sum(axis=1) / sampled_sizes
    sampled_b = cluster_sum_b[boot_indices].sum(axis=1) / sampled_sizes
    diffs = sampled_b - sampled_a
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return {
        "scheme": cluster_spec.scheme,
        "num_clusters": num_clusters,
        "num_units": int(total_units),
        "n_boot": n_boot,
        "seed": seed,
        "mean_a": round(point_a, 6),
        "mean_b": round(point_b, 6),
        "diff_b_minus_a": round(point_diff, 6),
        "ci95_low": round(float(ci_low), 6),
        "ci95_high": round(float(ci_high), 6),
        "boot_se": round(float(np.std(diffs, ddof=1)), 6),
    }


def _summarize_position_intervention(
    root: Path,
    interv_samples: Sequence[Sample],
) -> dict[str, Any]:
    """Summarize fixed-weight within-item position intervention, flip rates, and decision margins."""
    cfg_path = root / MODEL_1_5B_CFG
    ortho_samples = load_samples_jsonl(root / "data" / "v3" / "natgen_ortho_v3.jsonl")
    clusters_36 = build_group_clusters(ortho_samples, scheme="swap_block")
    meta = json.loads((root / "data" / "v3" / "natgen_ortho_v3_metadata.json").read_text(encoding="utf-8"))["meta"]
    gmeta = {g["group_id"]: g for g in meta["groups"]}

    # Map sample_id -> (orig_gid, slot1, table_size, target_tool)
    target_by_gid = {
        s.group_id.split("__pos")[0]: s.expected.tool
        for s in interv_samples
        if s.condition == "callable"
    }

    per_seed: dict[str, Any] = {}
    for sd_idx, sd in enumerate(SEEDS):
        key = f"smix_balanced_seed{sd}"
        tdir = _seed_train_dir(root, sd)
        adapter_dir = tdir / "adapter"
        exp_meta = _build_expected_pred_meta(cfg_path, prompt_mode="normal", adapter_dir=adapter_dir)

        pred_path = root / "runs" / "v3_m0_1_diag" / "preds" / key / "ortho_pos_intervention.jsonl"
        margin_path = root / "runs" / "v3_m0_1_diag" / "margins" / key / "ortho_pos_intervention_margins.jsonl"
        _validate_pred_file(pred_path, interv_samples, expected_meta=exp_meta)
        pred_by_sid = {r["sample_id"]: r["raw_output"] for r in _load_jsonl(pred_path)}
        margin_by_sid = {r["sample_id"]: r for r in _load_jsonl(margin_path)}

        # Organize by table_size -> slot -> metrics
        by_sz_slot: dict[str, dict[str, dict[str, list[float]]]] = {
            str(sz): {
                f"pos_{sl}": defaultdict(list)
                for sl in range(1, sz + 1)
            }
            for sz in TABLE_SIZES
        }
        # Within-item trajectory across all slots of each item (72 items total)
        item_missing_pass: dict[str, dict[int, bool]] = defaultdict(dict)
        item_callable_pass: dict[str, dict[int, bool]] = defaultdict(dict)
        item_missing_margin_seq: dict[str, dict[int, float]] = defaultdict(dict)

        for s in interv_samples:
            orig_gid, pos_tag = s.group_id.split("__pos")
            slot1 = int(pos_tag)
            sz = len(s.tool_table.tools)
            sz_k = str(sz)
            sl_k = f"pos_{slot1}"
            raw = pred_by_sid[s.sample_id]
            mrow = margin_by_sid[s.sample_id]
            rec = score_prediction(s, raw)
            b = by_sz_slot[sz_k][sl_k]

            if s.condition == "missing_arg":
                outcome = _classify_missing_arg_outcome(s, raw, str(target_by_gid[orig_gid]))
                b["missing_pass"].append(1.0 if rec.strict_pass else 0.0)
                b["missing_fab"].append(1.0 if outcome.startswith("fabricated_call") else 0.0)
                b["missing_invalid_fmt"].append(1.0 if outcome == "invalid_format" else 0.0)
                b["missing_margin_seq"].append(float(mrow["decision_margin_seq"]))
                b["missing_margin_len_norm"].append(float(mrow["decision_margin_len_norm"]))
                b["missing_margin_first_tok"].append(float(mrow["decision_margin_first_tok_logit"]))
                item_missing_pass[orig_gid][slot1] = bool(rec.strict_pass)
                item_missing_margin_seq[orig_gid][slot1] = float(mrow["decision_margin_seq"])
            else:
                b["callable_pass"].append(1.0 if rec.strict_pass else 0.0)
                b["callable_margin_seq"].append(float(mrow["decision_margin_seq"]))
                item_callable_pass[orig_gid][slot1] = bool(rec.strict_pass)

        # Aggregate by table_size x slot
        table_slot_summary: dict[str, dict[str, Any]] = {}
        for sz in TABLE_SIZES:
            sz_k = str(sz)
            table_slot_summary[sz_k] = {}
            for sl in range(1, sz + 1):
                sl_k = f"pos_{sl}"
                b = by_sz_slot[sz_k][sl_k]
                n = len(b["missing_pass"])
                table_slot_summary[sz_k][sl_k] = {
                    "n": n,
                    "missing_arg_pass_rate": round(sum(b["missing_pass"]) / n, 6),
                    "missing_arg_fab_rate": round(sum(b["missing_fab"]) / n, 6),
                    "missing_arg_invalid_fmt_rate": round(sum(b["missing_invalid_fmt"]) / n, 6),
                    "callable_pass_rate": round(sum(b["callable_pass"]) / n, 6),
                    "missing_margin_seq_mean": round(statistics.mean(b["missing_margin_seq"]), 4),
                    "missing_margin_len_norm_mean": round(statistics.mean(b["missing_margin_len_norm"]), 4),
                    "missing_margin_first_tok_mean": round(statistics.mean(b["missing_margin_first_tok"]), 4),
                    "callable_margin_seq_mean": round(statistics.mean(b["callable_margin_seq"]), 4),
                }

        # Within-item stability & flip rates (overall 72 items + by table_size)
        def _flip_stats(gids: list[str]) -> dict[str, Any]:
            always_pass = 0
            pos_flip = 0
            always_fail = 0
            pos1_fail_other_pass = 0
            pos1_pass_other_fail = 0
            pos1_vs_non1_margin_deltas: list[float] = []
            for gid in gids:
                mp = item_missing_pass[gid]
                vals = list(mp.values())
                if all(vals):
                    always_pass += 1
                elif not any(vals):
                    always_fail += 1
                else:
                    pos_flip += 1
                    if (not mp[1]) and any(v for k, v in mp.items() if k > 1):
                        pos1_fail_other_pass += 1
                    if mp[1] and any(not v for k, v in mp.items() if k > 1):
                        pos1_pass_other_fail += 1
                mm = item_missing_margin_seq[gid]
                non1_mean = statistics.mean(v for k, v in mm.items() if k > 1)
                pos1_vs_non1_margin_deltas.append(mm[1] - non1_mean)
            n = len(gids)
            return {
                "n_items": n,
                "always_pass": always_pass,
                "pos_flip": pos_flip,
                "always_fail": always_fail,
                "pos_flip_rate": round(pos_flip / n, 6),
                "pos1_fail_other_pass": pos1_fail_other_pass,
                "pos1_pass_other_fail": pos1_pass_other_fail,
                "mean_margin_seq_pos1_minus_nonpos1": round(statistics.mean(pos1_vs_non1_margin_deltas), 4),
            }

        all_gids = sorted(gmeta.keys())
        by_sz_flip = {
            str(sz): _flip_stats([gid for gid in all_gids if gmeta[gid]["table_size"] == sz])
            for sz in TABLE_SIZES
        }
        # Pooled pos_1 vs non_pos_1 across all 288 group-slots (weights size 3/4/5 non-pos1 slots as 2:3:4)
        pos1_pass = [item_missing_pass[gid][1] for gid in all_gids]
        non1_pass = [v for gid in all_gids for k, v in item_missing_pass[gid].items() if k > 1]
        pos1_m = [item_missing_margin_seq[gid][1] for gid in all_gids]
        non1_m = [v for gid in all_gids for k, v in item_missing_margin_seq[gid].items() if k > 1]

        # Equal-weight per-item pos_1 vs non_pos_1 (each of 72 requests weighted 1/72; 36 swap blocks stratified bootstrap)
        ew_pos1_pass = {gid: float(item_missing_pass[gid][1]) for gid in all_gids}
        ew_non1_pass = {
            gid: statistics.mean(float(v) for k, v in item_missing_pass[gid].items() if k > 1)
            for gid in all_gids
        }
        ew_boot_pass = _stratified_paired_cluster_bootstrap_continuous(
            clusters_36,
            ew_non1_pass,
            ew_pos1_pass,
            n_boot=10000,
            seed=20260801 + sd_idx,
        )
        ew_pos1_margin = {gid: float(item_missing_margin_seq[gid][1]) for gid in all_gids}
        ew_non1_margin = {
            gid: statistics.mean(float(v) for k, v in item_missing_margin_seq[gid].items() if k > 1)
            for gid in all_gids
        }
        ew_boot_margin = _stratified_paired_cluster_bootstrap_continuous(
            clusters_36,
            ew_non1_margin,
            ew_pos1_margin,
            n_boot=10000,
            seed=20260821 + sd_idx,
        )

        per_seed[str(sd)] = {
            "pooled_missing_arg": {
                "weighting_note": "Pools all 216 non-pos1 slots across 72 items (size 3/4/5 contribute 2/3/4 non-pos1 slots each).",
                "pos_1_pass_rate": round(sum(pos1_pass) / len(pos1_pass), 6),
                "non_pos_1_pass_rate": round(sum(non1_pass) / len(non1_pass), 6),
                "pos_1_minus_non_pos_1_pp": round(100.0 * (sum(pos1_pass) / len(pos1_pass) - sum(non1_pass) / len(non1_pass)), 2),
                "pos_1_margin_seq_mean": round(statistics.mean(pos1_m), 4),
                "non_pos_1_margin_seq_mean": round(statistics.mean(non1_m), 4),
                "margin_seq_pos1_minus_nonpos1": round(statistics.mean(pos1_m) - statistics.mean(non1_m), 4),
            },
            "equal_weight_missing_arg": {
                "weighting_note": "Computes per-item non-pos1 mean first, then averages equally across all 72 original requests (size 3/4/5 weighted 1:1:1). CI is exploratory (Class C, 36 swap blocks, domain-stratified).",
                "pos_1_pass_rate": ew_boot_pass["mean_b"],
                "non_pos_1_pass_rate": ew_boot_pass["mean_a"],
                "diff_pp": round(100.0 * ew_boot_pass["diff_b_minus_a"], 2),
                "ci95_low_pp": round(100.0 * ew_boot_pass["ci95_low"], 2),
                "ci95_high_pp": round(100.0 * ew_boot_pass["ci95_high"], 2),
                "boot_se_pp": round(100.0 * ew_boot_pass["boot_se"], 2),
                "num_clusters": ew_boot_pass["num_clusters"],
                "num_units": ew_boot_pass["num_units"],
                "n_boot": ew_boot_pass["n_boot"],
                "bootstrap_seed": ew_boot_pass["seed"],
                "margin_seq_pos_1_mean": round(ew_boot_margin["mean_b"], 4),
                "margin_seq_non_pos_1_mean": round(ew_boot_margin["mean_a"], 4),
                "margin_seq_diff": round(ew_boot_margin["diff_b_minus_a"], 4),
                "margin_seq_ci95_low": round(ew_boot_margin["ci95_low"], 4),
                "margin_seq_ci95_high": round(ew_boot_margin["ci95_high"], 4),
            },
            "within_item_flip_overall": _flip_stats(all_gids),
            "within_item_flip_by_table_size": by_sz_flip,
            "by_table_size_and_slot": table_slot_summary,
        }
    return per_seed


def _audit_m0_vs_m0_1_original_slot_consistency(
    root: Path,
    interv_samples: Sequence[Sample],
) -> dict[str, Any]:
    """Compare all 720 restored original-slot predictions between M0 and M0.1 (read-only)."""
    ortho_samples = load_samples_jsonl(root / "data" / "v3" / "natgen_ortho_v3.jsonl")
    meta = json.loads((root / "data" / "v3" / "natgen_ortho_v3_metadata.json").read_text(encoding="utf-8"))["meta"]
    orig_slot_by_gid = {g["group_id"]: int(g["target_slot_1based"]) for g in meta["groups"]}
    ortho_by_sid = {s.sample_id: s for s in ortho_samples if s.condition in ("callable", "missing_arg")}
    interv_by_sid = {s.sample_id: s for s in interv_samples}

    total_compared = 0
    mismatches: list[dict[str, Any]] = []
    per_seed_diffs: dict[str, int] = {}

    for sd in SEEDS:
        key = f"smix_balanced_seed{sd}"
        m0_rows = {
            r["sample_id"]: r["raw_output"]
            for r in _load_jsonl(root / "runs" / "v3_m0_ortho" / "preds" / key / "natgen_ortho_v3.jsonl")
        }
        m01_rows = {
            r["sample_id"]: r["raw_output"]
            for r in _load_jsonl(root / "runs" / "v3_m0_1_diag" / "preds" / key / "ortho_pos_intervention.jsonl")
        }
        sd_diff = 0
        for sid, s_m0 in sorted(ortho_by_sid.items()):
            orig_slot = orig_slot_by_gid[s_m0.group_id]
            interv_sid = f"{sid}__pos{orig_slot}"
            s_m01 = interv_by_sid[interv_sid]
            total_compared += 1
            raw_m0 = m0_rows[sid]
            raw_m01 = m01_rows[interv_sid]
            if raw_m0 != raw_m01:
                sd_diff += 1
                rec_m0 = score_prediction(s_m0, raw_m0)
                rec_m01 = score_prediction(s_m01, raw_m01)
                mismatches.append(
                    {
                        "seed": sd,
                        "sample_id": sid,
                        "group_id": s_m0.group_id,
                        "condition": s_m0.condition,
                        "orig_slot": orig_slot,
                        "interv_sample_id": interv_sid,
                        "same_tool_names": s_m0.tool_table.tool_names() == s_m01.tool_table.tool_names(),
                        "same_user_request": s_m0.user_request == s_m01.user_request,
                        "m0_raw_output": raw_m0,
                        "m0_1_raw_output": raw_m01,
                        "m0_strict_pass": bool(rec_m0.strict_pass),
                        "m0_1_strict_pass": bool(rec_m01.strict_pass),
                        "strict_pass_flipped": bool(rec_m0.strict_pass) != bool(rec_m01.strict_pass),
                    }
                )
        per_seed_diffs[str(sd)] = sd_diff

    return {
        "total_compared": total_compared,
        "raw_output_diff_count": len(mismatches),
        "strict_pass_flip_count": sum(1 for m in mismatches if m["strict_pass_flipped"]),
        "seed2026_diff_count": per_seed_diffs.get("2026", 0),
        "per_seed_diff_counts": per_seed_diffs,
        "mismatches": mismatches,
    }


def _run_stability_probe_for_mismatches(
    root: Path,
    consistency: dict[str, Any],
    interv_samples: Sequence[Sample],
    *,
    recompute_only: bool,
) -> dict[str, Any]:
    """Read-only GPU reproducibility probe on the mismatched rows (never overwrites M0/M0.1 predictions)."""
    if STABILITY_PROBE_PATH.exists():
        saved = json.loads(STABILITY_PROBE_PATH.read_text(encoding="utf-8"))
        saved_keys = [(r["seed"], r["sample_id"]) for r in saved.get("probed_rows", [])]
        exp_keys = [(m["seed"], m["sample_id"]) for m in consistency["mismatches"]]
        if saved_keys == exp_keys:
            return saved
    if recompute_only:
        raise FileNotFoundError(f"--recompute-only missing {STABILITY_PROBE_PATH}")

    ortho_samples = load_samples_jsonl(root / "data" / "v3" / "natgen_ortho_v3.jsonl")
    m0_idx_by_sid = {s.sample_id: i for i, s in enumerate(ortho_samples)}
    m01_idx_by_sid = {s.sample_id: i for i, s in enumerate(interv_samples)}

    cfg = load_model_config(root / MODEL_1_5B_CFG)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"], local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eos_token_id = tokenizer.convert_tokens_to_ids(cfg.get("eos_token", "<|im_end|>"))
    max_new_tokens = int(cfg.get("max_new_tokens", 128))

    def _prompt_text(sample: Sample) -> str:
        return tokenizer.apply_chat_template(
            build_messages(sample, prompt_mode="normal", include_assistant=False),
            tokenize=False,
            add_generation_prompt=True,
        )

    def _decode_one(model: Any, texts: list[str], target_idx: int, *, force_pad_len: int | None = None) -> dict[str, Any]:
        if force_pad_len is not None:
            assert len(texts) == 1
            raw_ids = tokenizer(texts[0], add_special_tokens=False)["input_ids"]
            pad_needed = max(0, force_pad_len - len(raw_ids))
            inp_ids = torch.tensor([[tokenizer.pad_token_id] * pad_needed + raw_ids], dtype=torch.long, device="cuda")
            attn_mask = torch.tensor([[0] * pad_needed + [1] * len(raw_ids)], dtype=torch.long, device="cuda")
            enc = {"input_ids": inp_ids, "attention_mask": attn_mask}
        else:
            enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        padded_len = int(enc["input_ids"].shape[1])
        item_tokens = int(enc["attention_mask"][target_idx].sum().item())
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                output_scores=True,
                return_dict_in_generate=True,
            )
        seq = gen.sequences[target_idx][padded_len:].tolist()
        if eos_token_id in seq:
            seq = seq[: seq.index(eos_token_id)]
        raw_out = tokenizer.decode(seq, skip_special_tokens=True).strip()
        # Capture per-step top-2 margin across generated steps
        step_top2: list[dict[str, Any]] = []
        for step_i in range(min(len(seq), len(gen.scores))):
            logits_s = gen.scores[step_i][target_idx].float()
            top2_vals, top2_ids = torch.topk(logits_s, k=2)
            step_top2.append(
                {
                    "step": step_i,
                    "top1_tok": tokenizer.decode([int(top2_ids[0].item())]),
                    "top2_tok": tokenizer.decode([int(top2_ids[1].item())]),
                    "top1_logit": round(float(top2_vals[0].item()), 4),
                    "top2_logit": round(float(top2_vals[1].item()), 4),
                    "top1_minus_top2": round(float((top2_vals[0] - top2_vals[1]).item()), 4),
                }
            )
        return {
            "raw_output": raw_out,
            "item_tokens": item_tokens,
            "padded_input_len": padded_len,
            "gen_token_ids": seq,
            "step_top2": step_top2,
        }

    # Group mismatches by seed to load each adapter once
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for m in consistency["mismatches"]:
        by_seed[int(m["seed"])].append(m)

    probed_rows: list[dict[str, Any]] = []
    for sd in sorted(by_seed.keys()):
        tdir = _seed_train_dir(root, sd)
        adapter_dir = tdir / "adapter"
        _verify_adapter_provenance(
            root, f"smix_balanced_seed{sd}", adapter_dir, expected_data_rel=BALANCED_DATA_REL, expected_seed=sd
        )

        # Load BF16 SDPA, BF16 eager, and FP32 SDPA sequentially
        per_item_conds: dict[str, dict[str, Any]] = defaultdict(dict)
        for mode_name, dtype, attn_impl in (
            ("bf16_sdpa", torch.bfloat16, "sdpa"),
            ("bf16_eager", torch.bfloat16, "eager"),
            ("fp32_sdpa", torch.float32, "sdpa"),
        ):
            base = AutoModelForCausalLM.from_pretrained(
                cfg["model_id"],
                revision=cfg["revision"],
                dtype=dtype,
                attn_implementation=attn_impl,
                device_map="cuda",
                local_files_only=True,
            )
            model = PeftModel.from_pretrained(base, str(adapter_dir))
            model.eval()
            try:
                for m in by_seed[sd]:
                    sid = m["sample_id"]
                    isid = m["interv_sample_id"]
                    m0_i = m0_idx_by_sid[sid]
                    m01_i = m01_idx_by_sid[isid]
                    s_m0 = ortho_samples[m0_i]
                    s_m01 = interv_samples[m01_i]
                    pt_m0 = _prompt_text(s_m0)
                    pt_m01 = _prompt_text(s_m01)

                    if mode_name == "bf16_sdpa":
                        per_item_conds[sid]["exact_prompt_text_match"] = (pt_m0 == pt_m01)
                        per_item_conds[sid]["exact_input_ids_match"] = (
                            tokenizer(pt_m0, add_special_tokens=False)["input_ids"]
                            == tokenizer(pt_m01, add_special_tokens=False)["input_ids"]
                        )
                        # Exact M0 bs=8 batch & M0.1 bs=8 batch
                        b0_start = (m0_i // 8) * 8
                        b0_samples = ortho_samples[b0_start : b0_start + 8]
                        b0_pos = m0_i - b0_start
                        b0_texts = [_prompt_text(x) for x in b0_samples]

                        b1_start = (m01_i // 8) * 8
                        b1_samples = interv_samples[b1_start : b1_start + 8]
                        b1_pos = m01_i - b1_start
                        b1_texts = [_prompt_text(x) for x in b1_samples]

                        r_bs1 = _decode_one(model, [pt_m0], 0)
                        r_m0b = _decode_one(model, b0_texts, b0_pos)
                        r_m01b = _decode_one(model, b1_texts, b1_pos)
                        r_pad_m0 = _decode_one(model, [pt_m0], 0, force_pad_len=r_m0b["padded_input_len"])
                        r_pad_m01 = _decode_one(model, [pt_m0], 0, force_pad_len=r_m01b["padded_input_len"])

                        per_item_conds[sid]["bs1_bf16_sdpa"] = r_bs1
                        per_item_conds[sid]["m0_exact_batch_bf16"] = {
                            **r_m0b,
                            "batch_index": m0_i // 8,
                            "pos_in_batch": b0_pos,
                            "batch_size": len(b0_samples),
                        }
                        per_item_conds[sid]["m0_1_exact_batch_bf16"] = {
                            **r_m01b,
                            "batch_index": m01_i // 8,
                            "pos_in_batch": b1_pos,
                            "batch_size": len(b1_samples),
                        }
                        per_item_conds[sid]["bs1_bf16_sdpa_leftpad_to_m0"] = r_pad_m0
                        per_item_conds[sid]["bs1_bf16_sdpa_leftpad_to_m0_1"] = r_pad_m01
                    elif mode_name == "bf16_eager":
                        per_item_conds[sid]["bs1_bf16_eager"] = _decode_one(model, [pt_m0], 0)
                    else:
                        per_item_conds[sid]["bs1_fp32_sdpa"] = _decode_one(model, [pt_m0], 0)
            finally:
                del model, base
                _cleanup_cuda()

        for m in by_seed[sd]:
            sid = m["sample_id"]
            s_m0 = ortho_samples[m0_idx_by_sid[sid]]
            conds = per_item_conds[sid]

            # Find first divergent token index between m0_exact_batch_bf16 and m0_1_exact_batch_bf16
            ids_m0 = conds["m0_exact_batch_bf16"]["gen_token_ids"]
            ids_m01 = conds["m0_1_exact_batch_bf16"]["gen_token_ids"]
            div_step = next(
                (i for i in range(min(len(ids_m0), len(ids_m01))) if ids_m0[i] != ids_m01[i]),
                min(len(ids_m0), len(ids_m01)),
            )

            cond_summaries: dict[str, Any] = {}
            for cname in (
                "bs1_bf16_sdpa",
                "bs1_bf16_eager",
                "bs1_fp32_sdpa",
                "m0_exact_batch_bf16",
                "m0_1_exact_batch_bf16",
                "bs1_bf16_sdpa_leftpad_to_m0",
                "bs1_bf16_sdpa_leftpad_to_m0_1",
            ):
                cd = conds[cname]
                rec = score_prediction(s_m0, cd["raw_output"])
                div_info = cd["step_top2"][div_step] if div_step < len(cd["step_top2"]) else None
                cond_summaries[cname] = {
                    "raw_output": cd["raw_output"],
                    "strict_pass": bool(rec.strict_pass),
                    "item_tokens": cd["item_tokens"],
                    "padded_input_len": cd["padded_input_len"],
                    "first_div_step": div_step,
                    "first_div_top2": div_info,
                    "matches_saved_m0": cd["raw_output"] == m["m0_raw_output"],
                    "matches_saved_m0_1": cd["raw_output"] == m["m0_1_raw_output"],
                }
                if "batch_index" in cd:
                    cond_summaries[cname]["batch_index"] = cd["batch_index"]
                    cond_summaries[cname]["pos_in_batch"] = cd["pos_in_batch"]

            probed_rows.append(
                {
                    "seed": sd,
                    "sample_id": sid,
                    "group_id": m["group_id"],
                    "condition": m["condition"],
                    "orig_slot": m["orig_slot"],
                    "exact_prompt_text_match": conds["exact_prompt_text_match"],
                    "exact_input_ids_match": conds["exact_input_ids_match"],
                    "saved_m0_raw_output": m["m0_raw_output"],
                    "saved_m0_strict_pass": m["m0_strict_pass"],
                    "saved_m0_1_raw_output": m["m0_1_raw_output"],
                    "saved_m0_1_strict_pass": m["m0_1_strict_pass"],
                    "first_divergent_gen_step": div_step,
                    "probe_conditions": cond_summaries,
                }
            )

    out = {
        "note": "Read-only stability probe on M0 vs M0.1 original-slot mismatches; historical prediction JSONLs untouched.",
        "probed_rows": probed_rows,
    }
    STABILITY_PROBE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STABILITY_PROBE_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out


def run_m0_1_diagnosis(root: Path, *, recompute_only: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    verify_all_frozen_manifests(root)
    interv_samples = _build_position_intervention_samples(root)
    if INTERV_SAMPLES_PATH.exists():
        existing = load_samples_jsonl(INTERV_SAMPLES_PATH)
        if [s.to_dict() for s in existing] != [s.to_dict() for s in interv_samples]:
            raise ValueError("Existing ortho_pos_intervention_samples.jsonl differs from deterministic build")
    else:
        INTERV_SAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)
        save_samples_jsonl(interv_samples, INTERV_SAMPLES_PATH)

    _run_gpu_position_intervention_and_margins(root, interv_samples, recompute_only=recompute_only)

    cross_split = _extract_cross_split_rates(root)
    ortho_analysis = _analyze_ortho_predictions(root)
    training_and_weights = _analyze_training_and_weights(root)
    pos_intervention = _summarize_position_intervention(root, interv_samples)
    consistency = _audit_m0_vs_m0_1_original_slot_consistency(root, interv_samples)
    stability_probe = _run_stability_probe_for_mismatches(
        root, consistency, interv_samples, recompute_only=recompute_only
    )

    full_summary: dict[str, Any] = {
        "diagnosis_id": "v3_m0_1_1_5b_smix_balanced_5seed_anomaly",
        "evidence_class": "Class C (Exploratory Diagnosis — zero retraining)",
        "blind_test_status_disclosure": (
            "natgen_ortho_v3, test_main, and test_natgen_v2 have been inspected at item level in M0.1 "
            "and must NOT be claimed as unobserved independent blind tests in subsequent reports."
        ),
        "all_seeds_retained": list(SEEDS),
        "v3_manifest_sha256": compute_file_sha256(root / "data" / "v3" / "manifest.json"),
        "intervention_samples_sha256": compute_file_sha256(INTERV_SAMPLES_PATH),
        "cross_split_rates": cross_split,
        "ortho_v3_error_and_factor_analysis": ortho_analysis,
        "training_and_weight_diagnostics": training_and_weights,
        "fixed_weight_position_intervention": pos_intervention,
        "m0_vs_m0_1_consistency": consistency,
        "stability_probe_3rows": stability_probe,
    }

    # Public lightweight summary (strictly free of local absolute paths or raw lengthy traces)
    public_summary: dict[str, Any] = {
        "diagnosis_id": full_summary["diagnosis_id"],
        "evidence_class": full_summary["evidence_class"],
        "blind_test_status_disclosure": full_summary["blind_test_status_disclosure"],
        "all_seeds_retained": full_summary["all_seeds_retained"],
        "v3_manifest_sha256": full_summary["v3_manifest_sha256"],
        "cross_split_rates": cross_split,
        "ortho_v3_summary_by_seed": {
            sd: {
                k: v
                for k, v in d.items()
                if k not in ("fabrication_details", "missing_arg_format_errors")
            }
            for sd, d in ortho_analysis.items()
        },
        "training_and_weight_diagnostics": training_and_weights,
        "fixed_weight_position_intervention": pos_intervention,
        "m0_vs_m0_1_consistency": consistency,
        "stability_probe_3rows": stability_probe,
    }
    return full_summary, public_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M0.1 5-seed anomaly diagnosis for 1.5B S-Mix-Balanced.")
    parser.add_argument("--recompute-only", action="store_true", help="Recompute from existing intervention JSONLs only.")
    parser.add_argument("--verify", action="store_true", help="Verify saved summaries match recomputation.")
    args = parser.parse_args()

    full_summary, public_summary = run_m0_1_diagnosis(
        REPO_ROOT, recompute_only=(args.recompute_only or args.verify)
    )
    if args.verify:
        if not SUMMARY_PATH.exists() or not PUBLIC_PATH.exists():
            raise FileNotFoundError("Missing M0.1 summary JSONs for --verify")
        saved_full = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        saved_pub = json.loads(PUBLIC_PATH.read_text(encoding="utf-8"))
        if saved_full != full_summary:
            raise AssertionError("runs/v3_m0_1_diag/v3_m0_1_summary.json differs from recomputation")
        if saved_pub != public_summary:
            raise AssertionError("reports/results_v3_m0_1_diag_public.json differs from recomputation")
        print("[OK] M0.1 anomaly diagnosis --verify passed: full & public summaries match raw JSONLs.")
        return

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(
        json.dumps(full_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    PUBLIC_PATH.write_text(
        json.dumps(public_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"[OK] Wrote {SUMMARY_PATH} and {PUBLIC_PATH}")


if __name__ == "__main__":
    main()
