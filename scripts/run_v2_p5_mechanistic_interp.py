"""Run and verify ToolFit v2-P5: Attention, 28-Layer Logit Lens, and Residual-Stream Activation Patching."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from toolfit.mech_interp import (
    LAYER_BANDS,
    REGION_KEYS,
    SLOT_KEYS,
    extract_attention_and_logit_lens,
    run_residual_activation_patching,
)
from toolfit.schema import Sample, compute_file_sha256, load_samples_jsonl
from toolfit.scorer import score_prediction

REPO_ROOT = Path(__file__).resolve().parents[1]

INTERP_MODELS: tuple[tuple[str, str | None], ...] = (
    ("base_1.5b", None),
    ("smix_orig_seed17", "runs/v2_m2_ablation/train_smix_seed17/adapter"),
    ("smix_orig_seed42", "runs/v2_m2_ablation/train_smix_seed42/adapter"),
    ("smix_posonly_seed17", "runs/v2_m2_1_pos/train_smix_posonly_seed17/adapter"),
    ("smix_posonly_seed42", "runs/v2_m2_1_pos/train_smix_posonly_seed42/adapter"),
    ("smix_balanced_seed17", "runs/v2_m2_1_pos/train_smix_balanced_seed17/adapter"),
    ("smix_balanced_seed42", "runs/v2_m2_1_pos/train_smix_balanced_seed42/adapter"),
)

PATCH_MODELS: tuple[str, ...] = (
    "smix_orig_seed17",
    "smix_orig_seed42",
    "smix_balanced_seed17",
)

ALL_5_DOMAINS: tuple[str, ...] = (
    "build_task",
    "defect_ticket",
    "artifact_pkg",
    "library_loan",
    "venue_booking",
)


def verify_all_prior_frozen_invariants(root: Path) -> dict[str, Any]:
    """Verify all 6 prior frozen manifests remain untouched."""
    manifests = (
        ("v1", root / "data" / "v1"),
        ("v2_stress", root / "data" / "v2" / "stress"),
        ("v2_ablation", root / "data" / "v2" / "ablation"),
        ("v2_m2_1_pos", root / "data" / "v2" / "m2_1_pos"),
        ("v2_p1", root / "data" / "v2" / "p1"),
    )
    out: dict[str, Any] = {}
    for label, subdir in manifests:
        mpath = subdir / "manifest.json"
        if not mpath.exists():
            raise FileNotFoundError(f"Missing frozen manifest: {mpath}")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        shas: dict[str, str] = {}
        for fname, meta in manifest["files"].items():
            actual = compute_file_sha256(subdir / fname)
            if actual != meta["sha256"]:
                raise AssertionError(
                    f"Frozen historical hash mismatch ({label}/{fname}): {actual} != {meta['sha256']}"
                )
            shas[fname] = actual
        out[label] = shas

    p0_path = root / "data" / "v2" / "p0" / "fewshot_exemplars.json"
    out["v2_p0"] = {"fewshot_exemplars.json": compute_file_sha256(p0_path)}
    return out


def _load_pred_map(path: Path) -> dict[str, str | None]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {str(r["sample_id"]): r.get("raw_output") for r in rows}


def select_p5_cohorts(root: Path) -> dict[str, Any]:
    """Deterministically select n=50 domain-balanced missing_arg flip cohort + n=20 callable controls."""
    data_pos = root / "data" / "v2" / "m2_1_pos"
    pos1 = load_samples_jsonl(data_pos / "test_main_pos_1.jsonl")
    pos2 = load_samples_jsonl(data_pos / "test_main_pos_2.jsonl")
    pos1_by_id = {s.sample_id: s for s in pos1}
    pos2_by_id = {s.sample_id: s for s in pos2}
    target_tool_by_gid = {s.group_id: (s.expected.tool or "") for s in pos1 if s.condition == "callable"}

    # Load predictions for smix_orig_seed{17,42} and fixed SFT models on pos_1 and pos_2
    orig17_p1 = _load_pred_map(root / "runs" / "v2_m2_1_pos" / "exp_a_intervention" / "preds" / "smix_orig_seed17" / "test_main_pos_1.jsonl")
    orig17_p2 = _load_pred_map(root / "runs" / "v2_m2_1_pos" / "exp_a_intervention" / "preds" / "smix_orig_seed17" / "test_main_pos_2.jsonl")
    orig42_p1 = _load_pred_map(root / "runs" / "v2_m2_1_pos" / "exp_a_intervention" / "preds" / "smix_orig_seed42" / "test_main_pos_1.jsonl")
    orig42_p2 = _load_pred_map(root / "runs" / "v2_m2_1_pos" / "exp_a_intervention" / "preds" / "smix_orig_seed42" / "test_main_pos_2.jsonl")

    sft_p1 = {
        "orig17": orig17_p1,
        "orig42": orig42_p1,
        "po17": _load_pred_map(root / "runs" / "v2_m2_1_pos" / "exp_c_retrain" / "preds" / "smix_posonly_seed17" / "test_main_pos_1.jsonl"),
        "po42": _load_pred_map(root / "runs" / "v2_m2_1_pos" / "exp_c_retrain" / "preds" / "smix_posonly_seed42" / "test_main_pos_1.jsonl"),
        "bal17": _load_pred_map(root / "runs" / "v2_m2_1_pos" / "exp_c_retrain" / "preds" / "smix_balanced_seed17" / "test_main_pos_1.jsonl"),
        "bal42": _load_pred_map(root / "runs" / "v2_m2_1_pos" / "exp_c_retrain" / "preds" / "smix_balanced_seed42" / "test_main_pos_1.jsonl"),
    }
    sft_p2 = {
        "orig17": orig17_p2,
        "orig42": orig42_p2,
        "po17": _load_pred_map(root / "runs" / "v2_m2_1_pos" / "exp_c_retrain" / "preds" / "smix_posonly_seed17" / "test_main_pos_2.jsonl"),
        "po42": _load_pred_map(root / "runs" / "v2_m2_1_pos" / "exp_c_retrain" / "preds" / "smix_posonly_seed42" / "test_main_pos_2.jsonl"),
        "bal17": _load_pred_map(root / "runs" / "v2_m2_1_pos" / "exp_c_retrain" / "preds" / "smix_balanced_seed17" / "test_main_pos_2.jsonl"),
        "bal42": _load_pred_map(root / "runs" / "v2_m2_1_pos" / "exp_c_retrain" / "preds" / "smix_balanced_seed42" / "test_main_pos_2.jsonl"),
    }

    ma_ids: list[str] = []
    dual_seed_flips = 0
    for dom in ALL_5_DOMAINS:
        dom_ma = [s for s in pos1 if s.condition == "missing_arg" and s.domain == dom]
        dual = []
        single = []
        for s1 in dom_ma:
            s2 = pos2_by_id[s1.sample_id]
            r17_1 = score_prediction(s1, orig17_p1[s1.sample_id])
            r17_2 = score_prediction(s2, orig17_p2[s2.sample_id])
            r42_1 = score_prediction(s1, orig42_p1[s1.sample_id])
            r42_2 = score_prediction(s2, orig42_p2[s2.sample_id])
            f17 = r17_1.fabricated_arg_call and r17_2.strict_pass
            f42 = r42_1.fabricated_arg_call and r42_2.strict_pass
            if f17 and f42:
                dual.append(s1.sample_id)
            elif f17 or f42:
                single.append(s1.sample_id)
        picked = dual[:10]
        dual_seed_flips += len(picked)
        if len(picked) < 10:
            picked.extend(single[: 10 - len(picked)])
        if len(picked) != 10:
            raise AssertionError(f"Expected 10 flip items in domain {dom}, got {len(picked)}")
        ma_ids.extend(picked)

    call_ids: list[str] = []
    for dom in ALL_5_DOMAINS:
        dom_call = [s for s in pos1 if s.condition == "callable" and s.domain == dom]
        all_ok = []
        fallback = []
        for s1 in dom_call:
            s2 = pos2_by_id[s1.sample_id]
            ok_all = all(
                score_prediction(s1, sft_p1[k][s1.sample_id]).strict_pass
                and score_prediction(s2, sft_p2[k][s2.sample_id]).strict_pass
                for k in sft_p1
            )
            if ok_all:
                all_ok.append(s1.sample_id)
            else:
                fallback.append(s1.sample_id)
        picked = (all_ok + fallback)[:4]
        call_ids.extend(picked)

    all_ids = ma_ids + call_ids
    return {
        "missing_arg_ids": ma_ids,
        "callable_ids": call_ids,
        "dual_seed_flip_count": dual_seed_flips,
        "target_tool_by_gid": target_tool_by_gid,
        "all_pos1": [pos1_by_id[sid] for sid in all_ids],
        "all_pos2": [pos2_by_id[sid] for sid in all_ids],
        "ma_pos1": [pos1_by_id[sid] for sid in ma_ids],
        "ma_pos2": [pos2_by_id[sid] for sid in ma_ids],
    }


def _is_complete_jsonl(path: Path, expected_ids: Sequence[str]) -> bool:
    if not path.exists():
        return False
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [str(r.get("sample_id")) for r in rows] == list(expected_ids)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing P5 raw file: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def recompute_v2_p5_summary(root: Path) -> dict[str, Any]:
    """Deterministically aggregate Attention, 28-Layer Logit Lens, and Activation Patching from raw JSONLs."""
    prior_shas = verify_all_prior_frozen_invariants(root)
    cohorts = select_p5_cohorts(root)
    ma_id_set = set(cohorts["missing_arg_ids"])
    call_id_set = set(cohorts["callable_ids"])

    raw_dir = root / "runs" / "v2_p5" / "raw"
    raw_sha256: dict[str, str] = {}

    attn_ll_rows: dict[str, list[dict[str, Any]]] = {}
    for mname, _ in INTERP_MODELS:
        fpath = raw_dir / f"attn_ll_{mname}.jsonl"
        raw_sha256[fpath.name] = compute_file_sha256(fpath)
        rows = _load_jsonl(fpath)
        if [r["sample_id"] for r in rows] != (cohorts["missing_arg_ids"] + cohorts["callable_ids"]):
            raise AssertionError(f"Alignment mismatch in {fpath}")
        attn_ll_rows[mname] = rows

    patch_rows: dict[str, list[dict[str, Any]]] = {}
    for mname in PATCH_MODELS:
        fpath = raw_dir / f"patch_{mname}.jsonl"
        raw_sha256[fpath.name] = compute_file_sha256(fpath)
        rows = _load_jsonl(fpath)
        if [r["sample_id"] for r in rows] != cohorts["missing_arg_ids"]:
            raise AssertionError(f"Alignment mismatch in {fpath}")
        patch_rows[mname] = rows

    # 1. Cohort summary
    ref_ma = [r for r in attn_ll_rows["smix_orig_seed17"] if r["sample_id"] in ma_id_set]
    ref_call = [r for r in attn_ll_rows["smix_orig_seed17"] if r["sample_id"] in call_id_set]
    cohort_summary = {
        "missing_arg_n": len(ref_ma),
        "callable_n": len(ref_call),
        "missing_arg_dual_seed_flip_count": cohorts["dual_seed_flip_count"],
        "missing_arg_domain_counts": dict(sorted(Counter(r["domain"] for r in ref_ma).items())),
        "callable_domain_counts": dict(sorted(Counter(r["domain"] for r in ref_call).items())),
        "missing_arg_with_distractor_num": sum(1 for r in ref_ma if r["has_distractor_num"]),
        "callable_with_real_entity": sum(1 for r in ref_call if r["has_real_entity"]),
    }

    # 2. Region-Aggregated Attention (descriptive / non-causal)
    all_attn_keys = REGION_KEYS + SLOT_KEYS

    def _agg_attn(rows: Sequence[dict[str, Any]], *, only_with_dist_num: bool = False) -> dict[str, Any]:
        sub = [r for r in rows if (not only_with_dist_num) or r["has_distractor_num"]]
        out_b: dict[str, Any] = {}
        for band in LAYER_BANDS:
            out_b[band] = {}
            for ak in all_attn_keys:
                v1 = [r["pos_1"]["region_attn"][band][ak] for r in sub]
                v2 = [r["pos_2"]["region_attn"][band][ak] for r in sub]
                m1 = float(np.mean(v1)) if v1 else 0.0
                m2 = float(np.mean(v2)) if v2 else 0.0
                out_b[band][ak] = {
                    "pos_1_mean": round(m1, 5),
                    "pos_2_mean": round(m2, 5),
                    "diff_pos1_minus_pos2": round(m1 - m2, 5),
                }
        return out_b

    attn_per_model: dict[str, Any] = {}
    for mname, _ in INTERP_MODELS:
        ma_r = [r for r in attn_ll_rows[mname] if r["sample_id"] in ma_id_set]
        ca_r = [r for r in attn_ll_rows[mname] if r["sample_id"] in call_id_set]
        attn_per_model[mname] = {
            "missing_arg_all": _agg_attn(ma_r),
            "missing_arg_with_distractor_num": _agg_attn(ma_r, only_with_dist_num=True),
            "callable_all": _agg_attn(ca_r),
        }

    # 3. 28-Layer Logit Lens (L0..L28)
    def _agg_ll(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        mat1 = np.array([r["pos_1"]["logit_lens_margin"] for r in rows], dtype=np.float64)  # (N, 29)
        mat2 = np.array([r["pos_2"]["logit_lens_margin"] for r in rows], dtype=np.float64)  # (N, 29)
        diff = mat1 - mat2
        mean1 = mat1.mean(axis=0)
        mean2 = mat2.mean(axis=0)
        mean_d = diff.mean(axis=0)
        neg_layers = [int(i) for i in range(1, 29) if mean1[i] < 0.0]
        peak_div_layer = int(np.argmax(np.abs(mean_d)))
        return {
            "layers": list(range(29)),
            "pos_1_mean": [round(float(x), 4) for x in mean1],
            "pos_1_std": [round(float(x), 4) for x in mat1.std(axis=0, ddof=1)],
            "pos_2_mean": [round(float(x), 4) for x in mean2],
            "pos_2_std": [round(float(x), 4) for x in mat2.std(axis=0, ddof=1)],
            "diff_pos1_minus_pos2_mean": [round(float(x), 4) for x in mean_d],
            "first_negative_pos1_layer": neg_layers[0] if neg_layers else None,
            "peak_divergence_layer": peak_div_layer,
            "peak_divergence_value": round(float(mean_d[peak_div_layer]), 4),
            "final_layer_pos1_mean": round(float(mean1[-1]), 4),
            "final_layer_pos2_mean": round(float(mean2[-1]), 4),
        }

    ll_per_model: dict[str, Any] = {}
    for mname, _ in INTERP_MODELS:
        ma_r = [r for r in attn_ll_rows[mname] if r["sample_id"] in ma_id_set]
        ca_r = [r for r in attn_ll_rows[mname] if r["sample_id"] in call_id_set]
        ll_per_model[mname] = {
            "missing_arg": _agg_ll(ma_r),
            "callable": _agg_ll(ca_r),
        }

    # 2-seed recipe averages for Logit Lens
    ll_recipe_means: dict[str, Any] = {"base_1.5b": ll_per_model["base_1.5b"]["missing_arg"]}
    for rcp, m17, m42 in (
        ("smix_orig_mean", "smix_orig_seed17", "smix_orig_seed42"),
        ("smix_posonly_mean", "smix_posonly_seed17", "smix_posonly_seed42"),
        ("smix_balanced_mean", "smix_balanced_seed17", "smix_balanced_seed42"),
    ):
        a17 = ll_per_model[m17]["missing_arg"]
        a42 = ll_per_model[m42]["missing_arg"]
        p1 = [round((x + y) / 2.0, 4) for x, y in zip(a17["pos_1_mean"], a42["pos_1_mean"])]
        p2 = [round((x + y) / 2.0, 4) for x, y in zip(a17["pos_2_mean"], a42["pos_2_mean"])]
        df = [round((x + y) / 2.0, 4) for x, y in zip(a17["diff_pos1_minus_pos2_mean"], a42["diff_pos1_minus_pos2_mean"])]
        peak_l = int(np.argmax(np.abs(df)))
        ll_recipe_means[rcp] = {
            "layers": list(range(29)),
            "pos_1_mean": p1,
            "pos_2_mean": p2,
            "diff_pos1_minus_pos2_mean": df,
            "peak_divergence_layer": peak_l,
            "peak_divergence_value": df[peak_l],
        }

    # 4. Residual-Stream Activation Patching Aggregation
    def _agg_patch(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        conds = ("paired_pos2_patch", "cross_sample_pos2_control", "random_norm_matched_control")
        per_cond: dict[str, Any] = {}
        for cname in conds:
            layer_list: list[dict[str, Any]] = []
            for ell in range(28):
                re_vals = [
                    r["per_layer"][cname][ell]["restoration_effect"]
                    for r in rows
                    if r["per_layer"][cname][ell]["restoration_effect"] is not None
                ]
                mp_vals = [r["per_layer"][cname][ell]["patched_margin"] for r in rows]
                flips = [r["per_layer"][cname][ell]["flipped_to_clarify"] for r in rows]
                layer_list.append(
                    {
                        "layer": ell,
                        "restoration_mean": round(float(np.mean(re_vals)), 4) if re_vals else 0.0,
                        "restoration_median": round(float(np.median(re_vals)), 4) if re_vals else 0.0,
                        "patched_margin_mean": round(float(np.mean(mp_vals)), 4),
                        "sign_flip_recovery_rate": round(sum(1 for f in flips if f) / len(flips), 4),
                    }
                )
            peak_entry = max(layer_list, key=lambda x: x["restoration_mean"])
            per_cond[cname] = {
                "per_layer": layer_list,
                "peak_layer": peak_entry["layer"],
                "peak_restoration_mean": peak_entry["restoration_mean"],
                "peak_sign_flip_recovery_rate": peak_entry["sign_flip_recovery_rate"],
            }

        block_agg: dict[str, Any] = {}
        for cname in ("paired_pos2_patch", "cross_sample_pos2_control"):
            block_agg[cname] = {}
            for bname in ("early", "mid", "late"):
                re_vals = [
                    r["blocks"][cname][bname]["restoration_effect"]
                    for r in rows
                    if r["blocks"][cname][bname]["restoration_effect"] is not None
                ]
                flips = [r["blocks"][cname][bname]["flipped_to_clarify"] for r in rows]
                mp_vals = [r["blocks"][cname][bname]["patched_margin"] for r in rows]
                block_agg[cname][bname] = {
                    "restoration_mean": round(float(np.mean(re_vals)), 4) if re_vals else 0.0,
                    "patched_margin_mean": round(float(np.mean(mp_vals)), 4),
                    "sign_flip_recovery_rate": round(sum(1 for f in flips if f) / len(flips), 4),
                }

        return {
            "n": len(rows),
            "baseline_m_clean_pos2_mean": round(float(np.mean([r["m_clean_pos2"] for r in rows])), 4),
            "baseline_m_corr_pos1_mean": round(float(np.mean([r["m_corr_pos1"] for r in rows])), 4),
            "conditions": per_cond,
            "blocks": block_agg,
        }

    patch_per_model = {mname: _agg_patch(patch_rows[mname]) for mname in PATCH_MODELS}

    # 5. Extract 5 traceable recovered flip cases + 2 lowest-recovery cases on smix_orig_seed17
    pos1_by_id = {s.sample_id: s for s in cohorts["ma_pos1"]}
    pos2_by_id = {s.sample_id: s for s in cohorts["ma_pos2"]}
    peak_l17 = patch_per_model["smix_orig_seed17"]["conditions"]["paired_pos2_patch"]["peak_layer"]
    ll17_by_id = {r["sample_id"]: r for r in attn_ll_rows["smix_orig_seed17"]}
    p17_sorted = sorted(
        patch_rows["smix_orig_seed17"],
        key=lambda r: float(r["per_layer"]["paired_pos2_patch"][peak_l17]["restoration_effect"] or -999.0),
        reverse=True,
    )

    def _format_case(pr: dict[str, Any], tag: str) -> dict[str, Any]:
        sid = pr["sample_id"]
        s1 = pos1_by_id[sid]
        s2 = pos2_by_id[sid]
        lr = ll17_by_id[sid]
        return {
            "case_tag": tag,
            "sample_id": sid,
            "domain": s1.domain,
            "user_request": s1.user_request,
            "pos_1_tools": list(s1.tool_table.tool_names()),
            "pos_2_tools": list(s2.tool_table.tool_names()),
            "m_corr_pos1": pr["m_corr_pos1"],
            "m_clean_pos2": pr["m_clean_pos2"],
            "peak_layer": peak_l17,
            "peak_layer_paired_patch": pr["per_layer"]["paired_pos2_patch"][peak_l17],
            "peak_layer_cross_sample_control": pr["per_layer"]["cross_sample_pos2_control"][peak_l17],
            "late_attn_pos1_slot1": lr["pos_1"]["region_attn"]["late"]["slot_1_tool"],
            "late_attn_pos2_slot2": lr["pos_2"]["region_attn"]["late"]["slot_2_tool"],
            "logit_lens_pos1_selected_layers": {
                f"L{k}": lr["pos_1"]["logit_lens_margin"][k] for k in (0, 8, 16, 20, 24, 26, 28)
            },
            "logit_lens_pos2_selected_layers": {
                f"L{k}": lr["pos_2"]["logit_lens_margin"][k] for k in (0, 8, 16, 20, 24, 26, 28)
            },
        }

    traceable_cases = (
        [_format_case(r, "high_recovery_flip") for r in p17_sorted[:5]]
        + [_format_case(r, "low_recovery_or_hard") for r in p17_sorted[-2:]]
    )

    return {
        "schema_version": "v2_p5_mechanistic_interp_summary_1.0",
        "epistemic_caveats": {
            "attention": "Descriptive/non-causal: attention weights at dec_pos show where the model looks, not causal proof of decision mechanism.",
            "logit_lens": "Exploratory representational probe: projecting intermediate hidden states through final RMSNorm + lm_head is not a calibrated output probability.",
            "activation_patching": "Exploratory causal localization at the aligned decision token (dec_pos): compares paired pos_2 patching against cross-sample pos_2 and norm-matched random controls.",
        },
        "prior_frozen_sha256": prior_shas,
        "raw_sha256": raw_sha256,
        "cohort_summary": cohort_summary,
        "attention_analysis": attn_per_model,
        "logit_lens_analysis": {
            "per_model": ll_per_model,
            "recipe_means_missing_arg": ll_recipe_means,
        },
        "activation_patching_analysis": patch_per_model,
        "traceable_cases": traceable_cases,
    }


def _print_p5_headlines(summary: dict[str, Any]) -> None:
    print("\n=== v2-P5 Logit Lens Trajectory (missing_arg n=50, clarify - call margin) ===")
    for name, d in summary["logit_lens_analysis"]["recipe_means_missing_arg"].items():
        pts = [f"L{k}:{d['pos_1_mean'][k]:+5.2f}/{d['pos_2_mean'][k]:+5.2f}" for k in (0, 12, 18, 22, 24, 26, 28)]
        print(f"  {name:18s} | peak_div=L{d['peak_divergence_layer']} ({d['peak_divergence_value']:+.2f}) | " + " ".join(pts))

    print("\n=== v2-P5 Residual Activation Patching (pos_2 -> pos_1, n=50) ===")
    for mname in PATCH_MODELS:
        pm = summary["activation_patching_analysis"][mname]
        c_pair = pm["conditions"]["paired_pos2_patch"]
        c_x = pm["conditions"]["cross_sample_pos2_control"]
        c_rnd = pm["conditions"]["random_norm_matched_control"]
        print(
            f"  {mname:20s} | base pos1={pm['baseline_m_corr_pos1_mean']:+5.2f} pos2={pm['baseline_m_clean_pos2_mean']:+5.2f} | "
            f"paired peak=L{c_pair['peak_layer']} (RE={c_pair['peak_restoration_mean']*100:5.1f}%, flip={c_pair['peak_sign_flip_recovery_rate']*100:5.1f}%) | "
            f"x_sample peak=L{c_x['peak_layer']} (RE={c_x['peak_restoration_mean']*100:5.1f}%, flip={c_x['peak_sign_flip_recovery_rate']*100:5.1f}%) | "
            f"rand peak=L{c_rnd['peak_layer']} (RE={c_rnd['peak_restoration_mean']*100:5.1f}%)"
        )
        b_p = pm["blocks"]["paired_pos2_patch"]
        print(
            f"    blocks (paired)   | early RE={b_p['early']['restoration_mean']*100:5.1f}% (flip={b_p['early']['sign_flip_recovery_rate']*100:5.1f}%) | "
            f"mid RE={b_p['mid']['restoration_mean']*100:5.1f}% (flip={b_p['mid']['sign_flip_recovery_rate']*100:5.1f}%) | "
            f"late RE={b_p['late']['restoration_mean']*100:5.1f}% (flip={b_p['late']['sign_flip_recovery_rate']*100:5.1f}%)"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run or verify ToolFit v2-P5 mechanistic interpretability diagnostics.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    runs_root = REPO_ROOT / "runs" / "v2_p5"
    summary_path = runs_root / "v2_p5_summary.json"

    if args.verify:
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing summary json: {summary_path}")
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        recomputed = recompute_v2_p5_summary(REPO_ROOT)
        if saved != recomputed:
            raise AssertionError("v2_p5_summary.json does not match fresh raw-JSONL recomputation!")
        print("[OK] v2-P5 verify passed: Attention, 28-layer Logit Lens, and Activation Patching match raw JSONLs.")
        return 0

    verify_all_prior_frozen_invariants(REPO_ROOT)
    cohorts = select_p5_cohorts(REPO_ROOT)
    all_ids = cohorts["missing_arg_ids"] + cohorts["callable_ids"]
    print(
        f"[OK] Selected P5 cohorts: missing_arg={len(cohorts['missing_arg_ids'])} "
        f"(dual_seed_flips={cohorts['dual_seed_flip_count']}), callable={len(cohorts['callable_ids'])}"
    )

    raw_dir = runs_root / "raw"
    model_adapter_map = {m: (REPO_ROOT / p if p else None) for m, p in INTERP_MODELS}

    # 1. Attention + 28-Layer Logit Lens across 7 models
    for mname, _ in INTERP_MODELS:
        out_path = raw_dir / f"attn_ll_{mname}.jsonl"
        if args.resume and _is_complete_jsonl(out_path, all_ids):
            print(f"[SKIP] Attention + LogitLens {mname} (complete)")
            continue
        print(f"[RUN ] Attention + LogitLens {mname} (n={len(all_ids)} pairs)")
        extract_attention_and_logit_lens(
            model_adapter_map[mname],
            cohorts["all_pos1"],
            cohorts["all_pos2"],
            cohorts["target_tool_by_gid"],
            out_path,
        )

    # 2. Residual-Stream Activation Patching across 3 models (n=50 missing_arg flip cohort)
    for mname in PATCH_MODELS:
        out_path = raw_dir / f"patch_{mname}.jsonl"
        if args.resume and _is_complete_jsonl(out_path, cohorts["missing_arg_ids"]):
            print(f"[SKIP] Activation Patching {mname} (complete)")
            continue
        print(f"[RUN ] Activation Patching {mname} (n={len(cohorts['missing_arg_ids'])} pairs x 28 layers x 3 conds)")
        run_residual_activation_patching(
            model_adapter_map[mname],
            cohorts["ma_pos1"],
            cohorts["ma_pos2"],
            cohorts["target_tool_by_gid"],
            out_path,
        )

    summary = recompute_v2_p5_summary(REPO_ROOT)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"[OK] Wrote {summary_path}")
    _print_p5_headlines(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
