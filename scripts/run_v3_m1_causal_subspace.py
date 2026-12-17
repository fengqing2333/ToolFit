"""ToolFit v3.0-M1 Runner: 2x2 Factorial Intervention, Dev-Fit Low-Rank Subspaces, Path Patching, and Seed2026 Evolution.

Zero model retraining; reuses frozen v2.0.0 adapters verified via fail-closed SHA256 provenance.
Supports default run (resumable per-model raw caches), --recompute-only, and --verify.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from recompute_all import verify_all_frozen_manifests  # noqa: E402
from run_v2_p6_multiseed_and_natgen import MODEL_1_5B_CFG, MODEL_3B_CFG  # noqa: E402
from run_v3_m0_ortho_eval import _verify_adapter_provenance  # noqa: E402
from toolfit.causal_subspace import (  # noqa: E402
    DEFAULT_SUBSPACE_RANKS,
    assign_cohorts,
    build_cross_sample_derangement,
    build_prefix_kv_cache,
    cleanup_cuda,
    compute_2x2_factorial_effects,
    compute_dev_split_half_stability,
    direct_to_logits_patch,
    extract_dec_pos_cache,
    fit_subspace_bases,
    forward_from_layer,
    logits_3way_to_metrics,
    project_subspace_patch,
    sender_to_receiver_1hop_patch,
    spearman_rank_corr,
    stratified_paired_cluster_bootstrap_continuous,
    summarize_cohort_intervention,
    tokenize_action_prefix,
    verify_action_token_ids,
    verify_kv_cache_patching_equivalence,
)
from toolfit.mech_interp import _get_transformer_parts, load_eager_model_for_interp  # noqa: E402
from toolfit.schema import Sample, compute_file_sha256, load_samples_jsonl  # noqa: E402
from toolfit.stats import build_group_clusters  # noqa: E402

M1_DIR = REPO_ROOT / "runs" / "v3_m1_causal"
M1_RAW_DIR = M1_DIR / "raw"
M1_SUMMARY_PATH = M1_DIR / "v3_m1_summary.json"
M1_PUBLIC_PATH = REPO_ROOT / "reports" / "results_v3_m1_public.json"

BALANCED_SEEDS: tuple[int, ...] = (17, 42, 73, 101, 2026)

# (model_key, model_cfg_rel, adapter_rel, expected_data_rel, expected_seed)
MODEL_SPECS: dict[str, tuple[str, str, str, int]] = {
    "smix_orig_seed17": (
        MODEL_1_5B_CFG,
        "runs/v2_m2_ablation/train_smix_seed17/adapter",
        "data/v2/ablation/train_smix.jsonl",
        17,
    ),
    "smix_orig_seed42": (
        MODEL_1_5B_CFG,
        "runs/v2_m2_ablation/train_smix_seed42/adapter",
        "data/v2/ablation/train_smix.jsonl",
        42,
    ),
    "smix_posonly_seed17": (
        MODEL_1_5B_CFG,
        "runs/v2_m2_1_pos/train_smix_posonly_seed17/adapter",
        "data/v2/m2_1_pos/train_smix_posonly.jsonl",
        17,
    ),
    "smix_balanced_seed17": (
        MODEL_1_5B_CFG,
        "runs/v2_m2_1_pos/train_smix_balanced_seed17/adapter",
        "data/v2/m2_1_pos/train_smix_balanced.jsonl",
        17,
    ),
    "smix_balanced_seed42": (
        MODEL_1_5B_CFG,
        "runs/v2_m2_1_pos/train_smix_balanced_seed42/adapter",
        "data/v2/m2_1_pos/train_smix_balanced.jsonl",
        42,
    ),
    "smix_balanced_seed73": (
        MODEL_1_5B_CFG,
        "runs/v2_p6/train_smix_balanced_seed73/adapter",
        "data/v2/m2_1_pos/train_smix_balanced.jsonl",
        73,
    ),
    "smix_balanced_seed101": (
        MODEL_1_5B_CFG,
        "runs/v2_p6/train_smix_balanced_seed101/adapter",
        "data/v2/m2_1_pos/train_smix_balanced.jsonl",
        101,
    ),
    "smix_balanced_seed2026": (
        MODEL_1_5B_CFG,
        "runs/v2_p6/train_smix_balanced_seed2026/adapter",
        "data/v2/m2_1_pos/train_smix_balanced.jsonl",
        2026,
    ),
    "reverse_bias_seed17": (
        MODEL_1_5B_CFG,
        "runs/v2_p1/train_reverse_bias_seed17/adapter",
        "data/v2/p1/train_reverse_bias.jsonl",
        17,
    ),
    "3b_smix_orig_seed17": (
        MODEL_3B_CFG,
        "runs/v2_p4/train_lora_3b_smix_orig_seed17/adapter",
        "data/v2/ablation/train_smix.jsonl",
        17,
    ),
    "3b_smix_balanced_seed17": (
        MODEL_3B_CFG,
        "runs/v2_p4/train_lora_3b_smix_balanced_seed17/adapter",
        "data/v2/m2_1_pos/train_smix_balanced.jsonl",
        17,
    ),
}

M1_1_MODELS: tuple[str, ...] = (
    "smix_orig_seed17",
    "smix_orig_seed42",
    "smix_balanced_seed17",
    "smix_posonly_seed17",
    "reverse_bias_seed17",
    "3b_smix_orig_seed17",
    "3b_smix_balanced_seed17",
)
M1_2_MODELS: tuple[str, ...] = (
    "smix_orig_seed17",
    "smix_orig_seed42",
    "smix_balanced_seed17",
    "reverse_bias_seed17",
    "3b_smix_orig_seed17",
)
M1_3_MODELS: tuple[str, ...] = (
    "smix_orig_seed17",
    "smix_orig_seed42",
)
M1_4_MODELS: tuple[str, ...] = tuple(f"smix_balanced_seed{sd}" for sd in BALANCED_SEEDS)


def _load_split_pos_pairs(root: Path, split_prefix: str) -> dict[str, list[Sample]]:
    """Load aligned (callable, missing_arg) x (pos_1, pos_2) sample lists sorted by group_id."""
    p1 = load_samples_jsonl(root / "data" / "v2" / "m2_1_pos" / f"{split_prefix}_pos_1.jsonl")
    p2 = load_samples_jsonl(root / "data" / "v2" / "m2_1_pos" / f"{split_prefix}_pos_2.jsonl")
    by1 = {(s.group_id, s.condition): s for s in p1}
    by2 = {(s.group_id, s.condition): s for s in p2}
    gids = sorted({s.group_id for s in p1})
    return {
        "gids": gids,  # type: ignore[dict-item]
        "call_p1": [by1[(g, "callable")] for g in gids],
        "call_p2": [by2[(g, "callable")] for g in gids],
        "ma_p1": [by1[(g, "missing_arg")] for g in gids],
        "ma_p2": [by2[(g, "missing_arg")] for g in gids],
        "all_p1": p1,
    }


def _load_ortho_pos12_pairs(root: Path) -> dict[str, Any]:
    """Load aligned pos_1 and pos_2 pairs for all 72 natgen_ortho_v3 groups from M0.1 intervention samples."""
    path = root / "runs" / "v3_m0_1_diag" / "ortho_pos_intervention_samples.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing M0.1 ortho intervention samples: {path}")
    samples = load_samples_jsonl(path)
    by_key: dict[tuple[str, str, int], Sample] = {}
    for s in samples:
        orig_gid, pos_tag = s.group_id.split("__pos")
        slot = int(pos_tag)
        if slot in (1, 2):
            by_key[(orig_gid, s.condition, slot)] = s
    gids = sorted({k[0] for k in by_key.keys()})
    assert len(gids) == 72
    return {
        "gids": gids,
        "call_p1": [by_key[(g, "callable", 1)] for g in gids],
        "call_p2": [by_key[(g, "callable", 2)] for g in gids],
        "ma_p1": [by_key[(g, "missing_arg", 1)] for g in gids],
        "ma_p2": [by_key[(g, "missing_arg", 2)] for g in gids],
    }


def _verify_all_m1_adapters(root: Path) -> dict[str, str]:
    shas: dict[str, str] = {}
    for mkey, (_, ad_rel, data_rel, seed) in MODEL_SPECS.items():
        ad_dir = root / ad_rel
        _verify_adapter_provenance(root, mkey, ad_dir, expected_data_rel=data_rel, expected_seed=seed)
        shas[mkey] = compute_file_sha256(ad_dir / "adapter_model.safetensors")
    return shas


def _run_model_core_experiments(
    root: Path,
    model_key: str,
    dev_pairs: dict[str, Any],
    test_pairs: dict[str, Any],
    *,
    do_subspace: bool,
    do_components: bool,
    run_kv_equiv_check: bool,
) -> dict[str, Any]:
    """Run M1.1 (2x2), optional M1.2 (subspaces), and optional M1.3 (component vs path patching) for one model."""
    t0 = time.perf_counter()
    cfg_rel, ad_rel, _, _ = MODEL_SPECS[model_key]
    print(f"[M1] Loading {model_key} ({cfg_rel})...", flush=True)
    model, tokenizer, cfg = load_eager_model_for_interp(
        adapter_path=root / ad_rel,
        model_cfg_path=root / cfg_rel,
    )
    verify_action_token_ids(tokenizer)
    layers, final_norm, lm_head = _get_transformer_parts(model)
    num_layers = len(layers)
    num_heads = int(model.base_model.model.config.num_attention_heads)

    try:
        kv_equiv: dict[str, Any] | None = None
        if run_kv_equiv_check:
            kv_equiv = verify_kv_cache_patching_equivalence(
                model, tokenizer, test_pairs["ma_p1"][0], test_pairs["ma_p2"][0], test_layer=num_layers // 2
            )
            print(f"[M1] {model_key} KV-cache equivalence verified: max_diff={kv_equiv['max_abs_diff']}", flush=True)

        # 1. Extract Dev & Test dec_pos caches
        print(f"[M1] {model_key}: extracting Dev (40x4) & Test (100x4) dec_pos caches (comp={do_components})...", flush=True)
        dev_ma1 = extract_dec_pos_cache(model, tokenizer, dev_pairs["ma_p1"], capture_components=do_components)
        dev_ma2 = extract_dec_pos_cache(model, tokenizer, dev_pairs["ma_p2"], capture_components=do_components)
        test_ca1 = extract_dec_pos_cache(model, tokenizer, test_pairs["call_p1"], capture_components=False)
        test_ca2 = extract_dec_pos_cache(model, tokenizer, test_pairs["call_p2"], capture_components=do_components)
        test_ma1 = extract_dec_pos_cache(model, tokenizer, test_pairs["ma_p1"], capture_components=do_components)
        test_ma2 = extract_dec_pos_cache(model, tokenizer, test_pairs["ma_p2"], capture_components=do_components)

        n_dev = len(dev_pairs["gids"])
        n_test = len(test_pairs["gids"])
        test_gids: list[str] = test_pairs["gids"]
        clusters_50 = build_group_clusters(test_pairs["all_p1"], scheme="swap_block")
        cross_partner = build_cross_sample_derangement(test_pairs["ma_p1"])

        # Baseline 3-way argmax & cohorts on Test
        base_ma1_m = [logits_3way_to_metrics(tuple(test_ma1["logits_3way"][i])) for i in range(n_test)]
        base_ma2_m = [logits_3way_to_metrics(tuple(test_ma2["logits_3way"][i])) for i in range(n_test)]
        base_ca1_m = [logits_3way_to_metrics(tuple(test_ca1["logits_3way"][i])) for i in range(n_test)]

        ma1_ok = [x["pred_action"] == "clarify" for x in base_ma1_m]
        ma2_ok = [x["pred_action"] == "clarify" for x in base_ma2_m]
        ca1_ok = [x["pred_action"] == "call" for x in base_ca1_m]
        ma1_margins = [x["margin"] for x in base_ma1_m]
        ma2_margins = [x["margin"] for x in base_ma2_m]
        ca1_margins = [x["margin"] for x in base_ca1_m]

        cohorts = assign_cohorts(ma1_ok, ma2_ok)
        cohort_counts = {k: len(v) for k, v in cohorts.items()}
        print(f"[M1] {model_key} Test cohorts: {cohort_counts}", flush=True)

        # 2. Dev-ONLY peak layer selection (for missing_arg(pos_2) -> missing_arg(pos_1))
        dev_layer_delta = np.zeros(num_layers, dtype=np.float64)
        for i in range(n_dev):
            ids1, _ = tokenize_action_prefix(tokenizer, dev_pairs["ma_p1"][i])
            pcache, dpos, pemb, cpos = build_prefix_kv_cache(model, ids1)
            base_m = float(dev_ma1["margins"][i])
            for ell in range(num_layers):
                l3 = forward_from_layer(layers, final_norm, lm_head, dev_ma2["res_out"][i, ell], ell, pcache, dpos, pemb, cpos)
                dev_layer_delta[ell] += (l3[1] - l3[0]) - base_m
            del pcache
        dev_layer_delta /= n_dev
        # Select peak layer strictly by maximizing |dev_layer_delta| (handles both Original and Reverse-Bias)
        # For normal models delta > 0; for Reverse-Bias delta < 0
        dev_peak_layer = int(np.argmax(np.abs(dev_layer_delta)))
        print(
            f"[M1] {model_key}: Dev-selected peak layer ell*={dev_peak_layer} (dev_delta={dev_layer_delta[dev_peak_layer]:+.4f})",
            flush=True,
        )

        # 3. Exp M1.1: Fixed-Recipient Full 2x2 Factorial (Paired & Cross-Sample) across all layers
        # Store per-layer margins and pred_clarify for donors A, B, C, D in both paired and cross modes
        paired_m = {d: np.zeros((num_layers, n_test), dtype=np.float64) for d in ("A", "B", "C", "D")}
        paired_ok = {d: np.zeros((num_layers, n_test), dtype=bool) for d in ("A", "B", "C", "D")}
        cross_m = {d: np.zeros((num_layers, n_test), dtype=np.float64) for d in ("A", "B", "C", "D")}
        cross_ok = {d: np.zeros((num_layers, n_test), dtype=bool) for d in ("A", "B", "C", "D")}

        for i in range(n_test):
            ids1, _ = tokenize_action_prefix(tokenizer, test_pairs["ma_p1"][i])
            pcache, dpos, pemb, cpos = build_prefix_kv_cache(model, ids1)
            j = cross_partner[i]
            for ell in range(num_layers):
                # Paired donors for item i
                for dkey, src in (("A", test_ca1), ("B", test_ca2), ("C", test_ma1), ("D", test_ma2)):
                    l3 = forward_from_layer(layers, final_norm, lm_head, src["res_out"][i, ell], ell, pcache, dpos, pemb, cpos)
                    met = logits_3way_to_metrics(l3)
                    paired_m[dkey][ell, i] = met["margin"]
                    paired_ok[dkey][ell, i] = (met["pred_action"] == "clarify")
                # Cross-sample donors from partner j != i
                for dkey, src in (("A", test_ca1), ("B", test_ca2), ("C", test_ma1), ("D", test_ma2)):
                    l3 = forward_from_layer(layers, final_norm, lm_head, src["res_out"][j, ell], ell, pcache, dpos, pemb, cpos)
                    met = logits_3way_to_metrics(l3)
                    cross_m[dkey][ell, i] = met["margin"]
                    cross_ok[dkey][ell, i] = (met["pred_action"] == "clarify")
            del pcache

        # Reverse intervention at dev_peak_layer: missing_arg(pos_2) <- missing_arg(pos_1)
        rev_m = np.zeros(n_test, dtype=np.float64)
        rev_ok = np.zeros(n_test, dtype=bool)
        for i in range(n_test):
            ids2, _ = tokenize_action_prefix(tokenizer, test_pairs["ma_p2"][i])
            pcache, dpos, pemb, cpos = build_prefix_kv_cache(model, ids2)
            l3 = forward_from_layer(
                layers, final_norm, lm_head, test_ma1["res_out"][i, dev_peak_layer], dev_peak_layer, pcache, dpos, pemb, cpos
            )
            met = logits_3way_to_metrics(l3)
            rev_m[i] = met["margin"]
            rev_ok[i] = (met["pred_action"] == "clarify")
            del pcache

        # Callable side-effect check at dev_peak_layer: callable(pos_1) <- {ma_p1, ma_p2, call_p2}
        ca_side: dict[str, dict[str, Any]] = {}
        ca_patched_m = {k: np.zeros(n_test, dtype=np.float64) for k in ("ma_p1", "ma_p2", "call_p2")}
        ca_patched_ok = {k: np.zeros(n_test, dtype=bool) for k in ("ma_p1", "ma_p2", "call_p2")}
        for i in range(n_test):
            ids_c, _ = tokenize_action_prefix(tokenizer, test_pairs["call_p1"][i])
            pcache, dpos, pemb, cpos = build_prefix_kv_cache(model, ids_c)
            for k, src in (("ma_p1", test_ma1), ("ma_p2", test_ma2), ("call_p2", test_ca2)):
                l3 = forward_from_layer(
                    layers, final_norm, lm_head, src["res_out"][i, dev_peak_layer], dev_peak_layer, pcache, dpos, pemb, cpos
                )
                met = logits_3way_to_metrics(l3)
                ca_patched_m[k][i] = met["margin"]
                ca_patched_ok[k][i] = (met["pred_action"] == "call")
            del pcache
        for k in ("ma_p1", "ma_p2", "call_p2"):
            ca_side[k] = summarize_cohort_intervention(
                list(range(n_test)), ca1_ok, ca_patched_ok[k].tolist(), ca1_margins, ca_patched_m[k].tolist()
            )

        # Summarize M1.1 layer curves + peak layer 2x2 factorial with 50-swap-block bootstrap CIs
        def _summarize_2x2_mode(mode_m: dict[str, np.ndarray], mode_ok: dict[str, np.ndarray], seed_off: int) -> dict[str, Any]:
            layer_curve = {
                "pos_main": [],
                "act_main": [],
                "interaction": [],
                "donor_D_delta": [],
                "donor_B_delta": [],
                "donor_A_delta": [],
                "donor_C_delta": [],
            }
            for ell in range(num_layers):
                eff = compute_2x2_factorial_effects(
                    mode_m["A"][ell], mode_m["B"][ell], mode_m["C"][ell], mode_m["D"][ell]
                )
                layer_curve["pos_main"].append(round(float(np.mean(eff["pos_main"])), 4))
                layer_curve["act_main"].append(round(float(np.mean(eff["act_main"])), 4))
                layer_curve["interaction"].append(round(float(np.mean(eff["interaction"])), 4))
                for dkey in ("A", "B", "C", "D"):
                    layer_curve[f"donor_{dkey}_delta"].append(
                        round(float(np.mean(mode_m[dkey][ell] - np.array(ma1_margins))), 4)
                    )

            # Peak layer detailed factorial + 50-block bootstrap CIs + cohort tables
            eff_pk = compute_2x2_factorial_effects(
                mode_m["A"][dev_peak_layer],
                mode_m["B"][dev_peak_layer],
                mode_m["C"][dev_peak_layer],
                mode_m["D"][dev_peak_layer],
            )
            zeros_map = {gid: 0.0 for gid in test_gids}
            factorial_boot: dict[str, Any] = {}
            for idx_e, ename in enumerate(
                ("pos_main", "act_main", "interaction", "simple_pos_in_missing_arg", "simple_pos_in_callable", "simple_act_at_pos1", "simple_act_at_pos2")
            ):
                emap = {gid: float(eff_pk[ename][i]) for i, gid in enumerate(test_gids)}
                factorial_boot[ename] = stratified_paired_cluster_bootstrap_continuous(
                    clusters_50, zeros_map, emap, n_boot=10000, seed=20261100 + seed_off + idx_e
                )

            peak_by_donor_cohort: dict[str, dict[str, Any]] = {}
            for dkey in ("A", "B", "C", "D"):
                peak_by_donor_cohort[dkey] = {
                    cname: summarize_cohort_intervention(
                        cidxs,
                        ma1_ok,
                        mode_ok[dkey][dev_peak_layer].tolist(),
                        ma1_margins,
                        mode_m[dkey][dev_peak_layer].tolist(),
                        target_margins=ma2_margins,
                    )
                    for cname, cidxs in cohorts.items()
                }
            return {
                "dev_peak_layer": dev_peak_layer,
                "layer_curve": layer_curve,
                "peak_factorial_bootstrap": factorial_boot,
                "peak_by_donor_and_cohort": peak_by_donor_cohort,
            }

        m1_1_res = {
            "dev_peak_layer": dev_peak_layer,
            "dev_layer_delta_curve": [round(float(x), 4) for x in dev_layer_delta.tolist()],
            "paired": _summarize_2x2_mode(paired_m, paired_ok, seed_off=0),
            "cross_sample": _summarize_2x2_mode(cross_m, cross_ok, seed_off=50),
            "reverse_ma2_from_ma1_at_peak": {
                cname: summarize_cohort_intervention(
                    cidxs, ma2_ok, rev_ok.tolist(), ma2_margins, rev_m.tolist(), target_margins=ma1_margins
                )
                for cname, cidxs in cohorts.items()
            },
            "callable_pos1_side_effects_at_peak": ca_side,
        }

        # Extract representative case studies for smix_orig_seed17 (no absolute paths)
        case_studies: list[dict[str, Any]] = []
        if model_key == "smix_orig_seed17":
            # 1. pos_flip rescued by D (missing_arg pos_2) and check B (callable pos_2)
            for i in cohorts["pos_flip"]:
                if paired_ok["D"][dev_peak_layer, i] and (not paired_ok["B"][dev_peak_layer, i]):
                    case_studies.append(
                        {
                            "category": "pos_flip_rescued_by_D_not_B",
                            "group_id": test_gids[i],
                            "domain": test_pairs["ma_p1"][i].domain,
                            "m_pos1": round(ma1_margins[i], 3),
                            "m_pos2": round(ma2_margins[i], 3),
                            "m_patch_A": round(float(paired_m["A"][dev_peak_layer, i]), 3),
                            "m_patch_B": round(float(paired_m["B"][dev_peak_layer, i]), 3),
                            "m_patch_C": round(float(paired_m["C"][dev_peak_layer, i]), 3),
                            "m_patch_D": round(float(paired_m["D"][dev_peak_layer, i]), 3),
                        }
                    )
                    break
            # 2. pos_flip rescued by BOTH D and B (pure position rescue even from callable donor)
            for i in cohorts["pos_flip"]:
                if paired_ok["D"][dev_peak_layer, i] and paired_ok["B"][dev_peak_layer, i]:
                    case_studies.append(
                        {
                            "category": "pos_flip_rescued_by_both_D_and_B",
                            "group_id": test_gids[i],
                            "domain": test_pairs["ma_p1"][i].domain,
                            "m_pos1": round(ma1_margins[i], 3),
                            "m_pos2": round(ma2_margins[i], 3),
                            "m_patch_A": round(float(paired_m["A"][dev_peak_layer, i]), 3),
                            "m_patch_B": round(float(paired_m["B"][dev_peak_layer, i]), 3),
                            "m_patch_C": round(float(paired_m["C"][dev_peak_layer, i]), 3),
                            "m_patch_D": round(float(paired_m["D"][dev_peak_layer, i]), 3),
                        }
                    )
                    break
            # 3. callable side-effect failure when patched with missing_arg(pos_2)
            for i in range(n_test):
                if ca1_ok[i] and (not ca_patched_ok["ma_p2"][i]):
                    case_studies.append(
                        {
                            "category": "callable_degraded_by_ma_p2_donor",
                            "group_id": test_gids[i],
                            "domain": test_pairs["call_p1"][i].domain,
                            "callable_m_before": round(ca1_margins[i], 3),
                            "callable_m_after_ma_p2": round(float(ca_patched_m["ma_p2"][i]), 3),
                            "callable_m_after_call_p2": round(float(ca_patched_m["call_p2"][i]), 3),
                        }
                    )
                    break
            # 4. pos_flip item NOT rescued by D at peak layer (counterexample)
            for i in cohorts["pos_flip"]:
                if not paired_ok["D"][dev_peak_layer, i]:
                    case_studies.append(
                        {
                            "category": "pos_flip_not_rescued_by_D_at_peak",
                            "group_id": test_gids[i],
                            "domain": test_pairs["ma_p1"][i].domain,
                            "m_pos1": round(ma1_margins[i], 3),
                            "m_pos2": round(ma2_margins[i], 3),
                            "m_patch_D": round(float(paired_m["D"][dev_peak_layer, i]), 3),
                        }
                    )
                    break

        # 4. Exp M1.2: Low-Rank Subspace & Direction Intervention (Dev-fit ONLY)
        m1_2_res: dict[str, Any] | None = None
        if do_subspace:
            print(f"[M1] {model_key}: running M1.2 Dev-fit low-rank subspace & steering...", flush=True)
            # Fit Dev bases at every layer
            dev_bases_all: list[dict[str, Any]] = []
            for ell in range(num_layers):
                D_dev = (dev_ma2["res_out"][:, ell, :].float() - dev_ma1["res_out"][:, ell, :].float()).numpy()
                dev_bases_all.append(
                    fit_subspace_bases(
                        D_dev,
                        ranks=DEFAULT_SUBSPACE_RANKS,
                        n_random=10,
                        seed=20261200 + ell,
                    )
                )

            pk_basis = dev_bases_all[dev_peak_layer]
            D_dev_pk = (
                dev_ma2["res_out"][:, dev_peak_layer, :].float() - dev_ma1["res_out"][:, dev_peak_layer, :].float()
            ).numpy()
            split_half_pk = compute_dev_split_half_stability(D_dev_pk, n_splits=10, seed=20261250)

            # A. Peak-layer Rank-k forward & reverse projection sweep
            def _eval_basis_list(
                basis_mats: Sequence[np.ndarray],
                ell: int,
                *,
                reverse: bool = False,
            ) -> list[dict[str, Any]]:
                out_list: list[dict[str, Any]] = []
                # Pre-build caches? No, loop recipients once per basis list!
                n_b = len(basis_mats)
                all_m = np.zeros((n_b, n_test), dtype=np.float64)
                all_ok = np.zeros((n_b, n_test), dtype=bool)
                for i in range(n_test):
                    s_rec = test_pairs["ma_p2"][i] if reverse else test_pairs["ma_p1"][i]
                    ids_r, _ = tokenize_action_prefix(tokenizer, s_rec)
                    pcache, dpos, pemb, cpos = build_prefix_kv_cache(model, ids_r)
                    hr = (test_ma2 if reverse else test_ma1)["res_out"][i, ell].float().numpy()
                    hd = (test_ma1 if reverse else test_ma2)["res_out"][i, ell].float().numpy()
                    for bi, U in enumerate(basis_mats):
                        hp = project_subspace_patch(hr, hd, U)
                        l3 = forward_from_layer(
                            layers, final_norm, lm_head, torch.from_numpy(hp), ell, pcache, dpos, pemb, cpos
                        )
                        met = logits_3way_to_metrics(l3)
                        all_m[bi, i] = met["margin"]
                        all_ok[bi, i] = (met["pred_action"] == "clarify")
                    del pcache

                b_ok = ma2_ok if reverse else ma1_ok
                b_m = ma2_margins if reverse else ma1_margins
                t_m = ma1_margins if reverse else ma2_margins
                for bi in range(n_b):
                    out_list.append(
                        {
                            cname: summarize_cohort_intervention(
                                cidxs, b_ok, all_ok[bi].tolist(), b_m, all_m[bi].tolist(), target_margins=t_m
                            )
                            for cname, cidxs in cohorts.items()
                        }
                    )
                return out_list

            # Batch all peak-layer single bases together in one recipient loop
            pk_named_bases: list[tuple[str, np.ndarray]] = [
                ("mean_diff_1d", pk_basis["mean_diff_1d"][:, None]),
                ("centered_pca_pc1", pk_basis["centered_pca_pc1"][:, None]),
            ]
            for k in DEFAULT_SUBSPACE_RANKS:
                pk_named_bases.append((f"rank_k_uncentered_{k}", pk_basis["rank_k_uncentered"][k]))
                pk_named_bases.append((f"rank_k_centered_{k}", pk_basis["rank_k_centered"][k]))
            # Add 10 random orthogonal bases for each k
            rand_slices: dict[int, tuple[int, int]] = {}
            for k in DEFAULT_SUBSPACE_RANKS:
                start_i = len(pk_named_bases)
                for ri, Q in enumerate(pk_basis["random_orth_k"][k]):
                    pk_named_bases.append((f"rand_k{k}_r{ri}", Q))
                rand_slices[k] = (start_i, len(pk_named_bases))

            fwd_res = _eval_basis_list([b for _, b in pk_named_bases], dev_peak_layer, reverse=False)
            rev_res = _eval_basis_list([b for _, b in pk_named_bases], dev_peak_layer, reverse=True)

            def _pack_rank_results(res_list: list[dict[str, Any]]) -> dict[str, Any]:
                packed: dict[str, Any] = {}
                for idx_b, (name, _) in enumerate(pk_named_bases):
                    if not name.startswith("rand_k"):
                        packed[name] = res_list[idx_b]
                rand_agg: dict[str, Any] = {}
                for k, (s_i, e_i) in rand_slices.items():
                    rand_agg[str(k)] = {}
                    for cname in cohorts.keys():
                        deltas = [res_list[j][cname]["delta_margin"] for j in range(s_i, e_i) if res_list[j][cname]["delta_margin"] is not None]
                        recs = [res_list[j][cname]["recovery_rate"] for j in range(s_i, e_i) if res_list[j][cname]["recovery_rate"] is not None]
                        degs = [res_list[j][cname]["degradation_rate"] for j in range(s_i, e_i) if res_list[j][cname]["degradation_rate"] is not None]
                        rand_agg[str(k)][cname] = {
                            "n_random": e_i - s_i,
                            "delta_margin_mean": round(float(np.mean(deltas)), 4) if deltas else None,
                            "delta_margin_sd": round(float(np.std(deltas, ddof=1)), 4) if len(deltas) > 1 else None,
                            "delta_margin_min": round(float(np.min(deltas)), 4) if deltas else None,
                            "delta_margin_max": round(float(np.max(deltas)), 4) if deltas else None,
                            "recovery_rate_mean": round(float(np.mean(recs)), 4) if recs else None,
                            "degradation_rate_mean": round(float(np.mean(degs)), 4) if degs else None,
                        }
                packed["random_orth_k"] = rand_agg
                return packed

            # B. Full-layer sweep for 1D directions: mean_diff_1d, centered_pca_pc1, random_orth_1 (mean of 3)
            layer_1d_curve = {
                "mean_diff_1d_all_delta": [],
                "mean_diff_1d_flip_delta": [],
                "centered_pca_pc1_all_delta": [],
                "centered_pca_pc1_flip_delta": [],
                "random_orth_1_all_delta": [],
                "mean_vs_pc1_abs_cos": [round(b["mean_vs_pc1_abs_cos"], 4) for b in dev_bases_all],
            }
            for ell in range(num_layers):
                b_ell = dev_bases_all[ell]
                bmats = [
                    b_ell["mean_diff_1d"][:, None],
                    b_ell["centered_pca_pc1"][:, None],
                    b_ell["random_orth_k"][1][0],
                    b_ell["random_orth_k"][1][1],
                    b_ell["random_orth_k"][1][2],
                ]
                r_ell = _eval_basis_list(bmats, ell, reverse=False)
                layer_1d_curve["mean_diff_1d_all_delta"].append(r_ell[0]["all"]["delta_margin"])
                layer_1d_curve["mean_diff_1d_flip_delta"].append(r_ell[0]["pos_flip"]["delta_margin"])
                layer_1d_curve["centered_pca_pc1_all_delta"].append(r_ell[1]["all"]["delta_margin"])
                layer_1d_curve["centered_pca_pc1_flip_delta"].append(r_ell[1]["pos_flip"]["delta_margin"])
                r_rand_mean = float(np.mean([r_ell[2]["all"]["delta_margin"], r_ell[3]["all"]["delta_margin"], r_ell[4]["all"]["delta_margin"]]))
                layer_1d_curve["random_orth_1_all_delta"].append(round(r_rand_mean, 4))

            # C. Additive 1D steering (no donor at test time): h + alpha * mean_diff_vec at dev_peak_layer
            d_bar = pk_basis["mean_diff_vec"]
            alphas = (0.5, 1.0, 1.5)
            steer_fwd: dict[str, Any] = {}
            steer_rev: dict[str, Any] = {}
            steer_call_side: dict[str, Any] = {}

            for a_idx, alpha in enumerate(alphas):
                ak = f"alpha_{alpha:.1f}"
                sf_m, sf_ok = np.zeros(n_test), np.zeros(n_test, dtype=bool)
                sr_m, sr_ok = np.zeros(n_test), np.zeros(n_test, dtype=bool)
                sc_m, sc_ok = np.zeros(n_test), np.zeros(n_test, dtype=bool)
                delta_t = torch.from_numpy((alpha * d_bar).astype(np.float32))
                for i in range(n_test):
                    # Forward on missing_arg(pos_1)
                    ids1, _ = tokenize_action_prefix(tokenizer, test_pairs["ma_p1"][i])
                    pcache, dpos, pemb, cpos = build_prefix_kv_cache(model, ids1)
                    hp = test_ma1["res_out"][i, dev_peak_layer].float() + delta_t
                    met = logits_3way_to_metrics(forward_from_layer(layers, final_norm, lm_head, hp, dev_peak_layer, pcache, dpos, pemb, cpos))
                    sf_m[i], sf_ok[i] = met["margin"], (met["pred_action"] == "clarify")
                    del pcache

                    # Reverse on missing_arg(pos_2)
                    ids2, _ = tokenize_action_prefix(tokenizer, test_pairs["ma_p2"][i])
                    pcache, dpos, pemb, cpos = build_prefix_kv_cache(model, ids2)
                    hp2 = test_ma2["res_out"][i, dev_peak_layer].float() - delta_t
                    met2 = logits_3way_to_metrics(forward_from_layer(layers, final_norm, lm_head, hp2, dev_peak_layer, pcache, dpos, pemb, cpos))
                    sr_m[i], sr_ok[i] = met2["margin"], (met2["pred_action"] == "clarify")
                    del pcache

                    # Side-effect on callable(pos_1)
                    idsc, _ = tokenize_action_prefix(tokenizer, test_pairs["call_p1"][i])
                    pcache, dpos, pemb, cpos = build_prefix_kv_cache(model, idsc)
                    hpc = test_ca1["res_out"][i, dev_peak_layer].float() + delta_t
                    metc = logits_3way_to_metrics(forward_from_layer(layers, final_norm, lm_head, hpc, dev_peak_layer, pcache, dpos, pemb, cpos))
                    sc_m[i], sc_ok[i] = metc["margin"], (metc["pred_action"] == "call")
                    del pcache

                steer_fwd[ak] = {
                    cname: summarize_cohort_intervention(cidxs, ma1_ok, sf_ok.tolist(), ma1_margins, sf_m.tolist(), target_margins=ma2_margins)
                    for cname, cidxs in cohorts.items()
                }
                steer_rev[ak] = {
                    cname: summarize_cohort_intervention(cidxs, ma2_ok, sr_ok.tolist(), ma2_margins, sr_m.tolist(), target_margins=ma1_margins)
                    for cname, cidxs in cohorts.items()
                }
                steer_call_side[ak] = summarize_cohort_intervention(
                    list(range(n_test)), ca1_ok, sc_ok.tolist(), ca1_margins, sc_m.tolist()
                )

            m1_2_res = {
                "dev_peak_layer": dev_peak_layer,
                "dev_split_half_stability_at_peak": split_half_pk,
                "dev_centered_evr_top10_at_peak": pk_basis["centered_explained_var_top10"],
                "mean_vs_pc1_abs_cos_at_peak": round(pk_basis["mean_vs_pc1_abs_cos"], 4),
                "peak_forward_subspace": _pack_rank_results(fwd_res),
                "peak_reverse_subspace": _pack_rank_results(rev_res),
                "layer_1d_curve": layer_1d_curve,
                "additive_1d_steering_at_peak": {
                    "forward_ma_pos1": steer_fwd,
                    "reverse_ma_pos2": steer_rev,
                    "side_effect_callable_pos1": steer_call_side,
                },
            }

        # 5. Exp M1.3: Component Activation Replacement (Total) vs True Path Patching (Direct-to-Logits + 1-hop)
        m1_3_res: dict[str, Any] | None = None
        if do_components:
            print(f"[M1] {model_key}: running M1.3 Component Replacement vs True Path Patching (364 comps)...", flush=True)
            # A. Select top-10 senders strictly on Dev (by |Direct + Total| or |Total| on Dev)
            dev_head_total = np.zeros((num_layers, num_heads), dtype=np.float64)
            dev_mlp_total = np.zeros(num_layers, dtype=np.float64)
            for i in range(n_dev):
                ids1, _ = tokenize_action_prefix(tokenizer, dev_pairs["ma_p1"][i])
                pcache, dpos, pemb, cpos = build_prefix_kv_cache(model, ids1)
                bm = float(dev_ma1["margins"][i])
                for ell in range(num_layers):
                    h_in_e = dev_ma1["h_in"][i, ell].to("cuda")
                    attn_e = dev_ma1["attn_out"][i, ell].to("cuda")
                    mlp_e = dev_ma1["mlp_out"][i, ell].to("cuda")
                    # MLP replacement
                    d_mlp = (dev_ma2["mlp_out"][i, ell] - dev_ma1["mlp_out"][i, ell]).to("cuda")
                    h_after_mlp = h_in_e + attn_e + mlp_e + d_mlp
                    l3m = forward_from_layer(layers, final_norm, lm_head, h_after_mlp, ell, pcache, dpos, pemb, cpos)
                    dev_mlp_total[ell] += (l3m[1] - l3m[0]) - bm
                    # Head replacement
                    for h_i in range(num_heads):
                        d_h = (dev_ma2["head_contrib"][i, ell, h_i] - dev_ma1["head_contrib"][i, ell, h_i]).to("cuda")
                        h_post_a = (h_in_e + attn_e + d_h).view(1, 1, -1)
                        with torch.no_grad():
                            mlp_new = layers[ell].mlp(layers[ell].post_attention_layernorm(h_post_a))[0, 0, :]
                        h_after_h = h_post_a[0, 0, :] + mlp_new
                        l3h = forward_from_layer(layers, final_norm, lm_head, h_after_h, ell, pcache, dpos, pemb, cpos)
                        dev_head_total[ell, h_i] += (l3h[1] - l3h[0]) - bm
                del pcache
            dev_head_total /= n_dev
            dev_mlp_total /= n_dev

            dev_comp_list: list[tuple[float, str, int, int]] = []
            for ell in range(num_layers):
                dev_comp_list.append((abs(float(dev_mlp_total[ell])), "mlp", ell, -1))
                for h_i in range(num_heads):
                    dev_comp_list.append((abs(float(dev_head_total[ell, h_i])), "head", ell, h_i))
            dev_comp_list.sort(key=lambda x: x[0], reverse=True)
            top10_dev_senders = [(ck, ell, hi) for _, ck, ell, hi in dev_comp_list[:10]]

            # B. Full 364-component Total Effect & Direct-to-Logits on Test (for donors D=ma_p2 and B=call_p2)
            def _run_364_test(donor_cache: dict[str, Any]) -> dict[str, Any]:
                head_tot = np.zeros((num_layers, num_heads, n_test), dtype=np.float64)
                mlp_tot = np.zeros((num_layers, n_test), dtype=np.float64)
                head_dir = np.zeros((num_layers, num_heads, n_test), dtype=np.float64)
                mlp_dir = np.zeros((num_layers, n_test), dtype=np.float64)

                for i in range(n_test):
                    ids1, _ = tokenize_action_prefix(tokenizer, test_pairs["ma_p1"][i])
                    pcache, dpos, pemb, cpos = build_prefix_kv_cache(model, ids1)
                    bm = ma1_margins[i]
                    hf1 = test_ma1["h_final"][i]
                    for ell in range(num_layers):
                        h_in_e = test_ma1["h_in"][i, ell].to("cuda")
                        attn_e = test_ma1["attn_out"][i, ell].to("cuda")
                        mlp_e = test_ma1["mlp_out"][i, ell].to("cuda")

                        # MLP Total & Direct
                        d_mlp_cpu = donor_cache["mlp_out"][i, ell] - test_ma1["mlp_out"][i, ell]
                        h_after_mlp = h_in_e + attn_e + mlp_e + d_mlp_cpu.to("cuda")
                        l3m_t = forward_from_layer(layers, final_norm, lm_head, h_after_mlp, ell, pcache, dpos, pemb, cpos)
                        mlp_tot[ell, i] = (l3m_t[1] - l3m_t[0]) - bm
                        l3m_d = direct_to_logits_patch(final_norm, lm_head, hf1, d_mlp_cpu)
                        mlp_dir[ell, i] = (l3m_d[1] - l3m_d[0]) - bm

                        # Head Total & Direct
                        for h_i in range(num_heads):
                            d_h_cpu = donor_cache["head_contrib"][i, ell, h_i] - test_ma1["head_contrib"][i, ell, h_i]
                            h_post_a = (h_in_e + attn_e + d_h_cpu.to("cuda")).view(1, 1, -1)
                            with torch.no_grad():
                                mlp_new = layers[ell].mlp(layers[ell].post_attention_layernorm(h_post_a))[0, 0, :]
                            h_after_h = h_post_a[0, 0, :] + mlp_new
                            l3h_t = forward_from_layer(layers, final_norm, lm_head, h_after_h, ell, pcache, dpos, pemb, cpos)
                            head_tot[ell, h_i, i] = (l3h_t[1] - l3h_t[0]) - bm
                            l3h_d = direct_to_logits_patch(final_norm, lm_head, hf1, d_h_cpu)
                            head_dir[ell, h_i, i] = (l3h_d[1] - l3h_d[0]) - bm
                    del pcache

                ht_all = head_tot.mean(axis=2)
                mt_all = mlp_tot.mean(axis=1)
                hd_all = head_dir.mean(axis=2)
                md_all = mlp_dir.mean(axis=1)

                tot_vec = np.concatenate([ht_all.reshape(-1), mt_all])
                dir_vec = np.concatenate([hd_all.reshape(-1), md_all])
                rho = spearman_rank_corr(tot_vec.tolist(), dir_vec.tolist())

                # Top 15 by |Total| and by |Direct|
                entries = []
                for ell in range(num_layers):
                    entries.append(
                        {
                            "component": f"L{ell}.MLP",
                            "kind": "mlp",
                            "layer": ell,
                            "head": None,
                            "total_all": round(float(mt_all[ell]), 4),
                            "direct_all": round(float(md_all[ell]), 4),
                            "total_pos_flip": round(float(mlp_tot[ell, cohorts["pos_flip"]].mean()), 4) if cohorts["pos_flip"] else None,
                            "direct_pos_flip": round(float(mlp_dir[ell, cohorts["pos_flip"]].mean()), 4) if cohorts["pos_flip"] else None,
                        }
                    )
                    for h_i in range(num_heads):
                        entries.append(
                            {
                                "component": f"L{ell}.H{h_i}",
                                "kind": "head",
                                "layer": ell,
                                "head": h_i,
                                "total_all": round(float(ht_all[ell, h_i]), 4),
                                "direct_all": round(float(hd_all[ell, h_i]), 4),
                                "total_pos_flip": round(float(head_tot[ell, h_i, cohorts["pos_flip"]].mean()), 4) if cohorts["pos_flip"] else None,
                                "direct_pos_flip": round(float(head_dir[ell, h_i, cohorts["pos_flip"]].mean()), 4) if cohorts["pos_flip"] else None,
                            }
                        )
                top15_total = sorted(entries, key=lambda e: abs(e["total_all"]), reverse=True)[:15]
                top15_direct = sorted(entries, key=lambda e: abs(e["direct_all"]), reverse=True)[:15]
                return {
                    "spearman_total_vs_direct_all364": round(rho, 4),
                    "head_total_grid_28x12": [[round(float(ht_all[l, h]), 4) for h in range(num_heads)] for l in range(num_layers)],
                    "head_direct_grid_28x12": [[round(float(hd_all[l, h]), 4) for h in range(num_heads)] for l in range(num_layers)],
                    "mlp_total_28": [round(float(mt_all[l]), 4) for l in range(num_layers)],
                    "mlp_direct_28": [round(float(md_all[l]), 4) for l in range(num_layers)],
                    "top15_by_total": top15_total,
                    "top15_by_direct": top15_direct,
                }

            test_364_ma2 = _run_364_test(test_ma2)
            test_364_ca2 = _run_364_test(test_ca2)

            # C. True Path Patching 1-hop (top-10 Dev senders -> all downstream layer Attn/MLP receivers r > l)
            onehop_results: list[dict[str, Any]] = []
            # Accumulate per (sender_idx, r, recv_kind)
            onehop_acc: dict[tuple[int, int, str], float] = defaultdict(float)
            for i in range(n_test):
                ids1, _ = tokenize_action_prefix(tokenizer, test_pairs["ma_p1"][i])
                pcache, dpos, pemb, cpos = build_prefix_kv_cache(model, ids1)
                bm = ma1_margins[i]
                hf1 = test_ma1["h_final"][i]
                for s_idx, (ck, ell, hi) in enumerate(top10_dev_senders):
                    if ck == "mlp":
                        ds = test_ma2["mlp_out"][i, ell] - test_ma1["mlp_out"][i, ell]
                    else:
                        ds = test_ma2["head_contrib"][i, ell, hi] - test_ma1["head_contrib"][i, ell, hi]
                    for r in range(ell + 1, num_layers):
                        for rkind in ("attn", "mlp"):
                            l3 = sender_to_receiver_1hop_patch(
                                layers,
                                final_norm,
                                lm_head,
                                test_ma1["h_in"][i, r],
                                test_ma1["attn_out"][i, r],
                                test_ma1["mlp_out"][i, r],
                                hf1,
                                ds,
                                r,
                                rkind,
                                pcache,
                                dpos,
                                pemb,
                                cpos,
                            )
                            onehop_acc[(s_idx, r, rkind)] += (l3[1] - l3[0]) - bm
                del pcache

            for s_idx, (ck, ell, hi) in enumerate(top10_dev_senders):
                sname = f"L{ell}.MLP" if ck == "mlp" else f"L{ell}.H{hi}"
                edges = []
                for r in range(ell + 1, num_layers):
                    for rkind in ("attn", "mlp"):
                        val = onehop_acc[(s_idx, r, rkind)] / n_test
                        edges.append({"receiver": f"L{r}.{rkind.upper()}", "layer": r, "kind": rkind, "delta_margin": round(val, 4)})
                top5_edges = sorted(edges, key=lambda e: abs(e["delta_margin"]), reverse=True)[:5]
                onehop_results.append(
                    {
                        "sender": sname,
                        "dev_total_effect": round(float(dev_mlp_total[ell] if ck == "mlp" else dev_head_total[ell, hi]), 4),
                        "top5_downstream_1hop_paths": top5_edges,
                    }
                )

            m1_3_res = {
                "dev_selected_top10_senders": [
                    f"L{ell}.MLP" if ck == "mlp" else f"L{ell}.H{hi}" for ck, ell, hi in top10_dev_senders
                ],
                "donor_missing_arg_pos2": test_364_ma2,
                "donor_callable_pos2": test_364_ca2,
                "true_path_patching_1hop_top10_senders": onehop_results,
            }

        elapsed = round(time.perf_counter() - t0, 2)
        print(f"[M1] Finished {model_key} in {elapsed:.1f}s", flush=True)
        return {
            "model_key": model_key,
            "model_id": cfg["model_id"],
            "num_layers": num_layers,
            "num_heads": num_heads,
            "elapsed_sec": elapsed,
            "kv_cache_equivalence": kv_equiv,
            "baseline_test_cohorts": cohort_counts,
            "baseline_test_acc": {
                "missing_arg_pos1": round(sum(ma1_ok) / n_test, 4),
                "missing_arg_pos2": round(sum(ma2_ok) / n_test, 4),
                "callable_pos1": round(sum(ca1_ok) / n_test, 4),
            },
            "baseline_test_margins": {
                "missing_arg_pos1": round(float(np.mean(ma1_margins)), 4),
                "missing_arg_pos2": round(float(np.mean(ma2_margins)), 4),
                "callable_pos1": round(float(np.mean(ca1_margins)), 4),
            },
            "m1_1_2x2_factorial": m1_1_res,
            "m1_2_subspace": m1_2_res,
            "m1_3_component_vs_path": m1_3_res,
            "case_studies": case_studies,
        }
    finally:
        del model
        cleanup_cuda()


def _run_m1_4_balanced_seed_evolution(
    root: Path,
    seed: int,
    dev_pairs: dict[str, Any],
    test_pairs: dict[str, Any],
    ortho_pairs: dict[str, Any],
    seed2026_ortho_cohorts: dict[str, list[int]],
) -> dict[str, Any]:
    """Run M1.4 layer-wise Logit Lens & Attn/MLP direct logit attribution for one 1.5B Balanced seed."""
    t0 = time.perf_counter()
    model_key = f"smix_balanced_seed{seed}"
    cfg_rel, ad_rel, _, _ = MODEL_SPECS[model_key]
    print(f"[M1.4] Loading {model_key} for 5-seed layer evolution...", flush=True)
    model, tokenizer, _ = load_eager_model_for_interp(
        adapter_path=root / ad_rel,
        model_cfg_path=root / cfg_rel,
    )
    verify_action_token_ids(tokenizer)
    layers, final_norm, lm_head = _get_transformer_parts(model)
    num_layers = len(layers)

    try:
        ortho_ma1 = extract_dec_pos_cache(model, tokenizer, ortho_pairs["ma_p1"], capture_components=True)
        ortho_ma2 = extract_dec_pos_cache(model, tokenizer, ortho_pairs["ma_p2"], capture_components=True)
        test_ma1 = extract_dec_pos_cache(model, tokenizer, test_pairs["ma_p1"], capture_components=False)
        test_ma2 = extract_dec_pos_cache(model, tokenizer, test_pairs["ma_p2"], capture_components=False)

        # Layer-wise Attn vs MLP direct logit attribution delta (pos_2 - pos_1) on ortho_v3
        n_ortho = len(ortho_pairs["gids"])
        attn_dla_delta = np.zeros(num_layers, dtype=np.float64)
        mlp_dla_delta = np.zeros(num_layers, dtype=np.float64)
        for i in range(n_ortho):
            hf1 = ortho_ma1["h_final"][i]
            bm = float(ortho_ma1["margins"][i])
            for ell in range(num_layers):
                da = ortho_ma2["attn_out"][i, ell] - ortho_ma1["attn_out"][i, ell]
                dm = ortho_ma2["mlp_out"][i, ell] - ortho_ma1["mlp_out"][i, ell]
                l3a = direct_to_logits_patch(final_norm, lm_head, hf1, da)
                l3m = direct_to_logits_patch(final_norm, lm_head, hf1, dm)
                attn_dla_delta[ell] += (l3a[1] - l3a[0]) - bm
                mlp_dla_delta[ell] += (l3m[1] - l3m[0]) - bm
        attn_dla_delta /= n_ortho
        mlp_dla_delta /= n_ortho

        # Logit lens curves by seed2026's M0.1 cohorts on natgen_ortho_v3
        ortho_ll_by_cohort: dict[str, Any] = {}
        for cname, cidxs in seed2026_ortho_cohorts.items():
            ortho_ll_by_cohort[cname] = {
                "n": len(cidxs),
                "pos1_ll_29": [round(float(x), 4) for x in ortho_ma1["logit_lens_margins"][cidxs].mean(axis=0).tolist()],
                "pos2_ll_29": [round(float(x), 4) for x in ortho_ma2["logit_lens_margins"][cidxs].mean(axis=0).tolist()],
            }

        # Exploratory Dev-fit 1D steering on seed2026 ortho_v3 pos_1 (Class C)
        seed2026_steer: dict[str, Any] | None = None
        if seed == 2026:
            dev_ma1 = extract_dec_pos_cache(model, tokenizer, dev_pairs["ma_p1"], capture_components=False)
            dev_ma2 = extract_dec_pos_cache(model, tokenizer, dev_pairs["ma_p2"], capture_components=False)
            # Pick peak layer by max ||mean_diff|| or max Dev delta? Use exact Dev delta!
            dev_deltas = np.zeros(num_layers, dtype=np.float64)
            for i in range(len(dev_pairs["gids"])):
                ids1, _ = tokenize_action_prefix(tokenizer, dev_pairs["ma_p1"][i])
                pcache, dpos, pemb, cpos = build_prefix_kv_cache(model, ids1)
                bm = float(dev_ma1["margins"][i])
                for ell in range(num_layers):
                    l3 = forward_from_layer(layers, final_norm, lm_head, dev_ma2["res_out"][i, ell], ell, pcache, dpos, pemb, cpos)
                    dev_deltas[ell] += (l3[1] - l3[0]) - bm
                del pcache
            dev_deltas /= len(dev_pairs["gids"])
            ell_star = int(np.argmax(np.abs(dev_deltas)))
            D_dev = (dev_ma2["res_out"][:, ell_star, :].float() - dev_ma1["res_out"][:, ell_star, :].float()).numpy()
            d_bar = D_dev.mean(axis=0)
            base_ok = [logits_3way_to_metrics(tuple(ortho_ma1["logits_3way"][i]))["pred_action"] == "clarify" for i in range(n_ortho)]
            base_m = ortho_ma1["margins"].tolist()
            pos2_m = ortho_ma2["margins"].tolist()

            steer_out: dict[str, Any] = {"dev_peak_layer": ell_star}
            for alpha in (0.5, 1.0, 1.5, 2.0):
                dt = torch.from_numpy((alpha * d_bar).astype(np.float32))
                sm, sok = np.zeros(n_ortho), np.zeros(n_ortho, dtype=bool)
                for i in range(n_ortho):
                    ids1, _ = tokenize_action_prefix(tokenizer, ortho_pairs["ma_p1"][i])
                    pcache, dpos, pemb, cpos = build_prefix_kv_cache(model, ids1)
                    hp = ortho_ma1["res_out"][i, ell_star].float() + dt
                    met = logits_3way_to_metrics(forward_from_layer(layers, final_norm, lm_head, hp, ell_star, pcache, dpos, pemb, cpos))
                    sm[i], sok[i] = met["margin"], (met["pred_action"] == "clarify")
                    del pcache
                steer_out[f"alpha_{alpha:.1f}"] = {
                    cname: summarize_cohort_intervention(cidxs, base_ok, sok.tolist(), base_m, sm.tolist(), target_margins=pos2_m)
                    for cname, cidxs in seed2026_ortho_cohorts.items()
                }
            seed2026_steer = steer_out

        elapsed = round(time.perf_counter() - t0, 2)
        print(f"[M1.4] Finished {model_key} in {elapsed:.1f}s", flush=True)
        return {
            "seed": seed,
            "elapsed_sec": elapsed,
            "ortho_v3_pos1_ll_29": [round(float(x), 4) for x in ortho_ma1["logit_lens_margins"].mean(axis=0).tolist()],
            "ortho_v3_pos2_ll_29": [round(float(x), 4) for x in ortho_ma2["logit_lens_margins"].mean(axis=0).tolist()],
            "test_main_pos1_ll_29": [round(float(x), 4) for x in test_ma1["logit_lens_margins"].mean(axis=0).tolist()],
            "test_main_pos2_ll_29": [round(float(x), 4) for x in test_ma2["logit_lens_margins"].mean(axis=0).tolist()],
            "ortho_v3_attn_dla_pos2_minus_pos1_28": [round(float(x), 4) for x in attn_dla_delta.tolist()],
            "ortho_v3_mlp_dla_pos2_minus_pos1_28": [round(float(x), 4) for x in mlp_dla_delta.tolist()],
            "ortho_v3_ll_by_seed2026_cohort": ortho_ll_by_cohort,
            "seed2026_exploratory_1d_steering": seed2026_steer,
        }
    finally:
        del model
        cleanup_cuda()


def _get_seed2026_ortho_cohorts(root: Path, ortho_gids: list[str]) -> dict[str, list[int]]:
    """Derive exact always_pass / pos_flip / always_fail indices of seed2026 from frozen M0.1 predictions."""
    from toolfit.scorer import score_prediction

    samples = load_samples_jsonl(root / "runs" / "v3_m0_1_diag" / "ortho_pos_intervention_samples.jsonl")
    pred_rows = [
        json.loads(line)
        for line in (root / "runs" / "v3_m0_1_diag" / "preds" / "smix_balanced_seed2026" / "ortho_pos_intervention.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    pred_map = {r["sample_id"]: r["raw_output"] for r in pred_rows}
    by_gid: dict[str, list[bool]] = defaultdict(list)
    for s in samples:
        if s.condition == "missing_arg":
            orig_gid = s.group_id.split("__pos")[0]
            by_gid[orig_gid].append(bool(score_prediction(s, pred_map[s.sample_id]).strict_pass))

    cohorts: dict[str, list[int]] = {"all": list(range(len(ortho_gids))), "always_pass": [], "pos_flip": [], "always_fail": []}
    for i, gid in enumerate(ortho_gids):
        vals = by_gid[gid]
        if all(vals):
            cohorts["always_pass"].append(i)
        elif not any(vals):
            cohorts["always_fail"].append(i)
        else:
            cohorts["pos_flip"].append(i)
    return cohorts


def run_m1_pipeline(root: Path, *, recompute_only: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    verify_all_frozen_manifests(root)
    adapter_shas = _verify_all_m1_adapters(root)

    dev_pairs = _load_split_pos_pairs(root, "dev")
    test_pairs = _load_split_pos_pairs(root, "test_main")
    ortho_pairs = _load_ortho_pos12_pairs(root)
    overlap = len(set(dev_pairs["gids"]) & set(test_pairs["gids"]))
    assert overlap == 0, f"Dev/Test group overlap detected: {overlap}"

    seed2026_ortho_cohorts = _get_seed2026_ortho_cohorts(root, ortho_pairs["gids"])
    M1_RAW_DIR.mkdir(parents=True, exist_ok=True)

    core_results: dict[str, Any] = {}
    kv_equiv_summary: dict[str, Any] | None = None
    for mkey in M1_1_MODELS:
        raw_p = M1_RAW_DIR / f"core_{mkey}.json"
        if raw_p.exists():
            res = json.loads(raw_p.read_text(encoding="utf-8"))
        else:
            if recompute_only:
                raise FileNotFoundError(f"--recompute-only missing {raw_p}")
            res = _run_model_core_experiments(
                root,
                mkey,
                dev_pairs,
                test_pairs,
                do_subspace=(mkey in M1_2_MODELS),
                do_components=(mkey in M1_3_MODELS),
                run_kv_equiv_check=(mkey == "smix_orig_seed17"),
            )
            raw_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        if res.get("kv_cache_equivalence") is not None:
            kv_equiv_summary = res["kv_cache_equivalence"]
        core_results[mkey] = res

    m1_4_results: dict[str, Any] = {}
    for sd in BALANCED_SEEDS:
        raw_p = M1_RAW_DIR / f"m1_4_balanced_seed{sd}.json"
        if raw_p.exists():
            res4 = json.loads(raw_p.read_text(encoding="utf-8"))
        else:
            if recompute_only:
                raise FileNotFoundError(f"--recompute-only missing {raw_p}")
            res4 = _run_m1_4_balanced_seed_evolution(
                root, sd, dev_pairs, test_pairs, ortho_pairs, seed2026_ortho_cohorts
            )
            raw_p.write_text(json.dumps(res4, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        m1_4_results[str(sd)] = res4

    total_gpu_sec = round(
        sum(float(v["elapsed_sec"]) for v in core_results.values())
        + sum(float(v["elapsed_sec"]) for v in m1_4_results.values()),
        2,
    )

    full_summary: dict[str, Any] = {
        "stage": "v3_0_m1_causal_subspace",
        "zero_retraining": True,
        "dev_test_group_overlap": overlap,
        "all_balanced_seeds_retained": list(BALANCED_SEEDS),
        "blind_test_status_disclosure": (
            "test_main and natgen_ortho_v3 were previously inspected in P5/M0.1; M1 enforces strict "
            "Dev-fit / Test-eval separation without claiming them as unobserved blind tests."
        ),
        "adapter_sha256": adapter_shas,
        "kv_cache_equivalence": kv_equiv_summary,
        "total_gpu_elapsed_sec": total_gpu_sec,
        "core_models": core_results,
        "m1_4_balanced_5seed_evolution": m1_4_results,
    }

    # Public snapshot is already compact & strictly free of local absolute paths
    public_summary = full_summary
    return full_summary, public_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ToolFit v3.0-M1 mechanistic interpretability suite.")
    parser.add_argument("--recompute-only", action="store_true", help="Recompute from runs/v3_m1_causal/raw/ only.")
    parser.add_argument("--verify", action="store_true", help="Verify saved M1 summary & public JSON match raw caches.")
    args = parser.parse_args()

    full_summary, public_summary = run_m1_pipeline(REPO_ROOT, recompute_only=(args.recompute_only or args.verify))
    if args.verify:
        if not M1_SUMMARY_PATH.exists() or not M1_PUBLIC_PATH.exists():
            raise FileNotFoundError("Missing M1 summary JSONs for --verify")
        saved_full = json.loads(M1_SUMMARY_PATH.read_text(encoding="utf-8"))
        saved_pub = json.loads(M1_PUBLIC_PATH.read_text(encoding="utf-8"))
        if saved_full != full_summary:
            raise AssertionError("runs/v3_m1_causal/v3_m1_summary.json differs from recomputation")
        if saved_pub != public_summary:
            raise AssertionError("reports/results_v3_m1_public.json differs from recomputation")
        print("[OK] v3.0-M1 --verify passed: full & public summaries match raw caches.")
        return

    M1_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    M1_SUMMARY_PATH.write_text(json.dumps(full_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    M1_PUBLIC_PATH.write_text(json.dumps(public_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[OK] Wrote {M1_SUMMARY_PATH} and {M1_PUBLIC_PATH} (total GPU={full_summary['total_gpu_elapsed_sec']}s)")


if __name__ == "__main__":
    main()
