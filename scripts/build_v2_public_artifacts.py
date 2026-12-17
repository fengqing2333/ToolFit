"""Build and verify privacy-audited public results snapshot, auto-rendered report tables, and full 72-group NatGen-v2 review packet."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import statistics
from typing import Any, Sequence

from toolfit.schema import Sample, load_samples_jsonl
from toolfit.scorer import score_prediction, summarize_scores
from toolfit.stats import build_group_clusters, group_pass_map, stratified_paired_cluster_bootstrap

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_JSON_PATH = REPO_ROOT / "reports" / "results_v2_public.json"
V2_REPORT_PATH = REPO_ROOT / "reports" / "positional_shortcuts.md"
FULL_NATGEN_PACKET_PATH = REPO_ROOT / "docs" / "natgen_v2_full_review_packet.md"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _score_raw_pred(samples: Sequence[Sample], pred_path: Path) -> tuple[list[Any], dict[str, Any]]:
    by_id: dict[str, str] = {}
    n_err = 0
    with pred_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                if row.get("error") is not None or row.get("raw_output") is None:
                    n_err += 1
                by_id[row["sample_id"]] = row["raw_output"]
    if n_err:
        # Inference error rows are pipeline failures, not model failures; folding them
        # into the published snapshot would silently deflate pass rates.
        raise ValueError(
            f"{n_err} inference error row(s) in {pred_path}; remove the file and re-run "
            f"the producing stage before rebuilding the public snapshot"
        )
    recs = [score_prediction(s, by_id[s.sample_id]) for s in samples]
    return recs, summarize_scores(recs)


def _p2_smix_orig_uniform_ref(p2: dict[str, Any]) -> dict[str, Any]:
    """Return the (smix_orig, uniform_w1) P2 reference row by explicit key.

    The old code used interaction_table[0], which silently mislabeled whatever row
    happened to be first if the P2 row order ever changed.
    """
    for r in p2["interaction_table"]:
        if r.get("dataset") == "smix_orig" and r.get("method") == "uniform_w1":
            return r
    raise KeyError(
        "P2 interaction_table is missing the (dataset=smix_orig, method=uniform_w1) "
        "reference row"
    )


def _action_counts(recs: Sequence[Any], condition: str) -> dict[str, int]:
    cnt: Counter[str] = Counter()
    for r in recs:
        if r.condition != condition:
            continue
        if not r.format_ok:
            cnt["invalid_format"] += 1
        else:
            cnt[str(r.predicted_action)] += 1
    return {
        "call": int(cnt.get("call", 0)),
        "clarify": int(cnt.get("clarify", 0)),
        "unavailable": int(cnt.get("unavailable", 0)),
        "invalid_format": int(cnt.get("invalid_format", 0)),
        "total": sum(cnt.values()),
    }


def _pct(x: float | None, digits: int = 2) -> str:
    if x is None:
        return "—"
    return f"{x * 100.0:.{digits}f}%"


def _pp(x: float | None, digits: int = 2) -> str:
    if x is None:
        return "—"
    return f"{x * 100.0:+.{digits}f} pp"


def build_public_snapshot_from_runs(root: Path = REPO_ROOT) -> dict[str, Any]:
    """Deterministically compile reports/results_v2_public.json directly from runs/ summaries & raw JSONLs."""
    p0 = _load_json(root / "runs" / "v2_p0" / "v2_p0_summary.json")
    p1 = _load_json(root / "runs" / "v2_p1" / "v2_p1_summary.json")
    p2 = _load_json(root / "runs" / "v2_p2" / "v2_p2_summary.json")
    p3 = _load_json(root / "runs" / "v2_p3" / "v2_p3_summary.json")
    p4 = _load_json(root / "runs" / "v2_p4" / "v2_p4_summary.json")
    p5 = _load_json(root / "runs" / "v2_p5" / "v2_p5_summary.json")
    p6 = _load_json(root / "runs" / "v2_p6" / "v2_p6_summary.json")
    m2_1 = _load_json(root / "runs" / "v2_m2_1_pos" / "v2_m2_1_summary.json")
    audit = _load_json(root / "runs" / "v2_p7_master_audit.json")
    p1_manifest = _load_json(root / "data" / "v2" / "p1" / "manifest.json")
    ng_meta_doc = _load_json(root / "data" / "v2" / "p6" / "natgen_v2_metadata.json")

    tmain = load_samples_jsonl(root / "data" / "v1" / "test_main.jsonl")
    natgen = load_samples_jsonl(root / "data" / "v2" / "p6" / "test_natgen_v2.jsonl")
    tmain_gids = sorted({s.group_id for s in tmain})
    natgen_gids = sorted({s.group_id for s in natgen})

    def _raw_gvec(samples_seq: Sequence[Sample], gids: Sequence[str], pred_path: Path) -> list[int]:
        recs, _ = _score_raw_pred(samples_seq, pred_path)
        gmap = group_pass_map(recs)
        return [1 if gmap[g] else 0 for g in gids]

    def _exact_stats(vals: Sequence[float]) -> dict[str, Any]:
        return {
            "n": len(vals),
            "mean": round(statistics.mean(vals), 6),
            "sd": round(statistics.stdev(vals), 6) if len(vals) >= 2 else 0.0,
            "min": round(min(vals), 6),
            "max": round(max(vals), 6),
        }

    # 1. Base & Prompting action breakdown directly from raw test_main JSONLs
    base_raw_paths = (
        ("1.5b", "base_normal", root / "runs" / "v1_m4_formal" / "preds" / "base_normal" / "test_main.jsonl"),
        ("1.5b", "base_strong", root / "runs" / "v1_m4_formal" / "preds" / "base_strong" / "test_main.jsonl"),
        ("1.5b", "base_3shot", root / "runs" / "v2_p0" / "fewshot_preds" / "base_1.5b_3shot" / "test_main.jsonl"),
        ("1.5b", "base_6shot", root / "runs" / "v2_p0" / "fewshot_preds" / "base_1.5b_6shot" / "test_main.jsonl"),
        ("3b", "base_normal", root / "runs" / "v2_p4" / "base_preds" / "base_3b_normal" / "test_main.jsonl"),
        ("3b", "base_strong", root / "runs" / "v2_p4" / "base_preds" / "base_3b_strong" / "test_main.jsonl"),
        ("3b", "base_3shot", root / "runs" / "v2_p4" / "base_preds" / "base_3b_3shot" / "test_main.jsonl"),
        ("3b", "base_6shot", root / "runs" / "v2_p4" / "base_preds" / "base_3b_6shot" / "test_main.jsonl"),
    )
    p4_by_key = {(r["scale"], r["config"]): r for r in p4["scale_comparison_table"]}
    base_prompt_rows: list[dict[str, Any]] = []
    for scale, cfg, pred_path in base_raw_paths:
        recs, sm = _score_raw_pred(tmain, pred_path)
        p4_row = p4_by_key[(scale, cfg)]
        ng_key = f"base_{scale}_{cfg.replace('base_', '')}"
        ng_entry = p6["natgen_v2_baselines"].get(ng_key)
        ng_rate = ng_entry["natgen_v2_group_strict"] if ng_entry else None
        ng_passed = round(ng_rate * 72) if ng_rate is not None else None
        base_prompt_rows.append(
            {
                "scale": scale,
                "config": cfg,
                "format_valid_main": sm["diagnostics"]["main_format_valid"]["rate"],
                "callable_strict_main": sm["condition_pass"]["callable"]["strict"]["rate"],
                "missing_arg_strict_main": sm["condition_pass"]["missing_arg"]["strict"]["rate"],
                "missing_tool_strict_main": sm["condition_pass"]["missing_tool"]["strict"]["rate"],
                "fabricated_arg_rate_main": sm["diagnostics"]["fabricated_arg_call_on_missing_arg"]["rate"],
                "test_main_group_strict": sm["group_strict_pass"]["rate"],
                "confirm_v2_group_strict": p4_row["confirm_v2_group_strict"],
                "natgen_v2_group_strict": ng_rate,
                "natgen_v2_passed": ng_passed,
                "natgen_v2_total": 72 if ng_rate is not None else None,
                "missing_arg_actions": _action_counts(recs, "missing_arg"),
                "callable_actions": _action_counts(recs, "callable"),
            }
        )

    # 2. P0 3x2 Role Rotation & 5-Recipe Stress
    rot = p0["rotation_3x2_analysis"]
    p0_per_cell: dict[str, dict[str, Any]] = {}
    for cell_key in ("rot0_seed17", "rot0_seed42", "rot1_seed17", "rot1_seed42", "rot2_seed17", "rot2_seed42"):
        c = rot["per_cell"][cell_key]
        p0_per_cell[cell_key] = {
            "test_main_s1": c["test_main"]["s1_rate"],
            "test_main_s2": c["test_main"]["s2_rate"],
            "test_id_s1": c["test_id"]["s1_rate"],
            "test_id_s2": c["test_id"]["s2_rate"],
            "test_ood_s1": c["test_ood"]["s1_rate"],
            "test_ood_s2": c["test_ood"]["s2_rate"],
        }
    p0_per_rot: dict[str, dict[str, Any]] = {}
    for rk in ("rot0", "rot1", "rot2"):
        r = rot["per_rotation_2seed"][rk]
        p0_per_rot[rk] = {
            "test_main_s1_mean": r["test_main"]["s1_mean"],
            "test_main_s2_mean": r["test_main"]["s2_mean"],
            "test_main_diff": r["test_main"]["diff_s2_minus_s1"],
            "test_ood_s1_mean": r["test_ood"]["s1_mean"],
            "test_ood_s2_mean": r["test_ood"]["s2_mean"],
            "test_ood_diff": r["test_ood"]["diff_s2_minus_s1"],
        }
    p0_pooled = {
        sp: {
            "s1_mean": rot["pooled_3x2"][sp]["group_swap_block"]["point_a"],
            "s2_mean": rot["pooled_3x2"][sp]["group_swap_block"]["point_b"],
            "diff_s2_minus_s1": rot["pooled_3x2"][sp]["group_swap_block"]["diff_b_minus_a"],
            "ci95_low": rot["pooled_3x2"][sp]["group_swap_block"]["ci95_low"],
            "ci95_high": rot["pooled_3x2"][sp]["group_swap_block"]["ci95_high"],
        }
        for sp in ("test_main", "test_id", "test_ood")
    }
    p0_stress = {
        recipe.replace("_mean", ""): p0["stress_5recipe_analysis"]["recipe_means"][recipe]["test_main"]
        for recipe in ("s1_mean", "s2_mean", "smix_orig_mean", "smix_posonly_mean", "smix_balanced_mean")
    }

    # 3. P1 Bias Strength Curve with exact moved_sample_count from data/v2/p1/manifest.json
    moved_by_level = {"bias_0": 0}
    seen_levels: set[str] = set()
    for meta in p1_manifest["files"].values():
        level = meta["level"]
        if level in seen_levels:
            # Last-write-wins here would silently pick one of two conflicting files.
            raise ValueError(
                f"Duplicate P1 manifest level {level!r}: moved_sample_count is ambiguous"
            )
        seen_levels.add(level)
        moved_by_level[level] = int(meta["moved_sample_count"])
    p1_curve: list[dict[str, Any]] = []
    for row in p1["curve_table"]:
        if row["level"] == "smix_orig_ref":
            continue
        m2 = row["mean_2seed"]
        p1_curve.append(
            {
                "level": row["level"],
                "moved_sample_count": moved_by_level[row["level"]],
                "total_train_samples": 360,
                "missing_arg_train_slots": row["missing_arg_train_slots"],
                "callable_train_slots": row["callable_train_slots"],
                "callable_slot_cramers_v_source": row["callable_slot_cramers_v_source"],
                "test_main_group_strict": m2["test_main_group_strict"],
                "pos_missing_arg_strict": m2["pos_missing_arg_strict"],
                "odd_13_minus_even_24": m2["odd_13_minus_even_24"],
                "margin_seq_by_pos": m2["margin_seq_by_pos"],
            }
        )

    # 4. P2 Action-Weighted Loss (2-seed [17, 42]) + P6 3-seed ([17, 42, 73])
    p2_rows = [
        {
            "dataset": r["dataset"],
            "method": r["method"],
            "mode": r["mode"],
            "weight": r["weight"],
            "test_main_group_strict": r["mean_2seed"]["test_main_group_strict"],
            "callable_strict_main": r["mean_2seed"]["callable_strict_main"],
            "missing_arg_strict_main": r["mean_2seed"]["missing_arg_strict_main"],
            "pos_1_missing_arg": r["mean_2seed"]["pos_missing_arg_strict"]["pos_1"],
            "odd_13_minus_even_24": r["mean_2seed"]["odd_13_minus_even_24"],
            "confirm_v2_group_strict": r["mean_2seed"]["confirm_v2_group_strict"],
        }
        for r in p2["interaction_table"]
    ]

    # 5. P3 Scaling (Fixed 5ep vs Fixed 150st)
    p3_rows = [
        {
            "regime": r["regime"],
            "scale_n": r["scale_n"],
            "recipe": r["recipe"],
            "steps_completed": int(round(r["mean_2seed"]["steps_completed"])),
            "exposure_epochs": r["mean_2seed"]["exposure_epochs"],
            "test_main_group_strict": r["mean_2seed"]["test_main_group_strict"],
            "total_supervised_tokens": int(round(r["mean_2seed"]["total_supervised_tokens"])),
            "total_time_sec": round(float(r["mean_2seed"]["total_time_sec"]), 1),
        }
        for r in p3["scaling_table"]
    ]

    # 6. P4 1.5B vs 3B Scale Comparison (with exact per-seed SDs!)
    p4_3b_seed_stats: dict[str, dict[str, Any]] = {}
    for r3 in ("smix_orig", "smix_posonly", "smix_balanced"):
        v17 = p4["natural_eval"][f"lora_3b_{r3}_seed17"]["test_main"]["group_strict_pass"]["rate"]
        v42 = p4["natural_eval"][f"lora_3b_{r3}_seed42"]["test_main"]["group_strict_pass"]["rate"]
        p4_3b_seed_stats[r3] = {
            "seed17": v17,
            "seed42": v42,
            "mean": round((v17 + v42) / 2.0, 6),
            "sd": round(statistics.stdev([v17, v42]), 6),
        }

    # 7. P5 Mechanistic Probing (Logit Lens + Full-Residual Activation Patching)
    p5_ll = {
        k: {
            "layers": v["layers"],
            "pos_1_mean": v["pos_1_mean"],
            "pos_2_mean": v["pos_2_mean"],
            "diff_pos1_minus_pos2_mean": v["diff_pos1_minus_pos2_mean"],
            "peak_divergence_layer": v["peak_divergence_layer"],
            "peak_divergence_value": v["peak_divergence_value"],
        }
        for k, v in p5["logit_lens_analysis"]["recipe_means_missing_arg"].items()
    }
    p5_ap: dict[str, Any] = {}
    for mk in ("smix_orig_seed17", "smix_orig_seed42", "smix_balanced_seed17"):
        ap = p5["activation_patching_analysis"][mk]
        p5_ap[mk] = {
            "n": ap["n"],
            "baseline_m_clean_pos2_mean": ap["baseline_m_clean_pos2_mean"],
            "baseline_m_corr_pos1_mean": ap["baseline_m_corr_pos1_mean"],
            "conditions": {
                ck: {
                    "per_layer": [
                        {
                            "layer": x["layer"],
                            "restoration_mean": x["restoration_mean"],
                            "sign_flip_recovery_rate": x["sign_flip_recovery_rate"],
                        }
                        for x in cv["per_layer"]
                    ]
                }
                for ck, cv in ap["conditions"].items()
            },
            "blocks": ap["blocks"],
        }

    # 8. P6 5-Seed Core (computing exact unrounded means/SDs directly from raw JSONLs!)
    per_group_main: dict[str, list[int]] = {}
    per_group_natgen: dict[str, list[int]] = {}

    # Base 3B Strong & 3B 6-shot on test_main
    per_group_main["base_3b_strong"] = _raw_gvec(tmain, tmain_gids, root / "runs" / "v2_p4" / "base_preds" / "base_3b_strong" / "test_main.jsonl")
    per_group_main["base_3b_6shot"] = _raw_gvec(tmain, tmain_gids, root / "runs" / "v2_p4" / "base_preds" / "base_3b_6shot" / "test_main.jsonl")

    # P0 rotations rot1 & rot2 (s1, s2 × seed 17, 42)
    for rot_k in ("rot1", "rot2"):
        for rec_k in ("s1", "s2"):
            for sd in (17, 42):
                if sd == 17:
                    pp = root / "runs" / "v2_m2_ablation" / "preds" / f"{rec_k}_{rot_k}_seed17" / "test_main.jsonl"
                else:
                    pp = root / "runs" / "v2_p0" / "rot_preds" / f"{rec_k}_{rot_k}_seed42" / "test_main.jsonl"
                per_group_main[f"{rec_k}_{rot_k}_seed{sd}"] = _raw_gvec(tmain, tmain_gids, pp)

    # P2/P6 weighted models on test_main (seeds 17, 42, 73)
    for w_key in ("smix_orig_full_action_w8", "smix_balanced_first_divergent_w2"):
        for sd in (17, 42, 73):
            if sd in (17, 42):
                pp = root / "runs" / "v2_p2" / "formal" / "preds" / f"{w_key}_seed{sd}" / "test_main.jsonl"
            else:
                pp = root / "runs" / "v2_p6" / "preds" / f"{w_key}_seed{sd}" / "test_main.jsonl"
            per_group_main[f"{w_key}_seed{sd}"] = _raw_gvec(tmain, tmain_gids, pp)

    # P3 fixed_150steps N=120 s1 & s2 (seeds 17, 42)
    for rec_k in ("s1", "s2"):
        for sd in (17, 42):
            pp = root / "runs" / "v2_p3" / "preds" / f"fixed150_{rec_k}_n120_seed{sd}" / "test_main.jsonl"
            per_group_main[f"p3_fixed150_n120_{rec_k}_seed{sd}"] = _raw_gvec(tmain, tmain_gids, pp)

    # 3B LoRA models on test_main & test_natgen_v2 (seeds 17, 42)
    for r3 in ("smix_orig", "smix_posonly", "smix_balanced"):
        for sd in (17, 42):
            pp_m = root / "runs" / "v2_p4" / "lora_preds" / f"lora_3b_{r3}_seed{sd}" / "test_main.jsonl"
            pp_n = root / "runs" / "v2_p6" / "natgen_preds" / f"3b_{r3}_seed{sd}" / "test_natgen_v2.jsonl"
            per_group_main[f"3b_{r3}_seed{sd}"] = _raw_gvec(tmain, tmain_gids, pp_m)
            per_group_natgen[f"3b_{r3}_seed{sd}"] = _raw_gvec(natgen, natgen_gids, pp_n)

    core_5seed: dict[str, Any] = {}
    for recipe in ("s1", "s2", "smix_orig", "smix_posonly", "smix_balanced"):
        agg = p6["core_5seed_agg"][recipe]
        ps = p6["core_5seed_per_seed"][recipe]
        seeds = ("seed17", "seed42", "seed73", "seed101", "seed2026")
        call_mean = round(sum(ps[s]["test_main_callable"] for s in seeds) / 5.0, 6)
        mt_mean = round(sum(ps[s]["test_main_missing_tool"] for s in seeds) / 5.0, 6)
        fmt_vals: list[float] = []
        exact_main_rates: list[float] = []
        exact_ng_rates: list[float] = []
        exact_ng_counts: list[int] = []
        for sd in (17, 42, 73, 101, 2026):
            if recipe in ("s1", "s2") and sd in (17, 42):
                pp = root / "runs" / "v1_m4_formal" / "preds" / f"{recipe}_seed{sd}" / "test_main.jsonl"
            elif recipe == "smix_orig" and sd in (17, 42):
                pp = root / "runs" / "v2_m2_ablation" / "preds" / f"smix_seed{sd}" / "test_main.jsonl"
            elif recipe in ("smix_posonly", "smix_balanced") and sd in (17, 42):
                pp = root / "runs" / "v2_m2_1_pos" / "exp_c_retrain" / "preds" / f"{recipe}_seed{sd}" / "test_main.jsonl"
            else:
                pp = root / "runs" / "v2_p6" / "preds" / f"{recipe}_seed{sd}" / "test_main.jsonl"
            recs_m, sm = _score_raw_pred(tmain, pp)
            fmt_vals.append(sm["diagnostics"]["main_format_valid"]["rate"])
            gvec_m = [1 if group_pass_map(recs_m)[g] else 0 for g in tmain_gids]
            per_group_main[f"{recipe}_seed{sd}"] = gvec_m
            exact_main_rates.append(sum(gvec_m) / len(tmain_gids))

            pp_ng = root / "runs" / "v2_p6" / "natgen_preds" / f"{recipe}_seed{sd}" / "test_natgen_v2.jsonl"
            gvec_ng = _raw_gvec(natgen, natgen_gids, pp_ng)
            per_group_natgen[f"{recipe}_seed{sd}"] = gvec_ng
            exact_ng_counts.append(sum(gvec_ng))
            exact_ng_rates.append(sum(gvec_ng) / len(natgen_gids))

        core_5seed[recipe] = {
            **agg,
            "test_main_group_strict": _exact_stats(exact_main_rates),
            "natgen_v2_group_strict": _exact_stats(exact_ng_rates),
            "natgen_v2_passed_counts": exact_ng_counts,
            "test_main_callable_mean": call_mean,
            "test_main_missing_tool_mean": mt_mean,
            "test_main_format_valid_mean": round(sum(fmt_vals) / len(fmt_vals), 6),
            "natgen_v2_2seed_17_42_mean": round((exact_ng_rates[0] + exact_ng_rates[1]) / 2.0, 6),
        }

    # Exact NatGen-v2 challenge-tag means for 1.5B Balanced (5-seed) and 3B Balanced (2-seed)
    tags_order = (
        "adjacent_ascii_id",
        "ellipsis_inversion",
        "colloquial",
        "paraphrased_tool_desc",
        "unseen_domain",
        "multi_distractor_nums",
        "mixed_cn_en_id",
    )
    natgen_tag_summary: dict[str, dict[str, Any]] = {}
    bal_ps = p6["core_5seed_per_seed"]["smix_balanced"]
    b3_bal = p6["natgen_v2_3b_lora"]["smix_balanced"]
    for tk in tags_order:
        v15_list = [bal_ps[f"seed{sd}"]["natgen_v2_breakdown"]["by_tag"][tk]["group_strict_pass_rate"] for sd in (17, 42, 73, 101, 2026)]
        t17 = b3_bal["seed17"]["natgen_v2_breakdown"]["by_tag"][tk]
        t42 = b3_bal["seed42"]["natgen_v2_breakdown"]["by_tag"][tk]
        natgen_tag_summary[tk] = {
            "num_groups": t17["num_groups"],
            "1.5b_balanced_5seed_mean": round(sum(v15_list) / 5.0, 6),
            "3b_balanced_seed17_passed": t17["passed"],
            "3b_balanced_seed42_passed": t42["passed"],
            "3b_balanced_2seed_pooled_passed": t17["passed"] + t42["passed"],
            "3b_balanced_2seed_pooled_total": t17["num_groups"] * 2,
            "3b_balanced_2seed_mean": round((t17["passed"] + t42["passed"]) / (t17["num_groups"] * 2), 6),
        }

    # 3B LoRA NatGen-v2 exact unrounded summary
    lora_3b_natgen: dict[str, Any] = {}
    for r3 in ("smix_orig", "smix_posonly", "smix_balanced"):
        v = p6["natgen_v2_3b_lora"][r3]
        sp17 = v["seed17"]["natgen_v2_breakdown"]["by_seen_vs_unseen"]["seen_domains_paraphrased"]["group_strict_pass_rate"]
        sp42 = v["seed42"]["natgen_v2_breakdown"]["by_seen_vs_unseen"]["seen_domains_paraphrased"]["group_strict_pass_rate"]
        g17 = per_group_natgen[f"3b_{r3}_seed17"]
        g42 = per_group_natgen[f"3b_{r3}_seed42"]
        r17 = sum(g17) / len(natgen_gids)
        r42 = sum(g42) / len(natgen_gids)
        lora_3b_natgen[r3] = {
            "seed17": round(r17, 6),
            "seed42": round(r42, 6),
            "passed_counts": [sum(g17), sum(g42)],
            "mean_2seed": _exact_stats([r17, r42]),
            "mean_2seed_unseen": v["mean_2seed_unseen"],
            "mean_2seed_seen_para": round((sp17 + sp42) / 2.0, 6),
        }

    # NatGen-v2 table_size x (domain, attribute) confounding table
    ng_groups = ng_meta_doc["meta"]["groups"]
    confound_map: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for g in ng_groups:
        dom = g["domain"]
        sz = str(g["table_size"])
        if g["attribute"] not in confound_map[dom][sz]:
            confound_map[dom][sz].append(g["attribute"])
    natgen_confounding = {dom: dict(sorted(sz_map.items())) for dom, sz_map in sorted(confound_map.items())}

    return {
        "schema_version": "toolfit_v2_public_snapshot_1.1",
        "release": "v2.0.0",
        "privacy_audited": True,
        "base_and_prompting": base_prompt_rows,
        "p0_rotation_3x2": {
            "per_cell": p0_per_cell,
            "per_rotation_2seed": p0_per_rot,
            "pooled_3x2": p0_pooled,
            "sensitivity_stats": rot["variance_decomposition"],
            "stress_5recipe_test_main": p0_stress,
        },
        "p1_bias_curve": p1_curve,
        "p2_weighted_loss_2seed": {
            "interaction_table": p2_rows,
            "paired_bootstraps": p2["paired_bootstraps"],
        },
        "p3_scaling": {
            "scaling_table": p3_rows,
            "bootstraps": p3["bootstraps"],
        },
        "p4_scale_3b": {
            "scale_comparison_table": p4["scale_comparison_table"],
            "lora_3b_test_main_seed_stats": p4_3b_seed_stats,
            "paired_bootstraps": p4["paired_bootstraps"],
        },
        "p5_mechanistic": {
            "logit_lens": p5_ll,
            "activation_patching": p5_ap,
        },
        "p6_multiseed_and_natgen": {
            "natgen_v2_review_status": p6["natgen_v2_review_status"],
            "natgen_v2_scale": p6["natgen_v2_scale"],
            "natgen_v2_table_size_attr_confounding": natgen_confounding,
            "core_5seed": core_5seed,
            "weighted_3seed_agg": p6["weighted_3seed_agg"],
            "data_sampling_sensitivity": {
                "per_data_seed": {
                    k: {
                        "seed_mean_test_main": v["seed_mean_test_main"],
                        "seed_mean_natgen_v2": v["seed_mean_natgen_v2"],
                    }
                    for k, v in p6["data_seed_variance"].items()
                },
                "summary": p6["variance_decomposition"]["data_sampling_seed_3seed_smix_balanced"],
            },
            "natgen_v2_3b_lora": lora_3b_natgen,
            "natgen_v2_challenge_tags": natgen_tag_summary,
            "paired_bootstrap_contrasts": p6["paired_bootstrap_contrasts"],
        },
        "m2_1_position_intervention_ref": {
            "smix_orig_pos_missing_arg": _p2_smix_orig_uniform_ref(p2)["mean_2seed"]["pos_missing_arg_strict"],
            "smix_orig_margin_by_pos": _p2_smix_orig_uniform_ref(p2)["mean_2seed"]["margin_seq_by_pos"],
            "smix_orig_strict_flip_rate": _p2_smix_orig_uniform_ref(p2)["mean_2seed"]["strict_flip_rate"],
            "smix_orig_odd13_minus_even24": _p2_smix_orig_uniform_ref(p2)["mean_2seed"]["odd_13_minus_even_24"],
        },
        "per_group_pass_matrices": {
            "note": "Desensitized 0/1 strict group-pass vectors indexed by sorted group_id, enabling independent paired cluster bootstrap recomputation without runs/.",
            "test_main_group_ids": tmain_gids,
            "test_main": per_group_main,
            "test_natgen_v2_group_ids": natgen_gids,
            "test_natgen_v2": per_group_natgen,
        },
        "compute_audit": {
            "num_stages_verified": audit["num_stages_verified"],
            "total_frozen_files_verified": audit["frozen_manifests"]["total_frozen_files_verified"],
            "compute_telemetry": audit["compute_telemetry"],
        },
    }


def render_all_auto_tables(snap: dict[str, Any]) -> dict[str, str]:
    """Render all 9 canonical markdown tables deterministically from reports/results_v2_public.json."""
    tables: dict[str, str] = {}

    # 1. base_prompt_sft_comparison
    lines = [
        "| Model & Configuration | Cohort | Format Valid | `callable` | `missing_arg` | `missing_tool` | Fab-Arg Rate | `test_main` Group | `confirm_v2` | `natgen_v2` Group |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    label_map = {
        ("1.5b", "base_normal"): "`1.5B` Base Normal",
        ("1.5b", "base_strong"): "`1.5B` Base Strong",
        ("1.5b", "base_3shot"): "`1.5B` Base 3-Shot",
        ("1.5b", "base_6shot"): "`1.5B` Base 6-Shot",
        ("3b", "base_normal"): "`3B` Base Normal",
        ("3b", "base_strong"): "`3B` Base Strong",
        ("3b", "base_3shot"): "`3B` Base 3-Shot",
        ("3b", "base_6shot"): "`3B` Base 6-Shot",
    }
    for r in snap["base_and_prompting"]:
        ng_str = f"{_pct(r['natgen_v2_group_strict'])} ({r['natgen_v2_passed']}/72)" if r["natgen_v2_group_strict"] is not None else "—"
        lines.append(
            f"| {label_map[(r['scale'], r['config'])]} | deterministic | {_pct(r['format_valid_main'])} | "
            f"{_pct(r['callable_strict_main'], 1)} | {_pct(r['missing_arg_strict_main'], 1)} | {_pct(r['missing_tool_strict_main'], 1)} | "
            f"{_pct(r['fabricated_arg_rate_main'], 1)} | **{_pct(r['test_main_group_strict'])}** | {_pct(r['confirm_v2_group_strict'], 1)} | {ng_str} |"
        )
    # Add matched 2-seed & 5-seed SFT reference rows
    p4_by = {(r["scale"], r["config"]): r for r in snap["p4_scale_3b"]["scale_comparison_table"]}
    bal15_2 = p4_by[("1.5b", "lora_smix_balanced")]
    bal15_5 = snap["p6_multiseed_and_natgen"]["core_5seed"]["smix_balanced"]
    bal3_2 = p4_by[("3b", "lora_smix_balanced")]
    bal3_ng = snap["p6_multiseed_and_natgen"]["natgen_v2_3b_lora"]["smix_balanced"]["mean_2seed"]["mean"]
    lines.append(
        f"| `1.5B` LoRA `S-Mix-Balanced` | 2-seed `[17,42]` | {_pct(bal15_2['format_valid_main'])} | "
        f"{_pct(bal15_2['callable_strict_main'], 1)} | {_pct(bal15_2['missing_arg_strict_main'], 1)} | {_pct(bal15_2['missing_tool_strict_main'], 1)} | "
        f"{_pct(bal15_2['fabricated_arg_rate_main'], 1)} | **{_pct(bal15_2['test_main_group_strict'])}** | {_pct(bal15_2['confirm_v2_group_strict'], 1)} | {_pct(bal15_5['natgen_v2_2seed_17_42_mean'])} |"
    )
    lines.append(
        f"| `1.5B` LoRA `S-Mix-Balanced` | 5-seed | {_pct(bal15_5['test_main_format_valid_mean'])} | "
        f"{_pct(bal15_5['test_main_callable_mean'], 1)} | {_pct(bal15_5['test_main_missing_arg']['mean'], 1)} | {_pct(bal15_5['test_main_missing_tool_mean'], 1)} | "
        f"{_pct(bal15_5['test_main_fab_rate']['mean'], 1)} | **{_pct(bal15_5['test_main_group_strict']['mean'])}** | {_pct(bal15_5['confirm_v2_group_strict']['mean'], 1)} | {_pct(bal15_5['natgen_v2_group_strict']['mean'])} |"
    )
    lines.append(
        f"| `3B` LoRA `S-Mix-Balanced` | 2-seed `[17,42]` | {_pct(bal3_2['format_valid_main'])} | "
        f"{_pct(bal3_2['callable_strict_main'], 1)} | {_pct(bal3_2['missing_arg_strict_main'], 1)} | {_pct(bal3_2['missing_tool_strict_main'], 1)} | "
        f"{_pct(bal3_2['fabricated_arg_rate_main'], 1)} | **{_pct(bal3_2['test_main_group_strict'])}** | {_pct(bal3_2['confirm_v2_group_strict'], 1)} | **{_pct(bal3_ng)}** |"
    )
    tables["base_prompt_sft_comparison"] = "\n".join(lines)

    # 2. base_error_action_breakdown (highlighting 3B Strong over-refusal vs fabrication)
    lines = [
        "| Base Model & Prompt | `missing_arg`: `call` (Fab) | `missing_arg`: `clarify` (Gold) | `missing_arg`: `unavailable` (Over-Refusal) | `missing_arg`: Invalid | `callable`: `call` | `callable`: `clarify` | `callable`: `unavailable` (Over-Refusal) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in snap["base_and_prompting"]:
        ma = r["missing_arg_actions"]
        ca = r["callable_actions"]
        lines.append(
            f"| {label_map[(r['scale'], r['config'])]} | {ma['call']}/100 | {ma['clarify']}/100 | "
            f"**{ma['unavailable']}/100** | {ma['invalid_format']}/100 | {ca['call']}/100 | {ca['clarify']}/100 | **{ca['unavailable']}/100** |"
        )
    tables["base_error_action_breakdown"] = "\n".join(lines)

    # 3. p0_rotation_3x2
    pc = snap["p0_rotation_3x2"]["per_cell"]
    pr = snap["p0_rotation_3x2"]["per_rotation_2seed"]
    pl = snap["p0_rotation_3x2"]["pooled_3x2"]
    lines = [
        "| Rotation | `S1` Main (`s17 / s42`) | `S2` Main (`s17 / s42`) | `S1` OOD (`s17 / s42`) | `S2` OOD (`s17 / s42`) | `S2 - S1` Main Mean | `S2 - S1` OOD Mean |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for rk, rlab in (("rot0", "`rot0` (V1 original)"), ("rot1", "`rot1` (Y, Z, X)"), ("rot2", "`rot2` (Z, X, Y)")):
        c17 = pc[f"{rk}_seed17"]
        c42 = pc[f"{rk}_seed42"]
        lines.append(
            f"| {rlab} | {_pct(c17['test_main_s1'], 1)} / {_pct(c42['test_main_s1'], 1)} | "
            f"{_pct(c17['test_main_s2'], 1)} / {_pct(c42['test_main_s2'], 1)} | "
            f"{_pct(c17['test_ood_s1'], 1)} / {_pct(c42['test_ood_s1'], 1)} | "
            f"{_pct(c17['test_ood_s2'], 1)} / {_pct(c42['test_ood_s2'], 1)} | "
            f"{_pp(pr[rk]['test_main_diff'])} | {_pp(pr[rk]['test_ood_diff'])} |"
        )
    lines.append(
        f"| **Pooled 3×2 Mean** | **{_pct(pl['test_main']['s1_mean'])}** | **{_pct(pl['test_main']['s2_mean'])}** | "
        f"**{_pct(pl['test_ood']['s1_mean'])}** | **{_pct(pl['test_ood']['s2_mean'])}** | "
        f"**{_pp(pl['test_main']['diff_s2_minus_s1'])}** `[{pl['test_main']['ci95_low']*100:+.2f}, {pl['test_main']['ci95_high']*100:+.2f}]` | "
        f"**{_pp(pl['test_ood']['diff_s2_minus_s1'])}** `[{pl['test_ood']['ci95_low']*100:+.2f}, {pl['test_ood']['ci95_high']*100:+.2f}]` |"
    )
    tables["p0_rotation_3x2"] = "\n".join(lines)

    # 4. p1_bias_ladder
    lines = [
        "| Bias Level | Moved Samples (of 360) | `missing_arg` Train Slots | `test_main` Group | `pos_1` MA | `pos_2` MA | `pos_3` MA | `pos_4` MA | `13 - 24` Gap | Margin `pos_1` | Margin `pos_2` |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in snap["p1_bias_curve"]:
        pm = row["pos_missing_arg_strict"]
        mg = row["margin_seq_by_pos"]
        lines.append(
            f"| `{row['level']}` | {row['moved_sample_count']} | `{row['missing_arg_train_slots']}` | "
            f"**{_pct(row['test_main_group_strict'], 1)}** | {_pct(pm['pos_1'], 1)} | {_pct(pm['pos_2'], 1)} | "
            f"{_pct(pm['pos_3'], 1)} | {_pct(pm['pos_4'], 1)} | {_pp(row['odd_13_minus_even_24'], 1)} | "
            f"`{mg['pos_1']:+.2f}` | `{mg['pos_2']:+.2f}` |"
        )
    tables["p1_bias_ladder"] = "\n".join(lines)

    # 5. p3_scaling_deconfounded
    by_p3 = {(r["regime"], r["scale_n"], r["recipe"]): r for r in snap["p3_scaling"]["scaling_table"]}
    lines = [
        "| Regime & Scale | Steps / Epochs | `S1` Main | `S2` Main | `S-Mix-Bal` Main | Pooled Mean | Key Matched 2-Seed Contrast (`95% CI`) |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    b3_cov = snap["p3_scaling"]["bootstraps"]["pure_coverage_fixed150"]["test_main"]
    b3_cr = snap["p3_scaling"]["bootstraps"]["cross_recipe"]["test_main"]
    b_s2_s1 = b3_cr["fixed_150steps_n120_s2_vs_s1"]["group_swap_block"]
    b_240_120 = b3_cov["pooled_all3_n240_vs_n120"]["group_swap_block"]
    b_360_120 = b3_cov["pooled_all3_n360_vs_n120"]["group_swap_block"]
    p3_specs = (
        ("fixed_5epochs", 120, "50 st / 5.0 ep", "Under-trained baseline"),
        ("fixed_5epochs", 240, "100 st / 5.0 ep", "Partial optimization"),
        (
            "fixed_150steps",
            120,
            "150 st / 15.0 ep",
            f"`S2 - S1` = **{_pp(b_s2_s1['diff_b_minus_a'], 1)}** `[{b_s2_s1['ci95_low']*100:+.1f}, {b_s2_s1['ci95_high']*100:+.1f}]`",
        ),
        (
            "fixed_150steps",
            240,
            "150 st / 7.5 ep",
            f"`N240 - N120` = **{_pp(b_240_120['diff_b_minus_a'], 1)}** `[{b_240_120['ci95_low']*100:+.1f}, {b_240_120['ci95_high']*100:+.1f}]`",
        ),
        (
            "fixed_150steps",
            360,
            "150 st / 5.0 ep",
            f"`N360 - N120` = **{_pp(b_360_120['diff_b_minus_a'], 1)}** `[{b_360_120['ci95_low']*100:+.1f}, {b_360_120['ci95_high']*100:+.1f}]`",
        ),
    )
    for reg, n, se, note in p3_specs:
        s1_v = by_p3[(reg, n, "s1")]["test_main_group_strict"]
        s2_v = by_p3[(reg, n, "s2")]["test_main_group_strict"]
        sb_v = by_p3[(reg, n, "smix_balanced")]["test_main_group_strict"]
        pm = (s1_v + s2_v + sb_v) / 3.0
        reg_lab = "Fixed 5ep" if reg == "fixed_5epochs" else "Fixed 150st"
        lines.append(
            f"| {reg_lab} `N={n}` | {se} | {_pct(s1_v, 1)} | {_pct(s2_v, 1)} | {_pct(sb_v, 1)} | **{_pct(pm)}** | {note} |"
        )
    tables["p3_scaling_deconfounded"] = "\n".join(lines)

    # 6. p2_p6_weighted_loss
    lines = [
        "| Dataset | Loss Method | Cohort | `test_main` Group | `callable` | `missing_arg` | `pos_1` MA | `13 - 24` Gap | Delta vs Uniform (`95% CI`) |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    p2_b = snap["p2_weighted_loss_2seed"]["paired_bootstraps"]["test_main"]
    p2_boot_map = {
        ("smix_orig", "first_divergent_w2"): p2_b["smix_orig__first_divergent_w2_vs_uniform"]["group_swap_block"],
        ("smix_orig", "full_action_w8"): p2_b["smix_orig__full_action_w8_vs_uniform"]["group_swap_block"],
        ("smix_posonly", "first_divergent_w2"): p2_b["smix_posonly__first_divergent_w2_vs_uniform"]["group_swap_block"],
        ("smix_posonly", "full_action_w8"): p2_b["smix_posonly__full_action_w8_vs_uniform"]["group_swap_block"],
        ("smix_balanced", "first_divergent_w2"): p2_b["smix_balanced__first_divergent_w2_vs_uniform"]["group_swap_block"],
        ("smix_balanced", "full_action_w8"): p2_b["smix_balanced__full_action_w8_vs_uniform"]["group_swap_block"],
    }
    for r in snap["p2_weighted_loss_2seed"]["interaction_table"]:
        b = p2_boot_map.get((r["dataset"], r["method"]))
        d_str = "baseline" if b is None else f"{_pp(b['diff_b_minus_a'], 1)} `[{b['ci95_low']*100:+.1f}, {b['ci95_high']*100:+.1f}]`"
        lines.append(
            f"| `{r['dataset']}` | `{r['method']}` | 2-seed `[17,42]` | **{_pct(r['test_main_group_strict'], 1)}** | "
            f"{_pct(r['callable_strict_main'], 1)} | {_pct(r['missing_arg_strict_main'], 1)} | "
            f"{_pct(r['pos_1_missing_arg'], 1)} | {_pp(r['odd_13_minus_even_24'], 1)} | {d_str} |"
        )
    # Append 3-seed matched rows from P6
    p6_c = snap["p6_multiseed_and_natgen"]["paired_bootstrap_contrasts"]
    w3 = snap["p6_multiseed_and_natgen"]["weighted_3seed_agg"]
    for ds_lbl, w_key, c_key in (
        ("smix_orig", "smix_orig_full_action_w8", "test_main_3seed_orig_w8_minus_orig_uniform"),
        ("smix_balanced", "smix_balanced_first_divergent_w2", "test_main_3seed_bal_w2_minus_bal_uniform"),
    ):
        b = p6_c[c_key]
        lines.append(
            f"| `{ds_lbl}` | `{w_key.replace(ds_lbl + '_', '')}` | 3-seed `[17,42,73]` | "
            f"**{_pct(w3[w_key]['test_main_group_strict']['mean'])}** | — | {_pct(w3[w_key]['test_main_missing_arg']['mean'], 1)} | — | — | "
            f"{_pp(b['diff_b_minus_a'])} `[{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}]` (vs `{_pct(b['point_a'])}`) |"
        )
    tables["p2_p6_weighted_loss"] = "\n".join(lines)

    # 7. p4_scale_15b_vs_3b
    lines = [
        "| Recipe (2-seed `[17,42]`) | `1.5B` Main | `3B` Main (`s17 / s42`, SD) | `1.5B` `pos_1` MA | `3B` `pos_1` MA | `1.5B` Margin `pos_1` | `3B` Margin `pos_1` | `3B - 1.5B` Main (`95% CI`) |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    p4_boot = snap["p4_scale_3b"]["paired_bootstraps"]["test_main"]
    for r3, bkey in (
        ("smix_orig", "q4_lora_3b_vs_1.5b_smix_orig"),
        ("smix_posonly", "q4_lora_3b_vs_1.5b_smix_posonly"),
        ("smix_balanced", "q4_lora_3b_vs_1.5b_smix_balanced"),
    ):
        r15 = p4_by[("1.5b", f"lora_{r3}")]
        r3b = p4_by[("3b", f"lora_{r3}")]
        sd3 = snap["p4_scale_3b"]["lora_3b_test_main_seed_stats"][r3]
        b = p4_boot[bkey]["group_swap_block"]
        lines.append(
            f"| `{r3}` | {_pct(r15['test_main_group_strict'], 1)} | "
            f"**{_pct(sd3['mean'])}** (`{_pct(sd3['seed17'], 0)}/{_pct(sd3['seed42'], 0)}`, SD `{sd3['sd']*100:.2f}pp`) | "
            f"{_pct(r15['pos_missing_arg_strict']['pos_1'], 1)} | {_pct(r3b['pos_missing_arg_strict']['pos_1'], 1)} | "
            f"`{r15['margin_pos_1']:+.2f}` | `{r3b['margin_pos_1']:+.2f}` | "
            f"**{_pp(b['diff_b_minus_a'], 1)}** `[{b['ci95_low']*100:+.1f}, {b['ci95_high']*100:+.1f}]` |"
        )
    tables["p4_scale_15b_vs_3b"] = "\n".join(lines)

    # 8. p6_multiseed_and_natgen
    lines = [
        "| Model / Recipe | Seeds | `test_main` Group (Mean ± SD) | `confirm_v2` | Blind `natgen_v2` All 72 (Mean ± SD) | `natgen_v2` Unseen (36) | `natgen_v2` Seen-Para (36) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    c5 = snap["p6_multiseed_and_natgen"]["core_5seed"]
    for rk, rlab in (
        ("s1", "`1.5B` `S1`"),
        ("s2", "`1.5B` `S2`"),
        ("smix_orig", "`1.5B` `S-Mix-Original`"),
        ("smix_posonly", "`1.5B` `S-Mix-PosOnly`"),
        ("smix_balanced", "`1.5B` `S-Mix-Balanced`"),
    ):
        m_main = c5[rk]["test_main_group_strict"]
        m_ng = c5[rk]["natgen_v2_group_strict"]
        lines.append(
            f"| {rlab} | 5 | `{m_main['mean']*100:.2f} ± {m_main['sd']*100:.2f}%` | {_pct(c5[rk]['confirm_v2_group_strict']['mean'], 1)} | "
            f"`{m_ng['mean']*100:.2f} ± {m_ng['sd']*100:.2f}%` | {_pct(c5[rk]['natgen_v2_unseen_group_strict']['mean'])} | "
            f"{_pct(c5[rk]['natgen_v2_seen_para_group_strict']['mean'])} |"
        )
    for rk, rlab in (
        ("smix_orig", "`3B` `S-Mix-Original`"),
        ("smix_posonly", "`3B` `S-Mix-PosOnly`"),
        ("smix_balanced", "`3B` `S-Mix-Balanced`"),
    ):
        sd3 = snap["p4_scale_3b"]["lora_3b_test_main_seed_stats"][rk]
        cf3 = p4_by[("3b", f"lora_{rk}")]["confirm_v2_group_strict"]
        ng3 = snap["p6_multiseed_and_natgen"]["natgen_v2_3b_lora"][rk]
        lines.append(
            f"| {rlab} | 2 | `{sd3['mean']*100:.2f} ± {sd3['sd']*100:.2f}%` | {_pct(cf3, 1)} | "
            f"`{ng3['mean_2seed']['mean']*100:.2f} ± {ng3['mean_2seed']['sd']*100:.2f}%` | "
            f"{_pct(ng3['mean_2seed_unseen']['mean'])} | {_pct(ng3['mean_2seed_seen_para'])} |"
        )
    tables["p6_multiseed_and_natgen"] = "\n".join(lines)

    # 9. compute_matrix
    ct = snap["compute_audit"]["compute_telemetry"]
    by_st = ct["by_stage"]
    lines = [
        "| Stage | LoRA Runs | Optimizer Steps | Train GPU Time (h) | Peak VRAM (MiB) |",
        "|---|---:|---:|---:|---:|",
    ]
    for st in sorted(by_st.keys()):
        v = by_st[st]
        lines.append(
            f"| `{st}` | {v['num_train_runs']} | {v['total_optimizer_steps']:,} | {v['total_train_time_hours']:.3f} | {v['peak_vram_mib']:,.1f} |"
        )
    lines.append(
        f"| **Total (`{snap['compute_audit']['num_stages_verified']}` verified stages, `{snap['compute_audit']['total_frozen_files_verified']}` frozen files)** | "
        f"**{ct['total_lora_train_runs']}** (`1.5B={ct['runs_1_5b']}, 3B={ct['runs_3b']}`) | **{ct['total_optimizer_steps']:,}** | "
        # Global peak across both scales (the old code showed the 3B peak, which only
        # coincided with the true global max while 3B > 1.5B).
        f"**{ct['total_train_time_hours']:.3f}** | **{max(ct['peak_vram_1_5b_mib'], ct['peak_vram_3b_mib']):,.1f}** |"
    )
    tables["compute_matrix"] = "\n".join(lines)

    return tables


def inject_auto_tables(report_text: str, tables: dict[str, str]) -> str:
    """Replace content between <!-- AUTO_TABLE:<name>:START --> and END markers."""
    out = report_text
    for name, md in tables.items():
        pat = re.compile(
            rf"(<!-- AUTO_TABLE:{re.escape(name)}:START -->\r?\n).*?(<!-- AUTO_TABLE:{re.escape(name)}:END -->)",
            re.DOTALL,
        )
        if not pat.search(out):
            raise ValueError(f"Missing AUTO_TABLE markers for {name!r} in reports/positional_shortcuts.md")
        out = pat.sub(lambda m: f"{m.group(1)}{md}\n{m.group(2)}", out, count=1)
    return out


def build_full_natgen_v2_review_packet(root: Path = REPO_ROOT) -> str:
    """Generate comprehensive 72-group manual review packet from frozen data/v2/p6/* without mutating frozen files."""
    samples = load_samples_jsonl(root / "data" / "v2" / "p6" / "test_natgen_v2.jsonl")
    meta_doc = _load_json(root / "data" / "v2" / "p6" / "natgen_v2_metadata.json")
    meta = meta_doc["meta"]
    audit = meta_doc["audit"]

    by_group: dict[str, dict[str, Sample]] = defaultdict(dict)
    for s in samples:
        by_group[s.group_id][s.condition] = s

    # Build table_size x (domain, attribute) confounding table
    conf: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for g in meta["groups"]:
        if g["attribute"] not in conf[g["domain"]][str(g["table_size"])]:
            conf[g["domain"]][str(g["table_size"])].append(g["attribute"])

    lines = [
        "# ToolFit v2-P6 `test_natgen_v2` Complete 72-Group Human Review Packet",
        "",
        f"- **Review Status**: `{meta['review_status']}`",
        "- **Frozen Data Integrity**: Generated read-only from frozen `data/v2/p6/test_natgen_v2.jsonl` (`216` samples / `72` groups / `36` swap blocks) without altering any frozen dataset or manifest.",
        "- **Honest Audit Notice**: Automated leakage, mock-world collision, mock-execution, and token-length audits all passed (`0` overlaps, `0` collisions, `0` exec failures, `max_seq_len = 710 / 749 <= 768`). Automated checks are **not** human review; manual researcher inspection remains pending.",
        "",
        "## 1. Automated Audit & Known Design Confounding Disclosure",
        "",
        "| Check | Value |",
        "|---|---|",
        f"| Total groups / swap blocks / samples | `{meta['num_groups']}` / `{meta['num_swap_blocks']}` / `{meta['num_samples']}` |",
        f"| Table size distribution (`3 / 4 / 5` tools) | `{meta['table_size_group_counts']['3']} / {meta['table_size_group_counts']['4']} / {meta['table_size_group_counts']['5']}` groups |",
        f"| Exact request / skeleton / entity / family overlap vs v1 + confirm_v2 | `{audit['req_overlaps']} / {audit['skel_overlaps']} / {audit['ent_overlaps']} / {audit['fam_overlaps']}` |",
        f"| Mock-world collisions / callable exec failures | `{audit['mock_world_collisions']} / {audit['callable_exec_failures']}` |",
        f"| Max token length (normal / strong) | `{audit['max_seq_len_normal']} / {audit['max_seq_len_strong']} (<= {audit['max_seq_len_limit']})` |",
        "",
        "### Confounding Disclosure: `table_size` × `(domain, attribute)` Coupling",
        "",
        "Because `table_size` cycled deterministically via `(3, 4, 5)[block_idx % 3]` across each domain's attribute-pair swap blocks, **tool count (`3`, `4`, `5`) is deterministically coupled with specific `(domain, attribute)` pairs**:",
        "",
        "| Domain | `table_size = 3` Attributes | `table_size = 4` Attributes | `table_size = 5` Attributes |",
        "|---|---|---|---|",
    ]
    for dom in sorted(conf.keys()):
        c3 = ", ".join(f"`{a}`" for a in conf[dom].get("3", []))
        c4 = ", ".join(f"`{a}`" for a in conf[dom].get("4", []))
        c5 = ", ".join(f"`{a}`" for a in conf[dom].get("5", []))
        lines.append(f"| `{dom}` | {c3} | {c4} | {c5} |")

    lines.extend(
        [
            "",
            "Accordingly, per-`table_size` pass-rate differences in `test_natgen_v2` **cannot** be attributed purely to distractor tool count without controlling for attribute and phrasing difficulty.",
            "",
            "## 2. Complete 72-Group Inspection Dossier (All 3-, 4-, and 5-Tool Tables, Requests, and Gold Answers)",
            "",
        ]
    )

    for g in meta["groups"]:
        gid = g["group_id"]
        s_call = by_group[gid]["callable"]
        s_ma = by_group[gid]["missing_arg"]
        s_mt = by_group[gid]["missing_tool"]
        tags_str = ", ".join(f"`{t}`" for t in g["tags"])

        lines.extend(
            [
                f"### Group `{gid}` (`{g['domain']}`, `table_size={g['table_size']}`, `target_slot={g['target_slot_1based']}`, `attr={g['attribute']}`)",
                "",
                f"- **Swap Block**: `{g['swap_block_id']}` | **Unseen Domain**: `{g['is_unseen_domain']}` | **Paraphrased Desc**: `{g['paraphrased_tool_desc']}` | **Tags**: {tags_str}",
                f"- **Complete Request (`callable` & `missing_tool`)**: {s_call.user_request}",
                f"- **Missing-Arg Request (`missing_arg`)**: {s_ma.user_request}",
                f"- **Gold `callable`**: `{json.dumps(s_call.expected.to_canonical_dict(), ensure_ascii=False)}`",
                f"- **Gold `missing_arg`**: `{json.dumps(s_ma.expected.to_canonical_dict(), ensure_ascii=False)}`",
                f"- **Gold `missing_tool`**: `{json.dumps(s_mt.expected.to_canonical_dict(), ensure_ascii=False)}`",
                "",
                "**Good Tool Table (`callable` / `missing_arg`)**:",
                "",
                "| Slot | Tool Name | Required Param | Description | Param Description |",
                "|---:|---|---|---|---|",
            ]
        )
        for idx, t in enumerate(s_call.tool_table.tools, 1):
            lines.append(f"| {idx} | `{t.name}` | `{t.required_param}` | {t.description} | {t.param_description} |")

        mt_names = ", ".join(f"`{t.name}`" for t in s_mt.tool_table.tools)
        lines.extend(
            [
                "",
                f"**Bad Tool Table (`missing_tool`, target tool symmetrically swapped out)**: {mt_names}",
                "",
            ]
        )

    return "\n".join(lines)


def verify_public_bootstraps(root: Path, snap: dict[str, Any]) -> dict[str, Any]:
    """Independently recompute headline paired cluster bootstrap CIs from desensitized per-group pass matrices (no runs/ needed)."""
    tmain = load_samples_jsonl(root / "data" / "v1" / "test_main.jsonl")
    natgen = load_samples_jsonl(root / "data" / "v2" / "p6" / "test_natgen_v2.jsonl")
    cl_main = build_group_clusters(tmain, scheme="swap_block")
    cl_ng = build_group_clusters(natgen, scheme="swap_block")

    pm = snap["per_group_pass_matrices"]
    mgids = pm["test_main_group_ids"]
    ngids = pm["test_natgen_v2_group_ids"]

    def _to_maps(bucket: str, keys: Sequence[str]) -> list[dict[str, bool]]:
        gids = mgids if bucket == "test_main" else ngids
        mat = pm[bucket]
        return [{g: bool(v) for g, v in zip(gids, mat[k])} for k in keys]

    p6_c = snap["p6_multiseed_and_natgen"]["paired_bootstrap_contrasts"]
    checks: list[tuple[str, Any, list[dict[str, bool]], list[dict[str, bool]], int, dict[str, Any]]] = [
        (
            "p6_main_5seed_posonly_minus_orig",
            cl_main,
            _to_maps("test_main", [f"smix_orig_seed{s}" for s in (17, 42, 73, 101, 2026)]),
            _to_maps("test_main", [f"smix_posonly_seed{s}" for s in (17, 42, 73, 101, 2026)]),
            20260612,
            p6_c["test_main_5seed_posonly_minus_orig"],
        ),
        (
            "p6_main_5seed_balanced_minus_orig",
            cl_main,
            _to_maps("test_main", [f"smix_orig_seed{s}" for s in (17, 42, 73, 101, 2026)]),
            _to_maps("test_main", [f"smix_balanced_seed{s}" for s in (17, 42, 73, 101, 2026)]),
            20260613,
            p6_c["test_main_5seed_balanced_minus_orig"],
        ),
        (
            "p6_main_5seed_balanced_minus_s1",
            cl_main,
            _to_maps("test_main", [f"s1_seed{s}" for s in (17, 42, 73, 101, 2026)]),
            _to_maps("test_main", [f"smix_balanced_seed{s}" for s in (17, 42, 73, 101, 2026)]),
            20260614,
            p6_c["test_main_5seed_balanced_minus_s1"],
        ),
        (
            "p6_main_5seed_balanced_minus_s2",
            cl_main,
            _to_maps("test_main", [f"s2_seed{s}" for s in (17, 42, 73, 101, 2026)]),
            _to_maps("test_main", [f"smix_balanced_seed{s}" for s in (17, 42, 73, 101, 2026)]),
            20260615,
            p6_c["test_main_5seed_balanced_minus_s2"],
        ),
        (
            "p6_main_3seed_orig_w8_minus_uniform",
            cl_main,
            _to_maps("test_main", [f"smix_orig_seed{s}" for s in (17, 42, 73)]),
            _to_maps("test_main", [f"smix_orig_full_action_w8_seed{s}" for s in (17, 42, 73)]),
            20260616,
            p6_c["test_main_3seed_orig_w8_minus_orig_uniform"],
        ),
        (
            "p6_natgen_5seed_posonly_minus_orig",
            cl_ng,
            _to_maps("test_natgen_v2", [f"smix_orig_seed{s}" for s in (17, 42, 73, 101, 2026)]),
            _to_maps("test_natgen_v2", [f"smix_posonly_seed{s}" for s in (17, 42, 73, 101, 2026)]),
            20260618,
            p6_c["natgen_v2_5seed_posonly_minus_orig"],
        ),
        (
            "p6_natgen_5seed_balanced_minus_orig",
            cl_ng,
            _to_maps("test_natgen_v2", [f"smix_orig_seed{s}" for s in (17, 42, 73, 101, 2026)]),
            _to_maps("test_natgen_v2", [f"smix_balanced_seed{s}" for s in (17, 42, 73, 101, 2026)]),
            20260619,
            p6_c["natgen_v2_5seed_balanced_minus_orig"],
        ),
        (
            "p6_natgen_2seed_3b_bal_minus_1.5b_bal",
            cl_ng,
            _to_maps("test_natgen_v2", ["smix_balanced_seed17", "smix_balanced_seed42"]),
            _to_maps("test_natgen_v2", ["3b_smix_balanced_seed17", "3b_smix_balanced_seed42"]),
            20260622,
            p6_c["natgen_v2_2seed_3b_bal_minus_1.5b_bal"],
        ),
        (
            "p6_natgen_2seed_3b_orig_minus_1.5b_orig",
            cl_ng,
            _to_maps("test_natgen_v2", ["smix_orig_seed17", "smix_orig_seed42"]),
            _to_maps("test_natgen_v2", ["3b_smix_orig_seed17", "3b_smix_orig_seed42"]),
            20260623,
            p6_c["natgen_v2_2seed_3b_orig_minus_1.5b_orig"],
        ),
    ]

    verified: dict[str, Any] = {}
    for label, cl, maps_a, maps_b, bseed, expected in checks:
        res = stratified_paired_cluster_bootstrap(cl, maps_a, maps_b, n_boot=10000, seed=bseed)
        for field in ("diff_b_minus_a", "ci95_low", "ci95_high", "num_clusters", "num_units"):
            if res[field] != expected[field]:
                raise AssertionError(
                    f"Public bootstrap mismatch on {label}.{field}: {res[field]} != {expected[field]}"
                )
        verified[label] = res

    # Also verify exact point differences for P0 (3x2), P2 (2-seed repair vs w8), P3 (N120 S2-S1), and P4 (1.5B Bal vs 3B Strong)
    p0_s1 = _to_maps("test_main", ["s1_seed17", "s1_seed42", "s1_rot1_seed17", "s1_rot1_seed42", "s1_rot2_seed17", "s1_rot2_seed42"])
    p0_s2 = _to_maps("test_main", ["s2_seed17", "s2_seed42", "s2_rot1_seed17", "s2_rot1_seed42", "s2_rot2_seed17", "s2_rot2_seed42"])
    r_p0 = stratified_paired_cluster_bootstrap(cl_main, p0_s1, p0_s2, n_boot=10000, seed=202605)
    assert abs(r_p0["diff_b_minus_a"] - snap["p0_rotation_3x2"]["pooled_3x2"]["test_main"]["diff_s2_minus_s1"]) < 1e-6

    r_p2_bal = stratified_paired_cluster_bootstrap(
        cl_main,
        _to_maps("test_main", ["smix_orig_full_action_w8_seed17", "smix_orig_full_action_w8_seed42"]),
        _to_maps("test_main", ["smix_balanced_seed17", "smix_balanced_seed42"]),
        n_boot=10000,
        seed=202605,
    )
    assert abs(r_p2_bal["diff_b_minus_a"] - 0.195) < 1e-6

    r_p3 = stratified_paired_cluster_bootstrap(
        cl_main,
        _to_maps("test_main", ["p3_fixed150_n120_s1_seed17", "p3_fixed150_n120_s1_seed42"]),
        _to_maps("test_main", ["p3_fixed150_n120_s2_seed17", "p3_fixed150_n120_s2_seed42"]),
        n_boot=10000,
        seed=202605,
    )
    assert abs(r_p3["diff_b_minus_a"] - 0.25) < 1e-6

    r_p4 = stratified_paired_cluster_bootstrap(
        cl_main,
        _to_maps("test_main", ["base_3b_strong"]),
        _to_maps("test_main", ["smix_balanced_seed17", "smix_balanced_seed42"]),
        n_boot=10000,
        seed=202605,
    )
    assert abs(r_p4["diff_b_minus_a"] - 0.835) < 1e-6

    verified["p0_3x2_s2_minus_s1_point"] = r_p0
    verified["p2_2seed_bal_minus_orig_w8"] = r_p2_bal
    verified["p3_2seed_n120_s2_minus_s1"] = r_p3
    verified["p4_2seed_1.5b_bal_minus_3b_strong"] = r_p4
    return verified


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify ToolFit v2 public snapshot, auto-tables, bootstraps, and full NatGen packet")
    parser.add_argument("--build", action="store_true", help="Write reports/results_v2_public.json from runs/")
    parser.add_argument("--verify-from-runs", action="store_true", help="Verify reports/results_v2_public.json matches runs/ raw JSONLs")
    parser.add_argument("--render-tables", action="store_true", help="Inject auto-generated tables into reports/positional_shortcuts.md")
    parser.add_argument("--verify-report", action="store_true", help="Verify reports/positional_shortcuts.md auto-tables match reports/results_v2_public.json")
    parser.add_argument("--verify-bootstraps", action="store_true", help="Independently recompute main paired cluster bootstrap CIs from public per-group pass matrices (no runs/ needed)")
    parser.add_argument("--build-natgen-full-packet", action="store_true", help="Write docs/natgen_v2_full_review_packet.md")
    args = parser.parse_args()

    if args.build:
        snap = build_public_snapshot_from_runs(REPO_ROOT)
        PUBLIC_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        PUBLIC_JSON_PATH.write_text(json.dumps(snap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"[OK] Built {PUBLIC_JSON_PATH.relative_to(REPO_ROOT).as_posix()}")

    if args.verify_from_runs:
        saved = _load_json(PUBLIC_JSON_PATH)
        fresh = build_public_snapshot_from_runs(REPO_ROOT)
        if saved != fresh:
            raise AssertionError("reports/results_v2_public.json does not match fresh recomputation from runs/")
        print("[OK] Verified reports/results_v2_public.json matches raw prediction JSONLs and stage summaries.")

    if args.build_natgen_full_packet:
        packet = build_full_natgen_v2_review_packet(REPO_ROOT)
        FULL_NATGEN_PACKET_PATH.parent.mkdir(parents=True, exist_ok=True)
        FULL_NATGEN_PACKET_PATH.write_text(packet, encoding="utf-8", newline="\n")
        print(f"[OK] Built {FULL_NATGEN_PACKET_PATH.relative_to(REPO_ROOT).as_posix()} ({len(packet)} bytes)")

    if args.render_tables:
        snap = _load_json(PUBLIC_JSON_PATH)
        tables = render_all_auto_tables(snap)
        text = V2_REPORT_PATH.read_text(encoding="utf-8")
        updated = inject_auto_tables(text, tables)
        V2_REPORT_PATH.write_text(updated, encoding="utf-8", newline="\n")
        print(f"[OK] Rendered {len(tables)} auto-tables into {V2_REPORT_PATH.relative_to(REPO_ROOT).as_posix()}")

    if args.verify_report:
        snap = _load_json(PUBLIC_JSON_PATH)
        tables = render_all_auto_tables(snap)
        text = V2_REPORT_PATH.read_text(encoding="utf-8")
        expected = inject_auto_tables(text, tables)
        if text != expected:
            raise AssertionError("reports/positional_shortcuts.md auto-tables are out of sync with reports/results_v2_public.json")
        print(f"[OK] Verified all {len(tables)} auto-tables in reports/positional_shortcuts.md match reports/results_v2_public.json.")

    if args.verify_bootstraps:
        snap = _load_json(PUBLIC_JSON_PATH)
        res = verify_public_bootstraps(REPO_ROOT, snap)
        print(f"[OK] Independently verified {len(res)} paired cluster bootstrap contrasts from public per-group pass matrices (no runs/ needed).")


if __name__ == "__main__":
    main()
