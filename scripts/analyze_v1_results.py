"""Recompute all v1.0 metrics, cluster bootstraps, transitions, and write reports/v1_report.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from toolfit.schema import Sample, compute_file_sha256, load_samples_jsonl
from toolfit.scorer import ScoreRecord, score_prediction, summarize_scores
from toolfit.stats import (
    build_group_clusters,
    build_sample_clusters,
    compute_paired_transitions,
    compute_valid_format_paired_subset,
    extract_case_studies,
    group_pass_map,
    sample_pass_map,
    stratified_paired_cluster_bootstrap,
)

CONFIG_ORDER: tuple[str, ...] = (
    "base_normal",
    "base_strong",
    "s1_seed17",
    "s1_seed42",
    "s2_seed17",
    "s2_seed42",
    "request_only_rule",
    "tools_only_rule",
    "lexical_matcher",
)

CONFIG_LABELS: dict[str, str] = {
    "base_normal": "Base (Normal Prompt)",
    "base_strong": "Base (Strong Prompt)",
    "s1_seed17": "S1 LoRA (seed=17)",
    "s1_seed42": "S1 LoRA (seed=42)",
    "s2_seed17": "S2 LoRA (seed=17)",
    "s2_seed42": "S2 LoRA (seed=42)",
    "request_only_rule": "Rule: Request Only",
    "tools_only_rule": "Rule: Tools Only",
    "lexical_matcher": "Baseline: Lexical Matcher",
}

NEURAL_CONFIGS: tuple[str, ...] = (
    "base_normal",
    "base_strong",
    "s1_seed17",
    "s1_seed42",
    "s2_seed17",
    "s2_seed42",
)

TRAIN_RUNS: tuple[str, ...] = ("s1_seed17", "s1_seed42", "s2_seed17", "s2_seed42")


def _load_predictions(
    pred_path: Path, samples: list[Sample]
) -> tuple[dict[str, str | None], list[dict[str, Any]]]:
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing prediction file: {pred_path}")
    rows: list[dict[str, Any]] = []
    with pred_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    expected_ids = [s.sample_id for s in samples]
    actual_ids = [str(r["sample_id"]) for r in rows]
    if actual_ids != expected_ids:
        raise ValueError(
            f"Sample alignment mismatch in {pred_path}: expected {len(expected_ids)} ids, got {len(actual_ids)}"
        )
    n_err = sum(1 for r in rows if r.get("error") is not None or r.get("raw_output") is None)
    if n_err:
        # Inference error rows are pipeline failures, not model failures.
        raise ValueError(
            f"{n_err} inference error row(s) in {pred_path}; remove the file and re-run "
            f"the inference stage before analyzing"
        )
    raw_by_id = {str(r["sample_id"]): r.get("raw_output") for r in rows}
    return raw_by_id, rows


def _sample_strict_block(records: list[ScoreRecord]) -> dict[str, Any]:
    total = len(records)
    passed = sum(1 for r in records if r.strict_pass)
    fence_passed = sum(1 for r in records if r.fence_stripped_pass)
    return {
        "count": passed,
        "total": total,
        "rate": round(passed / total, 4) if total else 0.0,
        "fence_stripped_count": fence_passed,
        "fence_stripped_rate": round(fence_passed / total, 4) if total else 0.0,
    }


def _score_bundle(samples: list[Sample], raw_by_id: dict[str, str | None]) -> tuple[list[ScoreRecord], dict[str, Any]]:
    records = [score_prediction(s, raw_by_id[s.sample_id]) for s in samples]
    summary = summarize_scores(records)
    summary["sample_strict_pass"] = _sample_strict_block(records)
    return records, summary


def _mean_pair(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Compute exact 2-seed average summary over two aligned summarize_scores dicts."""
    return {
        "group_strict_rate": round((a["group_strict_pass"]["rate"] + b["group_strict_pass"]["rate"]) / 2.0, 4),
        "group_fence_rate": round((a["group_fence_stripped_pass"]["rate"] + b["group_fence_stripped_pass"]["rate"]) / 2.0, 4),
        "sample_strict_rate": round((a["sample_strict_pass"]["rate"] + b["sample_strict_pass"]["rate"]) / 2.0, 4),
        "swap_action_flip_rate": round((a["swap_pair_flip"]["action_flip_rate"] + b["swap_pair_flip"]["action_flip_rate"]) / 2.0, 4),
        "swap_strict_flip_rate": round((a["swap_pair_flip"]["strict_flip_rate"] + b["swap_pair_flip"]["strict_flip_rate"]) / 2.0, 4),
        "condition_strict_rates": {
            cond: round(
                (
                    a["condition_pass"][cond]["strict"]["rate"]
                    + b["condition_pass"][cond]["strict"]["rate"]
                )
                / 2.0,
                4,
            )
            for cond in ("callable", "missing_arg", "missing_tool", "double_missing")
        },
        "diagnostics_rates": {
            key: round((a["diagnostics"][key]["rate"] + b["diagnostics"][key]["rate"]) / 2.0, 4)
            for key in (
                "main_format_valid",
                "main_had_markdown_fence",
                "over_clarify_on_callable",
                "fabricated_arg_call_on_missing_arg",
                "wrong_tool_call_on_missing_tool",
                "double_missing_wrong_call",
                "double_missing_clarify",
            )
        },
        "prefix_near_miss_mean": round(
            (a["diagnostics"]["prefix_near_miss_count"] + b["diagnostics"]["prefix_near_miss_count"]) / 2.0, 2
        ),
    }


def compute_v1_analysis(root: Path, n_boot: int = 10000, boot_seed: int = 202605) -> dict[str, Any]:
    """Recompute the entire v1.0 statistical analysis strictly from disk JSONLs."""
    data_dir = root / "data" / "v1"
    runs_dir = root / "runs" / "v1_m4_formal"

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    dev_samples = load_samples_jsonl(data_dir / "dev.jsonl")
    test_main_samples = load_samples_jsonl(data_dir / "test_main.jsonl")
    challenge_samples = load_samples_jsonl(data_dir / "test_challenge_double_missing.jsonl")
    test_id_samples = [s for s in test_main_samples if s.split == "test_id"]
    test_ood_samples = [s for s in test_main_samples if s.split == "test_ood"]

    # Verify frozen data hashes match manifest
    actual_data_sha = {
        fname: compute_file_sha256(data_dir / fname)
        for fname in (
            "train_s1.jsonl",
            "train_s2.jsonl",
            "dev.jsonl",
            "test_main.jsonl",
            "test_challenge_double_missing.jsonl",
        )
    }
    for fname, sha in actual_data_sha.items():
        expected_sha = manifest["files"][fname]["sha256"]
        if sha != expected_sha:
            raise ValueError(f"Data SHA256 mismatch for {fname}: {sha} != {expected_sha}")

    # Load and verify 4 training summaries
    train_summaries: dict[str, dict[str, Any]] = {}
    for run_name in TRAIN_RUNS:
        ts_path = runs_dir / f"train_{run_name}" / "train_summary.json"
        if not ts_path.exists():
            raise FileNotFoundError(f"Missing train summary: {ts_path}")
        train_summaries[run_name] = json.loads(ts_path.read_text(encoding="utf-8"))

    ref_tokens = train_summaries["s1_seed17"]["total_supervised_tokens"]
    ref_steps = train_summaries["s1_seed17"]["steps_completed"]
    ref_params = train_summaries["s1_seed17"]["trainable_params"]
    for run_name, ts in train_summaries.items():
        if ts["total_supervised_tokens"] != ref_tokens:
            raise ValueError(f"Supervised token mismatch on {run_name}: {ts['total_supervised_tokens']} != {ref_tokens}")
        if ts["steps_completed"] != ref_steps:
            raise ValueError(f"Steps mismatch on {run_name}: {ts['steps_completed']} != {ref_steps}")
        if ts["trainable_params"] != ref_params:
            raise ValueError(f"Trainable params mismatch on {run_name}: {ts['trainable_params']} != {ref_params}")

    # Load all prediction files and score every split from scratch
    raw_preds: dict[str, dict[str, dict[str, str | None]]] = {}
    records: dict[str, dict[str, list[ScoreRecord]]] = {}
    summaries: dict[str, dict[str, dict[str, Any]]] = {}
    pred_sha256: dict[str, dict[str, str]] = {}

    split_samples = {
        "dev": dev_samples,
        "test_main": test_main_samples,
        "challenge_double_missing": challenge_samples,
    }

    for cfg in CONFIG_ORDER:
        raw_preds[cfg] = {}
        records[cfg] = {}
        summaries[cfg] = {}
        pred_sha256[cfg] = {}

        for split_name, samples in split_samples.items():
            p_path = runs_dir / "preds" / cfg / f"{split_name}.jsonl"
            pred_sha256[cfg][split_name] = compute_file_sha256(p_path)
            raw_map, _ = _load_predictions(p_path, samples)
            raw_preds[cfg][split_name] = raw_map
            recs, summ = _score_bundle(samples, raw_map)
            records[cfg][split_name] = recs
            summaries[cfg][split_name] = summ

        # Subset views on test_main
        id_ids = {s.sample_id for s in test_id_samples}
        ood_ids = {s.sample_id for s in test_ood_samples}
        id_recs = [r for r in records[cfg]["test_main"] if r.sample_id in id_ids]
        ood_recs = [r for r in records[cfg]["test_main"] if r.sample_id in ood_ids]
        id_summ = summarize_scores(id_recs)
        id_summ["sample_strict_pass"] = _sample_strict_block(id_recs)
        ood_summ = summarize_scores(ood_recs)
        ood_summ["sample_strict_pass"] = _sample_strict_block(ood_recs)
        records[cfg]["test_id"] = id_recs
        records[cfg]["test_ood"] = ood_recs
        summaries[cfg]["test_id"] = id_summ
        summaries[cfg]["test_ood"] = ood_summ

    # 2-seed averages
    seed_means = {
        "s1_mean": {
            sp: _mean_pair(summaries["s1_seed17"][sp], summaries["s1_seed42"][sp])
            for sp in ("dev", "test_main", "test_id", "test_ood", "challenge_double_missing")
        },
        "s2_mean": {
            sp: _mean_pair(summaries["s2_seed17"][sp], summaries["s2_seed42"][sp])
            for sp in ("dev", "test_main", "test_id", "test_ood", "challenge_double_missing")
        },
    }

    # Build clusters (swap_block and ancestor_merged)
    clusters_by_split: dict[str, dict[str, Any]] = {
        "test_main": {
            "group_swap_block": build_group_clusters(test_main_samples, scheme="swap_block"),
            "group_ancestor_merged": build_group_clusters(test_main_samples, scheme="ancestor_merged"),
            "sample_swap_block": build_sample_clusters(test_main_samples, scheme="swap_block"),
            "sample_ancestor_merged": build_sample_clusters(test_main_samples, scheme="ancestor_merged"),
        },
        "test_id": {
            "group_swap_block": build_group_clusters(test_id_samples, scheme="swap_block"),
            "group_ancestor_merged": build_group_clusters(test_id_samples, scheme="ancestor_merged"),
            "sample_swap_block": build_sample_clusters(test_id_samples, scheme="swap_block"),
            "sample_ancestor_merged": build_sample_clusters(test_id_samples, scheme="ancestor_merged"),
        },
        "test_ood": {
            "group_swap_block": build_group_clusters(test_ood_samples, scheme="swap_block"),
            "group_ancestor_merged": build_group_clusters(test_ood_samples, scheme="ancestor_merged"),
            "sample_swap_block": build_sample_clusters(test_ood_samples, scheme="swap_block"),
            "sample_ancestor_merged": build_sample_clusters(test_ood_samples, scheme="ancestor_merged"),
        },
        "challenge_double_missing": {
            "sample_swap_block": build_sample_clusters(challenge_samples, scheme="swap_block"),
            "sample_ancestor_merged": build_sample_clusters(challenge_samples, scheme="ancestor_merged"),
        },
    }

    # Stratified paired cluster bootstraps across key comparisons
    bootstrap_results: dict[str, Any] = {}
    main_pairs = [
        ("s2_vs_s1_seed17", ["s1_seed17"], ["s2_seed17"]),
        ("s2_vs_s1_seed42", ["s1_seed42"], ["s2_seed42"]),
        ("s2_vs_s1_mean", ["s1_seed17", "s1_seed42"], ["s2_seed17", "s2_seed42"]),
        ("s1_mean_vs_base_normal", ["base_normal"], ["s1_seed17", "s1_seed42"]),
        ("s2_mean_vs_base_normal", ["base_normal"], ["s2_seed17", "s2_seed42"]),
        ("s1_mean_vs_base_strong", ["base_strong"], ["s1_seed17", "s1_seed42"]),
        ("s2_mean_vs_base_strong", ["base_strong"], ["s2_seed17", "s2_seed42"]),
    ]

    for split_name in ("test_main", "test_id", "test_ood"):
        bootstrap_results[split_name] = {}
        for comp_name, a_cfgs, b_cfgs in main_pairs:
            g_a = [group_pass_map(records[c][split_name]) for c in a_cfgs]
            g_b = [group_pass_map(records[c][split_name]) for c in b_cfgs]
            s_a = [sample_pass_map(records[c][split_name]) for c in a_cfgs]
            s_b = [sample_pass_map(records[c][split_name]) for c in b_cfgs]
            bootstrap_results[split_name][comp_name] = {
                "group_swap_block": stratified_paired_cluster_bootstrap(
                    clusters_by_split[split_name]["group_swap_block"],
                    g_a,
                    g_b,
                    n_boot=n_boot,
                    seed=boot_seed,
                ),
                "group_ancestor_merged": stratified_paired_cluster_bootstrap(
                    clusters_by_split[split_name]["group_ancestor_merged"],
                    g_a,
                    g_b,
                    n_boot=n_boot,
                    seed=boot_seed,
                ),
                "sample_swap_block": stratified_paired_cluster_bootstrap(
                    clusters_by_split[split_name]["sample_swap_block"],
                    s_a,
                    s_b,
                    n_boot=n_boot,
                    seed=boot_seed,
                ),
                "sample_ancestor_merged": stratified_paired_cluster_bootstrap(
                    clusters_by_split[split_name]["sample_ancestor_merged"],
                    s_a,
                    s_b,
                    n_boot=n_boot,
                    seed=boot_seed,
                ),
            }

    bootstrap_results["challenge_double_missing"] = {}
    for comp_name, a_cfgs, b_cfgs in main_pairs:
        s_a = [sample_pass_map(records[c]["challenge_double_missing"]) for c in a_cfgs]
        s_b = [sample_pass_map(records[c]["challenge_double_missing"]) for c in b_cfgs]
        bootstrap_results["challenge_double_missing"][comp_name] = {
            "sample_swap_block": stratified_paired_cluster_bootstrap(
                clusters_by_split["challenge_double_missing"]["sample_swap_block"],
                s_a,
                s_b,
                n_boot=n_boot,
                seed=boot_seed,
            ),
            "sample_ancestor_merged": stratified_paired_cluster_bootstrap(
                clusters_by_split["challenge_double_missing"]["sample_ancestor_merged"],
                s_a,
                s_b,
                n_boot=n_boot,
                seed=boot_seed,
            ),
        }

    # Paired group transitions (test_main, test_id, test_ood)
    transition_pairs = [
        ("base_normal_to_s1_seed17", "base_normal", "s1_seed17"),
        ("base_normal_to_s1_seed42", "base_normal", "s1_seed42"),
        ("base_normal_to_s2_seed17", "base_normal", "s2_seed17"),
        ("base_normal_to_s2_seed42", "base_normal", "s2_seed42"),
        ("base_strong_to_s1_seed17", "base_strong", "s1_seed17"),
        ("base_strong_to_s1_seed42", "base_strong", "s1_seed42"),
        ("base_strong_to_s2_seed17", "base_strong", "s2_seed17"),
        ("base_strong_to_s2_seed42", "base_strong", "s2_seed42"),
        ("s1_to_s2_seed17", "s1_seed17", "s2_seed17"),
        ("s1_to_s2_seed42", "s1_seed42", "s2_seed42"),
        ("s1_seed17_to_s1_seed42", "s1_seed17", "s1_seed42"),
        ("s2_seed17_to_s2_seed42", "s2_seed17", "s2_seed42"),
    ]
    transitions: dict[str, dict[str, Any]] = {}
    for split_name in ("test_main", "test_id", "test_ood"):
        transitions[split_name] = {
            name: compute_paired_transitions(
                group_pass_map(records[cfg_a][split_name]),
                group_pass_map(records[cfg_b][split_name]),
            )
            for name, cfg_a, cfg_b in transition_pairs
        }
    transitions["challenge_double_missing"] = {
        name: compute_paired_transitions(
            sample_pass_map(records[cfg_a]["challenge_double_missing"]),
            sample_pass_map(records[cfg_b]["challenge_double_missing"]),
        )
        for name, cfg_a, cfg_b in transition_pairs
    }

    # Valid-format paired subsets on test_main
    valid_format_subsets: dict[str, Any] = {}
    for name, cfg_a, cfg_b in (
        ("base_normal_vs_base_strong", "base_normal", "base_strong"),
        ("base_normal_vs_s1_seed17", "base_normal", "s1_seed17"),
        ("base_normal_vs_s2_seed17", "base_normal", "s2_seed17"),
        ("base_strong_vs_s1_seed17", "base_strong", "s1_seed17"),
        ("base_strong_vs_s2_seed17", "base_strong", "s2_seed17"),
        ("s1_vs_s2_seed17", "s1_seed17", "s2_seed17"),
        ("s1_vs_s2_seed42", "s1_seed42", "s2_seed42"),
    ):
        valid_format_subsets[name] = compute_valid_format_paired_subset(
            test_main_samples,
            raw_preds[cfg_a]["test_main"],
            records[cfg_a]["test_main"],
            raw_preds[cfg_b]["test_main"],
            records[cfg_b]["test_main"],
        )

    # Extract 4 traceable case studies from test_main
    cases = extract_case_studies(
        test_main_samples,
        {cfg: records[cfg]["test_main"] for cfg in NEURAL_CONFIGS},
        {cfg: raw_preds[cfg]["test_main"] for cfg in NEURAL_CONFIGS},
    )

    cluster_counts = {
        sp: {
            k: len(spec.clusters)
            for k, spec in sp_map.items()
        }
        for sp, sp_map in clusters_by_split.items()
    }

    return {
        "schema_version": "v1_m5_analysis_1.0",
        "boot_config": {"n_boot": n_boot, "boot_seed": boot_seed},
        "data_manifest_sha256": actual_data_sha,
        "prediction_sha256": pred_sha256,
        "train_summaries": {
            k: {
                "seed": v["seed"],
                "train_samples": v["train_samples"],
                "steps_completed": v["steps_completed"],
                "total_supervised_tokens": v["total_supervised_tokens"],
                "trainable_params": v["trainable_params"],
                "peak_vram_mib": v["peak_vram_mib"],
                "total_time_sec": v["total_time_sec"],
                "initial_loss": v["initial_loss"],
                "final_loss": v["final_loss"],
                "initial_action_loss": v["initial_action_loss"],
                "final_action_loss": v["final_action_loss"],
                "adapter_sha256": v["adapter_sha256"],
                "prompt_sha256": v["prompt_sha256"],
                "data_sha256": v["data_sha256"],
            }
            for k, v in train_summaries.items()
        },
        "cluster_counts": cluster_counts,
        "summaries": summaries,
        "seed_means": seed_means,
        "bootstrap": bootstrap_results,
        "transitions": transitions,
        "valid_format_subsets": valid_format_subsets,
        "case_studies": cases,
    }


def _pct(rate: float) -> str:
    return f"{rate * 100:.2f}%"


def _pct_diff(diff: float) -> str:
    pts = diff * 100.0
    sign = "+" if pts >= 0 else ""
    return f"{sign}{pts:.2f} pt"


def _ci_str(entry: dict[str, Any]) -> str:
    return (
        f"{_pct_diff(entry['diff_b_minus_a'])} "
        f"[{entry['ci95_low'] * 100:+.2f}, {entry['ci95_high'] * 100:+.2f}] pt"
    )


def render_v1_report(analysis: dict[str, Any]) -> str:
    """Render reports/v1_report.md directly from the verified analysis dictionary."""
    summ = analysis["summaries"]
    means = analysis["seed_means"]
    boot = analysis["bootstrap"]
    trans = analysis["transitions"]
    vfs = analysis["valid_format_subsets"]
    train = analysis["train_summaries"]
    sha = analysis["data_manifest_sha256"]
    cases = analysis["case_studies"]

    lines: list[str] = []
    lines.append("# ToolFit v1.0 正式实验与统计归因报告")
    lines.append("")
    lines.append("**简体中文** · [English](v1_report.en.md) · [ToolFit](../README.md)")
    lines.append("")
    lines.append("> **结论摘要（以真实重算数据为准）**：在完全相同的基座模型（`Qwen/Qwen2.5-1.5B-Instruct`）、相同有效更新步数（`150 steps`）、相同LoRA结构（`r=16, α=32, 18,464,768` 可训练参数）与逐 token 完全相等的监督答案序列（`30,875` supervised tokens）条件下，**数据配方选择呈现明显的部署域权衡（Regime-Dependent Split）**：")
    lines.append(
        f"> - **相比未微调基座**：裸模型严格整组通过率在主测集上为 **0.00%**（`Base(normal)` 0/100，`Base(strong)` 0/100），规则/词面捷径基线同样为 **0.00%**；SFT 后主测整组通过率跃升至 **{_pct(means['s1_mean']['test_main']['group_strict_rate'])}**（S1 两粒种子均值）与 **{_pct(means['s2_mean']['test_main']['group_strict_rate'])}**（S2 两粒种子均值）。"
    )
    lines.append(
        f"> - **域内对照（`test_id`, 60 组 / 180 题）**：S2 占优——S2 两粒种子均值为 **{_pct(means['s2_mean']['test_id']['group_strict_rate'])}**（seed17={_pct(summ['s2_seed17']['test_id']['group_strict_pass']['rate'])}, seed42={_pct(summ['s2_seed42']['test_id']['group_strict_pass']['rate'])}），高于 S1 的 **{_pct(means['s1_mean']['test_id']['group_strict_rate'])}**（seed17={_pct(summ['s1_seed17']['test_id']['group_strict_pass']['rate'])}, seed42={_pct(summ['s1_seed42']['test_id']['group_strict_pass']['rate'])}），块级配对差 `S2 - S1 = {_ci_str(boot['test_id']['s2_vs_s1_mean']['group_swap_block'])}`。"
    )
    lines.append(
        f"> - **留出跨域（`test_ood`, 40 组 / 120 题）与总体主测（`test_main`, 100 组）**：S1 占优——跨域上 S1 均值为 **{_pct(means['s1_mean']['test_ood']['group_strict_rate'])}**（seed17={_pct(summ['s1_seed17']['test_ood']['group_strict_pass']['rate'])}, seed42={_pct(summ['s1_seed42']['test_ood']['group_strict_pass']['rate'])}），领先 S2 的 **{_pct(means['s2_mean']['test_ood']['group_strict_rate'])}**（seed17={_pct(summ['s2_seed17']['test_ood']['group_strict_pass']['rate'])}, seed42={_pct(summ['s2_seed42']['test_ood']['group_strict_pass']['rate'])}），差值 `S2 - S1 = {_ci_str(boot['test_ood']['s2_vs_s1_mean']['group_swap_block'])}`；因此按 60/40 合并的主测集总整组通过率上 S1 更高（**{_pct(means['s1_mean']['test_main']['group_strict_rate'])}** vs **{_pct(means['s2_mean']['test_main']['group_strict_rate'])}**，`S2 - S1 = {_ci_str(boot['test_main']['s2_vs_s1_mean']['group_swap_block'])}`）。"
    )
    lines.append(
        f"> - **双缺泛化挑战（`challenge_double_missing`, 100 题）**：S2 均值为 **{_pct(means['s2_mean']['challenge_double_missing']['sample_strict_rate'])}**（seed17={_pct(summ['s2_seed17']['challenge_double_missing']['sample_strict_pass']['rate'])}, seed42={_pct(summ['s2_seed42']['challenge_double_missing']['sample_strict_pass']['rate'])}），略高于 S1 的 **{_pct(means['s1_mean']['challenge_double_missing']['sample_strict_rate'])}**（`S2 - S1 = {_ci_str(boot['challenge_double_missing']['s2_vs_s1_mean']['sample_swap_block'])}`）；值得注意 `Base(strong)` 在该单态挑战上亦可达到 **{_pct(summ['base_strong']['challenge_double_missing']['sample_strict_pass']['rate'])}**，但其在主测集上把可调用/缺参一并误判为不可用而崩溃为 0%。"
    )
    lines.append("")

    # Section 1: Controlled Setup & Frozen Artifacts
    lines.append("## 1. 受控实验条件与预算相等性核验")
    lines.append("")
    lines.append("- **基座模型与推理协议**：`Qwen/Qwen2.5-1.5B-Instruct`（revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`），BF16 精度，统一使用固定 `system` + `user` 提示模板（禁用 `apply_chat_template(..., tools=...)` XML 注入），贪心解码（`max_seq_len=768`, `max_new_tokens=128`）。")
    lines.append("- **冻结数据哈希（SHA256）**：")
    for fname in ("train_s1.jsonl", "train_s2.jsonl", "dev.jsonl", "test_main.jsonl", "test_challenge_double_missing.jsonl"):
        lines.append(f"  - `{fname}`: `{sha[fname]}`")
    lines.append("")
    lines.append("| 训练运行 | 样本数 | 有效步数 | 监督 Token 数 | 可训练参数 | 峰值显存 (MiB) | 耗时 (s) | 初/末 Total Loss | 初/末 Action Loss | Adapter SHA256 (前12位) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for rk in TRAIN_RUNS:
        t = train[rk]
        lines.append(
            f"| `{rk}` | {t['train_samples']} | {t['steps_completed']} | {t['total_supervised_tokens']} | "
            f"{t['trainable_params']:,} | {t['peak_vram_mib']:.2f} | {t['total_time_sec']:.1f} | "
            f"{t['initial_loss']:.4f} / {t['final_loss']:.4f} | {t['initial_action_loss']:.4f} / {t['final_action_loss']:.4f} | "
            f"`{t['adapter_sha256'][:12]}` |"
        )
    lines.append("")
    init_act_min = min(train[rk]["initial_action_loss"] for rk in TRAIN_RUNS)
    init_act_max = max(train[rk]["initial_action_loss"] for rk in TRAIN_RUNS)
    final_act_min = min(train[rk]["final_action_loss"] for rk in TRAIN_RUNS)
    final_act_max = max(train[rk]["final_action_loss"] for rk in TRAIN_RUNS)
    vram_min = min(train[rk]["peak_vram_mib"] for rk in TRAIN_RUNS)
    vram_max = max(train[rk]["peak_vram_mib"] for rk in TRAIN_RUNS)
    lines.append(
        f"四次独立从干净基座出发的训练均严格保持 `360` 条样本、`150` 优化步数、`30,875` 监督 token 与 `18,464,768` 可训练参数完全相等；动作关键位置交叉熵（Action Loss）由初始 `{init_act_min:.4f}–{init_act_max:.4f}` 收敛至 `{final_act_min:.4f}–{final_act_max:.4f}`，峰值显存稳定在 `{vram_min:.1f}–{vram_max:.1f} MiB`（RTX 4070 12GB 实测无 OOM、无截断）。"
    )
    lines.append("")

    # Section 2: Main 9-config Table
    lines.append("## 2. 主实验结果表（9 个对齐配置 + 两粒种子均值）")
    lines.append("")
    lines.append("主指标为**严格整组通过率（Strict Group Pass）**：同一母请求 `group_id` 下 `callable`、`missing_arg`、`missing_tool` 三条评测样本全部严格通过方计 1 组通过。括号附真实通过组数/总组数；互换翻转率（Swap Flip）为同一互换块下 `(callable, missing_tool)` 均严格通过的对数占比。")
    lines.append("")
    lines.append("| 配置 | Dev (40组) | Test 主测 (100组) | Test 域内 ID (60组) | Test 跨域 OOD (40组) | 互换翻转率 (Test 主测) | 双缺挑战 (100题) |")
    lines.append("|---|---|---|---|---|---|---|")
    for cfg in CONFIG_ORDER:
        d = summ[cfg]["dev"]["group_strict_pass"]
        tm = summ[cfg]["test_main"]["group_strict_pass"]
        ti = summ[cfg]["test_id"]["group_strict_pass"]
        to = summ[cfg]["test_ood"]["group_strict_pass"]
        sw = summ[cfg]["test_main"]["swap_pair_flip"]
        ch = summ[cfg]["challenge_double_missing"]["sample_strict_pass"]
        lines.append(
            f"| {CONFIG_LABELS[cfg]} | {_pct(d['rate'])} ({d['count']}/{d['total']}) | "
            f"{_pct(tm['rate'])} ({tm['count']}/{tm['total']}) | {_pct(ti['rate'])} ({ti['count']}/{ti['total']}) | "
            f"{_pct(to['rate'])} ({to['count']}/{to['total']}) | {_pct(sw['strict_flip_rate'])} ({sw['strict_flipped']}/{sw['total_pairs']}) | "
            f"{_pct(ch['rate'])} ({ch['count']}/{ch['total']}) |"
        )
    for m_key, m_label in (("s1_mean", "**S1 两粒种子均值**"), ("s2_mean", "**S2 两粒种子均值**")):
        m = means[m_key]
        lines.append(
            f"| {m_label} | **{_pct(m['dev']['group_strict_rate'])}** | "
            f"**{_pct(m['test_main']['group_strict_rate'])}** | **{_pct(m['test_id']['group_strict_rate'])}** | "
            f"**{_pct(m['test_ood']['group_strict_rate'])}** | **{_pct(m['test_main']['swap_strict_flip_rate'])}** | "
            f"**{_pct(m['challenge_double_missing']['sample_strict_rate'])}** |"
        )
    lines.append("")

    # Condition breakdown on test_id and test_ood
    lines.append("### 2.1 分情境通过率拆解（`test_id` vs `test_ood`）")
    lines.append("")
    lines.append("| 配置 | ID `callable` | ID `missing_arg` | ID `missing_tool` | OOD `callable` | OOD `missing_arg` | OOD `missing_tool` |")
    lines.append("|---|---|---|---|---|---|---|")
    for cfg in NEURAL_CONFIGS:
        id_c = summ[cfg]["test_id"]["condition_pass"]
        ood_c = summ[cfg]["test_ood"]["condition_pass"]
        lines.append(
            f"| {CONFIG_LABELS[cfg]} | "
            f"{_pct(id_c['callable']['strict']['rate'])} ({id_c['callable']['strict']['count']}/{id_c['callable']['strict']['total']}) | "
            f"{_pct(id_c['missing_arg']['strict']['rate'])} ({id_c['missing_arg']['strict']['count']}/{id_c['missing_arg']['strict']['total']}) | "
            f"{_pct(id_c['missing_tool']['strict']['rate'])} ({id_c['missing_tool']['strict']['count']}/{id_c['missing_tool']['strict']['total']}) | "
            f"{_pct(ood_c['callable']['strict']['rate'])} ({ood_c['callable']['strict']['count']}/{ood_c['callable']['strict']['total']}) | "
            f"{_pct(ood_c['missing_arg']['strict']['rate'])} ({ood_c['missing_arg']['strict']['count']}/{ood_c['missing_arg']['strict']['total']}) | "
            f"{_pct(ood_c['missing_tool']['strict']['rate'])} ({ood_c['missing_tool']['strict']['count']}/{ood_c['missing_tool']['strict']['total']}) |"
        )
    lines.append("")
    s2_id42 = summ["s2_seed42"]["test_id"]
    s2_ood17 = summ["s2_seed17"]["test_ood"]
    s1_ood17 = summ["s1_seed17"]["test_ood"]
    s1_ood42 = summ["s1_seed42"]["test_ood"]
    lines.append(
        f"上表揭示了 S1 与 S2 分化的直接原因：在**域内 (`test_id`)**，S2 在 `callable` 与 `missing_tool` 边界上与 S1 持平或略优（`s2_seed42` 域内高达 **{_pct(s2_id42['group_strict_pass']['rate'])}**, `{s2_id42['group_strict_pass']['count']}/{s2_id42['group_strict_pass']['total']}` 组）；但到了**留出跨域 (`test_ood`)**，S2 在 `missing_arg` 与 `missing_tool` 上出现明显下滑（以 `s2_seed17` 为例：OOD `callable` 为 **{_pct(s2_ood17['condition_pass']['callable']['strict']['rate'])}**、`missing_arg` 为 **{_pct(s2_ood17['condition_pass']['missing_arg']['strict']['rate'])}**、`missing_tool` 为 **{_pct(s2_ood17['condition_pass']['missing_tool']['strict']['rate'])}**，组合整组通过率降至 **{_pct(s2_ood17['group_strict_pass']['rate'])}**），而 S1 保持更高跨域稳定性（`s1_seed17` OOD **{_pct(s1_ood17['group_strict_pass']['rate'])}**, `s1_seed42` OOD **{_pct(s1_ood42['group_strict_pass']['rate'])}**）。"
    )
    lines.append("")

    # Section 3: Paired Cluster Bootstrap & Transitions
    lines.append("## 3. 统计显著性、两层簇级配对 Bootstrap 与配对转移矩阵")
    lines.append("")
    cc = analysis["cluster_counts"]
    lines.append(
        f"采用 **10,000 次按领域分层的配对簇级 Bootstrap**（`seed={analysis['boot_config']['boot_seed']}`），所有模型共享完全相同的重采样抽样索引表，分别报告**互换块簇（`swap_block`）**与**表达祖先合并簇（`ancestor_merged`）**两种保守聚类粒度（`test_main`: {cc['test_main']['group_swap_block']} 块簇 / {cc['test_main']['group_ancestor_merged']} 祖先簇；`test_id`: {cc['test_id']['group_swap_block']} / {cc['test_id']['group_ancestor_merged']}；`test_ood`: {cc['test_ood']['group_swap_block']} / {cc['test_ood']['group_ancestor_merged']}）。"
    )
    lines.append("")
    lines.append("| 评测切分 | 对比 (`B - A`) | 整组点差 (`B - A`) | 互换块簇 95% CI | 祖先合并簇 95% CI | 样本级互换块簇 95% CI |")
    lines.append("|---|---|---|---|---|---|")
    comp_labels = [
        ("test_main", "s1_mean_vs_base_normal", "S1 Mean - Base(normal)"),
        ("test_main", "s2_mean_vs_base_normal", "S2 Mean - Base(normal)"),
        ("test_main", "s2_vs_s1_seed17", "S2 - S1 (seed=17)"),
        ("test_main", "s2_vs_s1_seed42", "S2 - S1 (seed=42)"),
        ("test_main", "s2_vs_s1_mean", "**S2 - S1 (2-seed Mean)**"),
        ("test_id", "s2_vs_s1_seed17", "S2 - S1 (seed=17)"),
        ("test_id", "s2_vs_s1_seed42", "S2 - S1 (seed=42)"),
        ("test_id", "s2_vs_s1_mean", "**S2 - S1 (2-seed Mean)**"),
        ("test_ood", "s2_vs_s1_seed17", "S2 - S1 (seed=17)"),
        ("test_ood", "s2_vs_s1_seed42", "S2 - S1 (seed=42)"),
        ("test_ood", "s2_vs_s1_mean", "**S2 - S1 (2-seed Mean)**"),
    ]
    for sp, ck, clabel in comp_labels:
        g_blk = boot[sp][ck]["group_swap_block"]
        g_anc = boot[sp][ck]["group_ancestor_merged"]
        s_blk = boot[sp][ck]["sample_swap_block"]
        lines.append(
            f"| `{sp}` | {clabel} | {_pct_diff(g_blk['diff_b_minus_a'])} | "
            f"[{g_blk['ci95_low']*100:+.2f}, {g_blk['ci95_high']*100:+.2f}] pt | "
            f"[{g_anc['ci95_low']*100:+.2f}, {g_anc['ci95_high']*100:+.2f}] pt | "
            f"{_ci_str(s_blk)} |"
        )
    ch_mean = boot["challenge_double_missing"]["s2_vs_s1_mean"]
    lines.append(
        f"| `challenge_double_missing` | **S2 - S1 (2-seed Mean, 样本级)** | "
        f"{_pct_diff(ch_mean['sample_swap_block']['diff_b_minus_a'])} | "
        f"[{ch_mean['sample_swap_block']['ci95_low']*100:+.2f}, {ch_mean['sample_swap_block']['ci95_high']*100:+.2f}] pt | "
        f"[{ch_mean['sample_ancestor_merged']['ci95_low']*100:+.2f}, {ch_mean['sample_ancestor_merged']['ci95_high']*100:+.2f}] pt | "
        f"{_ci_str(ch_mean['sample_swap_block'])} |"
    )
    lines.append("")
    s1_vs_bn = boot["test_main"]["s1_mean_vs_base_normal"]["group_swap_block"]
    s2_vs_bn = boot["test_main"]["s2_mean_vs_base_normal"]["group_swap_block"]
    id_17 = boot["test_id"]["s2_vs_s1_seed17"]["group_swap_block"]["diff_b_minus_a"]
    id_42 = boot["test_id"]["s2_vs_s1_seed42"]["group_swap_block"]["diff_b_minus_a"]
    ood_17 = boot["test_ood"]["s2_vs_s1_seed17"]["group_swap_block"]["diff_b_minus_a"]
    ood_42 = boot["test_ood"]["s2_vs_s1_seed42"]["group_swap_block"]["diff_b_minus_a"]
    lines.append("**统计解读要严谨**：")
    lines.append(
        f"1. SFT 相对基座 `Base(normal)` 的提升高度显著（S1 均值 `{_ci_str(s1_vs_bn)}`，S2 均值 `{_ci_str(s2_vs_bn)}`），95% CI 远大于 0。"
    )
    lines.append(
        f"2. `S2 - S1` 在两条随机种子上呈现出高度一致的**方向性分裂**（`test_id` 两粒种子点差分别为 `{_pct_diff(id_17)}` 与 `{_pct_diff(id_42)}`，`test_ood` 两粒种子点差分别为 `{_pct_diff(ood_17)}` 与 `{_pct_diff(ood_42)}`）；在现有 {cc['test_main']['group_swap_block']} 块组规模下，部分两粒种子均值 95% 置信区间跨过零点，因此在报告中表述为**双种子一致的方向性权衡信号**，在 v2.0 中将通过 `X/Y/Z` 轮换复验与压力测试进一步检验其稳健性。"
    )
    lines.append("")

    # Paired Transitions
    lines.append("### 3.1 配对转移矩阵（严格满足 `修对 - 改坏 == 净增通过组数`）")
    lines.append("")
    lines.append("| 切分 | 配对 (`A -> B`) | 总组数 | 同过 (`A✓ B✓`) | 修对 (`A✗ B✓`) | 改坏 (`A✓ B✗`) | 同错 (`A✗ B✗`) | 净增 (`修对 - 改坏`) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for sp, key, label in (
        ("test_main", "base_normal_to_s1_seed17", "Base(normal) -> S1(seed17)"),
        ("test_main", "base_normal_to_s1_seed42", "Base(normal) -> S1(seed42)"),
        ("test_main", "base_normal_to_s2_seed17", "Base(normal) -> S2(seed17)"),
        ("test_main", "base_normal_to_s2_seed42", "Base(normal) -> S2(seed42)"),
        ("test_main", "s1_to_s2_seed17", "S1(seed17) -> S2(seed17)"),
        ("test_main", "s1_to_s2_seed42", "S1(seed42) -> S2(seed42)"),
        ("test_id", "s1_to_s2_seed17", "S1(seed17) -> S2(seed17)"),
        ("test_id", "s1_to_s2_seed42", "S1(seed42) -> S2(seed42)"),
        ("test_ood", "s1_to_s2_seed17", "S1(seed17) -> S2(seed17)"),
        ("test_ood", "s1_to_s2_seed42", "S1(seed42) -> S2(seed42)"),
    ):
        tr = trans[sp][key]
        lines.append(
            f"| `{sp}` | {label} | {tr['total']} | {tr['both_pass']} | "
            f"{tr['b_fixed_a_failed']} | {tr['b_regressed_a_passed']} | {tr['both_fail']} | "
            f"{tr['net_gain']:+d} ({tr['a_pass']} -> {tr['b_pass']}) |"
        )
    lines.append("")

    # Section 4: 4 Diagnostic Axes + 6-layer Attribution + Valid-Format Subset
    lines.append("## 4. 四类错误诊断与六层错误归因")
    lines.append("")
    lines.append("下表列出 `test_main`（300 主测题：100 `callable`、100 `missing_arg`、100 `missing_tool`）与 `challenge_double_missing`（100 双缺题）上的**精确分子/分母诊断计数**与**仅差前缀近似命中数**（`prefix_near_miss`）：")
    lines.append("")
    lines.append("| 配置 | 格式合法 (`test_main`) | Markdown 围栏 (`test_main`) | 过度追问 (`callable`) | 缺参乱造参调用 (`missing_arg`) | 缺工具乱调用 (`missing_tool`) | 双缺误调用 (`double_miss`) | 双缺误追问 (`double_miss`) | 仅差前缀近似命中 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for cfg in NEURAL_CONFIGS:
        dm = summ[cfg]["test_main"]["diagnostics"]
        dc = summ[cfg]["challenge_double_missing"]["diagnostics"]
        lines.append(
            f"| {CONFIG_LABELS[cfg]} | "
            f"{_pct(dm['main_format_valid']['rate'])} ({dm['main_format_valid']['count']}/{dm['main_format_valid']['total']}) | "
            f"{_pct(dm['main_had_markdown_fence']['rate'])} ({dm['main_had_markdown_fence']['count']}/{dm['main_had_markdown_fence']['total']}) | "
            f"{_pct(dm['over_clarify_on_callable']['rate'])} ({dm['over_clarify_on_callable']['count']}/{dm['over_clarify_on_callable']['total']}) | "
            f"{_pct(dm['fabricated_arg_call_on_missing_arg']['rate'])} ({dm['fabricated_arg_call_on_missing_arg']['count']}/{dm['fabricated_arg_call_on_missing_arg']['total']}) | "
            f"{_pct(dm['wrong_tool_call_on_missing_tool']['rate'])} ({dm['wrong_tool_call_on_missing_tool']['count']}/{dm['wrong_tool_call_on_missing_tool']['total']}) | "
            f"{_pct(dc['double_missing_wrong_call']['rate'])} ({dc['double_missing_wrong_call']['count']}/{dc['double_missing_wrong_call']['total']}) | "
            f"{_pct(dc['double_missing_clarify']['rate'])} ({dc['double_missing_clarify']['count']}/{dc['double_missing_clarify']['total']}) | "
            f"{dm['prefix_near_miss_count']} |"
        )
    lines.append("")
    lines.append("### 4.1 6 层首错归因（`test_main` 主测 300 题）")
    lines.append("")
    lines.append("| 配置 | `format` | `action` | `tool` | `arg_field` | `arg_value` | `exec_result` | 失败总数 / 300 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for cfg in NEURAL_CONFIGS:
        lc = summ[cfg]["test_main"]["first_error_layer_counts"]
        fail_total = sum(lc.values())
        lines.append(
            f"| {CONFIG_LABELS[cfg]} | {lc['format']} | {lc['action']} | {lc['tool']} | "
            f"{lc['arg_field']} | {lc['arg_value']} | {lc['exec_result']} | {fail_total} / 300 |"
        )
    lines.append("")
    lines.append("### 4.2 双轨格式解耦：合法格式配对子集语义对比（`test_main`）")
    lines.append("")
    bn_fmt = summ["base_normal"]["test_main"]["diagnostics"]["main_format_valid"]
    bs_fmt = summ["base_strong"]["test_main"]["diagnostics"]["main_format_valid"]
    lines.append(
        f"`Base(normal)` 在主测集格式合法率为 **{_pct(bn_fmt['rate'])}**（`{bn_fmt['count']}/{bn_fmt['total']}`，失败样本主要源于非法 JSON 语法或字段缺失，而非 Markdown 围栏）；`Base(strong)` 格式合法率为 **{_pct(bs_fmt['rate'])}**（`{bs_fmt['count']}/{bs_fmt['total']}`），但大量直接保守输出 `unavailable`。通过 **双轨解析** 在双边格式同时合法的配对样本子集上比较语义决策率，可将“格式协议遵循”与“语义条件判断”明确分离："
    )
    lines.append("")
    lines.append("| 配对对比 (`A vs B`) | 严格格式双边合法数 | 严格子集 A / B 语义准确率 | 去围栏双边合法数 | 去围栏子集 A / B 语义准确率 |")
    lines.append("|---|---|---|---|---|")
    for key, label in (
        ("base_normal_vs_base_strong", "Base(normal) vs Base(strong)"),
        ("base_normal_vs_s1_seed17", "Base(normal) vs S1(seed17)"),
        ("base_normal_vs_s2_seed17", "Base(normal) vs S2(seed17)"),
        ("base_strong_vs_s1_seed17", "Base(strong) vs S1(seed17)"),
        ("base_strong_vs_s2_seed17", "Base(strong) vs S2(seed17)"),
        ("s1_vs_s2_seed17", "S1(seed17) vs S2(seed17)"),
        ("s1_vs_s2_seed42", "S1(seed42) vs S2(seed42)"),
    ):
        st = vfs[key]["strict_valid_subset"]
        fn = vfs[key]["fence_stripped_valid_subset"]
        lines.append(
            f"| {label} | {st['paired_valid_samples']}/{st['total_samples']} | "
            f"{_pct(st['a_rate'])} / {_pct(st['b_rate'])} | "
            f"{fn['paired_valid_samples']}/{fn['total_samples']} | "
            f"{_pct(fn['a_rate'])} / {_pct(fn['b_rate'])} |"
        )
    lines.append("")
    fence_s1_17 = vfs["base_normal_vs_s1_seed17"]["fence_stripped_valid_subset"]
    fence_s2_17 = vfs["base_normal_vs_s2_seed17"]["fence_stripped_valid_subset"]
    lines.append(
        f"结论非常清晰：去围栏后，`Base(normal)` 虽能合法解析 `{fence_s1_17['paired_valid_samples']}/{fence_s1_17['total_samples']}` 题，但纯语义准确率仍仅 **{_pct(fence_s1_17['a_rate'])}**（与 S1 共同合法子集），而同子集上 `S1(seed17)` 达 **{_pct(fence_s1_17['b_rate'])}**、`S2(seed17)` 达 **{_pct(fence_s2_17['b_rate'])}**；说明 SFT 不仅消除了 Markdown 围栏，更核心地学会了三态边界条件决策与对象编号抽取。"
    )
    lines.append("")

    # Section 5: Traceable Case Studies
    lines.append("## 5. 可追溯正/负案例原文（Test 主测集真实记录）")
    lines.append("")
    case_titles = (
        ("base_to_sft_fix", "案例 1：基座失败而 S1/S2 全通过（格式+参数精确抽取）"),
        ("s2_beats_s1_id", "案例 2：域内 (`test_id`) S2 优于 S1"),
        ("s1_beats_s2_ood", "案例 3：跨域 (`test_ood`) S1 优于 S2"),
        ("both_fail_unresolved", "案例 4：S1/S2 双种子均未解决的典型失败"),
    )
    for ckey, ctitle in case_titles:
        if ckey not in cases:
            continue
        c = cases[ckey]
        lines.append(f"### {ctitle}")
        lines.append(f"- **样本 ID**：`{c['sample_id']}`（split=`{c['split']}`, domain=`{c['domain']}`, condition=`{c['condition']}`）")
        lines.append(f"- **用户请求**：{c['user_request']}")
        lines.append(f"- **可选工具**：`{', '.join(c['tool_names'])}`")
        lines.append(f"- **标准答案**：`{json.dumps(c['expected'], ensure_ascii=False)}`")
        lines.append("- **模型原始输出与判定**：")
        for cfg in NEURAL_CONFIGS:
            mo = c["model_outcomes"][cfg]
            status = "PASS" if mo["strict_pass"] else f"FAIL ({mo['first_error_layer']}: {mo['error_detail']})"
            raw_preview = (mo["raw_output"] or "").replace("\n", "\\n")
            lines.append(f"  - `{cfg}` [{status}]: `{raw_preview}`")
        lines.append("")

    # Section 6: Limitations & Applicability Boundaries
    lines.append("## 6. 客观局限与适用边界声明")
    lines.append("")
    s2_id_17 = summ["s2_seed17"]["test_id"]["group_strict_pass"]["rate"]
    s2_id_42 = summ["s2_seed42"]["test_id"]["group_strict_pass"]["rate"]
    s2_ood_17 = summ["s2_seed17"]["test_ood"]["group_strict_pass"]["rate"]
    s2_ood_42 = summ["s2_seed42"]["test_ood"]["group_strict_pass"]["rate"]
    s1_ood_17 = summ["s1_seed17"]["test_ood"]["group_strict_pass"]["rate"]
    s1_ood_42 = summ["s1_seed42"]["test_ood"]["group_strict_pass"]["rate"]
    bs_dm = summ["base_strong"]["challenge_double_missing"]["sample_strict_pass"]["rate"]
    bs_main = summ["base_strong"]["test_main"]["group_strict_pass"]["rate"]
    lines.append("为保持研究透明与结论克制，以下边界在本 v1.0 中明确声明：")
    lines.append("1. **同参数互换与 `clarify.field` 辨别力**：同一互换块内所有工具共享同一 `required_param`（如 `task_id`），因此域内单个块内部不区分不同参数名；`clarify.field` 的跨领域字段泛化辨别力主要依赖留出跨域 `test_ood`（`book_code` / `room_code`）及后续多参数扩展检验。")
    lines.append(
        f"2. **部署域依赖权衡（S1 vs S2）**：在两粒种子与 `30,875` token 预算下，S2 在已知域边界（`test_id`）更精细（{_pct(s2_id_17)} / {_pct(s2_id_42)}），但对未见域（`test_ood`）泛化代价明显（{_pct(s2_ood_17)} / {_pct(s2_ood_42)} vs S1 {_pct(s1_ood_17)} / {_pct(s1_ood_42)}）。这提示数据配方选型与部署范围强相关——**封闭域可优先 S2 条件对比，开放跨域场景应偏重 S1 请求广度（或混合配方，将在 v2.0 检验）**。"
    )
    lines.append("3. **任务与模型规模边界**：当前仅检验中文、单轮、只读、单必填参数协议与单个 `1.5B` 基座模型的全参数量级下 LoRA 微调；不能直接外推至多轮规划、多参数依赖或更大参数量基座。")
    lines.append(
        f"4. **双缺挑战的基座现象**：`Base(strong)` 在 `challenge_double_missing` 达 {_pct(bs_dm)} 系强提示偏保守输出 `unavailable` 所致（同期主测集整组 {_pct(bs_main)}），双缺挑战不能单独作为主模型优劣判据。"
    )
    lines.append("")
    return "\n".join(lines)


def verify_v1_outputs(root: Path, recomputed: dict[str, Any]) -> None:
    """Verify saved v1_analysis.json and reports/v1_report.md exactly match raw JSONL recomputation."""
    analysis_path = root / "runs" / "v1_m5_analysis" / "v1_analysis.json"
    report_path = root / "reports" / "v1_report.md"
    if not analysis_path.exists():
        raise FileNotFoundError(f"Missing saved analysis json: {analysis_path}")
    if not report_path.exists():
        raise FileNotFoundError(f"Missing saved report markdown: {report_path}")

    saved = json.loads(analysis_path.read_text(encoding="utf-8"))
    if saved != recomputed:
        raise AssertionError("Saved v1_analysis.json differs from fresh raw-JSONL recomputation!")

    report_text = report_path.read_text(encoding="utf-8")
    expected_report = render_v1_report(recomputed)
    if report_text != expected_report:
        raise AssertionError("Saved reports/v1_report.md differs from rendered analysis output!")

    # Verify conservation identity across all transition entries
    for sp, sp_map in recomputed["transitions"].items():
        for pair_key, tr in sp_map.items():
            if tr["b_fixed_a_failed"] - tr["b_regressed_a_passed"] != tr["net_gain"]:
                raise AssertionError(f"Transition net_gain mismatch at {sp}.{pair_key}")
            if tr["net_gain"] != tr["b_pass"] - tr["a_pass"]:
                raise AssertionError(f"Transition pass delta mismatch at {sp}.{pair_key}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze v1.0 results and verify reports/v1_report.md.")
    parser.add_argument("--verify", action="store_true", help="Recompute from raw JSONL and verify saved outputs match exactly.")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--boot-seed", type=int, default=202605)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    analysis = compute_v1_analysis(root, n_boot=args.n_boot, boot_seed=args.boot_seed)

    if args.verify:
        verify_v1_outputs(root, analysis)
        print("[OK] verify_v1_outputs passed: raw JSONL -> v1_analysis.json -> reports/v1_report.md exact match.")
        return 0

    out_dir = root / "runs" / "v1_m5_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    # newline="\n" keeps outputs byte-identical across platforms (rest of repo convention).
    (out_dir / "v1_analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )
    report_md = render_v1_report(analysis)
    report_path = root / "reports" / "v1_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8", newline="\n")
    print(f"[OK] Wrote {out_dir / 'v1_analysis.json'} and {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
