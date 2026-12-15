"""Build, train, evaluate, margin-score, and verify ToolFit v2-P1 positional bias strength curve."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import subprocess
from typing import Any, Sequence

import torch
from transformers import AutoTokenizer

from toolfit.bias_curve import (
    BIAS_LADDER_LEVELS,
    BIAS_LADDER_SEED,
    build_bias_ladder_datasets,
    compute_position_asymmetry_and_action_flips,
    score_action_margins_multi_split,
    verify_bias_ladder_invariants,
)
from toolfit.infer import load_model_config, run_inference
from toolfit.position_study import (
    analyze_position_intervention,
    summarize_action_margin_positions,
)
from toolfit.prompts import compute_prompt_sha256
from toolfit.schema import Sample, compute_file_sha256, load_samples_jsonl, save_samples_jsonl
from toolfit.scorer import ScoreRecord, score_prediction, summarize_scores
from toolfit.stats import (
    build_group_clusters,
    build_sample_clusters,
    group_pass_map,
    sample_pass_map,
    stratified_paired_cluster_bootstrap,
)
from toolfit.train import TrainConfig, train_lora_run

REPO_ROOT = Path(__file__).resolve().parents[1]

NEW_BIAS_LEVELS: tuple[str, ...] = (
    "bias_20",
    "bias_40",
    "bias_60",
    "bias_80",
    "bias_100",
    "reverse_bias",
)

SEEDS: tuple[int, ...] = (17, 42)

TRAIN_SUMMARY_KEYS: tuple[str, ...] = (
    "seed",
    "train_samples",
    "steps_completed",
    "total_supervised_tokens",
    "trainable_params",
    "peak_vram_mib",
    "total_time_sec",
    "initial_loss",
    "final_loss",
    "initial_action_loss",
    "final_action_loss",
    "adapter_sha256",
    "data_sha256",
)


def verify_all_prior_frozen_invariants(root: Path) -> dict[str, Any]:
    """Verify all historical frozen manifests (v1, v2/stress, v2/ablation, v2/m2_1_pos, v2/p0)."""
    manifests = (
        ("v1", root / "data" / "v1"),
        ("v2_stress", root / "data" / "v2" / "stress"),
        ("v2_ablation", root / "data" / "v2" / "ablation"),
        ("v2_m2_1_pos", root / "data" / "v2" / "m2_1_pos"),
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
    if not p0_path.exists():
        raise FileNotFoundError(f"Missing frozen P0 manifest: {p0_path}")
    out["v2_p0"] = {"fewshot_exemplars.json": compute_file_sha256(p0_path)}
    return out


def _git_provenance(root: Path, data_path: Path) -> dict[str, Any]:
    def _run_git(args: list[str]) -> str:
        res = subprocess.run(
            ["git", "-c", f"safe.directory={root.as_posix()}", *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 else "unknown"

    status_out = _run_git(["status", "--short"])
    return {
        "git_sha": _run_git(["rev-parse", "HEAD"]),
        "git_branch": _run_git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "git_dirty": bool(status_out),
        "git_status_summary": status_out.splitlines()[:20],
        "script_sha256": compute_file_sha256(Path(__file__).resolve()),
        "bias_curve_py_sha256": compute_file_sha256(root / "src" / "toolfit" / "bias_curve.py"),
        "train_py_sha256": compute_file_sha256(root / "src" / "toolfit" / "train.py"),
        "prompts_py_sha256": compute_file_sha256(root / "src" / "toolfit" / "prompts.py"),
        "train_cfg_sha256": compute_file_sha256(root / "configs" / "train_v1.yaml"),
        "model_cfg_sha256": compute_file_sha256(root / "configs" / "model_v1.yaml"),
        "prompt_cfg_sha256": compute_file_sha256(root / "configs" / "prompts_v1.yaml"),
        "train_data_relpath": data_path.relative_to(root).as_posix(),
        "train_data_sha256": compute_file_sha256(data_path),
    }


def build_and_freeze_p1_datasets(
    root: Path,
    *,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Generate, verify, audit, and freeze the 6 new P1 bias-ladder datasets + manifest.json."""
    prior_shas = verify_all_prior_frozen_invariants(root)

    pos_dir = root / "data" / "v2" / "m2_1_pos"
    p1_dir = root / "data" / "v2" / "p1"
    p1_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = p1_dir / "manifest.json"

    smix_balanced_path = pos_dir / "train_smix_balanced.jsonl"
    lineage_path = pos_dir / "smix_balanced_lineage.json"
    smix_balanced = load_samples_jsonl(smix_balanced_path)
    lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
    unit_sources: dict[str, str] = lineage["smix_balanced_unit_sources"]

    if (
        not force_rebuild
        and manifest_path.exists()
        and all((p1_dir / f"train_{lvl}.jsonl").exists() for lvl in NEW_BIAS_LEVELS)
    ):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for fname, meta in manifest["files"].items():
            actual = compute_file_sha256(p1_dir / fname)
            if actual != meta["sha256"]:
                raise AssertionError(
                    f"Frozen P1 file hash mismatch ({fname}): {actual} != {meta['sha256']}"
                )
        if manifest["bias_0_reused_source"]["sha256"] != compute_file_sha256(smix_balanced_path):
            raise AssertionError("Reused bias_0 source SHA256 mismatch!")
        return manifest

    datasets_by_level, bucket_plan = build_bias_ladder_datasets(
        smix_balanced, unit_sources, seed=BIAS_LADDER_SEED
    )

    model_cfg = load_model_config(root / "configs" / "model_v1.yaml")
    max_seq_len = int(model_cfg["max_seq_len"])
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        local_files_only=True,
    )

    audit_report = verify_bias_ladder_invariants(
        smix_balanced,
        datasets_by_level,
        unit_sources,
        tokenizer,
        max_seq_len=max_seq_len,
    )

    files_meta: dict[str, Any] = {}
    for lvl in NEW_BIAS_LEVELS:
        fname = f"train_{lvl}.jsonl"
        fpath = p1_dir / fname
        save_samples_jsonl(datasets_by_level[lvl], fpath)
        files_meta[fname] = {
            "level": lvl,
            "count": len(datasets_by_level[lvl]),
            "sha256": compute_file_sha256(fpath),
            "missing_arg_slots": audit_report["s2_linkage_summary"][lvl]["missing_arg_slots_overall"],
            "callable_slots": audit_report["s2_linkage_summary"][lvl]["callable_slots_overall"],
            "moved_sample_count": audit_report["s2_linkage_summary"][lvl]["moved_sample_count"],
        }

    manifest: dict[str, Any] = {
        "schema_version": "v2_p1_bias_ladder_manifest_1.0",
        "seed": BIAS_LADDER_SEED,
        "bias_0_reused_source": {
            "relpath": "data/v2/m2_1_pos/train_smix_balanced.jsonl",
            "sha256": prior_shas["v2_m2_1_pos"]["train_smix_balanced.jsonl"],
            "lineage_relpath": "data/v2/m2_1_pos/smix_balanced_lineage.json",
            "lineage_sha256": prior_shas["v2_m2_1_pos"]["smix_balanced_lineage.json"],
        },
        "files": files_meta,
        "bucket_plan": bucket_plan,
        "audit": audit_report,
    }
    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return manifest


def _is_complete_train(
    train_dir: Path,
    expected_data_sha: str,
    expected_steps: int,
    expected_prompt_sha: str,
) -> bool:
    summary_path = train_dir / "train_summary.json"
    adapter_dir = train_dir / "adapter"
    if not summary_path.exists() or not adapter_dir.exists():
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return (
        summary.get("data_sha256") == expected_data_sha
        and summary.get("steps_completed") == expected_steps
        and summary.get("prompt_sha256") == expected_prompt_sha
        and (adapter_dir / "adapter_config.json").exists()
    )


def _is_complete_pred(pred_path: Path, samples: Sequence[Sample], expected_prompt_sha: str) -> bool:
    if not pred_path.exists():
        return False
    rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [str(r.get("sample_id")) for r in rows] != [s.sample_id for s in samples]:
        return False
    if any(r.get("error") is not None or r.get("raw_output") is None for r in rows):
        return False
    if any(r.get("prompt_sha256") != expected_prompt_sha for r in rows):
        return False
    return True


def _is_complete_margin(margin_path: Path, samples: Sequence[Sample]) -> bool:
    if not margin_path.exists():
        return False
    rows = [json.loads(line) for line in margin_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [str(r.get("sample_id")) for r in rows] == [s.sample_id for s in samples]


def _infer_with_oom_fallback(
    samples: Sequence[Sample],
    out_jsonl: Path,
    *,
    adapter_path: Path,
    batch_size: int,
) -> None:
    rows = run_inference(
        samples=samples,
        output_jsonl=out_jsonl,
        prompt_mode="normal",
        adapter_path=adapter_path,
        batch_size=batch_size,
    )
    if any(r.get("error") is not None for r in rows):
        if batch_size > 4:
            print(f"[WARN] Retrying {out_jsonl.name} with batch_size=4 after batch error...")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            rows = run_inference(
                samples=samples,
                output_jsonl=out_jsonl,
                prompt_mode="normal",
                adapter_path=adapter_path,
                batch_size=4,
            )
        if any(r.get("error") is not None for r in rows):
            first_err = next(r.get("error") for r in rows if r.get("error") is not None)
            raise RuntimeError(f"Inference failed on {out_jsonl}: {first_err}")


def _load_pred_raw_map(pred_path: Path, samples: Sequence[Sample]) -> dict[str, str | None]:
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing prediction file: {pred_path}")
    rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [str(r["sample_id"]) for r in rows] != [s.sample_id for s in samples]:
        raise ValueError(f"Alignment mismatch in {pred_path}")
    if any(r.get("error") is not None for r in rows):
        raise ValueError(f"Inference error row(s) present in {pred_path}")
    return {str(r["sample_id"]): r.get("raw_output") for r in rows}


def _load_margin_rows(margin_path: Path, samples: Sequence[Sample]) -> list[dict[str, Any]]:
    if not margin_path.exists():
        raise FileNotFoundError(f"Missing margin file: {margin_path}")
    rows = [json.loads(line) for line in margin_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [str(r["sample_id"]) for r in rows] != [s.sample_id for s in samples]:
        raise ValueError(f"Margin alignment mismatch in {margin_path}")
    return rows


def _run_paths(root: Path, level: str, seed: int) -> dict[str, Path]:
    """Return train_summary, natural preds dir, pos preds dir, confirm_v2 pred path, margins dir."""
    if level == "bias_0":
        cfg = f"smix_balanced_seed{seed}"
        base = root / "runs" / "v2_m2_1_pos"
        return {
            "train_summary": base / f"train_{cfg}" / "train_summary.json",
            "natural_dir": base / "exp_c_retrain" / "preds" / cfg,
            "pos_dir": base / "exp_c_retrain" / "preds" / cfg,
            "confirm_v2": base / "confirm_v2" / "preds" / cfg / "confirm_v2.jsonl",
            "margins_dir": base / "margins" / cfg,
        }
    if level == "smix_orig_ref":
        cfg_ab = f"smix_seed{seed}"
        cfg_pos = f"smix_orig_seed{seed}"
        return {
            "train_summary": root / "runs" / "v2_m2_ablation" / f"train_{cfg_ab}" / "train_summary.json",
            "natural_dir": root / "runs" / "v2_m2_ablation" / "preds" / cfg_ab,
            "pos_dir": root / "runs" / "v2_m2_1_pos" / "exp_a_intervention" / "preds" / cfg_pos,
            "confirm_v2": root / "runs" / "v2_m2_1_pos" / "confirm_v2" / "preds" / cfg_pos / "confirm_v2.jsonl",
            "margins_dir": root / "runs" / "v2_m2_1_pos" / "margins" / cfg_pos,
        }
    run_name = f"{level}_seed{seed}"
    base = root / "runs" / "v2_p1"
    return {
        "train_summary": base / f"train_{run_name}" / "train_summary.json",
        "natural_dir": base / "preds" / run_name,
        "pos_dir": base / "preds" / run_name,
        "confirm_v2": base / "preds" / run_name / "confirm_v2.jsonl",
        "margins_dir": base / "margins" / run_name,
    }


def _rate(num: int, den: int) -> dict[str, Any]:
    return {"count": num, "total": den, "rate": round(num / den, 4) if den > 0 else 0.0}


def recompute_v2_p1_summary(
    root: Path,
    *,
    n_boot: int = 10000,
    boot_seed: int = 2026315,
) -> dict[str, Any]:
    """Recompute deterministic v2-P1 bias strength summary purely from frozen data and raw JSONLs."""
    prior_shas = verify_all_prior_frozen_invariants(root)
    p1_dir = root / "data" / "v2" / "p1"
    p1_manifest = json.loads((p1_dir / "manifest.json").read_text(encoding="utf-8"))
    p1_shas: dict[str, str] = {}
    for fname, meta in p1_manifest["files"].items():
        actual = compute_file_sha256(p1_dir / fname)
        if actual != meta["sha256"]:
            raise AssertionError(f"P1 data hash mismatch on {fname}: {actual} != {meta['sha256']}")
        p1_shas[fname] = actual

    data_v1 = root / "data" / "v1"
    data_pos = root / "data" / "v2" / "m2_1_pos"
    dev = load_samples_jsonl(data_v1 / "dev.jsonl")
    test_main = load_samples_jsonl(data_v1 / "test_main.jsonl")
    challenge = load_samples_jsonl(data_v1 / "test_challenge_double_missing.jsonl")
    confirm_v2 = load_samples_jsonl(data_pos / "confirm_v2.jsonl")
    test_id = [s for s in test_main if s.split == "test_id"]
    test_ood = [s for s in test_main if s.split == "test_ood"]
    id_ids = {s.sample_id for s in test_id}
    ood_ids = {s.sample_id for s in test_ood}

    pos_samples_map = {
        f"pos_{k}": load_samples_jsonl(data_pos / f"test_main_pos_{k}.jsonl") for k in range(1, 5)
    }
    orig_ma = [s for s in test_main if s.condition == "missing_arg"]

    all_levels = BIAS_LADDER_LEVELS + ("smix_orig_ref",)
    train_summaries: dict[str, dict[str, Any]] = {}
    natural_records: dict[str, dict[str, list[ScoreRecord]]] = {}
    natural_summaries: dict[str, dict[str, dict[str, Any]]] = {}
    pos_raw_by_run: dict[str, dict[str, dict[str, str | None]]] = {}
    margins_by_run_pos: dict[str, dict[str, list[dict[str, Any]]]] = {}
    new_pred_sha256: dict[str, dict[str, str]] = {}
    new_margin_sha256: dict[str, dict[str, str]] = {}

    for lvl in all_levels:
        for sd in SEEDS:
            run_name = f"{lvl}_seed{sd}"
            paths = _run_paths(root, lvl, sd)

            ts = json.loads(paths["train_summary"].read_text(encoding="utf-8"))
            if lvl in NEW_BIAS_LEVELS:
                exp_sha = p1_shas[f"train_{lvl}.jsonl"]
                if ts["data_sha256"] != exp_sha:
                    raise AssertionError(f"data_sha256 mismatch on {run_name}")
            if lvl in BIAS_LADDER_LEVELS:
                if ts["steps_completed"] != 150 or ts["total_supervised_tokens"] != 30875:
                    raise AssertionError(
                        f"Budget mismatch on {run_name}: steps={ts['steps_completed']}, "
                        f"toks={ts['total_supervised_tokens']}"
                    )
            train_summaries[run_name] = {k: ts[k] for k in TRAIN_SUMMARY_KEYS}

            natural_records[run_name] = {}
            natural_summaries[run_name] = {}
            for sp_name, samp_list, p_path in (
                ("dev", dev, paths["natural_dir"] / "dev.jsonl"),
                ("test_main", test_main, paths["natural_dir"] / "test_main.jsonl"),
                ("challenge_double_missing", challenge, paths["natural_dir"] / "challenge_double_missing.jsonl"),
                ("confirm_v2", confirm_v2, paths["confirm_v2"]),
            ):
                if p_path.is_relative_to(root / "runs" / "v2_p1"):
                    new_pred_sha256.setdefault(run_name, {})[sp_name] = compute_file_sha256(p_path)
                raw_map = _load_pred_raw_map(p_path, samp_list)
                recs = [score_prediction(s, raw_map[s.sample_id]) for s in samp_list]
                summ = summarize_scores(recs)
                summ["sample_strict_pass"] = _rate(sum(1 for r in recs if r.strict_pass), len(recs))
                natural_records[run_name][sp_name] = recs
                natural_summaries[run_name][sp_name] = summ
                if sp_name == "test_main":
                    for sub_name, sub_ids in (("test_id", id_ids), ("test_ood", ood_ids)):
                        sub_recs = [r for r in recs if r.sample_id in sub_ids]
                        sub_summ = summarize_scores(sub_recs)
                        sub_summ["sample_strict_pass"] = _rate(
                            sum(1 for r in sub_recs if r.strict_pass), len(sub_recs)
                        )
                        natural_records[run_name][sub_name] = sub_recs
                        natural_summaries[run_name][sub_name] = sub_summ

            pos_raw_by_run[run_name] = {}
            margins_by_run_pos[run_name] = {}
            for k in range(1, 5):
                pk = f"pos_{k}"
                p_path = paths["pos_dir"] / f"test_main_pos_{k}.jsonl"
                if p_path.is_relative_to(root / "runs" / "v2_p1"):
                    new_pred_sha256.setdefault(run_name, {})[f"test_main_{pk}"] = compute_file_sha256(p_path)
                pos_raw_by_run[run_name][pk] = _load_pred_raw_map(p_path, pos_samples_map[pk])

                m_path = paths["margins_dir"] / f"test_main_pos_{k}_missing_arg.jsonl"
                if m_path.is_relative_to(root / "runs" / "v2_p1"):
                    new_margin_sha256.setdefault(run_name, {})[pk] = compute_file_sha256(m_path)
                ma_samps = [s for s in pos_samples_map[pk] if s.condition == "missing_arg"]
                margins_by_run_pos[run_name][pk] = _load_margin_rows(m_path, ma_samps)

    pos_intervention = analyze_position_intervention(
        test_main,
        pos_samples_map,
        pos_raw_by_run,
        epistemic_label="post_hoc_mechanistic_diagnostic",
        n_boot=n_boot,
        boot_seed=boot_seed,
    )
    asym_and_action_flips = compute_position_asymmetry_and_action_flips(
        test_main, pos_samples_map, pos_raw_by_run
    )
    action_margins = summarize_action_margin_positions(
        orig_ma,
        margins_by_run_pos,
        pos_raw_by_run,
        pos_samples_map,
        n_boot=n_boot,
        boot_seed=boot_seed + 1,
    )

    # Paired 10k cluster bootstraps on natural eval splits vs bias_0 + bias_100 vs smix_orig_ref
    clusters = {
        "test_main": {
            "group_swap_block": build_group_clusters(test_main, scheme="swap_block"),
            "group_ancestor_merged": build_group_clusters(test_main, scheme="ancestor_merged"),
        },
        "test_id": {
            "group_swap_block": build_group_clusters(test_id, scheme="swap_block"),
            "group_ancestor_merged": build_group_clusters(test_id, scheme="ancestor_merged"),
        },
        "test_ood": {
            "group_swap_block": build_group_clusters(test_ood, scheme="swap_block"),
            "group_ancestor_merged": build_group_clusters(test_ood, scheme="ancestor_merged"),
        },
        "confirm_v2": {
            "group_swap_block": build_group_clusters(confirm_v2, scheme="swap_block"),
            "group_ancestor_merged": build_group_clusters(confirm_v2, scheme="ancestor_merged"),
        },
        "challenge_double_missing": {
            "sample_swap_block": build_sample_clusters(challenge, scheme="swap_block"),
            "sample_ancestor_merged": build_sample_clusters(challenge, scheme="ancestor_merged"),
        },
    }

    def _boot_level_pair(sp: str, lvl_a: str, lvl_b: str) -> dict[str, Any]:
        runs_a = [f"{lvl_a}_seed17", f"{lvl_a}_seed42"]
        runs_b = [f"{lvl_b}_seed17", f"{lvl_b}_seed42"]
        if sp == "challenge_double_missing":
            ma = [sample_pass_map(natural_records[r][sp]) for r in runs_a]
            mb = [sample_pass_map(natural_records[r][sp]) for r in runs_b]
            return {
                "sample_swap_block": stratified_paired_cluster_bootstrap(
                    clusters[sp]["sample_swap_block"], ma, mb, n_boot=n_boot, seed=boot_seed
                ),
                "sample_ancestor_merged": stratified_paired_cluster_bootstrap(
                    clusters[sp]["sample_ancestor_merged"], ma, mb, n_boot=n_boot, seed=boot_seed
                ),
            }
        ga = [group_pass_map(natural_records[r][sp]) for r in runs_a]
        gb = [group_pass_map(natural_records[r][sp]) for r in runs_b]
        return {
            "group_swap_block": stratified_paired_cluster_bootstrap(
                clusters[sp]["group_swap_block"], ga, gb, n_boot=n_boot, seed=boot_seed
            ),
            "group_ancestor_merged": stratified_paired_cluster_bootstrap(
                clusters[sp]["group_ancestor_merged"], ga, gb, n_boot=n_boot, seed=boot_seed
            ),
        }

    bootstraps: dict[str, dict[str, Any]] = {}
    for sp in ("test_main", "test_id", "test_ood", "confirm_v2", "challenge_double_missing"):
        b_sp: dict[str, Any] = {}
        for lvl in NEW_BIAS_LEVELS:
            b_sp[f"{lvl}_vs_bias_0"] = _boot_level_pair(sp, "bias_0", lvl)
        b_sp["bias_100_vs_smix_orig_ref"] = _boot_level_pair(sp, "smix_orig_ref", "bias_100")
        b_sp["reverse_bias_vs_bias_100"] = _boot_level_pair(sp, "bias_100", "reverse_bias")
        bootstraps[sp] = b_sp

    # Build clean ordered curve_table across all 7 levels + smix_orig_ref
    def _one_run_curve_row(run_name: str) -> dict[str, Any]:
        tm = natural_summaries[run_name]["test_main"]
        pi = pos_intervention["per_model"][run_name]["missing_arg"]
        as_ma = asym_and_action_flips[run_name]["missing_arg"]
        mg = action_margins[run_name]
        ts = train_summaries[run_name]
        return {
            "dev_group_strict": natural_summaries[run_name]["dev"]["group_strict_pass"]["rate"],
            "test_main_group_strict": tm["group_strict_pass"]["rate"],
            "test_id_group_strict": natural_summaries[run_name]["test_id"]["group_strict_pass"]["rate"],
            "test_ood_group_strict": natural_summaries[run_name]["test_ood"]["group_strict_pass"]["rate"],
            "confirm_v2_group_strict": natural_summaries[run_name]["confirm_v2"]["group_strict_pass"]["rate"],
            "challenge_sample_strict": natural_summaries[run_name]["challenge_double_missing"]["sample_strict_pass"]["rate"],
            "callable_strict_main": tm["condition_pass"]["callable"]["strict"]["rate"],
            "missing_arg_strict_main": tm["condition_pass"]["missing_arg"]["strict"]["rate"],
            "missing_tool_strict_main": tm["condition_pass"]["missing_tool"]["strict"]["rate"],
            "fabricated_arg_rate_main": tm["diagnostics"]["fabricated_arg_call_on_missing_arg"]["rate"],
            "pos_missing_arg_strict": {
                f"pos_{k}": pi["per_position"][f"pos_{k}"]["strict_pass_rate"] for k in range(1, 5)
            },
            "pos_missing_arg_wrong_call": {
                f"pos_{k}": pi["per_position"][f"pos_{k}"]["wrong_call_rate"] for k in range(1, 5)
            },
            "odd_13_minus_even_24": as_ma["odd_13_minus_even_24"],
            "pos1_minus_pos3": as_ma["pos1_minus_pos3"],
            "pos2_minus_pos4": as_ma["pos2_minus_pos4"],
            "strict_flip_rate": as_ma["strict_flip_rate"],
            "strict_action_flip_rate": as_ma["strict_action_flip_rate"],
            "raw_action_flip_rate": as_ma["raw_action_flip_rate"],
            "margin_seq_by_pos": {
                f"pos_{k}": mg["per_position"][f"pos_{k}"]["margin_seq_mean"] for k in range(1, 5)
            },
            "margin_uncov_minus_cov": mg["uncovered_minus_covered_margin_diff"],
            "margin_swing_mean": mg["within_sample_margin_swing_mean"],
            "margin_sign_flip_rate": mg["margin_sign_flip_rate"],
            "final_loss": ts["final_loss"],
            "final_action_loss": ts["final_action_loss"],
        }

    def _mean_two_dicts(d1: dict[str, Any], d2: dict[str, Any]) -> dict[str, Any]:
        out_d: dict[str, Any] = {}
        for k, v1 in d1.items():
            v2 = d2[k]
            if isinstance(v1, dict):
                out_d[k] = _mean_two_dicts(v1, v2)
            else:
                out_d[k] = round((float(v1) + float(v2)) / 2.0, 4)
        return out_d

    curve_table: list[dict[str, Any]] = []
    for lvl in all_levels:
        r17 = _one_run_curve_row(f"{lvl}_seed17")
        r42 = _one_run_curve_row(f"{lvl}_seed42")
        linkage = p1_manifest["audit"]["s2_linkage_summary"].get(lvl)
        curve_table.append(
            {
                "level": lvl,
                "missing_arg_train_slots": (
                    linkage["missing_arg_slots_overall"] if linkage else [0, 60, 0, 60]
                ),
                "callable_train_slots": (
                    linkage["callable_slots_overall"] if linkage else [30, 30, 30, 30]
                ),
                "callable_slot_cramers_v_source": (
                    linkage["callable_slot_cramers_v_source"] if linkage else 1.0
                ),
                "mean_2seed": _mean_two_dicts(r17, r42),
                "seed17": r17,
                "seed42": r42,
            }
        )

    return {
        "schema_version": "v2_p1_bias_curve_summary_1.0",
        "boot_config": {"n_boot": n_boot, "boot_seed": boot_seed},
        "prior_frozen_sha256": prior_shas,
        "p1_data_sha256": p1_shas,
        "new_pred_sha256": new_pred_sha256,
        "new_margin_sha256": new_margin_sha256,
        "s2_linkage_summary": p1_manifest["audit"]["s2_linkage_summary"],
        "linkage_note": p1_manifest["audit"]["linkage_note"],
        "train_summaries": train_summaries,
        "natural_eval": natural_summaries,
        "position_intervention": pos_intervention,
        "asymmetry_and_action_flips": asym_and_action_flips,
        "action_margins": action_margins,
        "bootstraps": bootstraps,
        "curve_table": curve_table,
    }


def _print_curve_table(summary: dict[str, Any]) -> None:
    print("\n=== v2-P1 Positional Bias Strength Curve (2-Seed Means, test_main + pos_1..4 + Margin) ===")
    for row in summary["curve_table"]:
        m = row["mean_2seed"]
        pm = m["pos_missing_arg_strict"]
        mg = m["margin_seq_by_pos"]
        print(
            f"  {row['level']:13s} | train_ma={str(row['missing_arg_train_slots']):16s} | "
            f"main={m['test_main_group_strict']*100:5.2f}% (ma={m['missing_arg_strict_main']*100:5.1f}%, fab={m['fabricated_arg_rate_main']*100:4.1f}%) | "
            f"cfv2={m['confirm_v2_group_strict']*100:5.1f}% | "
            f"pos=[{pm['pos_1']*100:4.1f},{pm['pos_2']*100:4.1f},{pm['pos_3']*100:4.1f},{pm['pos_4']*100:4.1f}] | "
            f"13-24={m['odd_13_minus_even_24']*100:+5.1f}pt | "
            f"a_flip={m['strict_action_flip_rate']*100:4.1f}% | "
            f"mg=[{mg['pos_1']:+5.2f},{mg['pos_2']:+5.2f},{mg['pos_3']:+5.2f},{mg['pos_4']:+5.2f}] (sf={m['margin_sign_flip_rate']*100:4.1f}%)"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build/run/verify ToolFit v2-P1 positional bias strength curve.")
    parser.add_argument("--phase", choices=("build", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--margin-batch-size", type=int, default=4)
    args = parser.parse_args()

    runs_root = REPO_ROOT / "runs" / "v2_p1"
    summary_path = runs_root / "v2_p1_summary.json"

    if args.verify:
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing summary json: {summary_path}")
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        recomputed = recompute_v2_p1_summary(REPO_ROOT)
        if saved != recomputed:
            raise AssertionError("v2_p1_summary.json does not match fresh raw-JSONL recomputation!")
        print("[OK] v2-P1 verify passed: all frozen hashes, 14 ladder runs, margins, and curve metrics match raw JSONLs.")
        return 0

    manifest = build_and_freeze_p1_datasets(REPO_ROOT, force_rebuild=args.force_rebuild)
    print(f"[OK] Built/verified data/v2/p1/manifest.json ({len(manifest['files'])} new datasets + reused bias_0):")
    for lvl in BIAS_LADDER_LEVELS:
        lk = manifest["audit"]["s2_linkage_summary"][lvl]
        print(
            f"  - {lvl:12s} | ma={lk['missing_arg_slots_overall']} | call={lk['callable_slots_overall']} | "
            f"moved={lk['moved_sample_count']:3d} | V(call,src)={lk['callable_slot_cramers_v_source']:.2f} | "
            f"probe={lk['surface_action_probe_5fold_acc']:.3f}"
        )

    if args.phase == "build":
        return 0

    # Verify reused bias_0 runs exist and match exact budget & data SHA256
    bias0_sha = manifest["bias_0_reused_source"]["sha256"]
    for sd in SEEDS:
        ts_path = _run_paths(REPO_ROOT, "bias_0", sd)["train_summary"]
        ts = json.loads(ts_path.read_text(encoding="utf-8"))
        if ts["data_sha256"] != bias0_sha or ts["steps_completed"] != 150 or ts["total_supervised_tokens"] != 30875:
            raise AssertionError(f"Reused bias_0 seed={sd} failed invariant check: {ts_path}")

    train_cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / "train_v1.yaml")
    prompt_sha = compute_prompt_sha256()
    p1_dir = REPO_ROOT / "data" / "v2" / "p1"

    # 1. Train 12 new BF16 LoRA runs (6 bias levels x 2 seeds)
    for lvl in NEW_BIAS_LEVELS:
        fname = f"train_{lvl}.jsonl"
        data_path = p1_dir / fname
        train_samples = load_samples_jsonl(data_path)
        data_sha = manifest["files"][fname]["sha256"]
        expected_steps = (len(train_samples) // train_cfg.effective_batch_size) * train_cfg.epochs
        for sd in SEEDS:
            run_name = f"{lvl}_seed{sd}"
            train_dir = runs_root / f"train_{run_name}"
            if args.resume and _is_complete_train(train_dir, data_sha, expected_steps, prompt_sha):
                print(f"[SKIP] Train {run_name} (complete, steps={expected_steps})")
                continue
            print(f"[TRAIN] {run_name} (file={fname}, n={len(train_samples)}, seed={sd}, steps={expected_steps})")
            ts = train_lora_run(
                train_samples=train_samples,
                output_dir=train_dir,
                train_cfg=train_cfg,
                seed=sd,
                data_sha256=data_sha,
                save_adapter=True,
            )
            if ts["total_supervised_tokens"] != 30875 or ts["steps_completed"] != 150:
                raise AssertionError(f"Unexpected budget on {run_name}: {ts}")
            prov_path = train_dir / "provenance.json"
            with prov_path.open("w", encoding="utf-8", newline="\n") as fh:
                json.dump(_git_provenance(REPO_ROOT, data_path), fh, ensure_ascii=False, indent=2)
                fh.write("\n")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 2. Evaluate all 12 new adapters on 8 splits
    data_v1 = REPO_ROOT / "data" / "v1"
    data_pos = REPO_ROOT / "data" / "v2" / "m2_1_pos"
    eval_splits = (
        ("dev", load_samples_jsonl(data_v1 / "dev.jsonl")),
        ("test_main", load_samples_jsonl(data_v1 / "test_main.jsonl")),
        ("challenge_double_missing", load_samples_jsonl(data_v1 / "test_challenge_double_missing.jsonl")),
        ("confirm_v2", load_samples_jsonl(data_pos / "confirm_v2.jsonl")),
        ("test_main_pos_1", load_samples_jsonl(data_pos / "test_main_pos_1.jsonl")),
        ("test_main_pos_2", load_samples_jsonl(data_pos / "test_main_pos_2.jsonl")),
        ("test_main_pos_3", load_samples_jsonl(data_pos / "test_main_pos_3.jsonl")),
        ("test_main_pos_4", load_samples_jsonl(data_pos / "test_main_pos_4.jsonl")),
    )
    preds_root = runs_root / "preds"
    for lvl in NEW_BIAS_LEVELS:
        for sd in SEEDS:
            run_name = f"{lvl}_seed{sd}"
            adapter_dir = runs_root / f"train_{run_name}" / "adapter"
            for sp_name, samp_list in eval_splits:
                out_jsonl = preds_root / run_name / f"{sp_name}.jsonl"
                if args.resume and _is_complete_pred(out_jsonl, samp_list, prompt_sha):
                    print(f"[SKIP] Eval {run_name} / {sp_name} (complete)")
                    continue
                print(f"[EVAL ] {run_name} / {sp_name} (n={len(samp_list)}, bs={args.batch_size})")
                _infer_with_oom_fallback(
                    samp_list, out_jsonl, adapter_path=adapter_dir, batch_size=args.batch_size
                )
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # 3. Single-load teacher-forced Action Margins on test_main_pos_1..4 missing_arg
    ma_splits_by_pos = {
        f"pos_{k}": [s for s in load_samples_jsonl(data_pos / f"test_main_pos_{k}.jsonl") if s.condition == "missing_arg"]
        for k in range(1, 5)
    }
    margins_root = runs_root / "margins"
    for lvl in NEW_BIAS_LEVELS:
        for sd in SEEDS:
            run_name = f"{lvl}_seed{sd}"
            adapter_dir = runs_root / f"train_{run_name}" / "adapter"
            todo_splits: dict[str, list[Sample]] = {}
            todo_paths: dict[str, Path] = {}
            for k in range(1, 5):
                pk = f"pos_{k}"
                out_m = margins_root / run_name / f"test_main_pos_{k}_missing_arg.jsonl"
                if args.resume and _is_complete_margin(out_m, ma_splits_by_pos[pk]):
                    print(f"[SKIP] Margin {run_name} / {pk} (complete)")
                    continue
                todo_splits[pk] = ma_splits_by_pos[pk]
                todo_paths[pk] = out_m
            if todo_splits:
                print(
                    f"[MARGIN] {run_name} / {list(todo_splits.keys())} "
                    f"(single-load, bs={args.margin_batch_size})"
                )
                score_action_margins_multi_split(
                    todo_splits,
                    todo_paths,
                    adapter_path=adapter_dir,
                    prompt_mode="normal",
                    batch_size=args.margin_batch_size,
                )

    # 4. Recompute deterministic summary & print headline curve table
    summary = recompute_v2_p1_summary(REPO_ROOT)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"[OK] Wrote {summary_path}")
    _print_curve_table(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
