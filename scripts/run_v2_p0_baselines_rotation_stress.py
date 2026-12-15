"""Run and verify ToolFit v2-P0: balanced few-shot baselines, 3x2 role rotation, and 5-recipe stress suite."""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import statistics
import subprocess
from typing import Any, Sequence

import torch
from transformers import AutoTokenizer

from toolfit.fewshot import (
    FEWSHOT_SELECTION_SEED,
    fewshot_leakage_report,
    fewshot_token_audit,
    run_fewshot_inference,
    select_fewshot_exemplars,
)
from toolfit.infer import load_model_config, run_inference
from toolfit.prompts import compute_prompt_sha256
from toolfit.schema import Sample, compute_file_sha256, load_samples_jsonl
from toolfit.scorer import ScoreRecord, score_prediction, summarize_scores
from toolfit.stats import (
    build_group_clusters,
    build_sample_clusters,
    group_pass_map,
    sample_pass_map,
    stratified_paired_cluster_bootstrap,
)
from toolfit.stress import (
    STRESS_DATASETS,
    _compute_decoy_rates,
    _compute_order_flip_stats,
    _slice_records_by_split,
)
from toolfit.train import TrainConfig, train_lora_run

REPO_ROOT = Path(__file__).resolve().parents[1]

MAX_FEWSHOT_CONTEXT_TOKENS = 4096

STRESS_FILENAMES: dict[str, str] = {
    "anon_tools": "test_anon_tools.jsonl",
    "order_p0": "test_order_p0.jsonl",
    "order_p1": "test_order_p1.jsonl",
    "order_p2": "test_order_p2.jsonl",
    "hard_distractor": "test_hard_distractor.jsonl",
}

ROT_SEED42_SPECS: tuple[tuple[str, str, int, int], ...] = (
    # (run_name, ablation_filename, seed, expected_total_supervised_tokens)
    ("s1_rot1_seed42", "train_s1_rot1.jsonl", 42, 31010),
    ("s2_rot1_seed42", "train_s2_rot1.jsonl", 42, 31010),
    ("s1_rot2_seed42", "train_s1_rot2.jsonl", 42, 30905),
    ("s2_rot2_seed42", "train_s2_rot2.jsonl", 42, 30905),
)

SMIX_STRESS_MODELS: tuple[str, ...] = (
    "smix_orig_seed17",
    "smix_orig_seed42",
    "smix_posonly_seed17",
    "smix_posonly_seed42",
    "smix_balanced_seed17",
    "smix_balanced_seed42",
)

ALL_STRESS_CONFIGS: tuple[str, ...] = (
    "base_normal",
    "base_strong",
    "s1_seed17",
    "s1_seed42",
    "s2_seed17",
    "s2_seed42",
    "smix_orig_seed17",
    "smix_orig_seed42",
    "smix_posonly_seed17",
    "smix_posonly_seed42",
    "smix_balanced_seed17",
    "smix_balanced_seed42",
)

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


def verify_all_frozen_invariants(root: Path) -> dict[str, dict[str, str]]:
    """Assert all 4 historical frozen manifests remain 100% untouched."""
    manifests = (
        ("v1", root / "data" / "v1"),
        ("v2_stress", root / "data" / "v2" / "stress"),
        ("v2_ablation", root / "data" / "v2" / "ablation"),
        ("v2_m2_1_pos", root / "data" / "v2" / "m2_1_pos"),
    )
    out: dict[str, dict[str, str]] = {}
    for label, subdir in manifests:
        mpath = subdir / "manifest.json"
        if not mpath.exists():
            raise FileNotFoundError(f"Missing historical manifest: {mpath}")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        shas: dict[str, str] = {}
        for fname, meta in manifest["files"].items():
            fpath = subdir / fname
            actual = compute_file_sha256(fpath)
            expected = meta["sha256"]
            if actual != expected:
                raise AssertionError(
                    f"Frozen historical hash mismatch ({label}/{fname}): {actual} != {expected}"
                )
            shas[fname] = actual
        out[label] = shas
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
        "fewshot_py_sha256": compute_file_sha256(root / "src" / "toolfit" / "fewshot.py"),
        "train_py_sha256": compute_file_sha256(root / "src" / "toolfit" / "train.py"),
        "prompts_py_sha256": compute_file_sha256(root / "src" / "toolfit" / "prompts.py"),
        "train_cfg_sha256": compute_file_sha256(root / "configs" / "train_v1.yaml"),
        "model_cfg_sha256": compute_file_sha256(root / "configs" / "model_v1.yaml"),
        "prompt_cfg_sha256": compute_file_sha256(root / "configs" / "prompts_v1.yaml"),
        "train_data_relpath": data_path.relative_to(root).as_posix(),
        "train_data_sha256": compute_file_sha256(data_path),
    }


def _target_slot_for_sample(sample: Sample, callable_tool_map: dict[str, str]) -> int:
    if sample.condition == "missing_tool":
        return 0
    uid = sample.budget_unit_id or ""
    target_tool = callable_tool_map.get(uid)
    if not target_tool:
        return 0
    return next((i for i, t in enumerate(sample.tool_table.tools) if t.name == target_tool), -1) + 1


def build_and_freeze_fewshot_exemplars(
    root: Path,
    *,
    force_rebuild: bool = False,
) -> tuple[dict[str, list[Sample]], dict[str, Any]]:
    """Select balanced 3-shot/6-shot exemplars from train_s1, audit leakage & tokens, and freeze JSON."""
    verify_all_frozen_invariants(root)

    data_v1 = root / "data" / "v1"
    data_pos = root / "data" / "v2" / "m2_1_pos"

    train_s1_path = data_v1 / "train_s1.jsonl"
    dev_path = data_v1 / "dev.jsonl"
    test_main_path = data_v1 / "test_main.jsonl"
    challenge_path = data_v1 / "test_challenge_double_missing.jsonl"
    confirm_v2_path = data_pos / "confirm_v2.jsonl"

    train_s1 = load_samples_jsonl(train_s1_path)
    eval_split_map: dict[str, list[Sample]] = {
        "dev": load_samples_jsonl(dev_path),
        "test_main": load_samples_jsonl(test_main_path),
        "challenge_double_missing": load_samples_jsonl(challenge_path),
        "confirm_v2": load_samples_jsonl(confirm_v2_path),
    }
    eval_all = (
        eval_split_map["dev"]
        + eval_split_map["test_main"]
        + eval_split_map["challenge_double_missing"]
        + eval_split_map["confirm_v2"]
    )

    selected = select_fewshot_exemplars(train_s1, eval_all)
    callable_tool_map = {
        (s.budget_unit_id or ""): (s.expected.tool or "")
        for s in train_s1
        if s.condition == "callable"
    }

    leakage_audit: dict[str, dict[str, dict[str, int]]] = {}
    for shot_label, exs in selected.items():
        leakage_audit[shot_label] = {}
        for sp_name, sp_samples in eval_split_map.items():
            rep = fewshot_leakage_report(exs, sp_samples)
            if any(v != 0 for v in rep.values()):
                raise AssertionError(
                    f"Few-shot leakage detected for {shot_label} on {sp_name}: {rep}"
                )
            leakage_audit[shot_label][sp_name] = rep

    model_cfg = load_model_config(root / "configs" / "model_v1.yaml")
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        local_files_only=True,
    )
    token_length_audit: dict[str, dict[str, dict[str, int | float]]] = {}
    for shot_label, exs in selected.items():
        token_length_audit[shot_label] = {}
        for sp_name, sp_samples in eval_split_map.items():
            stats = fewshot_token_audit(tokenizer, sp_samples, exs)
            if int(stats["max"]) > MAX_FEWSHOT_CONTEXT_TOKENS:
                raise ValueError(
                    f"Few-shot {shot_label} on {sp_name} exceeded budget {MAX_FEWSHOT_CONTEXT_TOKENS}: {stats}"
                )
            token_length_audit[shot_label][sp_name] = stats

    manifest: dict[str, Any] = {
        "schema_version": "v2_p0_fewshot_exemplars_1.0",
        "selection_seed": FEWSHOT_SELECTION_SEED,
        "max_context_tokens": MAX_FEWSHOT_CONTEXT_TOKENS,
        "source_sha256": {
            "data/v1/train_s1.jsonl": compute_file_sha256(train_s1_path),
            "data/v1/dev.jsonl": compute_file_sha256(dev_path),
            "data/v1/test_main.jsonl": compute_file_sha256(test_main_path),
            "data/v1/test_challenge_double_missing.jsonl": compute_file_sha256(challenge_path),
            "data/v2/m2_1_pos/confirm_v2.jsonl": compute_file_sha256(confirm_v2_path),
        },
        "exemplars": {
            shot_label: [
                {
                    "sample_id": ex.sample_id,
                    "budget_unit_id": ex.budget_unit_id,
                    "domain": ex.domain,
                    "condition": ex.condition,
                    "expected_action": ex.expected.action,
                    "entity_id": ex.entity_id,
                    "target_slot": _target_slot_for_sample(ex, callable_tool_map),
                }
                for ex in exs
            ]
            for shot_label, exs in selected.items()
        },
        "leakage_audit": leakage_audit,
        "token_length_audit": token_length_audit,
    }

    p0_dir = root / "data" / "v2" / "p0"
    p0_dir.mkdir(parents=True, exist_ok=True)
    out_path = p0_dir / "fewshot_exemplars.json"

    if not force_rebuild and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise AssertionError(
                f"Existing {out_path} does not match deterministic few-shot exemplar selection!"
            )
        return selected, existing

    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return selected, manifest


def _is_complete_pred(
    pred_path: Path,
    samples: Sequence[Sample],
    expected_prompt_sha: str,
    *,
    expected_exemplar_ids: list[str] | None = None,
) -> bool:
    if not pred_path.exists():
        return False
    rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [str(r.get("sample_id")) for r in rows] != [s.sample_id for s in samples]:
        return False
    if any(r.get("error") is not None or r.get("raw_output") is None for r in rows):
        return False
    if any(r.get("prompt_sha256") != expected_prompt_sha for r in rows):
        return False
    if expected_exemplar_ids is not None:
        if any(r.get("exemplar_ids") != expected_exemplar_ids for r in rows):
            return False
    return True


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


def _infer_with_oom_fallback(
    samples: Sequence[Sample],
    out_jsonl: Path,
    *,
    prompt_mode: str,
    adapter_path: Path | None,
    batch_size: int,
) -> None:
    rows = run_inference(
        samples=samples,
        output_jsonl=out_jsonl,
        prompt_mode=prompt_mode,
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
                prompt_mode=prompt_mode,
                adapter_path=adapter_path,
                batch_size=4,
            )
        if any(r.get("error") is not None for r in rows):
            first_err = next(r.get("error") for r in rows if r.get("error") is not None)
            raise RuntimeError(f"Inference failed on {out_jsonl}: {first_err}")


def _load_pred_rows(pred_path: Path, samples: Sequence[Sample]) -> list[dict[str, Any]]:
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing prediction file: {pred_path}")
    rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [str(r["sample_id"]) for r in rows] != [s.sample_id for s in samples]:
        raise ValueError(f"Sample alignment mismatch in {pred_path}")
    if any(r.get("error") is not None for r in rows):
        raise ValueError(f"Found inference error row(s) in {pred_path}")
    return rows


def _raw_map_from_rows(rows: Sequence[dict[str, Any]]) -> dict[str, str | None]:
    return {str(r["sample_id"]): r.get("raw_output") for r in rows}


def _runtime_stats_from_rows(
    rows: Sequence[dict[str, Any]],
    sample_id_filter: set[str] | None = None,
) -> dict[str, Any]:
    sub = [r for r in rows if sample_id_filter is None or str(r["sample_id"]) in sample_id_filter]
    in_toks = [int(r.get("input_tokens", 0)) for r in sub]
    out_toks = [int(r.get("output_tokens", 0)) for r in sub]
    lats = [float(r.get("latency_sec", 0.0)) for r in sub]
    return {
        "n": len(sub),
        "input_tokens_min": min(in_toks) if in_toks else 0,
        "input_tokens_mean": round(sum(in_toks) / len(in_toks), 2) if in_toks else 0.0,
        "input_tokens_max": max(in_toks) if in_toks else 0,
        "output_tokens_mean": round(sum(out_toks) / len(out_toks), 2) if out_toks else 0.0,
        "latency_sec_mean": round(sum(lats) / len(lats), 4) if lats else 0.0,
    }


def _rate(num: int, den: int) -> dict[str, Any]:
    return {"count": num, "total": den, "rate": round(num / den, 4) if den > 0 else 0.0}


def _six_layer_breakdown(records: Sequence[ScoreRecord]) -> dict[str, Any]:
    main_recs = [r for r in records if r.condition != "double_missing"]
    call_recs = [r for r in main_recs if r.condition == "callable"]
    clar_recs = [r for r in main_recs if r.condition == "missing_arg"]
    return {
        "format_ok_main": _rate(sum(1 for r in main_recs if r.format_ok), len(main_recs)),
        "action_ok_main": _rate(sum(1 for r in main_recs if r.action_ok), len(main_recs)),
        "callable_tool_ok": _rate(sum(1 for r in call_recs if r.tool_ok is True), len(call_recs)),
        "callable_arg_field_ok": _rate(sum(1 for r in call_recs if r.arg_field_ok is True), len(call_recs)),
        "clarify_arg_field_ok": _rate(sum(1 for r in clar_recs if r.arg_field_ok is True), len(clar_recs)),
        "callable_arg_value_ok": _rate(sum(1 for r in call_recs if r.arg_value_ok is True), len(call_recs)),
        "callable_exec_result_ok": _rate(sum(1 for r in call_recs if r.exec_result_ok is True), len(call_recs)),
    }


def _smix_adapter_path(root: Path, cfg_name: str) -> Path:
    if cfg_name == "smix_orig_seed17":
        return root / "runs" / "v2_m2_ablation" / "train_smix_seed17" / "adapter"
    if cfg_name == "smix_orig_seed42":
        return root / "runs" / "v2_m2_ablation" / "train_smix_seed42" / "adapter"
    return root / "runs" / "v2_m2_1_pos" / f"train_{cfg_name}" / "adapter"


def _orig_test_main_pred_path(root: Path, cfg_name: str) -> Path:
    if cfg_name in ("base_normal", "base_strong", "s1_seed17", "s1_seed42", "s2_seed17", "s2_seed42"):
        return root / "runs" / "v1_m4_formal" / "preds" / cfg_name / "test_main.jsonl"
    if cfg_name == "smix_orig_seed17":
        return root / "runs" / "v2_m2_ablation" / "preds" / "smix_seed17" / "test_main.jsonl"
    if cfg_name == "smix_orig_seed42":
        return root / "runs" / "v2_m2_ablation" / "preds" / "smix_seed42" / "test_main.jsonl"
    return root / "runs" / "v2_m2_1_pos" / "exp_c_retrain" / "preds" / cfg_name / "test_main.jsonl"


def _stress_pred_path(root: Path, cfg_name: str, stress_key: str) -> Path:
    if cfg_name in ("base_normal", "base_strong", "s1_seed17", "s1_seed42", "s2_seed17", "s2_seed42"):
        return root / "runs" / "v2_m1_stress" / "preds" / cfg_name / f"{stress_key}.jsonl"
    return root / "runs" / "v2_p0" / "stress_preds" / cfg_name / f"{stress_key}.jsonl"


def _rotation_run_paths(root: Path, run_name: str) -> tuple[Path, Path]:
    """Return (train_summary_path, preds_dir) for each of the 12 rotation runs."""
    if run_name in ("s1_seed17", "s1_seed42", "s2_seed17", "s2_seed42"):
        return (
            root / "runs" / "v1_m4_formal" / f"train_{run_name}" / "train_summary.json",
            root / "runs" / "v1_m4_formal" / "preds" / run_name,
        )
    if run_name.endswith("_seed17"):
        return (
            root / "runs" / "v2_m2_ablation" / f"train_{run_name}" / "train_summary.json",
            root / "runs" / "v2_m2_ablation" / "preds" / run_name,
        )
    return (
        root / "runs" / "v2_p0" / f"train_{run_name}" / "train_summary.json",
        root / "runs" / "v2_p0" / "rot_preds" / run_name,
    )


def _compute_missing_arg_order_stats(
    orig_samples: Sequence[Sample],
    orig_recs: Sequence[ScoreRecord],
    perm_recs_by_key: dict[str, Sequence[ScoreRecord]],
) -> dict[str, Any]:
    """Quantify missing_arg strict pass, fabrication rate, and cross-order flip across [orig, p0, p1, p2]."""
    split_ids = {
        "test_main": {s.sample_id for s in orig_samples if s.condition == "missing_arg"},
        "test_id": {s.sample_id for s in orig_samples if s.split == "test_id" and s.condition == "missing_arg"},
        "test_ood": {s.sample_id for s in orig_samples if s.split == "test_ood" and s.condition == "missing_arg"},
    }
    perm_keys = sorted(perm_recs_by_key.keys())
    orig_map = {r.sample_id: r for r in orig_recs}
    perm_maps = {k: {r.sample_id: r for r in recs} for k, recs in perm_recs_by_key.items()}

    out: dict[str, Any] = {}
    for sp in ("test_main", "test_id", "test_ood"):
        sids = sorted(split_ids[sp])
        orig_pass = sum(1 for sid in sids if orig_map[sid].strict_pass) / len(sids)
        orig_fab = sum(1 for sid in sids if orig_map[sid].fabricated_arg_call) / len(sids)
        perm_pass_rates = {
            k: round(sum(1 for sid in sids if perm_maps[k][sid].strict_pass) / len(sids), 4)
            for k in perm_keys
        }
        perm_fab_rates = {
            k: round(sum(1 for sid in sids if perm_maps[k][sid].fabricated_arg_call) / len(sids), 4)
            for k in perm_keys
        }
        strict_flips = sum(
            1
            for sid in sids
            if len({orig_map[sid].strict_pass, *(perm_maps[k][sid].strict_pass for k in perm_keys)}) > 1
        )
        action_flips = sum(
            1
            for sid in sids
            if len({orig_map[sid].predicted_action, *(perm_maps[k][sid].predicted_action for k in perm_keys)}) > 1
        )
        out[sp] = {
            "total_missing_arg": len(sids),
            "orig_strict_pass_rate": round(orig_pass, 4),
            "orig_fabricated_arg_rate": round(orig_fab, 4),
            "perm_strict_pass_rates": perm_pass_rates,
            "perm_strict_pass_mean": round(sum(perm_pass_rates.values()) / len(perm_keys), 4),
            "perm_fabricated_arg_rates": perm_fab_rates,
            "perm_fabricated_arg_mean": round(sum(perm_fab_rates.values()) / len(perm_keys), 4),
            "strict_flip_vs_orig_count": strict_flips,
            "strict_flip_vs_orig_rate": round(strict_flips / len(sids), 4),
            "action_flip_vs_orig_count": action_flips,
            "action_flip_vs_orig_rate": round(action_flips / len(sids), 4),
        }
    return out


def _variance_decomp_3x2(grid: dict[str, dict[str, float]]) -> dict[str, float]:
    """Decompose 3-rotation x 2-seed rates into between-rotation std, within-rotation seed std, and total std."""
    rots = ("rot0", "rot1", "rot2")
    rot_means = [(grid[r]["seed17"] + grid[r]["seed42"]) / 2.0 for r in rots]
    seed17_mean = sum(grid[r]["seed17"] for r in rots) / 3.0
    seed42_mean = sum(grid[r]["seed42"] for r in rots) / 3.0
    within_vars = [((grid[r]["seed42"] - grid[r]["seed17"]) ** 2) / 2.0 for r in rots]
    all_cells = [grid[r][sd] for r in rots for sd in ("seed17", "seed42")]
    return {
        "grand_mean": round(sum(all_cells) / len(all_cells), 4),
        "between_rotations_std": round(statistics.stdev(rot_means), 4),
        "within_rotation_seed_rms_std": round(math.sqrt(sum(within_vars) / len(within_vars)), 4),
        "between_seeds_mean_diff": round(seed42_mean - seed17_mean, 4),
        "total_cell_std": round(statistics.stdev(all_cells), 4),
    }


def recompute_v2_p0_summary(
    root: Path,
    *,
    n_boot: int = 10000,
    boot_seed: int = 2026305,
) -> dict[str, Any]:
    """Recompute complete deterministic v2-P0 summary purely from frozen data and raw prediction JSONLs."""
    frozen_shas = verify_all_frozen_invariants(root)
    fewshot_manifest_path = root / "data" / "v2" / "p0" / "fewshot_exemplars.json"
    if not fewshot_manifest_path.exists():
        raise FileNotFoundError(f"Missing frozen few-shot manifest: {fewshot_manifest_path}")
    fewshot_manifest_sha = compute_file_sha256(fewshot_manifest_path)

    data_v1 = root / "data" / "v1"
    data_stress = root / "data" / "v2" / "stress"
    data_pos = root / "data" / "v2" / "m2_1_pos"

    dev = load_samples_jsonl(data_v1 / "dev.jsonl")
    test_main = load_samples_jsonl(data_v1 / "test_main.jsonl")
    challenge = load_samples_jsonl(data_v1 / "test_challenge_double_missing.jsonl")
    confirm_v2 = load_samples_jsonl(data_pos / "confirm_v2.jsonl")
    test_id = [s for s in test_main if s.split == "test_id"]
    test_ood = [s for s in test_main if s.split == "test_ood"]
    id_ids = {s.sample_id for s in test_id}
    ood_ids = {s.sample_id for s in test_ood}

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

    def _boot_pair(
        sp: str,
        recs_a: list[list[ScoreRecord]],
        recs_b: list[list[ScoreRecord]],
    ) -> dict[str, Any]:
        if sp == "challenge_double_missing":
            ma = [sample_pass_map(r) for r in recs_a]
            mb = [sample_pass_map(r) for r in recs_b]
            return {
                "sample_swap_block": stratified_paired_cluster_bootstrap(
                    clusters[sp]["sample_swap_block"], ma, mb, n_boot=n_boot, seed=boot_seed
                ),
                "sample_ancestor_merged": stratified_paired_cluster_bootstrap(
                    clusters[sp]["sample_ancestor_merged"], ma, mb, n_boot=n_boot, seed=boot_seed
                ),
            }
        ga = [group_pass_map(r) for r in recs_a]
        gb = [group_pass_map(r) for r in recs_b]
        return {
            "group_swap_block": stratified_paired_cluster_bootstrap(
                clusters[sp]["group_swap_block"], ga, gb, n_boot=n_boot, seed=boot_seed
            ),
            "group_ancestor_merged": stratified_paired_cluster_bootstrap(
                clusters[sp]["group_ancestor_merged"], ga, gb, n_boot=n_boot, seed=boot_seed
            ),
        }

    new_pred_sha256: dict[str, dict[str, str]] = {"fewshot": {}, "rot_seed42": {}, "stress_smix": {}}

    # =========================================================================
    # SECTION 1: FEW-SHOT ANALYSIS
    # =========================================================================
    def _fewshot_pred_path(cfg: str, sp: str) -> Path:
        if cfg in ("base_1.5b_3shot", "base_1.5b_6shot"):
            return root / "runs" / "v2_p0" / "fewshot_preds" / cfg / f"{sp}.jsonl"
        if cfg in ("base_normal", "base_strong"):
            if sp == "confirm_v2":
                return root / "runs" / "v2_p0" / "fewshot_preds" / cfg / "confirm_v2.jsonl"
            return root / "runs" / "v1_m4_formal" / "preds" / cfg / f"{sp}.jsonl"
        if cfg in ("s1_seed17", "s1_seed42", "s2_seed17", "s2_seed42"):
            if sp == "confirm_v2":
                return root / "runs" / "v2_m2_1_pos" / "confirm_v2" / "preds" / cfg / "confirm_v2.jsonl"
            return root / "runs" / "v1_m4_formal" / "preds" / cfg / f"{sp}.jsonl"
        if cfg in ("smix_balanced_seed17", "smix_balanced_seed42"):
            if sp == "confirm_v2":
                return root / "runs" / "v2_m2_1_pos" / "confirm_v2" / "preds" / cfg / "confirm_v2.jsonl"
            return root / "runs" / "v2_m2_1_pos" / "exp_c_retrain" / "preds" / cfg / f"{sp}.jsonl"
        raise ValueError(f"Unknown config in fewshot analysis: {cfg}")

    fs_configs = (
        "base_normal",
        "base_strong",
        "base_1.5b_3shot",
        "base_1.5b_6shot",
        "s1_seed17",
        "s1_seed42",
        "s2_seed17",
        "s2_seed42",
        "smix_balanced_seed17",
        "smix_balanced_seed42",
    )
    fs_records: dict[str, dict[str, list[ScoreRecord]]] = {}
    fs_summaries: dict[str, dict[str, dict[str, Any]]] = {}

    raw_splits = (
        ("dev", dev),
        ("test_main", test_main),
        ("challenge_double_missing", challenge),
        ("confirm_v2", confirm_v2),
    )

    for cfg in fs_configs:
        fs_records[cfg] = {}
        fs_summaries[cfg] = {}
        for sp_name, samp_list in raw_splits:
            p_path = _fewshot_pred_path(cfg, sp_name)
            if p_path.is_relative_to(root / "runs" / "v2_p0"):
                new_pred_sha256["fewshot"][f"{cfg}/{sp_name}"] = compute_file_sha256(p_path)
            rows = _load_pred_rows(p_path, samp_list)
            raw_map = _raw_map_from_rows(rows)
            recs = [score_prediction(s, raw_map[s.sample_id]) for s in samp_list]
            summ = summarize_scores(recs)
            summ["sample_strict_pass"] = _rate(sum(1 for r in recs if r.strict_pass), len(recs))
            summ["six_layer_breakdown"] = _six_layer_breakdown(recs)
            summ["runtime_stats"] = _runtime_stats_from_rows(rows)
            fs_records[cfg][sp_name] = recs
            fs_summaries[cfg][sp_name] = summ

            if sp_name == "test_main":
                for sub_name, sub_ids in (("test_id", id_ids), ("test_ood", ood_ids)):
                    sub_recs = [r for r in recs if r.sample_id in sub_ids]
                    sub_summ = summarize_scores(sub_recs)
                    sub_summ["sample_strict_pass"] = _rate(sum(1 for r in sub_recs if r.strict_pass), len(sub_recs))
                    sub_summ["six_layer_breakdown"] = _six_layer_breakdown(sub_recs)
                    sub_summ["runtime_stats"] = _runtime_stats_from_rows(rows, sub_ids)
                    fs_records[cfg][sub_name] = sub_recs
                    fs_summaries[cfg][sub_name] = sub_summ

    fs_bootstraps: dict[str, dict[str, Any]] = {}
    for sp in ("test_main", "test_id", "test_ood", "confirm_v2"):
        fs_bootstraps[sp] = {
            "3shot_vs_base_normal": _boot_pair(sp, [fs_records["base_normal"][sp]], [fs_records["base_1.5b_3shot"][sp]]),
            "3shot_vs_base_strong": _boot_pair(sp, [fs_records["base_strong"][sp]], [fs_records["base_1.5b_3shot"][sp]]),
            "6shot_vs_base_normal": _boot_pair(sp, [fs_records["base_normal"][sp]], [fs_records["base_1.5b_6shot"][sp]]),
            "6shot_vs_base_strong": _boot_pair(sp, [fs_records["base_strong"][sp]], [fs_records["base_1.5b_6shot"][sp]]),
            "6shot_vs_3shot": _boot_pair(sp, [fs_records["base_1.5b_3shot"][sp]], [fs_records["base_1.5b_6shot"][sp]]),
            "s1_mean_vs_3shot": _boot_pair(
                sp,
                [fs_records["base_1.5b_3shot"][sp]],
                [fs_records["s1_seed17"][sp], fs_records["s1_seed42"][sp]],
            ),
            "s2_mean_vs_3shot": _boot_pair(
                sp,
                [fs_records["base_1.5b_3shot"][sp]],
                [fs_records["s2_seed17"][sp], fs_records["s2_seed42"][sp]],
            ),
            "smix_balanced_mean_vs_3shot": _boot_pair(
                sp,
                [fs_records["base_1.5b_3shot"][sp]],
                [fs_records["smix_balanced_seed17"][sp], fs_records["smix_balanced_seed42"][sp]],
            ),
            "s1_mean_vs_6shot": _boot_pair(
                sp,
                [fs_records["base_1.5b_6shot"][sp]],
                [fs_records["s1_seed17"][sp], fs_records["s1_seed42"][sp]],
            ),
            "s2_mean_vs_6shot": _boot_pair(
                sp,
                [fs_records["base_1.5b_6shot"][sp]],
                [fs_records["s2_seed17"][sp], fs_records["s2_seed42"][sp]],
            ),
            "smix_balanced_mean_vs_6shot": _boot_pair(
                sp,
                [fs_records["base_1.5b_6shot"][sp]],
                [fs_records["smix_balanced_seed17"][sp], fs_records["smix_balanced_seed42"][sp]],
            ),
        }

    fewshot_analysis = {
        "summaries": fs_summaries,
        "bootstraps": fs_bootstraps,
    }

    # =========================================================================
    # SECTION 2: 3 ROTATIONS x 2 SEEDS (12 RUNS) ANALYSIS
    # =========================================================================
    rot_grid_names = (
        ("rot0", "seed17", "s1_seed17", "s2_seed17"),
        ("rot0", "seed42", "s1_seed42", "s2_seed42"),
        ("rot1", "seed17", "s1_rot1_seed17", "s2_rot1_seed17"),
        ("rot1", "seed42", "s1_rot1_seed42", "s2_rot1_seed42"),
        ("rot2", "seed17", "s1_rot2_seed17", "s2_rot2_seed17"),
        ("rot2", "seed42", "s1_rot2_seed42", "s2_rot2_seed42"),
    )
    ab_shas = frozen_shas["v2_ablation"]
    expected_new_data_sha = {
        "s1_rot1_seed42": ab_shas["train_s1_rot1.jsonl"],
        "s2_rot1_seed42": ab_shas["train_s2_rot1.jsonl"],
        "s1_rot2_seed42": ab_shas["train_s1_rot2.jsonl"],
        "s2_rot2_seed42": ab_shas["train_s2_rot2.jsonl"],
    }

    rot_train_summaries: dict[str, dict[str, Any]] = {}
    rot_records: dict[str, dict[str, list[ScoreRecord]]] = {}
    rot_summaries: dict[str, dict[str, dict[str, Any]]] = {}

    all_rot_run_names = [rn for _, _, s1_r, s2_r in rot_grid_names for rn in (s1_r, s2_r)]
    for run_name in all_rot_run_names:
        ts_path, preds_dir = _rotation_run_paths(root, run_name)
        if not ts_path.exists():
            raise FileNotFoundError(f"Missing rotation train_summary: {ts_path}")
        ts = json.loads(ts_path.read_text(encoding="utf-8"))
        if run_name in expected_new_data_sha:
            if ts["data_sha256"] != expected_new_data_sha[run_name]:
                raise AssertionError(f"data_sha256 mismatch on {run_name}")
            if ts["steps_completed"] != 150:
                raise AssertionError(f"Expected 150 steps on {run_name}, got {ts['steps_completed']}")
        rot_train_summaries[run_name] = {k: ts[k] for k in TRAIN_SUMMARY_KEYS}

        rot_records[run_name] = {}
        rot_summaries[run_name] = {}
        for sp_name, samp_list in (("dev", dev), ("test_main", test_main), ("challenge_double_missing", challenge)):
            p_path = preds_dir / f"{sp_name}.jsonl"
            if p_path.is_relative_to(root / "runs" / "v2_p0"):
                new_pred_sha256["rot_seed42"][f"{run_name}/{sp_name}"] = compute_file_sha256(p_path)
            rows = _load_pred_rows(p_path, samp_list)
            raw_map = _raw_map_from_rows(rows)
            recs = [score_prediction(s, raw_map[s.sample_id]) for s in samp_list]
            summ = summarize_scores(recs)
            summ["sample_strict_pass"] = _rate(sum(1 for r in recs if r.strict_pass), len(recs))
            rot_records[run_name][sp_name] = recs
            rot_summaries[run_name][sp_name] = summ
            if sp_name == "test_main":
                for sub_name, sub_ids in (("test_id", id_ids), ("test_ood", ood_ids)):
                    sub_recs = [r for r in recs if r.sample_id in sub_ids]
                    sub_summ = summarize_scores(sub_recs)
                    sub_summ["sample_strict_pass"] = _rate(sum(1 for r in sub_recs if r.strict_pass), len(sub_recs))
                    rot_records[run_name][sub_name] = sub_recs
                    rot_summaries[run_name][sub_name] = sub_summ

    # Assert exact paired token & step budget inside each (rotation, seed) cell
    for rot_k, sd_k, s1_r, s2_r in rot_grid_names:
        tok_s1 = rot_train_summaries[s1_r]["total_supervised_tokens"]
        tok_s2 = rot_train_summaries[s2_r]["total_supervised_tokens"]
        st_s1 = rot_train_summaries[s1_r]["steps_completed"]
        st_s2 = rot_train_summaries[s2_r]["steps_completed"]
        if tok_s1 != tok_s2 or st_s1 != st_s2:
            raise AssertionError(
                f"Budget mismatch in {rot_k}/{sd_k}: S1=({st_s1}, {tok_s1}) vs S2=({st_s2}, {tok_s2})"
            )
    if rot_train_summaries["s1_rot1_seed42"]["total_supervised_tokens"] != 31010:
        raise AssertionError("Expected 31010 supervised tokens for rot1_seed42")
    if rot_train_summaries["s1_rot2_seed42"]["total_supervised_tokens"] != 30905:
        raise AssertionError("Expected 30905 supervised tokens for rot2_seed42")

    rot_splits = ("dev", "test_main", "test_id", "test_ood", "challenge_double_missing")

    def _primary_rate(run_name: str, sp: str) -> float:
        if sp == "challenge_double_missing":
            return float(rot_summaries[run_name][sp]["sample_strict_pass"]["rate"])
        return float(rot_summaries[run_name][sp]["group_strict_pass"]["rate"])

    per_cell: dict[str, dict[str, Any]] = {}
    for rot_k, sd_k, s1_r, s2_r in rot_grid_names:
        cell_key = f"{rot_k}_{sd_k}"
        per_cell[cell_key] = {}
        for sp in rot_splits:
            r_s1 = _primary_rate(s1_r, sp)
            r_s2 = _primary_rate(s2_r, sp)
            entry: dict[str, Any] = {
                "s1_run": s1_r,
                "s2_run": s2_r,
                "s1_rate": r_s1,
                "s2_rate": r_s2,
                "diff_s2_minus_s1": round(r_s2 - r_s1, 4),
            }
            if sp != "dev":
                entry["s2_vs_s1_boot"] = _boot_pair(sp, [rot_records[s1_r][sp]], [rot_records[s2_r][sp]])
            per_cell[cell_key][sp] = entry

    per_rotation_2seed: dict[str, dict[str, Any]] = {}
    for rot_k in ("rot0", "rot1", "rot2"):
        s1_runs = [s1_r for r, _, s1_r, _ in rot_grid_names if r == rot_k]
        s2_runs = [s2_r for r, _, _, s2_r in rot_grid_names if r == rot_k]
        per_rotation_2seed[rot_k] = {}
        for sp in rot_splits:
            m1 = round(sum(_primary_rate(r, sp) for r in s1_runs) / 2.0, 4)
            m2 = round(sum(_primary_rate(r, sp) for r in s2_runs) / 2.0, 4)
            entry = {"s1_mean": m1, "s2_mean": m2, "diff_s2_minus_s1": round(m2 - m1, 4)}
            if sp != "dev":
                entry["s2_vs_s1_boot"] = _boot_pair(
                    sp, [rot_records[r][sp] for r in s1_runs], [rot_records[r][sp] for r in s2_runs]
                )
            per_rotation_2seed[rot_k][sp] = entry

    per_seed_3rot: dict[str, dict[str, Any]] = {}
    for sd_k in ("seed17", "seed42"):
        s1_runs = [s1_r for _, sd, s1_r, _ in rot_grid_names if sd == sd_k]
        s2_runs = [s2_r for _, sd, _, s2_r in rot_grid_names if sd == sd_k]
        per_seed_3rot[sd_k] = {}
        for sp in rot_splits:
            m1 = round(sum(_primary_rate(r, sp) for r in s1_runs) / 3.0, 4)
            m2 = round(sum(_primary_rate(r, sp) for r in s2_runs) / 3.0, 4)
            entry = {"s1_mean": m1, "s2_mean": m2, "diff_s2_minus_s1": round(m2 - m1, 4)}
            if sp != "dev":
                entry["s2_vs_s1_boot"] = _boot_pair(
                    sp, [rot_records[r][sp] for r in s1_runs], [rot_records[r][sp] for r in s2_runs]
                )
            per_seed_3rot[sd_k][sp] = entry

    all_s1_6 = [s1_r for _, _, s1_r, _ in rot_grid_names]
    all_s2_6 = [s2_r for _, _, _, s2_r in rot_grid_names]
    pooled_3x2: dict[str, Any] = {}
    for sp in ("test_main", "test_id", "test_ood", "challenge_double_missing"):
        pooled_3x2[sp] = _boot_pair(
            sp, [rot_records[r][sp] for r in all_s1_6], [rot_records[r][sp] for r in all_s2_6]
        )

    variance_decomp: dict[str, Any] = {}
    for sp in ("test_main", "test_id", "test_ood"):
        g_s1: dict[str, dict[str, float]] = {"rot0": {}, "rot1": {}, "rot2": {}}
        g_s2: dict[str, dict[str, float]] = {"rot0": {}, "rot1": {}, "rot2": {}}
        g_diff: dict[str, dict[str, float]] = {"rot0": {}, "rot1": {}, "rot2": {}}
        for rot_k, sd_k, s1_r, s2_r in rot_grid_names:
            v1 = _primary_rate(s1_r, sp)
            v2 = _primary_rate(s2_r, sp)
            g_s1[rot_k][sd_k] = v1
            g_s2[rot_k][sd_k] = v2
            g_diff[rot_k][sd_k] = round(v2 - v1, 4)
        variance_decomp[sp] = {
            "s1": _variance_decomp_3x2(g_s1),
            "s2": _variance_decomp_3x2(g_s2),
            "diff_s2_minus_s1": _variance_decomp_3x2(g_diff),
        }

    rotation_3x2_analysis = {
        "train_summaries": rot_train_summaries,
        "per_cell": per_cell,
        "per_rotation_2seed": per_rotation_2seed,
        "per_seed_3rot": per_seed_3rot,
        "pooled_3x2": pooled_3x2,
        "variance_decomposition": variance_decomp,
        "methodological_note": (
            "The 3 X/Y/Z role rotations reuse the same 360-request parent pool rather than 3 independent fresh pools. "
            "Cluster bootstrap CIs quantify finite-test-sample uncertainty conditional on these 12 fixed training runs; "
            "cross-rotation and cross-seed variance are reported explicitly alongside the pooled bootstrap."
        ),
    }

    # =========================================================================
    # SECTION 3: 5-RECIPE STRESS SUITE (12 CONFIGS x 5 STRESS SETS)
    # =========================================================================
    stress_samples = {
        s_key: load_samples_jsonl(data_stress / STRESS_FILENAMES[s_key]) for s_key in STRESS_DATASETS
    }
    st_records: dict[str, dict[str, dict[str, list[ScoreRecord]]]] = {}
    st_summaries: dict[str, dict[str, dict[str, Any]]] = {}
    st_order_flip: dict[str, Any] = {}
    st_missing_arg_order: dict[str, Any] = {}

    for cfg in ALL_STRESS_CONFIGS:
        st_records[cfg] = {}
        st_summaries[cfg] = {}

        orig_rows = _load_pred_rows(_orig_test_main_pred_path(root, cfg), test_main)
        orig_raw = _raw_map_from_rows(orig_rows)
        orig_recs = [score_prediction(s, orig_raw[s.sample_id]) for s in test_main]
        orig_sliced = _slice_records_by_split(orig_recs, test_main)
        st_records[cfg]["orig"] = orig_sliced
        st_summaries[cfg]["orig"] = {sp: summarize_scores(recs) for sp, recs in orig_sliced.items()}

        for s_key in STRESS_DATASETS:
            p_path = _stress_pred_path(root, cfg, s_key)
            if p_path.is_relative_to(root / "runs" / "v2_p0"):
                new_pred_sha256["stress_smix"][f"{cfg}/{s_key}"] = compute_file_sha256(p_path)
            s_list = stress_samples[s_key]
            s_rows = _load_pred_rows(p_path, s_list)
            s_raw = _raw_map_from_rows(s_rows)
            s_recs = [score_prediction(s, s_raw[s.sample_id]) for s in s_list]
            sliced = _slice_records_by_split(s_recs, test_main)
            st_records[cfg][s_key] = sliced
            st_summaries[cfg][s_key] = {sp: summarize_scores(recs) for sp, recs in sliced.items()}
            if s_key == "hard_distractor":
                for sp, recs in sliced.items():
                    st_summaries[cfg][s_key][sp]["decoy_diagnostics"] = _compute_decoy_rates(recs)

        st_order_flip[cfg] = _compute_order_flip_stats(
            test_main,
            st_records[cfg]["orig"]["test_main"],
            {pk: st_records[cfg][pk]["test_main"] for pk in ("order_p0", "order_p1", "order_p2")},
        )
        st_missing_arg_order[cfg] = _compute_missing_arg_order_stats(
            test_main,
            st_records[cfg]["orig"]["test_main"],
            {pk: st_records[cfg][pk]["test_main"] for pk in ("order_p0", "order_p1", "order_p2")},
        )

    def _mean_cfgs(cfgs: Sequence[str], fn: Any) -> float:
        vals = [float(fn(c)) for c in cfgs]
        return round(sum(vals) / len(vals), 4)

    recipe_groups: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("base_normal", ("base_normal",)),
        ("base_strong", ("base_strong",)),
        ("s1_mean", ("s1_seed17", "s1_seed42")),
        ("s2_mean", ("s2_seed17", "s2_seed42")),
        ("smix_orig_mean", ("smix_orig_seed17", "smix_orig_seed42")),
        ("smix_posonly_mean", ("smix_posonly_seed17", "smix_posonly_seed42")),
        ("smix_balanced_mean", ("smix_balanced_seed17", "smix_balanced_seed42")),
    )
    recipe_map = dict(recipe_groups)

    st_recipe_means: dict[str, Any] = {}
    for rcp_name, cfgs in recipe_groups:
        st_recipe_means[rcp_name] = {}
        for sp in ("test_main", "test_id", "test_ood"):
            orig_r = _mean_cfgs(cfgs, lambda c: st_summaries[c]["orig"][sp]["group_strict_pass"]["rate"])
            anon_r = _mean_cfgs(cfgs, lambda c: st_summaries[c]["anon_tools"][sp]["group_strict_pass"]["rate"])
            hard_r = _mean_cfgs(cfgs, lambda c: st_summaries[c]["hard_distractor"][sp]["group_strict_pass"]["rate"])
            st_recipe_means[rcp_name][sp] = {
                "orig_group_pass_rate": orig_r,
                "anon_group_pass_rate": anon_r,
                "tool_name_drop": round(orig_r - anon_r, 4),
                "anon_wrong_tool_call_rate": _mean_cfgs(
                    cfgs,
                    lambda c: st_summaries[c]["anon_tools"][sp]["diagnostics"]["wrong_tool_call_on_missing_tool"]["rate"],
                ),
                "order_perm_group_pass_mean": _mean_cfgs(
                    cfgs, lambda c: st_order_flip[c][sp]["perm_group_pass_mean"]
                ),
                "group_order_flip_vs_orig_rate": _mean_cfgs(
                    cfgs, lambda c: st_order_flip[c][sp]["group_order_flip_vs_orig_rate"]
                ),
                "sample_action_tool_flip_vs_orig_rate": _mean_cfgs(
                    cfgs, lambda c: st_order_flip[c][sp]["sample_action_tool_flip_vs_orig_rate"]
                ),
                "missing_arg_order_flip_rate": _mean_cfgs(
                    cfgs, lambda c: st_missing_arg_order[c][sp]["strict_flip_vs_orig_rate"]
                ),
                "missing_arg_order_perm_pass_mean": _mean_cfgs(
                    cfgs, lambda c: st_missing_arg_order[c][sp]["perm_strict_pass_mean"]
                ),
                "missing_arg_order_perm_fab_mean": _mean_cfgs(
                    cfgs, lambda c: st_missing_arg_order[c][sp]["perm_fabricated_arg_mean"]
                ),
                "hard_group_pass_rate": hard_r,
                "hard_drop_vs_orig": round(orig_r - hard_r, 4),
                "hard_missing_tool_wrong_call_rate": _mean_cfgs(
                    cfgs, lambda c: st_summaries[c]["hard_distractor"][sp]["decoy_diagnostics"]["missing_tool_wrong_call_rate"]
                ),
                "hard_missing_tool_decoy_call_rate": _mean_cfgs(
                    cfgs, lambda c: st_summaries[c]["hard_distractor"][sp]["decoy_diagnostics"]["missing_tool_decoy_call_rate"]
                ),
                "hard_callable_decoy_call_rate": _mean_cfgs(
                    cfgs, lambda c: st_summaries[c]["hard_distractor"][sp]["decoy_diagnostics"]["callable_decoy_call_rate"]
                ),
            }

    st_bootstraps: dict[str, dict[str, Any]] = {}
    sft_recipes = ("s1_mean", "s2_mean", "smix_orig_mean", "smix_posonly_mean", "smix_balanced_mean")
    for s_key in ("anon_tools", "hard_distractor"):
        st_bootstraps[s_key] = {}
        for sp in ("test_main", "test_id", "test_ood"):
            b_sp: dict[str, Any] = {}
            for rcp in sft_recipes:
                cfgs = recipe_map[rcp]
                b_sp[f"{rcp}_stress_minus_orig"] = _boot_pair(
                    sp,
                    [st_records[c]["orig"][sp] for c in cfgs],
                    [st_records[c][s_key][sp] for c in cfgs],
                )
            for base_rcp in ("s1_mean", "s2_mean", "smix_orig_mean", "smix_posonly_mean"):
                b_sp[f"smix_balanced_vs_{base_rcp}"] = _boot_pair(
                    sp,
                    [st_records[c][s_key][sp] for c in recipe_map[base_rcp]],
                    [st_records[c][s_key][sp] for c in recipe_map["smix_balanced_mean"]],
                )
            b_sp["smix_posonly_vs_smix_orig"] = _boot_pair(
                sp,
                [st_records[c][s_key][sp] for c in recipe_map["smix_orig_mean"]],
                [st_records[c][s_key][sp] for c in recipe_map["smix_posonly_mean"]],
            )
            st_bootstraps[s_key][sp] = b_sp

    stress_5recipe_analysis = {
        "summaries": st_summaries,
        "order_flip": st_order_flip,
        "missing_arg_order_stats": st_missing_arg_order,
        "recipe_means": st_recipe_means,
        "bootstraps": st_bootstraps,
    }

    return {
        "schema_version": "v2_p0_summary_1.0",
        "boot_config": {"n_boot": n_boot, "boot_seed": boot_seed},
        "frozen_data_sha256": frozen_shas,
        "fewshot_exemplars_sha256": fewshot_manifest_sha,
        "new_pred_sha256": new_pred_sha256,
        "fewshot_analysis": fewshot_analysis,
        "rotation_3x2_analysis": rotation_3x2_analysis,
        "stress_5recipe_analysis": stress_5recipe_analysis,
    }


def _print_headline_tables(summary: dict[str, Any]) -> None:
    print("\n=== v2-P0 Part 1: Few-Shot vs Base & SFT (test_main / test_id / test_ood / confirm_v2) ===")
    fs_s = summary["fewshot_analysis"]["summaries"]
    for cfg in (
        "base_normal",
        "base_strong",
        "base_1.5b_3shot",
        "base_1.5b_6shot",
        "s1_seed17",
        "s1_seed42",
        "s2_seed17",
        "s2_seed42",
        "smix_balanced_seed17",
        "smix_balanced_seed42",
    ):
        tm = fs_s[cfg]["test_main"]
        tid = fs_s[cfg]["test_id"]
        tood = fs_s[cfg]["test_ood"]
        cfv2 = fs_s[cfg]["confirm_v2"]
        print(
            f"  {cfg:22s} | main={tm['group_strict_pass']['rate']*100:5.2f}% "
            f"(call={tm['condition_pass']['callable']['strict']['rate']*100:5.1f}%, "
            f"marg={tm['condition_pass']['missing_arg']['strict']['rate']*100:5.1f}%, "
            f"mtool={tm['condition_pass']['missing_tool']['strict']['rate']*100:5.1f}%) | "
            f"id={tid['group_strict_pass']['rate']*100:5.2f}% | "
            f"ood={tood['group_strict_pass']['rate']*100:5.2f}% | "
            f"cfv2={cfv2['group_strict_pass']['rate']*100:5.2f}% | "
            f"tok_mean={tm['runtime_stats']['input_tokens_mean']:6.1f}"
        )

    print("\n=== v2-P0 Part 2: 3 Rotations x 2 Seeds (12 Runs) S2 - S1 ===")
    rot = summary["rotation_3x2_analysis"]
    for rot_k in ("rot0", "rot1", "rot2"):
        r2 = rot["per_rotation_2seed"][rot_k]
        print(
            f"  {rot_k} (2-seed mean) | "
            f"main: S1={r2['test_main']['s1_mean']*100:5.2f}% S2={r2['test_main']['s2_mean']*100:5.2f}% ({r2['test_main']['diff_s2_minus_s1']*100:+5.2f}pt) | "
            f"id: S1={r2['test_id']['s1_mean']*100:5.2f}% S2={r2['test_id']['s2_mean']*100:5.2f}% ({r2['test_id']['diff_s2_minus_s1']*100:+5.2f}pt) | "
            f"ood: S1={r2['test_ood']['s1_mean']*100:5.2f}% S2={r2['test_ood']['s2_mean']*100:5.2f}% ({r2['test_ood']['diff_s2_minus_s1']*100:+5.2f}pt)"
        )
    for sp in ("test_main", "test_id", "test_ood"):
        p_blk = rot["pooled_3x2"][sp]["group_swap_block"]
        p_anc = rot["pooled_3x2"][sp]["group_ancestor_merged"]
        vd = rot["variance_decomposition"][sp]["diff_s2_minus_s1"]
        print(
            f"  POOLED 3x2 {sp:9s} | S1={p_blk['point_a']*100:5.2f}% S2={p_blk['point_b']*100:5.2f}% | "
            f"diff={p_blk['diff_b_minus_a']*100:+5.2f}pt | "
            f"blk95=[{p_blk['ci95_low']*100:+5.2f}, {p_blk['ci95_high']*100:+5.2f}] | "
            f"anc95=[{p_anc['ci95_low']*100:+5.2f}, {p_anc['ci95_high']*100:+5.2f}] | "
            f"rot_std={vd['between_rotations_std']*100:4.2f} seed_std={vd['within_rotation_seed_rms_std']*100:4.2f}"
        )

    print("\n=== v2-P0 Part 3: 5-Recipe Stress Suite (test_main, 2-Seed Means) ===")
    rm = summary["stress_5recipe_analysis"]["recipe_means"]
    for rcp in ("base_normal", "base_strong", "s1_mean", "s2_mean", "smix_orig_mean", "smix_posonly_mean", "smix_balanced_mean"):
        m = rm[rcp]["test_main"]
        print(
            f"  {rcp:20s} | orig={m['orig_group_pass_rate']*100:5.2f}% | "
            f"anon={m['anon_group_pass_rate']*100:5.2f}% (drop={m['tool_name_drop']*100:+5.2f}pt) | "
            f"order={m['order_perm_group_pass_mean']*100:5.2f}% (g_flip={m['group_order_flip_vs_orig_rate']*100:5.2f}%, marg_flip={m['missing_arg_order_flip_rate']*100:5.2f}%) | "
            f"hard={m['hard_group_pass_rate']*100:5.2f}% (decoy={m['hard_missing_tool_decoy_call_rate']*100:5.2f}%)"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run or verify ToolFit v2-P0 stage.")
    parser.add_argument("--phase", choices=("build", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--fewshot-batch-size", type=int, default=4)
    args = parser.parse_args()

    runs_root = REPO_ROOT / "runs" / "v2_p0"
    summary_path = runs_root / "v2_p0_summary.json"

    if args.verify:
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing summary json: {summary_path}")
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        recomputed = recompute_v2_p0_summary(REPO_ROOT)
        if saved != recomputed:
            raise AssertionError("v2_p0_summary.json does not match fresh raw-JSONL recomputation!")
        print("[OK] v2-P0 verify passed: all frozen hashes, 12 rotation runs, few-shot, and 5-recipe stress match raw JSONLs.")
        return 0

    selected_exemplars, fs_manifest = build_and_freeze_fewshot_exemplars(
        REPO_ROOT, force_rebuild=args.force_rebuild
    )
    print("[OK] Built/verified data/v2/p0/fewshot_exemplars.json:")
    for shot_label in ("3shot", "6shot"):
        ids = [e["sample_id"] for e in fs_manifest["exemplars"][shot_label]]
        t_audit = fs_manifest["token_length_audit"][shot_label]
        max_all = max(int(v["max"]) for v in t_audit.values())
        print(f"  - {shot_label}: {ids} | leakage=0 | max_tokens={max_all} <= {MAX_FEWSHOT_CONTEXT_TOKENS}")

    if args.phase == "build":
        return 0

    prompt_sha = compute_prompt_sha256()
    data_v1 = REPO_ROOT / "data" / "v1"
    data_ab = REPO_ROOT / "data" / "v2" / "ablation"
    data_stress = REPO_ROOT / "data" / "v2" / "stress"
    data_pos = REPO_ROOT / "data" / "v2" / "m2_1_pos"

    dev = load_samples_jsonl(data_v1 / "dev.jsonl")
    test_main = load_samples_jsonl(data_v1 / "test_main.jsonl")
    challenge = load_samples_jsonl(data_v1 / "test_challenge_double_missing.jsonl")
    confirm_v2 = load_samples_jsonl(data_pos / "confirm_v2.jsonl")

    # -------------------------------------------------------------------------
    # Part 1: Few-shot (3-shot & 6-shot) on 4 splits + Base normal/strong on confirm_v2
    # -------------------------------------------------------------------------
    fs_eval_splits = (
        ("dev", dev),
        ("test_main", test_main),
        ("challenge_double_missing", challenge),
        ("confirm_v2", confirm_v2),
    )
    fs_preds_root = runs_root / "fewshot_preds"
    for shot_label, cfg_name in (("3shot", "base_1.5b_3shot"), ("6shot", "base_1.5b_6shot")):
        exs = selected_exemplars[shot_label]
        ex_ids = [e.sample_id for e in exs]
        for sp_name, samp_list in fs_eval_splits:
            out_jsonl = fs_preds_root / cfg_name / f"{sp_name}.jsonl"
            if args.resume and _is_complete_pred(
                out_jsonl, samp_list, prompt_sha, expected_exemplar_ids=ex_ids
            ):
                print(f"[SKIP] Few-shot {cfg_name} / {sp_name} (complete)")
                continue
            print(f"[RUN ] Few-shot {cfg_name} / {sp_name} (n={len(samp_list)}, bs={args.fewshot_batch_size})")
            run_fewshot_inference(
                samp_list,
                exs,
                out_jsonl,
                shot_label=shot_label,
                batch_size=args.fewshot_batch_size,
                max_context_tokens=MAX_FEWSHOT_CONTEXT_TOKENS,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    for base_cfg, pmode in (("base_normal", "normal"), ("base_strong", "strong")):
        out_jsonl = fs_preds_root / base_cfg / "confirm_v2.jsonl"
        if args.resume and _is_complete_pred(out_jsonl, confirm_v2, prompt_sha):
            print(f"[SKIP] Base {base_cfg} / confirm_v2 (complete)")
            continue
        print(f"[RUN ] Base {base_cfg} / confirm_v2 (n={len(confirm_v2)}, bs={args.batch_size})")
        _infer_with_oom_fallback(
            confirm_v2,
            out_jsonl,
            prompt_mode=pmode,
            adapter_path=None,
            batch_size=args.batch_size,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Part 2: 4 Seed=42 Rotation LoRA Trainings + Evals
    # -------------------------------------------------------------------------
    train_cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / "train_v1.yaml")
    ab_manifest = json.loads((data_ab / "manifest.json").read_text(encoding="utf-8"))

    for run_name, fname, seed, exp_toks in ROT_SEED42_SPECS:
        data_path = data_ab / fname
        train_samples = load_samples_jsonl(data_path)
        data_sha = ab_manifest["files"][fname]["sha256"]
        expected_steps = (len(train_samples) // train_cfg.effective_batch_size) * train_cfg.epochs
        train_dir = runs_root / f"train_{run_name}"
        if args.resume and _is_complete_train(train_dir, data_sha, expected_steps, prompt_sha):
            print(f"[SKIP] Train {run_name} (complete, steps={expected_steps})")
            continue
        print(f"[TRAIN] {run_name} (file={fname}, n={len(train_samples)}, seed={seed}, steps={expected_steps})")
        train_summary = train_lora_run(
            train_samples=train_samples,
            output_dir=train_dir,
            train_cfg=train_cfg,
            seed=seed,
            data_sha256=data_sha,
            save_adapter=True,
        )
        if train_summary["total_supervised_tokens"] != exp_toks:
            raise AssertionError(
                f"Unexpected supervised token count on {run_name}: "
                f"{train_summary['total_supervised_tokens']} != {exp_toks}"
            )
        prov_path = train_dir / "provenance.json"
        with prov_path.open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(_git_provenance(REPO_ROOT, data_path), fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rot_eval_splits = (
        ("dev", dev),
        ("test_main", test_main),
        ("challenge_double_missing", challenge),
    )
    rot_preds_root = runs_root / "rot_preds"
    for run_name, _, _, _ in ROT_SEED42_SPECS:
        adapter_dir = runs_root / f"train_{run_name}" / "adapter"
        for sp_name, samp_list in rot_eval_splits:
            out_jsonl = rot_preds_root / run_name / f"{sp_name}.jsonl"
            if args.resume and _is_complete_pred(out_jsonl, samp_list, prompt_sha):
                print(f"[SKIP] Eval {run_name} / {sp_name} (complete)")
                continue
            print(f"[EVAL ] {run_name} / {sp_name} (n={len(samp_list)}, bs={args.batch_size})")
            _infer_with_oom_fallback(
                samp_list,
                out_jsonl,
                prompt_mode="normal",
                adapter_path=adapter_dir,
                batch_size=args.batch_size,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Part 3: 6 Existing S-Mix Adapters x 5 Frozen Stress Sets
    # -------------------------------------------------------------------------
    stress_sets = {
        s_key: load_samples_jsonl(data_stress / STRESS_FILENAMES[s_key]) for s_key in STRESS_DATASETS
    }
    stress_preds_root = runs_root / "stress_preds"
    for cfg_name in SMIX_STRESS_MODELS:
        adapter_dir = _smix_adapter_path(REPO_ROOT, cfg_name)
        if not adapter_dir.exists():
            raise FileNotFoundError(f"Missing S-Mix adapter for {cfg_name}: {adapter_dir}")
        for s_key in STRESS_DATASETS:
            s_samples = stress_sets[s_key]
            out_jsonl = stress_preds_root / cfg_name / f"{s_key}.jsonl"
            if args.resume and _is_complete_pred(out_jsonl, s_samples, prompt_sha):
                print(f"[SKIP] Stress {cfg_name} / {s_key} (complete)")
                continue
            print(f"[STRESS] {cfg_name} / {s_key} (n={len(s_samples)}, bs={args.batch_size})")
            _infer_with_oom_fallback(
                s_samples,
                out_jsonl,
                prompt_mode="normal",
                adapter_path=adapter_dir,
                batch_size=args.batch_size,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Part 4: Recompute deterministic summary & print headline tables
    # -------------------------------------------------------------------------
    summary = recompute_v2_p0_summary(REPO_ROOT)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"[OK] Wrote {summary_path}")
    _print_headline_tables(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
