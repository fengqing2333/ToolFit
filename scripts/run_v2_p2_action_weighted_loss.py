"""Run and verify ToolFit v2-P2: decision-token weighted SFT cross-entropy & data-bias interaction study."""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import subprocess
from typing import Any, Sequence

import torch

from toolfit.bias_curve import (
    compute_position_asymmetry_and_action_flips,
    score_action_margins_multi_split,
)
from toolfit.infer import run_inference
from toolfit.position_study import (
    analyze_position_intervention,
    summarize_action_margin_positions,
)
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
from toolfit.train import TrainConfig, train_lora_run

REPO_ROOT = Path(__file__).resolve().parents[1]

SCREEN_MODES: tuple[str, ...] = ("full_action", "first_divergent", "length_norm_action")
SCREEN_WEIGHTS: tuple[float, ...] = (2.0, 4.0, 8.0)
MODE_TIEBREAK_RANK: dict[str, int] = {
    "first_divergent": 3,
    "length_norm_action": 2,
    "full_action": 1,
}

DATASETS: dict[str, str] = {
    "smix_orig": "data/v2/ablation/train_smix.jsonl",
    "smix_posonly": "data/v2/m2_1_pos/train_smix_posonly.jsonl",
    "smix_balanced": "data/v2/m2_1_pos/train_smix_balanced.jsonl",
}

SEEDS: tuple[int, ...] = (17, 42)


def method_tag(mode: str, weight: float) -> str:
    w_str = str(int(weight)) if float(weight).is_integer() else str(weight).replace(".", "p")
    return f"{mode}_w{w_str}"


def verify_all_prior_frozen_invariants(root: Path) -> dict[str, Any]:
    """Verify all historical frozen manifests (v1, v2/stress, v2/ablation, v2/m2_1_pos, v2/p0, v2/p1)."""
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
    if not p0_path.exists():
        raise FileNotFoundError(f"Missing frozen P0 manifest: {p0_path}")
    out["v2_p0"] = {"fewshot_exemplars.json": compute_file_sha256(p0_path)}
    return out


def _git_provenance(root: Path, data_path: Path, mode: str, weight: float) -> dict[str, Any]:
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
        "train_py_sha256": compute_file_sha256(root / "src" / "toolfit" / "train.py"),
        "prompts_py_sha256": compute_file_sha256(root / "src" / "toolfit" / "prompts.py"),
        "train_cfg_sha256": compute_file_sha256(root / "configs" / "train_v1.yaml"),
        "model_cfg_sha256": compute_file_sha256(root / "configs" / "model_v1.yaml"),
        "prompt_cfg_sha256": compute_file_sha256(root / "configs" / "prompts_v1.yaml"),
        "train_data_relpath": data_path.relative_to(root).as_posix(),
        "train_data_sha256": compute_file_sha256(data_path),
        "action_weight_mode": mode,
        "action_loss_weight": weight,
    }


def _is_complete_train(
    train_dir: Path,
    expected_data_sha: str,
    expected_steps: int,
    expected_prompt_sha: str,
    expected_mode: str,
    expected_weight: float,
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
        and summary.get("action_weight_mode") == expected_mode
        and float(summary.get("action_loss_weight", -1.0)) == float(expected_weight)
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


def _extract_train_telemetry(ts: dict[str, Any], *, mode_fallback: str = "uniform", w_fallback: float = 1.0) -> dict[str, Any]:
    return {
        "seed": ts["seed"],
        "action_weight_mode": ts.get("action_weight_mode", mode_fallback),
        "action_loss_weight": float(ts.get("action_loss_weight", w_fallback)),
        "train_samples": ts["train_samples"],
        "steps_completed": ts["steps_completed"],
        "total_supervised_tokens": ts["total_supervised_tokens"],
        "total_effective_weight_sum": ts.get("total_effective_weight_sum", float(ts["total_supervised_tokens"])),
        "lora_b_l2_norm": ts.get("lora_b_l2_norm"),
        "peak_vram_mib": ts["peak_vram_mib"],
        "total_time_sec": ts["total_time_sec"],
        "initial_loss": ts["initial_loss"],
        "final_loss": ts["final_loss"],
        "initial_weighted_loss": ts.get("initial_weighted_loss", ts["initial_loss"]),
        "final_weighted_loss": ts.get("final_weighted_loss", ts["final_loss"]),
        "initial_action_loss": ts["initial_action_loss"],
        "final_action_loss": ts["final_action_loss"],
        "initial_first_action_loss": ts.get("initial_first_action_loss"),
        "final_first_action_loss": ts.get("final_first_action_loss"),
        "initial_non_action_loss": ts.get("initial_non_action_loss"),
        "final_non_action_loss": ts.get("final_non_action_loss"),
        "mean_action_weight_share": ts.get("mean_action_weight_share"),
        "mean_grad_norm": ts.get("mean_grad_norm"),
        "max_grad_norm_observed": ts.get("max_grad_norm_observed"),
        "adapter_sha256": ts["adapter_sha256"],
        "data_sha256": ts["data_sha256"],
    }


def _evaluate_dev_screening(
    root: Path,
    dev: Sequence[Sample],
    dev_pos_map: dict[str, list[Sample]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute Dev-only screening metrics for uniform + 9 weighted candidates and apply frozen rubric."""
    screen_root = root / "runs" / "v2_p2" / "screen"
    rows: list[dict[str, Any]] = []

    candidates: list[tuple[str, str, float, Path, Path]] = [
        (
            "uniform_w1",
            "uniform",
            1.0,
            root / "runs" / "v2_m2_1_pos" / "train_smix_balanced_seed17" / "train_summary.json",
            root / "runs" / "v2_m2_1_pos" / "exp_c_retrain" / "preds" / "smix_balanced_seed17",
        )
    ]
    for mode in SCREEN_MODES:
        for w in SCREEN_WEIGHTS:
            mtag = method_tag(mode, w)
            candidates.append(
                (
                    mtag,
                    mode,
                    w,
                    screen_root / f"train_{mtag}_seed17" / "train_summary.json",
                    screen_root / "preds" / f"{mtag}_seed17",
                )
            )

    for mtag, mode, w, ts_path, pred_dir in candidates:
        ts = json.loads(ts_path.read_text(encoding="utf-8"))
        dev_raw = _load_pred_raw_map(pred_dir / "dev.jsonl", dev)
        dev_recs = [score_prediction(s, dev_raw[s.sample_id]) for s in dev]
        dev_summ = summarize_scores(dev_recs)

        pos_ma_rates: dict[str, float] = {}
        for k in range(1, 5):
            pk = f"pos_{k}"
            p_raw = _load_pred_raw_map(pred_dir / f"dev_pos_{k}.jsonl", dev_pos_map[pk])
            p_recs = [score_prediction(s, p_raw[s.sample_id]) for s in dev_pos_map[pk] if s.condition == "missing_arg"]
            pos_ma_rates[pk] = round(sum(1 for r in p_recs if r.strict_pass) / len(p_recs), 4)

        rows.append(
            {
                "method": mtag,
                "mode": mode,
                "weight": w,
                "dev_group_strict_pass": dev_summ["group_strict_pass"]["rate"],
                "dev_callable_strict_pass": dev_summ["condition_pass"]["callable"]["strict"]["rate"],
                "dev_missing_arg_strict_pass": dev_summ["condition_pass"]["missing_arg"]["strict"]["rate"],
                "dev_missing_tool_strict_pass": dev_summ["condition_pass"]["missing_tool"]["strict"]["rate"],
                "dev_format_valid_rate": dev_summ["diagnostics"]["main_format_valid"]["rate"],
                "dev_fabricated_arg_rate": dev_summ["diagnostics"]["fabricated_arg_call_on_missing_arg"]["rate"],
                "dev_pos_missing_arg_strict": pos_ma_rates,
                "dev_pos14_missing_arg_mean": round(sum(pos_ma_rates.values()) / 4.0, 4),
                "train_telemetry": _extract_train_telemetry(ts, mode_fallback=mode, w_fallback=w),
            }
        )

    # Pre-frozen deterministic selection rule (Dev-only, zero test-set access!)
    def _rank_key_within_mode(r: dict[str, Any]) -> tuple[float, float, float, float, float]:
        return (
            float(r["dev_group_strict_pass"]),
            float(r["dev_pos14_missing_arg_mean"]),
            float(r["dev_callable_strict_pass"]),
            float(r["dev_format_valid_rate"]),
            -float(r["weight"]),
        )

    per_mode_winners: dict[str, dict[str, Any]] = {}
    for mode in SCREEN_MODES:
        mode_rows = [r for r in rows if r["mode"] == mode]
        best = max(mode_rows, key=_rank_key_within_mode)
        per_mode_winners[mode] = best

    ranked_modes = sorted(
        SCREEN_MODES,
        key=lambda m: (
            *_rank_key_within_mode(per_mode_winners[m]),
            MODE_TIEBREAK_RANK[m],
        ),
        reverse=True,
    )
    top2 = [
        {"method": per_mode_winners[m]["method"], "mode": m, "weight": per_mode_winners[m]["weight"]}
        for m in ranked_modes[:2]
    ]
    top2_tags = {x["method"] for x in top2}
    include_high_w_probe = "full_action_w8" not in top2_tags

    decision = {
        "schema_version": "v2_p2_dev_screening_decision_1.0",
        "selection_dataset": "smix_balanced_seed17",
        "selection_splits": ["dev", "dev_pos_1", "dev_pos_2", "dev_pos_3", "dev_pos_4"],
        "rubric": (
            "Lexicographic Dev-only ranking: (1) dev_group_strict_pass, (2) dev_pos14_missing_arg_mean, "
            "(3) dev_callable_strict_pass, (4) dev_format_valid_rate, (5) -weight (parsimony); "
            "cross-mode tie-break prefers first_divergent > length_norm_action > full_action."
        ),
        "per_mode_winners": {
            m: {"method": per_mode_winners[m]["method"], "mode": m, "weight": per_mode_winners[m]["weight"]}
            for m in SCREEN_MODES
        },
        "top2_formal_methods": top2,
        "high_weight_stress_probe": {
            "included_separately": include_high_w_probe,
            "method": "full_action_w8",
            "mode": "full_action",
            "weight": 8.0,
            "datasets": ["smix_orig", "smix_balanced"] if include_high_w_probe else [],
        },
    }
    return rows, decision


def _build_formal_cell_plan(decision: dict[str, Any]) -> list[tuple[str, str, str, float, int]]:
    """Return ordered list of (dataset_key, method_label, mode, weight, seed) for Phase B weighted runs."""
    plan: list[tuple[str, str, str, float, int]] = []
    seen: set[tuple[str, str, int]] = set()
    for item in decision["top2_formal_methods"]:
        for ds in ("smix_orig", "smix_posonly", "smix_balanced"):
            for sd in SEEDS:
                key = (ds, item["method"], sd)
                if key not in seen:
                    seen.add(key)
                    plan.append((ds, item["method"], item["mode"], float(item["weight"]), sd))
    probe = decision["high_weight_stress_probe"]
    if probe["included_separately"]:
        for ds in probe["datasets"]:
            for sd in SEEDS:
                key = (ds, probe["method"], sd)
                if key not in seen:
                    seen.add(key)
                    plan.append((ds, probe["method"], probe["mode"], float(probe["weight"]), sd))
    return plan


def _formal_train_dir(root: Path, ds: str, mtag: str, sd: int) -> Path:
    """Reuse Phase A screen adapter for (smix_balanced, mtag, seed=17), otherwise formal train dir."""
    if ds == "smix_balanced" and sd == 17:
        return root / "runs" / "v2_p2" / "screen" / f"train_{mtag}_seed17"
    return root / "runs" / "v2_p2" / "formal" / f"train_{ds}_{mtag}_seed{sd}"


def _uniform_baseline_paths(root: Path, ds: str, sd: int) -> dict[str, Path]:
    if ds == "smix_orig":
        return {
            "train_summary": root / "runs" / "v2_m2_ablation" / f"train_smix_seed{sd}" / "train_summary.json",
            "natural_dir": root / "runs" / "v2_m2_ablation" / "preds" / f"smix_seed{sd}",
            "pos_dir": root / "runs" / "v2_m2_1_pos" / "exp_a_intervention" / "preds" / f"smix_orig_seed{sd}",
            "confirm_v2": root / "runs" / "v2_m2_1_pos" / "confirm_v2" / "preds" / f"smix_orig_seed{sd}" / "confirm_v2.jsonl",
            "margins_dir": root / "runs" / "v2_m2_1_pos" / "margins" / f"smix_orig_seed{sd}",
        }
    cfg = f"{ds}_seed{sd}"
    base = root / "runs" / "v2_m2_1_pos"
    return {
        "train_summary": base / f"train_{cfg}" / "train_summary.json",
        "natural_dir": base / "exp_c_retrain" / "preds" / cfg,
        "pos_dir": base / "exp_c_retrain" / "preds" / cfg,
        "confirm_v2": base / "confirm_v2" / "preds" / cfg / "confirm_v2.jsonl",
        "margins_dir": base / "margins" / cfg,
    }


def _rate(num: int, den: int) -> dict[str, Any]:
    return {"count": num, "total": den, "rate": round(num / den, 4) if den > 0 else 0.0}


def recompute_v2_p2_summary(
    root: Path,
    *,
    n_boot: int = 10000,
    boot_seed: int = 2026325,
) -> dict[str, Any]:
    """Recompute deterministic v2-P2 summary purely from frozen data and raw JSONLs."""
    prior_shas = verify_all_prior_frozen_invariants(root)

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

    dev_pos_map = {
        f"pos_{k}": load_samples_jsonl(data_pos / f"dev_pos_{k}.jsonl") for k in range(1, 5)
    }
    test_pos_map = {
        f"pos_{k}": load_samples_jsonl(data_pos / f"test_main_pos_{k}.jsonl") for k in range(1, 5)
    }
    orig_ma = [s for s in test_main if s.condition == "missing_arg"]

    screen_rows, recomputed_decision = _evaluate_dev_screening(root, dev, dev_pos_map)
    decision_path = root / "runs" / "v2_p2" / "dev_screening_decision.json"
    if not decision_path.exists():
        raise FileNotFoundError(f"Missing frozen screening decision: {decision_path}")
    saved_decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if saved_decision != recomputed_decision:
        raise AssertionError("dev_screening_decision.json does not match recomputed Dev screening!")

    formal_plan = _build_formal_cell_plan(recomputed_decision)
    formal_root = root / "runs" / "v2_p2" / "formal"

    # Collect all cells: uniform_w1 (3 datasets x 2 seeds) + formal weighted cells
    all_cells: list[tuple[str, str, str, float, int]] = []
    for ds in ("smix_orig", "smix_posonly", "smix_balanced"):
        for sd in SEEDS:
            all_cells.append((ds, "uniform_w1", "uniform", 1.0, sd))
    all_cells.extend(formal_plan)

    train_summaries: dict[str, dict[str, Any]] = {}
    natural_records: dict[str, dict[str, list[ScoreRecord]]] = {}
    natural_summaries: dict[str, dict[str, dict[str, Any]]] = {}
    pos_raw_by_run: dict[str, dict[str, dict[str, str | None]]] = {}
    margins_by_run_pos: dict[str, dict[str, list[dict[str, Any]]]] = {}
    new_pred_sha256: dict[str, dict[str, str]] = {}
    new_margin_sha256: dict[str, dict[str, str]] = {}

    for ds, mtag, mode, w, sd in all_cells:
        run_key = f"{ds}__{mtag}__seed{sd}"
        if mtag == "uniform_w1":
            paths = _uniform_baseline_paths(root, ds, sd)
            ts = json.loads(paths["train_summary"].read_text(encoding="utf-8"))
            train_summaries[run_key] = _extract_train_telemetry(ts, mode_fallback="uniform", w_fallback=1.0)
        else:
            t_dir = _formal_train_dir(root, ds, mtag, sd)
            ts = json.loads((t_dir / "train_summary.json").read_text(encoding="utf-8"))
            if ts["steps_completed"] != 150 or ts["total_supervised_tokens"] != 30875:
                raise AssertionError(f"Budget mismatch on {run_key}: {ts['steps_completed']}, {ts['total_supervised_tokens']}")
            if (ts.get("lora_b_l2_norm") or 0.0) <= 0.0:
                raise AssertionError(f"Zero LoRA update on {run_key}")
            train_summaries[run_key] = _extract_train_telemetry(ts, mode_fallback=mode, w_fallback=w)
            pred_run_dir = formal_root / "preds" / f"{ds}_{mtag}_seed{sd}"
            paths = {
                "natural_dir": pred_run_dir,
                "pos_dir": pred_run_dir,
                "confirm_v2": pred_run_dir / "confirm_v2.jsonl",
                "margins_dir": formal_root / "margins" / f"{ds}_{mtag}_seed{sd}",
            }

        natural_records[run_key] = {}
        natural_summaries[run_key] = {}
        for sp_name, samp_list, p_path in (
            ("dev", dev, paths["natural_dir"] / "dev.jsonl"),
            ("test_main", test_main, paths["natural_dir"] / "test_main.jsonl"),
            ("challenge_double_missing", challenge, paths["natural_dir"] / "challenge_double_missing.jsonl"),
            ("confirm_v2", confirm_v2, paths["confirm_v2"]),
        ):
            if p_path.is_relative_to(root / "runs" / "v2_p2"):
                new_pred_sha256.setdefault(run_key, {})[sp_name] = compute_file_sha256(p_path)
            raw_map = _load_pred_raw_map(p_path, samp_list)
            recs = [score_prediction(s, raw_map[s.sample_id]) for s in samp_list]
            summ = summarize_scores(recs)
            summ["sample_strict_pass"] = _rate(sum(1 for r in recs if r.strict_pass), len(recs))
            natural_records[run_key][sp_name] = recs
            natural_summaries[run_key][sp_name] = summ
            if sp_name == "test_main":
                for sub_name, sub_ids in (("test_id", id_ids), ("test_ood", ood_ids)):
                    sub_recs = [r for r in recs if r.sample_id in sub_ids]
                    sub_summ = summarize_scores(sub_recs)
                    sub_summ["sample_strict_pass"] = _rate(
                        sum(1 for r in sub_recs if r.strict_pass), len(sub_recs)
                    )
                    natural_records[run_key][sub_name] = sub_recs
                    natural_summaries[run_key][sub_name] = sub_summ

        pos_raw_by_run[run_key] = {}
        margins_by_run_pos[run_key] = {}
        for k in range(1, 5):
            pk = f"pos_{k}"
            p_path = paths["pos_dir"] / f"test_main_pos_{k}.jsonl"
            if p_path.is_relative_to(root / "runs" / "v2_p2"):
                new_pred_sha256.setdefault(run_key, {})[f"test_main_{pk}"] = compute_file_sha256(p_path)
            pos_raw_by_run[run_key][pk] = _load_pred_raw_map(p_path, test_pos_map[pk])

            m_path = paths["margins_dir"] / f"test_main_pos_{k}_missing_arg.jsonl"
            if m_path.is_relative_to(root / "runs" / "v2_p2"):
                new_margin_sha256.setdefault(run_key, {})[pk] = compute_file_sha256(m_path)
            ma_samps = [s for s in test_pos_map[pk] if s.condition == "missing_arg"]
            margins_by_run_pos[run_key][pk] = _load_margin_rows(m_path, ma_samps)

    pos_intervention = analyze_position_intervention(
        test_main,
        test_pos_map,
        pos_raw_by_run,
        epistemic_label="post_hoc_mechanistic_diagnostic",
        n_boot=n_boot,
        boot_seed=boot_seed,
    )
    asym_and_flips = compute_position_asymmetry_and_action_flips(
        test_main, test_pos_map, pos_raw_by_run
    )
    action_margins = summarize_action_margin_positions(
        orig_ma,
        margins_by_run_pos,
        pos_raw_by_run,
        test_pos_map,
        n_boot=n_boot,
        boot_seed=boot_seed + 1,
    )

    # Summarize 2-seed cells into clean interaction table
    def _one_cell_metrics(run_key: str) -> dict[str, Any]:
        tm = natural_summaries[run_key]["test_main"]
        pi_ma = pos_intervention["per_model"][run_key]["missing_arg"]
        fl_ma = asym_and_flips[run_key]["missing_arg"]
        mg = action_margins[run_key]
        ts = train_summaries[run_key]
        return {
            "dev_group_strict": natural_summaries[run_key]["dev"]["group_strict_pass"]["rate"],
            "test_main_group_strict": tm["group_strict_pass"]["rate"],
            "test_id_group_strict": natural_summaries[run_key]["test_id"]["group_strict_pass"]["rate"],
            "test_ood_group_strict": natural_summaries[run_key]["test_ood"]["group_strict_pass"]["rate"],
            "confirm_v2_group_strict": natural_summaries[run_key]["confirm_v2"]["group_strict_pass"]["rate"],
            "challenge_sample_strict": natural_summaries[run_key]["challenge_double_missing"]["sample_strict_pass"]["rate"],
            "callable_strict_main": tm["condition_pass"]["callable"]["strict"]["rate"],
            "missing_arg_strict_main": tm["condition_pass"]["missing_arg"]["strict"]["rate"],
            "missing_tool_strict_main": tm["condition_pass"]["missing_tool"]["strict"]["rate"],
            "format_valid_main": tm["diagnostics"]["main_format_valid"]["rate"],
            "fabricated_arg_rate_main": tm["diagnostics"]["fabricated_arg_call_on_missing_arg"]["rate"],
            "pos_missing_arg_strict": {
                f"pos_{k}": pi_ma["per_position"][f"pos_{k}"]["strict_pass_rate"] for k in range(1, 5)
            },
            "odd_13_minus_even_24": fl_ma["odd_13_minus_even_24"],
            "strict_flip_rate": fl_ma["strict_flip_rate"],
            "strict_action_flip_rate": fl_ma["strict_action_flip_rate"],
            "margin_seq_by_pos": {
                f"pos_{k}": mg["per_position"][f"pos_{k}"]["margin_seq_mean"] for k in range(1, 5)
            },
            "margin_uncov_minus_cov": mg["uncovered_minus_covered_margin_diff"],
            "margin_sign_flip_rate": mg["margin_sign_flip_rate"],
            "final_loss": ts["final_loss"],
            "final_weighted_loss": ts["final_weighted_loss"],
            "final_action_loss": ts["final_action_loss"],
            "final_non_action_loss": ts["final_non_action_loss"],
            "mean_action_weight_share": ts["mean_action_weight_share"],
            "max_grad_norm_observed": ts["max_grad_norm_observed"],
        }

    def _avg_two(d1: dict[str, Any], d2: dict[str, Any]) -> dict[str, Any]:
        out_d: dict[str, Any] = {}
        for k, v1 in d1.items():
            v2 = d2[k]
            if isinstance(v1, dict):
                out_d[k] = _avg_two(v1, v2)
            elif v1 is None or v2 is None:
                out_d[k] = None
            else:
                out_d[k] = round((float(v1) + float(v2)) / 2.0, 4)
        return out_d

    ordered_pairs: list[tuple[str, str, str, float]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for ds, mtag, mode, w, _ in all_cells:
        if (ds, mtag) not in seen_pairs:
            seen_pairs.add((ds, mtag))
            ordered_pairs.append((ds, mtag, mode, w))

    interaction_table: list[dict[str, Any]] = []
    for ds, mtag, mode, w in ordered_pairs:
        m17 = _one_cell_metrics(f"{ds}__{mtag}__seed17")
        m42 = _one_cell_metrics(f"{ds}__{mtag}__seed42")
        interaction_table.append(
            {
                "dataset": ds,
                "method": mtag,
                "mode": mode,
                "weight": w,
                "mean_2seed": _avg_two(m17, m42),
                "seed17": m17,
                "seed42": m42,
            }
        )

    # Paired 10k cluster bootstraps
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

    def _boot_pair(sp: str, keys_a: list[str], keys_b: list[str]) -> dict[str, Any]:
        if sp == "challenge_double_missing":
            ma = [sample_pass_map(natural_records[k][sp]) for k in keys_a]
            mb = [sample_pass_map(natural_records[k][sp]) for k in keys_b]
            return {
                "sample_swap_block": stratified_paired_cluster_bootstrap(
                    clusters[sp]["sample_swap_block"], ma, mb, n_boot=n_boot, seed=boot_seed
                ),
                "sample_ancestor_merged": stratified_paired_cluster_bootstrap(
                    clusters[sp]["sample_ancestor_merged"], ma, mb, n_boot=n_boot, seed=boot_seed
                ),
            }
        ga = [group_pass_map(natural_records[k][sp]) for k in keys_a]
        gb = [group_pass_map(natural_records[k][sp]) for k in keys_b]
        return {
            "group_swap_block": stratified_paired_cluster_bootstrap(
                clusters[sp]["group_swap_block"], ga, gb, n_boot=n_boot, seed=boot_seed
            ),
            "group_ancestor_merged": stratified_paired_cluster_bootstrap(
                clusters[sp]["group_ancestor_merged"], ga, gb, n_boot=n_boot, seed=boot_seed
            ),
        }

    paired_bootstraps: dict[str, dict[str, Any]] = {}
    for sp in ("test_main", "test_id", "test_ood", "confirm_v2", "challenge_double_missing"):
        b_sp: dict[str, Any] = {}
        for ds, mtag, _, _ in ordered_pairs:
            if mtag == "uniform_w1":
                continue
            b_sp[f"{ds}__{mtag}_vs_uniform"] = _boot_pair(
                sp,
                [f"{ds}__uniform_w1__seed17", f"{ds}__uniform_w1__seed42"],
                [f"{ds}__{mtag}__seed17", f"{ds}__{mtag}__seed42"],
            )
            if ds == "smix_orig":
                b_sp[f"smix_posonly_uniform_vs_smix_orig_{mtag}"] = _boot_pair(
                    sp,
                    [f"smix_orig__{mtag}__seed17", f"smix_orig__{mtag}__seed42"],
                    ["smix_posonly__uniform_w1__seed17", "smix_posonly__uniform_w1__seed42"],
                )
                b_sp[f"smix_balanced_uniform_vs_smix_orig_{mtag}"] = _boot_pair(
                    sp,
                    [f"smix_orig__{mtag}__seed17", f"smix_orig__{mtag}__seed42"],
                    ["smix_balanced__uniform_w1__seed17", "smix_balanced__uniform_w1__seed42"],
                )
        paired_bootstraps[sp] = b_sp

    return {
        "schema_version": "v2_p2_action_weighted_loss_summary_1.0",
        "boot_config": {"n_boot": n_boot, "boot_seed": boot_seed},
        "prior_frozen_sha256": prior_shas,
        "new_pred_sha256": new_pred_sha256,
        "new_margin_sha256": new_margin_sha256,
        "dev_screening": {
            "rows": screen_rows,
            "decision": recomputed_decision,
        },
        "train_summaries": train_summaries,
        "natural_eval": natural_summaries,
        "position_intervention": pos_intervention,
        "asymmetry_and_action_flips": asym_and_flips,
        "action_margins": action_margins,
        "interaction_table": interaction_table,
        "paired_bootstraps": paired_bootstraps,
        "budget_distinction_note": (
            "All runs share identical total_supervised_tokens=30,875, steps_completed=150, effective_batch_size=12, "
            "and identical training data/seeds. However, action-weighted cross-entropy alters the optimization "
            "objective (weighted_loss, total_effective_weight_sum, and action_weight_share), shifting gradient "
            "budget from format/argument tokens onto decision tokens; token-count equality must not be conflated "
            "with identical loss weighting."
        ),
    }


def _print_summary_tables(summary: dict[str, Any]) -> None:
    print("\n=== v2-P2 Phase A: Dev-Only Screening (S-Mix-Balanced, seed=17) ===")
    for r in summary["dev_screening"]["rows"]:
        t = r["train_telemetry"]
        sh = t["mean_action_weight_share"]
        sh_str = f"{sh*100:5.1f}%" if sh is not None else "  n/a "
        print(
            f"  {r['method']:22s} | dev_grp={r['dev_group_strict_pass']*100:5.2f}% | "
            f"dev_pos14_ma={r['dev_pos14_missing_arg_mean']*100:5.2f}% | "
            f"call={r['dev_callable_strict_pass']*100:5.1f}% | fmt={r['dev_format_valid_rate']*100:5.1f}% | "
            f"act_share={sh_str} | loss={t['final_loss']:.5f}"
        )
    dec = summary["dev_screening"]["decision"]
    print(f"  [FROZEN TOP-2]: {[x['method'] for x in dec['top2_formal_methods']]} | high_w_probe={dec['high_weight_stress_probe']['included_separately']}")

    print("\n=== v2-P2 Phase B: Formal Interaction Matrix (2-Seed Means, test_main + pos_1..4 + Margin) ===")
    for r in summary["interaction_table"]:
        m = r["mean_2seed"]
        pm = m["pos_missing_arg_strict"]
        mg = m["margin_seq_by_pos"]
        print(
            f"  {r['dataset']:13s} | {r['method']:21s} | main={m['test_main_group_strict']*100:5.2f}% "
            f"(id={m['test_id_group_strict']*100:5.1f}%, ood={m['test_ood_group_strict']*100:5.1f}%, cfv2={m['confirm_v2_group_strict']*100:5.1f}%) | "
            f"call={m['callable_strict_main']*100:5.1f}% fab={m['fabricated_arg_rate_main']*100:4.1f}% | "
            f"pos=[{pm['pos_1']*100:4.1f},{pm['pos_2']*100:4.1f},{pm['pos_3']*100:4.1f},{pm['pos_4']*100:4.1f}] | "
            f"13-24={m['odd_13_minus_even_24']*100:+5.1f}pt | mg1={mg['pos_1']:+5.2f} sf={m['margin_sign_flip_rate']*100:4.1f}%"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run or verify ToolFit v2-P2 action-weighted SFT study.")
    parser.add_argument("--phase", choices=("screen", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--margin-batch-size", type=int, default=4)
    args = parser.parse_args()

    runs_root = REPO_ROOT / "runs" / "v2_p2"
    summary_path = runs_root / "v2_p2_summary.json"

    if args.verify:
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing summary json: {summary_path}")
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        recomputed = recompute_v2_p2_summary(REPO_ROOT)
        if saved != recomputed:
            raise AssertionError("v2_p2_summary.json does not match fresh raw-JSONL recomputation!")
        print("[OK] v2-P2 verify passed: frozen hashes, Dev screening decision, and full interaction matrix match raw JSONLs.")
        return 0

    verify_all_prior_frozen_invariants(REPO_ROOT)
    base_train_cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / "train_v1.yaml")
    prompt_sha = compute_prompt_sha256()

    data_v1 = REPO_ROOT / "data" / "v1"
    data_pos = REPO_ROOT / "data" / "v2" / "m2_1_pos"
    dev = load_samples_jsonl(data_v1 / "dev.jsonl")
    dev_pos_map = {
        f"pos_{k}": load_samples_jsonl(data_pos / f"dev_pos_{k}.jsonl") for k in range(1, 5)
    }

    # -------------------------------------------------------------------------
    # Phase A: Dev-Only Screening on S-Mix-Balanced (seed=17, 9 runs)
    # -------------------------------------------------------------------------
    screen_root = runs_root / "screen"
    bal_path = REPO_ROOT / DATASETS["smix_balanced"]
    bal_samples = load_samples_jsonl(bal_path)
    bal_sha = compute_file_sha256(bal_path)

    for mode in SCREEN_MODES:
        for w in SCREEN_WEIGHTS:
            mtag = method_tag(mode, w)
            t_dir = screen_root / f"train_{mtag}_seed17"
            cfg = replace(base_train_cfg, action_weight_mode=mode, action_loss_weight=w)
            if args.resume and _is_complete_train(t_dir, bal_sha, 150, prompt_sha, mode, w):
                print(f"[SKIP] Screen Train {mtag} seed=17 (complete)")
            else:
                print(f"[TRAIN] Screen {mtag} (smix_balanced, seed=17, mode={mode}, w={w})")
                ts = train_lora_run(
                    train_samples=bal_samples,
                    output_dir=t_dir,
                    train_cfg=cfg,
                    seed=17,
                    data_sha256=bal_sha,
                    save_adapter=True,
                )
                if ts["total_supervised_tokens"] != 30875 or ts["steps_completed"] != 150:
                    raise AssertionError(f"Budget mismatch on screen {mtag}: {ts}")
                prov_path = t_dir / "provenance.json"
                with prov_path.open("w", encoding="utf-8", newline="\n") as fh:
                    json.dump(_git_provenance(REPO_ROOT, bal_path, mode, w), fh, ensure_ascii=False, indent=2)
                    fh.write("\n")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            adapter_dir = t_dir / "adapter"
            pred_dir = screen_root / "preds" / f"{mtag}_seed17"
            for sp_name, samp_list in (
                ("dev", dev),
                ("dev_pos_1", dev_pos_map["pos_1"]),
                ("dev_pos_2", dev_pos_map["pos_2"]),
                ("dev_pos_3", dev_pos_map["pos_3"]),
                ("dev_pos_4", dev_pos_map["pos_4"]),
            ):
                out_jsonl = pred_dir / f"{sp_name}.jsonl"
                if args.resume and _is_complete_pred(out_jsonl, samp_list, prompt_sha):
                    print(f"[SKIP] Screen Eval {mtag} / {sp_name} (complete)")
                    continue
                print(f"[EVAL ] Screen {mtag} / {sp_name} (n={len(samp_list)}, bs={args.batch_size})")
                _infer_with_oom_fallback(
                    samp_list, out_jsonl, adapter_path=adapter_dir, batch_size=args.batch_size
                )
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    screen_rows, decision = _evaluate_dev_screening(REPO_ROOT, dev, dev_pos_map)
    runs_root.mkdir(parents=True, exist_ok=True)
    decision_path = runs_root / "dev_screening_decision.json"
    with decision_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(decision, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"[OK] Froze Dev screening decision -> {decision_path}")
    print(f"     Top-2 formal methods: {[x['method'] for x in decision['top2_formal_methods']]}")
    print(f"     High-weight probe separately included: {decision['high_weight_stress_probe']['included_separately']}")

    if args.phase == "screen":
        return 0

    # -------------------------------------------------------------------------
    # Phase B: Formal Interaction Matrix (S-Mix-Original / PosOnly / Balanced x 2 seeds)
    # -------------------------------------------------------------------------
    formal_plan = _build_formal_cell_plan(decision)
    formal_root = runs_root / "formal"
    ds_samples = {ds: load_samples_jsonl(REPO_ROOT / rel) for ds, rel in DATASETS.items()}
    ds_shas = {ds: compute_file_sha256(REPO_ROOT / rel) for ds, rel in DATASETS.items()}

    for ds, mtag, mode, w, sd in formal_plan:
        t_dir = _formal_train_dir(REPO_ROOT, ds, mtag, sd)
        data_path = REPO_ROOT / DATASETS[ds]
        cfg = replace(base_train_cfg, action_weight_mode=mode, action_loss_weight=w)
        if args.resume and _is_complete_train(t_dir, ds_shas[ds], 150, prompt_sha, mode, w):
            print(f"[SKIP] Formal Train {ds} / {mtag} / seed={sd} (complete)")
            continue
        print(f"[TRAIN] Formal {ds} / {mtag} / seed={sd} (mode={mode}, w={w})")
        ts = train_lora_run(
            train_samples=ds_samples[ds],
            output_dir=t_dir,
            train_cfg=cfg,
            seed=sd,
            data_sha256=ds_shas[ds],
            save_adapter=True,
        )
        if ts["total_supervised_tokens"] != 30875 or ts["steps_completed"] != 150:
            raise AssertionError(f"Budget mismatch on formal {ds}/{mtag}/seed{sd}: {ts}")
        prov_path = t_dir / "provenance.json"
        with prov_path.open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(_git_provenance(REPO_ROOT, data_path, mode, w), fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    test_main = load_samples_jsonl(data_v1 / "test_main.jsonl")
    challenge = load_samples_jsonl(data_v1 / "test_challenge_double_missing.jsonl")
    confirm_v2 = load_samples_jsonl(data_pos / "confirm_v2.jsonl")
    test_pos_list = [
        (f"test_main_pos_{k}", load_samples_jsonl(data_pos / f"test_main_pos_{k}.jsonl"))
        for k in range(1, 5)
    ]
    eval_splits = (
        ("dev", dev),
        ("test_main", test_main),
        ("challenge_double_missing", challenge),
        ("confirm_v2", confirm_v2),
        *test_pos_list,
    )
    ma_splits_by_pos = {
        f"pos_{k}": [s for s in load_samples_jsonl(data_pos / f"test_main_pos_{k}.jsonl") if s.condition == "missing_arg"]
        for k in range(1, 5)
    }

    for ds, mtag, mode, w, sd in formal_plan:
        run_tag = f"{ds}_{mtag}_seed{sd}"
        adapter_dir = _formal_train_dir(REPO_ROOT, ds, mtag, sd) / "adapter"
        pred_dir = formal_root / "preds" / run_tag
        for sp_name, samp_list in eval_splits:
            out_jsonl = pred_dir / f"{sp_name}.jsonl"
            if args.resume and _is_complete_pred(out_jsonl, samp_list, prompt_sha):
                print(f"[SKIP] Formal Eval {run_tag} / {sp_name} (complete)")
                continue
            print(f"[EVAL ] Formal {run_tag} / {sp_name} (n={len(samp_list)}, bs={args.batch_size})")
            _infer_with_oom_fallback(
                samp_list, out_jsonl, adapter_path=adapter_dir, batch_size=args.batch_size
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        margin_dir = formal_root / "margins" / run_tag
        todo_splits: dict[str, list[Sample]] = {}
        todo_paths: dict[str, Path] = {}
        for k in range(1, 5):
            pk = f"pos_{k}"
            out_m = margin_dir / f"test_main_pos_{k}_missing_arg.jsonl"
            if args.resume and _is_complete_margin(out_m, ma_splits_by_pos[pk]):
                print(f"[SKIP] Formal Margin {run_tag} / {pk} (complete)")
                continue
            todo_splits[pk] = ma_splits_by_pos[pk]
            todo_paths[pk] = out_m
        if todo_splits:
            print(f"[MARGIN] Formal {run_tag} / {list(todo_splits.keys())} (single-load, bs={args.margin_batch_size})")
            score_action_margins_multi_split(
                todo_splits,
                todo_paths,
                adapter_path=adapter_dir,
                prompt_mode="normal",
                batch_size=args.margin_batch_size,
            )

    summary = recompute_v2_p2_summary(REPO_ROOT)
    with summary_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"[OK] Wrote {summary_path}")
    _print_summary_tables(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
