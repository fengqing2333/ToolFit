"""Run formal v1-M4 clean-slate LoRA trainings and full aligned inference."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Sequence

import torch
import yaml

from toolfit.baselines import (
    predict_lexical_matcher,
    predict_request_only_rule,
    predict_tools_only_rule,
)
from toolfit.infer import run_inference
from toolfit.prompts import compute_prompt_sha256
from toolfit.schema import Sample, compute_file_sha256, load_samples_jsonl
from toolfit.scorer import score_prediction, summarize_scores
from toolfit.train import TrainConfig, train_lora_run

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "v1"
RUN_ROOT = REPO_ROOT / "runs" / "v1_m4_formal"


def _archive_failed_dir(path: Path) -> None:
    if path.exists():
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = path.parent / f"failed_{path.name}_{ts}"
        shutil.move(str(path), str(dest))


def _is_completed_train_run(run_dir: Path, expected_steps: int) -> bool:
    summary_path = run_dir / "train_summary.json"
    adapter_path = run_dir / "adapter" / "adapter_model.safetensors"
    steps_path = run_dir / "train_steps.jsonl"
    if not (summary_path.exists() and adapter_path.exists() and steps_path.exists()):
        return False
    try:
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)
        return int(summary.get("steps_completed", -1)) == expected_steps
    except Exception:  # noqa: BLE001
        return False


def _is_completed_pred_jsonl(pred_path: Path, expected_samples: Sequence[Sample]) -> bool:
    if not pred_path.exists():
        return False
    try:
        rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except Exception:  # noqa: BLE001
        return False
    if len(rows) != len(expected_samples):
        return False
    expected_ids = [s.sample_id for s in expected_samples]
    actual_ids = [r.get("sample_id") for r in rows]
    if actual_ids != expected_ids:
        return False
    return all(r.get("error") is None for r in rows)


def _run_rule_predictions(
    samples: Sequence[Sample],
    predictor: Callable[[Sample], str],
    baseline_name: str,
    output_jsonl: Path,
) -> list[dict[str, Any]]:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for s in samples:
        t0 = time.perf_counter()
        raw = predictor(s)
        elapsed = round(time.perf_counter() - t0, 6)
        rows.append(
            {
                "sample_id": s.sample_id,
                "group_id": s.group_id,
                "swap_block_id": s.swap_block_id,
                "domain": s.domain,
                "condition": s.condition,
                "prompt_mode": "rule",
                "prompt_sha256": None,
                "model_id": baseline_name,
                "revision": None,
                "adapter_path": None,
                "raw_output": raw,
                "input_tokens": 0,
                "output_tokens": 0,
                "latency_sec": elapsed,
                "error": None,
            }
        )
    with output_jsonl.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def _load_step_valid_tokens(run_dir: Path) -> list[int]:
    steps_path = run_dir / "train_steps.jsonl"
    rows = [json.loads(line) for line in steps_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [int(r["valid_tokens"]) for r in rows]


def _score_jsonl(samples: Sequence[Sample], pred_jsonl: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in pred_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    row_map = {r["sample_id"]: r for r in rows}
    recs = [
        score_prediction(s, row_map[s.sample_id]["raw_output"] if s.sample_id in row_map else None)
        for s in samples
    ]
    return summarize_scores(recs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v1-M4 formal experiments")
    parser.add_argument("--resume", action="store_true", help="Resume completed runs/predictions")
    parser.add_argument("--batch-size", type=int, default=8, help="Inference batch size")
    args = parser.parse_args()

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    train_cfg = TrainConfig.from_yaml()
    with (REPO_ROOT / train_cfg.model_config).open("r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    train_s1 = load_samples_jsonl(DATA_DIR / "train_s1.jsonl")
    train_s2 = load_samples_jsonl(DATA_DIR / "train_s2.jsonl")
    s1_sha = compute_file_sha256(DATA_DIR / "train_s1.jsonl")
    s2_sha = compute_file_sha256(DATA_DIR / "train_s2.jsonl")

    dev_samples = load_samples_jsonl(DATA_DIR / "dev.jsonl")
    test_main = load_samples_jsonl(DATA_DIR / "test_main.jsonl")
    test_chal = load_samples_jsonl(DATA_DIR / "test_challenge_double_missing.jsonl")
    test_id = [s for s in test_main if s.split == "test_id"]
    test_ood = [s for s in test_main if s.split == "test_ood"]

    expected_steps = (len(train_s1) // train_cfg.effective_batch_size) * train_cfg.epochs
    train_specs = [
        ("s1_seed17", train_s1, s1_sha, 17),
        ("s1_seed42", train_s1, s1_sha, 42),
        ("s2_seed17", train_s2, s2_sha, 17),
        ("s2_seed42", train_s2, s2_sha, 42),
    ]

    train_summaries: dict[str, Any] = {}
    for run_name, samples, data_sha, seed in train_specs:
        run_dir = RUN_ROOT / f"train_{run_name}"
        if args.resume and _is_completed_train_run(run_dir, expected_steps):
            print(f"[RESUME] Skipping completed training: {run_name}")
            train_summaries[run_name] = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
            continue
        if run_dir.exists():
            _archive_failed_dir(run_dir)
        print(f"[TRAIN] Starting clean-slate LoRA run: {run_name} (seed={seed}, steps={expected_steps})")
        try:
            summary = train_lora_run(
                train_samples=samples,
                output_dir=run_dir,
                train_cfg=train_cfg,
                seed=seed,
                data_sha256=data_sha,
                save_adapter=True,
            )
            train_summaries[run_name] = summary
            print(
                f"[TRAIN DONE] {run_name}: loss {summary['initial_loss']}->{summary['final_loss']} "
                f"| action_loss {summary['initial_action_loss']}->{summary['final_action_loss']} "
                f"| time={summary['total_time_sec']}s | peak_vram={summary['peak_vram_mib']} MiB"
            )
        except Exception:
            _archive_failed_dir(run_dir)
            raise

    # Verify paired token alignment between S1 and S2 for each seed.
    for seed in train_cfg.seeds:
        k1, k2 = f"s1_seed{seed}", f"s2_seed{seed}"
        if train_summaries[k1]["total_supervised_tokens"] != train_summaries[k2]["total_supervised_tokens"]:
            raise AssertionError(
                f"Total supervised token mismatch for seed {seed}: "
                f"{train_summaries[k1]['total_supervised_tokens']} vs {train_summaries[k2]['total_supervised_tokens']}"
            )
        toks1 = _load_step_valid_tokens(RUN_ROOT / f"train_{k1}")
        toks2 = _load_step_valid_tokens(RUN_ROOT / f"train_{k2}")
        if toks1 != toks2:
            raise AssertionError(f"Per-step valid_tokens mismatch between {k1} and {k2}")

    # Full aligned inference across all 6 neural configs + 3 rule baselines.
    eval_splits: dict[str, Sequence[Sample]] = {
        "dev": dev_samples,
        "test_main": test_main,
        "challenge_double_missing": test_chal,
    }
    neural_configs: list[tuple[str, str, Path | None]] = [
        ("base_normal", "normal", None),
        ("base_strong", "strong", None),
        ("s1_seed17", "normal", RUN_ROOT / "train_s1_seed17" / "adapter"),
        ("s1_seed42", "normal", RUN_ROOT / "train_s1_seed42" / "adapter"),
        ("s2_seed17", "normal", RUN_ROOT / "train_s2_seed17" / "adapter"),
        ("s2_seed42", "normal", RUN_ROOT / "train_s2_seed42" / "adapter"),
    ]
    rule_configs: list[tuple[str, Callable[[Sample], str]]] = [
        ("request_only_rule", predict_request_only_rule),
        ("tools_only_rule", predict_tools_only_rule),
        ("lexical_matcher", predict_lexical_matcher),
    ]

    pred_files_meta: dict[str, dict[str, Any]] = {}
    scores: dict[str, dict[str, Any]] = {}

    for cfg_name, prompt_mode, adapter_path in neural_configs:
        pred_files_meta[cfg_name] = {}
        for split_name, split_samples in eval_splits.items():
            out_jsonl = RUN_ROOT / "preds" / cfg_name / f"{split_name}.jsonl"
            if args.resume and _is_completed_pred_jsonl(out_jsonl, split_samples):
                print(f"[RESUME] Skipping completed preds: {cfg_name}/{split_name}")
            else:
                if out_jsonl.exists():
                    _archive_failed_dir(out_jsonl)
                bs = args.batch_size
                print(f"[INFER] {cfg_name} on {split_name} ({len(split_samples)} rows, bs={bs})")
                rows = run_inference(
                    split_samples,
                    output_jsonl=out_jsonl,
                    prompt_mode=prompt_mode,
                    adapter_path=adapter_path,
                    batch_size=bs,
                )
                if any(r.get("error") is not None for r in rows) and bs > 2:
                    _archive_failed_dir(out_jsonl)
                    torch.cuda.empty_cache()
                    print(f"[INFER RETRY] {cfg_name} on {split_name} with bs=2")
                    rows = run_inference(
                        split_samples,
                        output_jsonl=out_jsonl,
                        prompt_mode=prompt_mode,
                        adapter_path=adapter_path,
                        batch_size=2,
                    )
                if any(r.get("error") is not None for r in rows):
                    raise RuntimeError(f"Inference errors remain in {cfg_name}/{split_name}")

            pred_files_meta[cfg_name][split_name] = {
                "path": str(out_jsonl.relative_to(REPO_ROOT)).replace("\\", "/"),
                "sha256": compute_file_sha256(out_jsonl),
                "rows": len(split_samples),
            }

    for r_name, r_fn in rule_configs:
        pred_files_meta[r_name] = {}
        for split_name, split_samples in eval_splits.items():
            out_jsonl = RUN_ROOT / "preds" / r_name / f"{split_name}.jsonl"
            _run_rule_predictions(split_samples, r_fn, r_name, out_jsonl)
            pred_files_meta[r_name][split_name] = {
                "path": str(out_jsonl.relative_to(REPO_ROOT)).replace("\\", "/"),
                "sha256": compute_file_sha256(out_jsonl),
                "rows": len(split_samples),
            }

    all_config_names = [c[0] for c in neural_configs] + [r[0] for r in rule_configs]
    for cfg_name in all_config_names:
        scores[cfg_name] = {
            "dev": _score_jsonl(dev_samples, RUN_ROOT / "preds" / cfg_name / "dev.jsonl"),
            "test_main": _score_jsonl(test_main, RUN_ROOT / "preds" / cfg_name / "test_main.jsonl"),
            "test_id": _score_jsonl(test_id, RUN_ROOT / "preds" / cfg_name / "test_main.jsonl"),
            "test_ood": _score_jsonl(test_ood, RUN_ROOT / "preds" / cfg_name / "test_main.jsonl"),
            "challenge_double_missing": _score_jsonl(
                test_chal, RUN_ROOT / "preds" / cfg_name / "challenge_double_missing.jsonl"
            ),
        }

    manifest = {
        "experiment_stage": "v1_m4_formal",
        "model_id": model_cfg["model_id"],
        "revision": model_cfg["revision"],
        "prompt_sha256": compute_prompt_sha256(),
        "train_config": train_cfg.to_dict(),
        "data_sha256": {
            "train_s1.jsonl": s1_sha,
            "train_s2.jsonl": s2_sha,
            "dev.jsonl": compute_file_sha256(DATA_DIR / "dev.jsonl"),
            "test_main.jsonl": compute_file_sha256(DATA_DIR / "test_main.jsonl"),
            "test_challenge_double_missing.jsonl": compute_file_sha256(
                DATA_DIR / "test_challenge_double_missing.jsonl"
            ),
        },
        "train_summaries": train_summaries,
        "prediction_files": pred_files_meta,
        "scores": scores,
    }
    manifest_path = RUN_ROOT / "m4_manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("\n=== v1-M4 Formal Experiment Summary (Group Strict Pass / Double-Missing Strict) ===")
    for cfg_name in all_config_names:
        sc = scores[cfg_name]
        print(
            f"{cfg_name:18s} | dev={sc['dev']['group_strict_pass']['rate']:6.2%} "
            f"| test_main={sc['test_main']['group_strict_pass']['rate']:6.2%} "
            f"| test_id={sc['test_id']['group_strict_pass']['rate']:6.2%} "
            f"| test_ood={sc['test_ood']['group_strict_pass']['rate']:6.2%} "
            f"| double_miss={sc['challenge_double_missing']['condition_pass']['double_missing']['strict']['rate']:6.2%}"
        )


if __name__ == "__main__":
    main()
