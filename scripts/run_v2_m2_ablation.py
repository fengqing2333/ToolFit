"""Build/audit v2-M2 ablation datasets, run 12 LoRA trainings + evals, and verify results."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from toolfit.ablation import (
    build_rotation_datasets,
    build_smix_dataset,
    compute_v2_m2_metrics,
    select_nested_scaling_units,
    slice_by_units,
    verify_paired_sets_and_leakage,
)
from toolfit.infer import load_model_config, run_inference
from toolfit.prompts import compute_prompt_sha256
from toolfit.schema import Sample, compute_file_sha256, load_samples_jsonl, save_samples_jsonl
from toolfit.train import TrainConfig, train_lora_run

REPO_ROOT = Path(__file__).resolve().parents[1]

ABLATION_RUN_SPECS: tuple[tuple[str, str, int], ...] = (
    ("s1_rot1_seed17", "train_s1_rot1.jsonl", 17),
    ("s2_rot1_seed17", "train_s2_rot1.jsonl", 17),
    ("s1_rot2_seed17", "train_s1_rot2.jsonl", 17),
    ("s2_rot2_seed17", "train_s2_rot2.jsonl", 17),
    ("smix_seed17", "train_smix.jsonl", 17),
    ("smix_seed42", "train_smix.jsonl", 42),
    ("s1_n120_seed17", "train_s1_n120.jsonl", 17),
    ("s2_n120_seed17", "train_s2_n120.jsonl", 17),
    ("smix_n120_seed17", "train_smix_n120.jsonl", 17),
    ("s1_n240_seed17", "train_s1_n240.jsonl", 17),
    ("s2_n240_seed17", "train_s2_n240.jsonl", 17),
    ("smix_n240_seed17", "train_smix_n240.jsonl", 17),
)

CONTRAST_GROUPS: dict[str, tuple[str, ...]] = {
    "rot1": ("s1_rot1_seed17", "s2_rot1_seed17"),
    "rot2": ("s1_rot2_seed17", "s2_rot2_seed17"),
    "n360_seed17": ("s1_seed17", "s2_seed17", "smix_seed17"),
    "n360_seed42": ("s1_seed42", "s2_seed42", "smix_seed42"),
    "n240_seed17": ("s1_n240_seed17", "s2_n240_seed17", "smix_n240_seed17"),
    "n120_seed17": ("s1_n120_seed17", "s2_n120_seed17", "smix_n120_seed17"),
}


def verify_v1_frozen_invariant(root: Path) -> dict[str, str]:
    """Verify every frozen data/v1/* file matches manifest.json."""
    data_v1 = root / "data" / "v1"
    manifest = json.loads((data_v1 / "manifest.json").read_text(encoding="utf-8"))
    shas: dict[str, str] = {}
    for fname, meta in manifest["files"].items():
        actual = compute_file_sha256(data_v1 / fname)
        if actual != meta["sha256"]:
            raise AssertionError(f"Frozen v1 hash changed on {fname}: {actual} != {meta['sha256']}")
        shas[fname] = actual
    return shas


def build_and_freeze_ablation_datasets(
    root: Path,
    *,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Generate, token-audit, leakage-audit, and freeze the 11 v2-M2 datasets."""
    v1_shas = verify_v1_frozen_invariant(root)
    data_v1 = root / "data" / "v1"
    ab_dir = root / "data" / "v2" / "ablation"
    ab_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = ab_dir / "manifest.json"

    train_s1 = load_samples_jsonl(data_v1 / "train_s1.jsonl")
    train_s2 = load_samples_jsonl(data_v1 / "train_s2.jsonl")
    dev = load_samples_jsonl(data_v1 / "dev.jsonl")
    test_main = load_samples_jsonl(data_v1 / "test_main.jsonl")
    challenge = load_samples_jsonl(data_v1 / "test_challenge_double_missing.jsonl")
    eval_all = dev + test_main + challenge

    s1_rot1, s2_rot1, _ = build_rotation_datasets(1, v1_lineage_path=data_v1 / "train_pool_lineage.json")
    s1_rot2, s2_rot2, _ = build_rotation_datasets(2, v1_lineage_path=data_v1 / "train_pool_lineage.json")
    smix_360 = build_smix_dataset(train_s1, train_s2)

    scaling_units = select_nested_scaling_units()
    datasets: dict[str, list[Sample]] = {
        "train_s1_rot1.jsonl": s1_rot1,
        "train_s2_rot1.jsonl": s2_rot1,
        "train_s1_rot2.jsonl": s1_rot2,
        "train_s2_rot2.jsonl": s2_rot2,
        "train_smix.jsonl": smix_360,
        "train_s1_n120.jsonl": slice_by_units(train_s1, scaling_units[120], split_tag="train_s1_n120"),
        "train_s2_n120.jsonl": slice_by_units(train_s2, scaling_units[120], split_tag="train_s2_n120"),
        "train_smix_n120.jsonl": slice_by_units(smix_360, scaling_units[120], split_tag="train_smix_n120"),
        "train_s1_n240.jsonl": slice_by_units(train_s1, scaling_units[240], split_tag="train_s1_n240"),
        "train_s2_n240.jsonl": slice_by_units(train_s2, scaling_units[240], split_tag="train_s2_n240"),
        "train_smix_n240.jsonl": slice_by_units(smix_360, scaling_units[240], split_tag="train_smix_n240"),
    }

    if not force_rebuild and manifest_path.exists() and all((ab_dir / fn).exists() for fn in datasets):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for fname, meta in manifest["files"].items():
            actual = compute_file_sha256(ab_dir / fname)
            if actual != meta["sha256"]:
                raise AssertionError(f"Frozen ablation hash mismatch ({fname}): {actual} != {meta['sha256']}")
        return manifest

    model_cfg = load_model_config(root / "configs" / "model_v1.yaml")
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        local_files_only=True,
    )
    paired_groups = (
        ("rot1_s1_vs_s2", datasets["train_s1_rot1.jsonl"], datasets["train_s2_rot1.jsonl"]),
        ("rot2_s1_vs_s2", datasets["train_s1_rot2.jsonl"], datasets["train_s2_rot2.jsonl"]),
        ("n360_s1_vs_smix", train_s1, datasets["train_smix.jsonl"]),
        ("n360_s2_vs_smix", train_s2, datasets["train_smix.jsonl"]),
        ("n240_s1_vs_s2", datasets["train_s1_n240.jsonl"], datasets["train_s2_n240.jsonl"]),
        ("n240_s1_vs_smix", datasets["train_s1_n240.jsonl"], datasets["train_smix_n240.jsonl"]),
        ("n120_s1_vs_s2", datasets["train_s1_n120.jsonl"], datasets["train_s2_n120.jsonl"]),
        ("n120_s1_vs_smix", datasets["train_s1_n120.jsonl"], datasets["train_smix_n120.jsonl"]),
    )
    audit_report = verify_paired_sets_and_leakage(
        paired_groups, eval_all, tokenizer, max_seq_len=int(model_cfg["max_seq_len"])
    )

    files_meta: dict[str, Any] = {}
    for fname, samp_list in datasets.items():
        fpath = ab_dir / fname
        save_samples_jsonl(samp_list, fpath)
        files_meta[fname] = {
            "count": len(samp_list),
            "sha256": compute_file_sha256(fpath),
        }

    manifest = {
        "schema_version": "v2_m2_ablation_manifest_1.0",
        "v1_source_sha256": {
            "train_s1.jsonl": v1_shas["train_s1.jsonl"],
            "train_s2.jsonl": v1_shas["train_s2.jsonl"],
            "train_pool_lineage.json": v1_shas["train_pool_lineage.json"],
        },
        "files": files_meta,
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


def _is_complete_pred(pred_path: Path, samples: list[Sample], expected_prompt_sha: str) -> bool:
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


def _load_pred_raw_map(pred_path: Path, samples: list[Sample]) -> dict[str, str | None]:
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing prediction file: {pred_path}")
    rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [str(r["sample_id"]) for r in rows] != [s.sample_id for s in samples]:
        raise ValueError(f"Alignment mismatch in {pred_path}")
    if any(r.get("error") is not None for r in rows):
        raise ValueError(f"Inference error row(s) present in {pred_path}")
    return {str(r["sample_id"]): r.get("raw_output") for r in rows}


def _infer_with_oom_fallback(
    samples: list[Sample],
    out_jsonl: Path,
    adapter_dir: Path,
    batch_size: int,
) -> None:
    rows = run_inference(
        samples=samples,
        output_jsonl=out_jsonl,
        prompt_mode="normal",
        adapter_path=adapter_dir,
        batch_size=batch_size,
    )
    if any(r.get("error") is not None for r in rows):
        if batch_size > 4:
            print(f"[WARN] Retrying {out_jsonl.name} at batch_size=4...")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            rows = run_inference(
                samples=samples,
                output_jsonl=out_jsonl,
                prompt_mode="normal",
                adapter_path=adapter_dir,
                batch_size=4,
            )
        if any(r.get("error") is not None for r in rows):
            err = next(r.get("error") for r in rows if r.get("error") is not None)
            raise RuntimeError(f"Inference failed on {out_jsonl}: {err}")


def recompute_v2_m2_summary(root: Path, *, n_boot: int = 10000, boot_seed: int = 202635) -> dict[str, Any]:
    """Verify frozen files, verify token/step budgets, and recompute v2_m2_summary.json from raw JSONLs."""
    v1_shas = verify_v1_frozen_invariant(root)
    ab_dir = root / "data" / "v2" / "ablation"
    ab_manifest = json.loads((ab_dir / "manifest.json").read_text(encoding="utf-8"))
    ab_shas: dict[str, str] = {}
    for fname, meta in ab_manifest["files"].items():
        actual = compute_file_sha256(ab_dir / fname)
        if actual != meta["sha256"]:
            raise AssertionError(f"Ablation data hash mismatch on {fname}: {actual} != {meta['sha256']}")
        ab_shas[fname] = actual

    data_v1 = root / "data" / "v1"
    dev = load_samples_jsonl(data_v1 / "dev.jsonl")
    test_main = load_samples_jsonl(data_v1 / "test_main.jsonl")
    challenge = load_samples_jsonl(data_v1 / "test_challenge_double_missing.jsonl")
    eval_splits = {
        "dev": dev,
        "test_main": test_main,
        "challenge_double_missing": challenge,
    }

    # Collect v1 formal baselines (s1/s2 seeds 17 & 42) + 12 ablation runs
    v1_runs = ("s1_seed17", "s1_seed42", "s2_seed17", "s2_seed42")
    raw_preds: dict[str, dict[str, dict[str, str | None]]] = {}
    train_summaries: dict[str, dict[str, Any]] = {}
    pred_sha256: dict[str, dict[str, str]] = {}

    for run_name in v1_runs:
        ts_path = root / "runs" / "v1_m4_formal" / f"train_{run_name}" / "train_summary.json"
        ts = json.loads(ts_path.read_text(encoding="utf-8"))
        train_summaries[run_name] = {
            k: ts[k]
            for k in (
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
        }
        raw_preds[run_name] = {}
        pred_sha256[run_name] = {}
        for sp_name, samp_list in eval_splits.items():
            p_path = root / "runs" / "v1_m4_formal" / "preds" / run_name / f"{sp_name}.jsonl"
            pred_sha256[run_name][sp_name] = compute_file_sha256(p_path)
            raw_preds[run_name][sp_name] = _load_pred_raw_map(p_path, samp_list)

    ab_runs_root = root / "runs" / "v2_m2_ablation"
    for run_name, fname, _ in ABLATION_RUN_SPECS:
        ts_path = ab_runs_root / f"train_{run_name}" / "train_summary.json"
        if not ts_path.exists():
            raise FileNotFoundError(f"Missing ablation train_summary: {ts_path}")
        ts = json.loads(ts_path.read_text(encoding="utf-8"))
        if ts["data_sha256"] != ab_shas[fname]:
            raise AssertionError(f"Train summary data_sha256 mismatch on {run_name}")
        train_summaries[run_name] = {
            k: ts[k]
            for k in (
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
        }
        raw_preds[run_name] = {}
        pred_sha256[run_name] = {}
        for sp_name, samp_list in eval_splits.items():
            p_path = ab_runs_root / "preds" / run_name / f"{sp_name}.jsonl"
            pred_sha256[run_name][sp_name] = compute_file_sha256(p_path)
            raw_preds[run_name][sp_name] = _load_pred_raw_map(p_path, samp_list)

    # Assert exact steps_completed and total_supervised_tokens equality inside each contrast group
    for group_key, run_names in CONTRAST_GROUPS.items():
        toks = {train_summaries[r]["total_supervised_tokens"] for r in run_names}
        steps = {train_summaries[r]["steps_completed"] for r in run_names}
        if len(toks) != 1:
            raise AssertionError(f"Supervised token mismatch inside contrast group {group_key}: {toks}")
        if len(steps) != 1:
            raise AssertionError(f"Step count mismatch inside contrast group {group_key}: {steps}")

    summary = compute_v2_m2_metrics(
        dev, test_main, challenge, raw_preds, train_summaries, n_boot=n_boot, boot_seed=boot_seed
    )
    summary["v1_data_sha256"] = v1_shas
    summary["ablation_data_sha256"] = ab_shas
    summary["prediction_sha256"] = pred_sha256
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build/run/verify ToolFit v2-M2 ablations.")
    parser.add_argument("--phase", choices=("build", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    if args.verify:
        summary_path = REPO_ROOT / "runs" / "v2_m2_ablation" / "v2_m2_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing summary: {summary_path}")
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        recomputed = recompute_v2_m2_summary(REPO_ROOT)
        if saved != recomputed:
            raise AssertionError("v2_m2_summary.json does not match fresh raw-JSONL recomputation!")
        print("[OK] v2-M2 verify passed: all 12 training budgets, hashes, and metrics match raw JSONLs.")
        return 0

    manifest = build_and_freeze_ablation_datasets(REPO_ROOT)
    print(f"[OK] Built/verified 11 ablation datasets: {list(manifest['files'].keys())}")
    for chk_name, chk in manifest["audit"]["paired_token_checks"].items():
        print(
            f"  [PAIR] {chk_name}: {chk['pairs_verified']} pairs | "
            f"sup_tokens={chk['supervised_tokens']} | max_len=({chk['max_input_tokens_a']}, {chk['max_input_tokens_b']})"
        )
    if args.phase == "build":
        return 0

    train_cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / "train_v1.yaml")
    prompt_sha = compute_prompt_sha256()
    ab_dir = REPO_ROOT / "data" / "v2" / "ablation"
    runs_root = REPO_ROOT / "runs" / "v2_m2_ablation"

    for run_name, fname, seed in ABLATION_RUN_SPECS:
        train_samples = load_samples_jsonl(ab_dir / fname)
        data_sha = manifest["files"][fname]["sha256"]
        expected_steps = (len(train_samples) // train_cfg.effective_batch_size) * train_cfg.epochs
        train_dir = runs_root / f"train_{run_name}"
        if args.resume and _is_complete_train(train_dir, data_sha, expected_steps, prompt_sha):
            print(f"[SKIP] Train {run_name} (complete, steps={expected_steps})")
            continue
        print(f"[TRAIN] {run_name} (file={fname}, n={len(train_samples)}, seed={seed}, steps={expected_steps})")
        train_lora_run(
            train_samples=train_samples,
            output_dir=train_dir,
            train_cfg=train_cfg,
            seed=seed,
            data_sha256=data_sha,
            save_adapter=True,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    data_v1 = REPO_ROOT / "data" / "v1"
    eval_splits = (
        ("dev", load_samples_jsonl(data_v1 / "dev.jsonl")),
        ("test_main", load_samples_jsonl(data_v1 / "test_main.jsonl")),
        ("challenge_double_missing", load_samples_jsonl(data_v1 / "test_challenge_double_missing.jsonl")),
    )
    preds_root = runs_root / "preds"
    for run_name, _, _ in ABLATION_RUN_SPECS:
        adapter_dir = runs_root / f"train_{run_name}" / "adapter"
        for sp_name, samp_list in eval_splits:
            out_jsonl = preds_root / run_name / f"{sp_name}.jsonl"
            if args.resume and _is_complete_pred(out_jsonl, samp_list, prompt_sha):
                print(f"[SKIP] Eval {run_name} / {sp_name} (complete)")
                continue
            print(f"[EVAL ] {run_name} / {sp_name} (n={len(samp_list)}, bs={args.batch_size})")
            _infer_with_oom_fallback(samp_list, out_jsonl, adapter_dir, args.batch_size)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary = recompute_v2_m2_summary(REPO_ROOT)
    summary_path = runs_root / "v2_m2_summary.json"
    with summary_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"[OK] Wrote {summary_path}")

    print("\n=== v2-M2 Rotation Replication (seed=17) ===")
    for rot_k in ("rot0", "rot1", "rot2"):
        r_map = summary["rotation_analysis"]["per_rotation"][rot_k]
        print(
            f"  {rot_k} | main: S1={r_map['test_main']['s1_rate']*100:5.2f}% S2={r_map['test_main']['s2_rate']*100:5.2f}% | "
            f"id: S1={r_map['test_id']['s1_rate']*100:5.2f}% S2={r_map['test_id']['s2_rate']*100:5.2f}% | "
            f"ood: S1={r_map['test_ood']['s1_rate']*100:5.2f}% S2={r_map['test_ood']['s2_rate']*100:5.2f}%"
        )
    print("\n=== v2-M2 S-Mix vs S1 & S2 (N=360, 2-Seed Mean) ===")
    for rcp in ("s1_mean", "s2_mean", "smix_mean"):
        m = summary["smix_analysis"]["seed_means"][rcp]
        print(
            f"  {rcp:9s} | dev={m['dev_group_strict_rate']*100:5.2f}% | "
            f"main={m['test_main_group_strict_rate']*100:5.2f}% | "
            f"id={m['test_id_group_strict_rate']*100:5.2f}% | "
            f"ood={m['test_ood_group_strict_rate']*100:5.2f}% | "
            f"double_miss={m['challenge_sample_strict_rate']*100:5.2f}%"
        )
    print("\n=== v2-M2 Scaling Curve (seed=17) ===")
    for n_str in ("120", "240", "360"):
        rm = summary["scaling_analysis"][n_str]["rates"]
        print(
            f"  N={n_str} | main: S1={rm['test_main']['s1']*100:5.2f}% S2={rm['test_main']['s2']*100:5.2f}% S-Mix={rm['test_main']['smix']*100:5.2f}% | "
            f"ood: S1={rm['test_ood']['s1']*100:5.2f}% S2={rm['test_ood']['s2']*100:5.2f}% S-Mix={rm['test_ood']['smix']*100:5.2f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
