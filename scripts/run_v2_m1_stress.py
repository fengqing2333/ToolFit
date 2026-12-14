"""Generate frozen v2-M1 stress datasets, run 6x5 GPU inference, and verify stress metrics."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from toolfit.infer import load_model_config, run_inference
from toolfit.prompts import build_messages, compute_prompt_sha256
from toolfit.schema import Sample, compute_file_sha256, load_samples_jsonl, save_samples_jsonl
from toolfit.stress import (
    NEURAL_CONFIGS,
    STRESS_DATASETS,
    build_anonymized_tool_copy,
    build_hard_distractor_copy,
    build_order_permuted_copies,
    compute_stress_metrics,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

STRESS_FILENAMES: dict[str, str] = {
    "anon_tools": "test_anon_tools.jsonl",
    "order_p0": "test_order_p0.jsonl",
    "order_p1": "test_order_p1.jsonl",
    "order_p2": "test_order_p2.jsonl",
    "hard_distractor": "test_hard_distractor.jsonl",
}


def verify_v1_frozen_invariant(root: Path) -> dict[str, str]:
    """Assert all frozen data/v1/* files match their manifest.json SHA256."""
    data_v1 = root / "data" / "v1"
    manifest = json.loads((data_v1 / "manifest.json").read_text(encoding="utf-8"))
    actual: dict[str, str] = {}
    for fname, meta in manifest["files"].items():
        path = data_v1 / fname
        sha = compute_file_sha256(path)
        expected = meta["sha256"]
        if sha != expected:
            raise AssertionError(f"Frozen v1 data mutated ({fname}): {sha} != {expected}")
        actual[fname] = sha
    return actual


def build_and_freeze_stress_datasets(
    root: Path,
    *,
    force_rebuild: bool = False,
) -> tuple[dict[str, list[Sample]], dict[str, Any]]:
    """Build deterministic v2-M1 stress sets, validate <=768 tokens, and freeze manifest.json."""
    verify_v1_frozen_invariant(root)
    orig_samples = load_samples_jsonl(root / "data" / "v1" / "test_main.jsonl")

    stress_dir = root / "data" / "v2" / "stress"
    stress_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = stress_dir / "manifest.json"

    anon = build_anonymized_tool_copy(orig_samples)
    order_map = build_order_permuted_copies(orig_samples, num_perms=3, base_seed=2026200)
    hard = build_hard_distractor_copy(orig_samples, seed=2026210)

    stress_sets: dict[str, list[Sample]] = {
        "anon_tools": anon,
        "order_p0": order_map["order_p0"],
        "order_p1": order_map["order_p1"],
        "order_p2": order_map["order_p2"],
        "hard_distractor": hard,
    }

    if (
        not force_rebuild
        and manifest_path.exists()
        and all((stress_dir / STRESS_FILENAMES[k]).exists() for k in STRESS_DATASETS)
    ):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for s_key, fname in STRESS_FILENAMES.items():
            actual_sha = compute_file_sha256(stress_dir / fname)
            expected_sha = manifest["files"][fname]["sha256"]
            if actual_sha != expected_sha:
                raise AssertionError(f"Frozen stress file hash mismatch ({fname}): {actual_sha} != {expected_sha}")
        return stress_sets, manifest

    # Validate max input tokens <= 768 under BOTH normal and strong prompts using pinned Qwen tokenizer
    model_cfg = load_model_config(root / "configs" / "model_v1.yaml")
    max_seq_len = int(model_cfg["max_seq_len"])
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        local_files_only=True,
    )

    token_stats: dict[str, dict[str, int]] = {}
    for s_key in STRESS_DATASETS:
        s_list = stress_sets[s_key]
        token_stats[s_key] = {}
        for mode in ("normal", "strong"):
            max_tok = 0
            for samp in s_list:
                txt = tokenizer.apply_chat_template(
                    build_messages(samp, prompt_mode=mode, include_assistant=False),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                n_tok = len(tokenizer(txt, add_special_tokens=False)["input_ids"])
                if n_tok > max_tok:
                    max_tok = n_tok
            if max_tok > max_seq_len:
                raise ValueError(
                    f"Stress dataset {s_key} under prompt_mode={mode} exceeded max_seq_len={max_seq_len}: got {max_tok}"
                )
            token_stats[s_key][f"{mode}_max_input_tokens"] = max_tok

    file_entries: dict[str, Any] = {}
    for s_key in STRESS_DATASETS:
        fname = STRESS_FILENAMES[s_key]
        fpath = stress_dir / fname
        save_samples_jsonl(stress_sets[s_key], fpath)
        file_entries[fname] = {
            "stress_key": s_key,
            "count": len(stress_sets[s_key]),
            "sha256": compute_file_sha256(fpath),
            **token_stats[s_key],
        }

    manifest = {
        "schema_version": "v2_m1_stress_manifest_1.0",
        "source_test_main_sha256": compute_file_sha256(root / "data" / "v1" / "test_main.jsonl"),
        "max_seq_len": max_seq_len,
        "files": file_entries,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return stress_sets, manifest


def _is_complete_pred_file(
    pred_path: Path,
    samples: list[Sample],
    expected_prompt_sha: str,
) -> bool:
    if not pred_path.exists():
        return False
    rows: list[dict[str, Any]] = []
    with pred_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if len(rows) != len(samples):
        return False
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
        raise ValueError(f"Sample alignment mismatch in {pred_path}")
    if any(r.get("error") is not None for r in rows):
        raise ValueError(f"Found inference error row(s) in {pred_path}")
    return {str(r["sample_id"]): r.get("raw_output") for r in rows}


def _model_specs(root: Path) -> list[tuple[str, str, Path | None]]:
    formal = root / "runs" / "v1_m4_formal"
    return [
        ("base_normal", "normal", None),
        ("base_strong", "strong", None),
        ("s1_seed17", "normal", formal / "train_s1_seed17" / "adapter"),
        ("s1_seed42", "normal", formal / "train_s1_seed42" / "adapter"),
        ("s2_seed17", "normal", formal / "train_s2_seed17" / "adapter"),
        ("s2_seed42", "normal", formal / "train_s2_seed42" / "adapter"),
    ]


def recompute_v2_m1_summary(root: Path, *, n_boot: int = 10000, boot_seed: int = 202625) -> dict[str, Any]:
    """Recompute complete v2-M1 stress analysis purely from frozen data and raw prediction JSONLs."""
    v1_shas = verify_v1_frozen_invariant(root)
    orig_samples = load_samples_jsonl(root / "data" / "v1" / "test_main.jsonl")

    stress_dir = root / "data" / "v2" / "stress"
    stress_manifest = json.loads((stress_dir / "manifest.json").read_text(encoding="utf-8"))
    stress_samples: dict[str, list[Sample]] = {}
    stress_shas: dict[str, str] = {}
    for s_key in STRESS_DATASETS:
        fname = STRESS_FILENAMES[s_key]
        fpath = stress_dir / fname
        sha = compute_file_sha256(fpath)
        if sha != stress_manifest["files"][fname]["sha256"]:
            raise AssertionError(f"Stress dataset hash mismatch ({fname})")
        stress_shas[fname] = sha
        stress_samples[s_key] = load_samples_jsonl(fpath)

    orig_raw_by_cfg: dict[str, dict[str, str | None]] = {}
    stress_raw_by_cfg: dict[str, dict[str, dict[str, str | None]]] = {}
    pred_sha256: dict[str, dict[str, str]] = {}

    for cfg in NEURAL_CONFIGS:
        orig_pred_path = root / "runs" / "v1_m4_formal" / "preds" / cfg / "test_main.jsonl"
        orig_raw_by_cfg[cfg] = _load_pred_raw_map(orig_pred_path, orig_samples)
        stress_raw_by_cfg[cfg] = {}
        pred_sha256[cfg] = {}
        for s_key in STRESS_DATASETS:
            p_path = root / "runs" / "v2_m1_stress" / "preds" / cfg / f"{s_key}.jsonl"
            pred_sha256[cfg][s_key] = compute_file_sha256(p_path)
            stress_raw_by_cfg[cfg][s_key] = _load_pred_raw_map(p_path, stress_samples[s_key])

    metrics = compute_stress_metrics(
        orig_samples,
        stress_samples,
        orig_raw_by_cfg,
        stress_raw_by_cfg,
        n_boot=n_boot,
        boot_seed=boot_seed,
    )
    metrics["v1_data_sha256"] = v1_shas
    metrics["stress_data_sha256"] = stress_shas
    metrics["stress_pred_sha256"] = pred_sha256
    return metrics


def _run_with_oom_fallback(
    samples: list[Sample],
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Run or verify ToolFit v2-M1 robustness stress suite.")
    parser.add_argument("--resume", action="store_true", help="Skip complete aligned stress predictions.")
    parser.add_argument("--verify", action="store_true", help="Verify frozen hashes and recompute v2_m1_summary.json.")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    if args.verify:
        summary_path = REPO_ROOT / "runs" / "v2_m1_stress" / "v2_m1_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing summary json: {summary_path}")
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        recomputed = recompute_v2_m1_summary(REPO_ROOT)
        if saved != recomputed:
            raise AssertionError("v2_m1_summary.json does not match fresh raw-JSONL recomputation!")
        print("[OK] v2-M1 verify passed: v1 hashes unchanged, stress hashes valid, summary exact match.")
        return 0

    stress_sets, manifest = build_and_freeze_stress_datasets(REPO_ROOT)
    print(f"[OK] Stress datasets verified/frozen: {list(manifest['files'].keys())}")
    for fname, meta in manifest["files"].items():
        print(
            f"  - {fname}: n={meta['count']} | normal_max_tok={meta['normal_max_input_tokens']} | "
            f"strong_max_tok={meta['strong_max_input_tokens']}"
        )

    prompt_sha = compute_prompt_sha256()
    preds_root = REPO_ROOT / "runs" / "v2_m1_stress" / "preds"

    for cfg_name, prompt_mode, adapter_path in _model_specs(REPO_ROOT):
        if adapter_path is not None and not adapter_path.exists():
            raise FileNotFoundError(f"Missing v1 adapter for {cfg_name}: {adapter_path}")
        for s_key in STRESS_DATASETS:
            s_samples = stress_sets[s_key]
            out_jsonl = preds_root / cfg_name / f"{s_key}.jsonl"
            if args.resume and _is_complete_pred_file(out_jsonl, s_samples, prompt_sha):
                print(f"[SKIP] {cfg_name} / {s_key} (complete)")
                continue
            print(f"[RUN ] {cfg_name} / {s_key} (n={len(s_samples)}, bs={args.batch_size})")
            _run_with_oom_fallback(
                s_samples,
                out_jsonl,
                prompt_mode=prompt_mode,
                adapter_path=adapter_path,
                batch_size=args.batch_size,
            )

    summary = recompute_v2_m1_summary(REPO_ROOT)
    summary_path = REPO_ROOT / "runs" / "v2_m1_stress" / "v2_m1_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {summary_path}")

    print("\n=== v2-M1 Stress Headline Summary (2-Seed Mean Group Strict Pass %) ===")
    for recipe in ("s1_mean", "s2_mean"):
        for sp in ("test_main", "test_id", "test_ood"):
            m = summary["seed_means"][recipe][sp]
            print(
                f"  {recipe} | {sp:9s} | orig={m['orig_group_pass_rate']*100:5.2f}% | "
                f"anon={m['anon_group_pass_rate']*100:5.2f}% (drop={m['tool_name_drop']*100:+5.2f}pt) | "
                f"order_mean={m['order_perm_group_pass_mean']*100:5.2f}% (flip={m['group_order_flip_vs_orig_rate']*100:5.2f}%) | "
                f"hard={m['hard_group_pass_rate']*100:5.2f}% (decoy_miss={m['hard_missing_tool_decoy_call_rate']*100:5.2f}%)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
