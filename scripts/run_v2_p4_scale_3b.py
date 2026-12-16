"""Run and verify ToolFit v2-P4: Qwen2.5-3B-Instruct scale comparison & cross-scale shortcut replication."""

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
    compute_position_asymmetry_and_action_flips,
    score_action_margins_multi_split,
)
from toolfit.fewshot import fewshot_token_audit, run_fewshot_inference
from toolfit.infer import load_model_config, run_inference
from toolfit.position_study import (
    analyze_position_intervention,
    summarize_action_margin_positions,
)
from toolfit.prompts import compute_prompt_sha256, encode_sft_example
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
MODEL_3B_CFG = REPO_ROOT / "configs" / "model_3b_v2.yaml"
TRAIN_3B_CFG = REPO_ROOT / "configs" / "train_3b_v2.yaml"
MAX_FEWSHOT_CONTEXT_TOKENS = 4096

LORA_3B_SPECS: tuple[tuple[str, str, int], ...] = (
    ("smix_orig", "data/v2/ablation/train_smix.jsonl", 17),
    ("smix_orig", "data/v2/ablation/train_smix.jsonl", 42),
    ("smix_posonly", "data/v2/m2_1_pos/train_smix_posonly.jsonl", 17),
    ("smix_posonly", "data/v2/m2_1_pos/train_smix_posonly.jsonl", 42),
    ("smix_balanced", "data/v2/m2_1_pos/train_smix_balanced.jsonl", 17),
    ("smix_balanced", "data/v2/m2_1_pos/train_smix_balanced.jsonl", 42),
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
    if not p0_path.exists():
        raise FileNotFoundError(f"Missing frozen P0 manifest: {p0_path}")
    out["v2_p0"] = {"fewshot_exemplars.json": compute_file_sha256(p0_path)}
    return out


def load_frozen_fewshot_exemplars(root: Path) -> dict[str, list[Sample]]:
    """Reload exact frozen 3-shot and 6-shot exemplars from data/v2/p0/fewshot_exemplars.json."""
    manifest = json.loads((root / "data" / "v2" / "p0" / "fewshot_exemplars.json").read_text(encoding="utf-8"))
    train_s1 = load_samples_jsonl(root / "data" / "v1" / "train_s1.jsonl")
    by_id = {s.sample_id: s for s in train_s1}
    return {
        shot: [by_id[e["sample_id"]] for e in manifest["exemplars"][shot]]
        for shot in ("3shot", "6shot")
    }


def audit_3b_tokenizer_alignment(root: Path) -> dict[str, Any]:
    """Verify Qwen2.5-3B-Instruct tokenizer matches 1.5B token budgets and BPE action boundaries."""
    mcfg = load_model_config(root / "configs" / "model_3b_v2.yaml")
    tok = AutoTokenizer.from_pretrained(
        mcfg["model_id"], revision=mcfg["revision"], local_files_only=True
    )
    max_seq_len = int(mcfg["max_seq_len"])
    expected_ids = {"call": [6659], "clarify": [12821, 1437], "unavailable": [359, 10334]}

    train_checks: dict[str, Any] = {}
    for key, rel in (
        ("smix_orig", "data/v2/ablation/train_smix.jsonl"),
        ("smix_posonly", "data/v2/m2_1_pos/train_smix_posonly.jsonl"),
        ("smix_balanced", "data/v2/m2_1_pos/train_smix_balanced.jsonl"),
    ):
        samps = load_samples_jsonl(root / rel)
        sup_toks = 0
        max_len = 0
        for s in samps:
            ex = encode_sft_example(tok, s, prompt_mode="normal", max_seq_len=max_seq_len)
            act_ids = [ex.labels[i] for i in ex.action_token_indices]
            if act_ids != expected_ids[s.expected.action]:
                raise AssertionError(f"3B BPE mismatch on {s.sample_id}: {act_ids}")
            sup_toks += sum(1 for lbl in ex.labels[1:] if lbl != -100)
            max_len = max(max_len, len(ex.input_ids))
        if sup_toks != 6175:
            raise AssertionError(f"Expected 6175 supervised tokens/epoch on 3B {key}, got {sup_toks}")
        train_checks[key] = {"supervised_tokens_per_epoch": sup_toks, "max_input_tokens": max_len}

    exemplars = load_frozen_fewshot_exemplars(root)
    eval_splits = {
        "dev": load_samples_jsonl(root / "data" / "v1" / "dev.jsonl"),
        "test_main": load_samples_jsonl(root / "data" / "v1" / "test_main.jsonl"),
        "challenge_double_missing": load_samples_jsonl(root / "data" / "v1" / "test_challenge_double_missing.jsonl"),
        "confirm_v2": load_samples_jsonl(root / "data" / "v2" / "m2_1_pos" / "confirm_v2.jsonl"),
    }
    fs_audit: dict[str, Any] = {}
    for shot in ("3shot", "6shot"):
        fs_audit[shot] = {}
        for sp_name, sp_samps in eval_splits.items():
            st = fewshot_token_audit(tok, sp_samps, exemplars[shot])
            if int(st["max"]) > MAX_FEWSHOT_CONTEXT_TOKENS:
                raise ValueError(f"3B few-shot {shot}/{sp_name} exceeded {MAX_FEWSHOT_CONTEXT_TOKENS}: {st}")
            fs_audit[shot][sp_name] = st

    return {"train_checks": train_checks, "fewshot_token_audit": fs_audit}


def _git_provenance(root: Path, data_path: Path, recipe: str, seed: int) -> dict[str, Any]:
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
        "model_3b_cfg_sha256": compute_file_sha256(root / "configs" / "model_3b_v2.yaml"),
        "train_3b_cfg_sha256": compute_file_sha256(root / "configs" / "train_3b_v2.yaml"),
        "prompt_cfg_sha256": compute_file_sha256(root / "configs" / "prompts_v1.yaml"),
        "train_data_relpath": data_path.relative_to(root).as_posix(),
        "train_data_sha256": compute_file_sha256(data_path),
        "recipe": recipe,
        "seed": seed,
    }


def _is_complete_train(
    train_dir: Path,
    expected_data_sha: str,
    expected_steps: int,
    expected_prompt_sha: str,
    expected_rev: str,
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
        and summary.get("revision") == expected_rev
        and (adapter_dir / "adapter_config.json").exists()
    )


def _is_complete_pred(
    pred_path: Path,
    samples: Sequence[Sample],
    expected_prompt_sha: str,
    expected_rev: str,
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
    if any(r.get("prompt_sha256") != expected_prompt_sha or r.get("revision") != expected_rev for r in rows):
        return False
    if expected_exemplar_ids is not None:
        if any(r.get("exemplar_ids") != expected_exemplar_ids for r in rows):
            return False
    return True


def _is_complete_margin(margin_path: Path, samples: Sequence[Sample]) -> bool:
    if not margin_path.exists():
        return False
    rows = [json.loads(line) for line in margin_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [str(r.get("sample_id")) for r in rows] == [s.sample_id for s in samples]


def _infer_3b_with_fallback(
    samples: Sequence[Sample],
    out_jsonl: Path,
    *,
    prompt_mode: str,
    adapter_path: Path | None,
    batch_size: int,
) -> None:
    cur_bs = batch_size
    while True:
        rows = run_inference(
            samples=samples,
            output_jsonl=out_jsonl,
            prompt_mode=prompt_mode,
            model_cfg_path=MODEL_3B_CFG,
            adapter_path=adapter_path,
            batch_size=cur_bs,
        )
        if not any(r.get("error") is not None for r in rows):
            return
        if cur_bs == 1:
            first_err = next(r.get("error") for r in rows if r.get("error") is not None)
            raise RuntimeError(f"3B inference failed at bs=1 on {out_jsonl}: {first_err}")
        cur_bs = max(1, cur_bs // 2)
        print(f"[WARN] Retrying {out_jsonl.name} at batch_size={cur_bs}...")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _load_pred_rows(pred_path: Path, samples: Sequence[Sample]) -> list[dict[str, Any]]:
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing prediction file: {pred_path}")
    rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [str(r["sample_id"]) for r in rows] != [s.sample_id for s in samples]:
        raise ValueError(f"Alignment mismatch in {pred_path}")
    if any(r.get("error") is not None for r in rows):
        raise ValueError(f"Inference error row(s) present in {pred_path}")
    return rows


def _load_margin_rows(margin_path: Path, samples: Sequence[Sample]) -> list[dict[str, Any]]:
    if not margin_path.exists():
        raise FileNotFoundError(f"Missing margin file: {margin_path}")
    rows = [json.loads(line) for line in margin_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [str(r["sample_id"]) for r in rows] != [s.sample_id for s in samples]:
        raise ValueError(f"Margin alignment mismatch in {margin_path}")
    return rows


def _rate(num: int, den: int) -> dict[str, Any]:
    return {"count": num, "total": den, "rate": round(num / den, 4) if den > 0 else 0.0}


def _six_layer(records: Sequence[ScoreRecord]) -> dict[str, Any]:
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


def _runtime_stats(rows: Sequence[dict[str, Any]], id_filter: set[str] | None = None) -> dict[str, Any]:
    sub = [r for r in rows if id_filter is None or str(r["sample_id"]) in id_filter]
    in_t = [int(r.get("input_tokens", 0)) for r in sub]
    out_t = [int(r.get("output_tokens", 0)) for r in sub]
    lat = [float(r.get("latency_sec", 0.0)) for r in sub]
    return {
        "n": len(sub),
        "input_tokens_mean": round(sum(in_t) / len(in_t), 2) if in_t else 0.0,
        "input_tokens_max": max(in_t) if in_t else 0,
        "output_tokens_mean": round(sum(out_t) / len(out_t), 2) if out_t else 0.0,
        "latency_sec_mean": round(sum(lat) / len(lat), 4) if lat else 0.0,
    }


def _base_pred_path(root: Path, scale: str, cfg: str, sp: str) -> Path:
    if scale == "3b":
        return root / "runs" / "v2_p4" / "base_preds" / f"base_3b_{cfg}" / f"{sp}.jsonl"
    if cfg in ("3shot", "6shot"):
        return root / "runs" / "v2_p0" / "fewshot_preds" / f"base_1.5b_{cfg}" / f"{sp}.jsonl"
    if sp == "confirm_v2":
        return root / "runs" / "v2_p0" / "fewshot_preds" / f"base_{cfg}" / "confirm_v2.jsonl"
    return root / "runs" / "v1_m4_formal" / "preds" / f"base_{cfg}" / f"{sp}.jsonl"


def _lora_paths(root: Path, scale: str, recipe: str, sd: int) -> dict[str, Path]:
    if scale == "3b":
        tag = f"lora_3b_{recipe}_seed{sd}"
        base = root / "runs" / "v2_p4"
        return {
            "train_summary": base / f"train_{tag}" / "train_summary.json",
            "natural_dir": base / "lora_preds" / tag,
            "pos_dir": base / "lora_preds" / tag,
            "confirm_v2": base / "lora_preds" / tag / "confirm_v2.jsonl",
            "margins_dir": base / "margins" / tag,
        }
    if recipe == "smix_orig":
        return {
            "train_summary": root / "runs" / "v2_m2_ablation" / f"train_smix_seed{sd}" / "train_summary.json",
            "natural_dir": root / "runs" / "v2_m2_ablation" / "preds" / f"smix_seed{sd}",
            "pos_dir": root / "runs" / "v2_m2_1_pos" / "exp_a_intervention" / "preds" / f"smix_orig_seed{sd}",
            "confirm_v2": root / "runs" / "v2_m2_1_pos" / "confirm_v2" / "preds" / f"smix_orig_seed{sd}" / "confirm_v2.jsonl",
            "margins_dir": root / "runs" / "v2_m2_1_pos" / "margins" / f"smix_orig_seed{sd}",
        }
    cfg = f"{recipe}_seed{sd}"
    base = root / "runs" / "v2_m2_1_pos"
    return {
        "train_summary": base / f"train_{cfg}" / "train_summary.json",
        "natural_dir": base / "exp_c_retrain" / "preds" / cfg,
        "pos_dir": base / "exp_c_retrain" / "preds" / cfg,
        "confirm_v2": base / "confirm_v2" / "preds" / cfg / "confirm_v2.jsonl",
        "margins_dir": base / "margins" / cfg,
    }


def recompute_v2_p4_summary(
    root: Path,
    *,
    n_boot: int = 10000,
    boot_seed: int = 2026345,
) -> dict[str, Any]:
    """Recompute deterministic v2-P4 3B vs 1.5B summary purely from frozen data and raw JSONLs."""
    prior_shas = verify_all_prior_frozen_invariants(root)
    m3_cfg = load_model_config(root / "configs" / "model_3b_v2.yaml")
    t3_cfg = TrainConfig.from_yaml(root / "configs" / "train_3b_v2.yaml")

    pilot_path = root / "runs" / "v2_p4" / "pilot_bf16_5step" / "train_summary.json"
    if not pilot_path.exists():
        raise FileNotFoundError(f"Missing 3B BF16 pilot summary: {pilot_path}")
    pilot_ts = json.loads(pilot_path.read_text(encoding="utf-8"))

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
    test_pos_map = {
        f"pos_{k}": load_samples_jsonl(data_pos / f"test_main_pos_{k}.jsonl") for k in range(1, 5)
    }
    orig_ma = [s for s in test_main if s.condition == "missing_arg"]

    natural_records: dict[str, dict[str, list[ScoreRecord]]] = {}
    natural_summaries: dict[str, dict[str, dict[str, Any]]] = {}
    new_pred_sha256: dict[str, dict[str, str]] = {}
    new_margin_sha256: dict[str, dict[str, str]] = {}

    def _score_natural(run_key: str, split_paths: list[tuple[str, Sequence[Sample], Path]]) -> None:
        natural_records[run_key] = {}
        natural_summaries[run_key] = {}
        for sp_name, samp_list, p_path in split_paths:
            if p_path.is_relative_to(root / "runs" / "v2_p4"):
                new_pred_sha256.setdefault(run_key, {})[sp_name] = compute_file_sha256(p_path)
            rows = _load_pred_rows(p_path, samp_list)
            raw_map = {str(r["sample_id"]): r.get("raw_output") for r in rows}
            recs = [score_prediction(s, raw_map[s.sample_id]) for s in samp_list]
            summ = summarize_scores(recs)
            summ["sample_strict_pass"] = _rate(sum(1 for r in recs if r.strict_pass), len(recs))
            summ["six_layer_breakdown"] = _six_layer(recs)
            summ["runtime_stats"] = _runtime_stats(rows)
            natural_records[run_key][sp_name] = recs
            natural_summaries[run_key][sp_name] = summ
            if sp_name == "test_main":
                for sub_name, sub_ids in (("test_id", id_ids), ("test_ood", ood_ids)):
                    sub_recs = [r for r in recs if r.sample_id in sub_ids]
                    sub_summ = summarize_scores(sub_recs)
                    sub_summ["sample_strict_pass"] = _rate(
                        sum(1 for r in sub_recs if r.strict_pass), len(sub_recs)
                    )
                    sub_summ["six_layer_breakdown"] = _six_layer(sub_recs)
                    sub_summ["runtime_stats"] = _runtime_stats(rows, sub_ids)
                    natural_records[run_key][sub_name] = sub_recs
                    natural_summaries[run_key][sub_name] = sub_summ

    # 1. Base models (1.5B & 3B x {normal, strong, 3shot, 6shot})
    for scale in ("1.5b", "3b"):
        for cfg in ("normal", "strong", "3shot", "6shot"):
            rk = f"base_{scale}_{cfg}"
            _score_natural(
                rk,
                [
                    ("dev", dev, _base_pred_path(root, scale, cfg, "dev")),
                    ("test_main", test_main, _base_pred_path(root, scale, cfg, "test_main")),
                    ("challenge_double_missing", challenge, _base_pred_path(root, scale, cfg, "challenge_double_missing")),
                    ("confirm_v2", confirm_v2, _base_pred_path(root, scale, cfg, "confirm_v2")),
                ],
            )

    # 2. LoRA models (1.5B & 3B x {smix_orig, smix_posonly, smix_balanced} x {17, 42})
    lora_train_summaries: dict[str, dict[str, Any]] = {}
    pos_raw_by_run: dict[str, dict[str, dict[str, str | None]]] = {}
    margins_by_run_pos: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for scale in ("1.5b", "3b"):
        for recipe in ("smix_orig", "smix_posonly", "smix_balanced"):
            for sd in (17, 42):
                rk = f"lora_{scale}_{recipe}_seed{sd}"
                paths = _lora_paths(root, scale, recipe, sd)
                ts = json.loads(paths["train_summary"].read_text(encoding="utf-8"))
                if ts["steps_completed"] != 150 or ts["total_supervised_tokens"] != 30875:
                    raise AssertionError(f"Budget mismatch on {rk}: {ts['steps_completed']}, {ts['total_supervised_tokens']}")
                if scale == "3b" and (ts.get("lora_b_l2_norm") or 0.0) <= 0.0:
                    raise AssertionError(f"Zero LoRA update on {rk}")
                lora_train_summaries[rk] = {
                    k: ts.get(k)
                    for k in (
                        "model_id",
                        "revision",
                        "seed",
                        "steps_completed",
                        "total_supervised_tokens",
                        "trainable_params",
                        "total_params",
                        "lora_b_l2_norm",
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

                _score_natural(
                    rk,
                    [
                        ("dev", dev, paths["natural_dir"] / "dev.jsonl"),
                        ("test_main", test_main, paths["natural_dir"] / "test_main.jsonl"),
                        ("challenge_double_missing", challenge, paths["natural_dir"] / "challenge_double_missing.jsonl"),
                        ("confirm_v2", confirm_v2, paths["confirm_v2"]),
                    ],
                )

                pos_raw_by_run[rk] = {}
                margins_by_run_pos[rk] = {}
                for k in range(1, 5):
                    pk = f"pos_{k}"
                    p_path = paths["pos_dir"] / f"test_main_pos_{k}.jsonl"
                    if p_path.is_relative_to(root / "runs" / "v2_p4"):
                        new_pred_sha256.setdefault(rk, {})[f"test_main_{pk}"] = compute_file_sha256(p_path)
                    p_rows = _load_pred_rows(p_path, test_pos_map[pk])
                    pos_raw_by_run[rk][pk] = {str(r["sample_id"]): r.get("raw_output") for r in p_rows}

                    m_path = paths["margins_dir"] / f"test_main_pos_{k}_missing_arg.jsonl"
                    if m_path.is_relative_to(root / "runs" / "v2_p4"):
                        new_margin_sha256.setdefault(rk, {})[pk] = compute_file_sha256(m_path)
                    ma_samps = [s for s in test_pos_map[pk] if s.condition == "missing_arg"]
                    margins_by_run_pos[rk][pk] = _load_margin_rows(m_path, ma_samps)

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

    # Build clean scale_comparison_table
    scale_comparison_table: list[dict[str, Any]] = []
    for cfg in ("normal", "strong", "3shot", "6shot"):
        for scale in ("1.5b", "3b"):
            rk = f"base_{scale}_{cfg}"
            tm = natural_summaries[rk]["test_main"]
            scale_comparison_table.append(
                {
                    "config": f"base_{cfg}",
                    "scale": scale,
                    "dev_group_strict": natural_summaries[rk]["dev"]["group_strict_pass"]["rate"],
                    "test_main_group_strict": tm["group_strict_pass"]["rate"],
                    "test_id_group_strict": natural_summaries[rk]["test_id"]["group_strict_pass"]["rate"],
                    "test_ood_group_strict": natural_summaries[rk]["test_ood"]["group_strict_pass"]["rate"],
                    "confirm_v2_group_strict": natural_summaries[rk]["confirm_v2"]["group_strict_pass"]["rate"],
                    "callable_strict_main": tm["condition_pass"]["callable"]["strict"]["rate"],
                    "missing_arg_strict_main": tm["condition_pass"]["missing_arg"]["strict"]["rate"],
                    "missing_tool_strict_main": tm["condition_pass"]["missing_tool"]["strict"]["rate"],
                    "format_valid_main": tm["diagnostics"]["main_format_valid"]["rate"],
                    "fabricated_arg_rate_main": tm["diagnostics"]["fabricated_arg_call_on_missing_arg"]["rate"],
                    "infer_input_tokens_mean": tm["runtime_stats"]["input_tokens_mean"],
                    "infer_latency_sec_mean": tm["runtime_stats"]["latency_sec_mean"],
                    "pos_missing_arg_strict": None,
                    "odd_13_minus_even_24": None,
                    "strict_action_flip_rate": None,
                    "margin_pos_1": None,
                    "margin_sign_flip_rate": None,
                    "train_peak_vram_mib": None,
                    "train_time_sec_mean": None,
                }
            )

    for recipe in ("smix_orig", "smix_posonly", "smix_balanced"):
        for scale in ("1.5b", "3b"):
            rks = (f"lora_{scale}_{recipe}_seed17", f"lora_{scale}_{recipe}_seed42")
            avg = lambda fn: round((fn(rks[0]) + fn(rks[1])) / 2.0, 4)
            scale_comparison_table.append(
                {
                    "config": f"lora_{recipe}",
                    "scale": scale,
                    "dev_group_strict": avg(lambda k: natural_summaries[k]["dev"]["group_strict_pass"]["rate"]),
                    "test_main_group_strict": avg(lambda k: natural_summaries[k]["test_main"]["group_strict_pass"]["rate"]),
                    "test_id_group_strict": avg(lambda k: natural_summaries[k]["test_id"]["group_strict_pass"]["rate"]),
                    "test_ood_group_strict": avg(lambda k: natural_summaries[k]["test_ood"]["group_strict_pass"]["rate"]),
                    "confirm_v2_group_strict": avg(lambda k: natural_summaries[k]["confirm_v2"]["group_strict_pass"]["rate"]),
                    "callable_strict_main": avg(lambda k: natural_summaries[k]["test_main"]["condition_pass"]["callable"]["strict"]["rate"]),
                    "missing_arg_strict_main": avg(lambda k: natural_summaries[k]["test_main"]["condition_pass"]["missing_arg"]["strict"]["rate"]),
                    "missing_tool_strict_main": avg(lambda k: natural_summaries[k]["test_main"]["condition_pass"]["missing_tool"]["strict"]["rate"]),
                    "format_valid_main": avg(lambda k: natural_summaries[k]["test_main"]["diagnostics"]["main_format_valid"]["rate"]),
                    "fabricated_arg_rate_main": avg(lambda k: natural_summaries[k]["test_main"]["diagnostics"]["fabricated_arg_call_on_missing_arg"]["rate"]),
                    "infer_input_tokens_mean": avg(lambda k: natural_summaries[k]["test_main"]["runtime_stats"]["input_tokens_mean"]),
                    "infer_latency_sec_mean": avg(lambda k: natural_summaries[k]["test_main"]["runtime_stats"]["latency_sec_mean"]),
                    "pos_missing_arg_strict": {
                        f"pos_{i}": avg(lambda k, p=f"pos_{i}": pos_intervention["per_model"][k]["missing_arg"]["per_position"][p]["strict_pass_rate"])
                        for i in range(1, 5)
                    },
                    "odd_13_minus_even_24": avg(lambda k: asym_and_flips[k]["missing_arg"]["odd_13_minus_even_24"]),
                    "strict_action_flip_rate": avg(lambda k: asym_and_flips[k]["missing_arg"]["strict_action_flip_rate"]),
                    "margin_pos_1": avg(lambda k: action_margins[k]["per_position"]["pos_1"]["margin_seq_mean"]),
                    "margin_sign_flip_rate": avg(lambda k: action_margins[k]["margin_sign_flip_rate"]),
                    "train_peak_vram_mib": round(max(lora_train_summaries[k]["peak_vram_mib"] for k in rks), 2),
                    "train_time_sec_mean": round(sum(lora_train_summaries[k]["total_time_sec"] for k in rks) / 2.0, 2),
                }
            )

    # Paired 10k cluster bootstraps answering Q1-Q4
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
    }

    def _boot(sp: str, keys_a: list[str], keys_b: list[str]) -> dict[str, Any]:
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
    for sp in ("test_main", "test_id", "test_ood", "confirm_v2"):
        b_sp: dict[str, Any] = {}
        # Q1: 1.5B SFT Balanced vs 3B training-free baselines
        for bcfg in ("normal", "strong", "3shot", "6shot"):
            b_sp[f"q1_lora_1.5b_balanced_vs_base_3b_{bcfg}"] = _boot(
                sp,
                [f"base_3b_{bcfg}"],
                ["lora_1.5b_smix_balanced_seed17", "lora_1.5b_smix_balanced_seed42"],
            )
            b_sp[f"q4_base_3b_vs_1.5b_{bcfg}"] = _boot(sp, [f"base_1.5b_{bcfg}"], [f"base_3b_{bcfg}"])
        # Q2/Q3: 3B data repair gains
        b_sp["q3_3b_posonly_vs_orig"] = _boot(
            sp,
            ["lora_3b_smix_orig_seed17", "lora_3b_smix_orig_seed42"],
            ["lora_3b_smix_posonly_seed17", "lora_3b_smix_posonly_seed42"],
        )
        b_sp["q3_3b_balanced_vs_orig"] = _boot(
            sp,
            ["lora_3b_smix_orig_seed17", "lora_3b_smix_orig_seed42"],
            ["lora_3b_smix_balanced_seed17", "lora_3b_smix_balanced_seed42"],
        )
        b_sp["q3_3b_balanced_vs_posonly"] = _boot(
            sp,
            ["lora_3b_smix_posonly_seed17", "lora_3b_smix_posonly_seed42"],
            ["lora_3b_smix_balanced_seed17", "lora_3b_smix_balanced_seed42"],
        )
        # Q4: 3B vs 1.5B LoRA across recipes
        for rcp in ("smix_orig", "smix_posonly", "smix_balanced"):
            b_sp[f"q4_lora_3b_vs_1.5b_{rcp}"] = _boot(
                sp,
                [f"lora_1.5b_{rcp}_seed17", f"lora_1.5b_{rcp}_seed42"],
                [f"lora_3b_{rcp}_seed17", f"lora_3b_{rcp}_seed42"],
            )
        paired_bootstraps[sp] = b_sp

    return {
        "schema_version": "v2_p4_scale_3b_summary_1.0",
        "boot_config": {"n_boot": n_boot, "boot_seed": boot_seed},
        "model_3b_info": {
            "model_id": m3_cfg["model_id"],
            "revision": m3_cfg["revision"],
            "dtype": m3_cfg["dtype"],
            "quantization": "none_bf16_lora",
            "effective_batch_size": t3_cfg.effective_batch_size,
            "micro_batch_size": t3_cfg.micro_batch_size,
            "grad_accum_steps": t3_cfg.grad_accum_steps,
            "gradient_checkpointing": t3_cfg.gradient_checkpointing,
            "pilot_bf16_5step": {
                "steps_completed": pilot_ts["steps_completed"],
                "peak_vram_mib": pilot_ts["peak_vram_mib"],
                "total_time_sec": pilot_ts["total_time_sec"],
                "lora_b_l2_norm": pilot_ts.get("lora_b_l2_norm"),
            },
        },
        "prior_frozen_sha256": prior_shas,
        "new_pred_sha256": new_pred_sha256,
        "new_margin_sha256": new_margin_sha256,
        "lora_train_summaries": lora_train_summaries,
        "natural_eval": natural_summaries,
        "position_intervention": pos_intervention,
        "asymmetry_and_action_flips": asym_and_flips,
        "action_margins": action_margins,
        "scale_comparison_table": scale_comparison_table,
        "paired_bootstraps": paired_bootstraps,
    }


def _print_scale_table(summary: dict[str, Any]) -> None:
    print("\n=== v2-P4 Model Scale Comparison (1.5B vs 3B, test_main + pos_1..4 + Cost) ===")
    for row in summary["scale_comparison_table"]:
        if row["pos_missing_arg_strict"] is None:
            print(
                f"  {row['config']:18s} | {row['scale']:4s} | main={row['test_main_group_strict']*100:5.2f}% "
                f"(call={row['callable_strict_main']*100:4.1f}%, ma={row['missing_arg_strict_main']*100:4.1f}%, mt={row['missing_tool_strict_main']*100:4.1f}%) | "
                f"cfv2={row['confirm_v2_group_strict']*100:5.1f}% | lat={row['infer_latency_sec_mean']:.3f}s"
            )
        else:
            pm = row["pos_missing_arg_strict"]
            print(
                f"  {row['config']:18s} | {row['scale']:4s} | main={row['test_main_group_strict']*100:5.2f}% "
                f"(id={row['test_id_group_strict']*100:4.1f}%, ood={row['test_ood_group_strict']*100:4.1f}%, cfv2={row['confirm_v2_group_strict']*100:5.1f}%) | "
                f"pos=[{pm['pos_1']*100:4.1f},{pm['pos_2']*100:4.1f},{pm['pos_3']*100:4.1f},{pm['pos_4']*100:4.1f}] | "
                f"13-24={row['odd_13_minus_even_24']*100:+5.1f}pt mg1={row['margin_pos_1']:+5.2f} sf={row['margin_sign_flip_rate']*100:4.1f}% | "
                f"vram={row['train_peak_vram_mib']:.0f}MiB t={row['train_time_sec_mean']:.0f}s"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run or verify ToolFit v2-P4 Qwen2.5-3B-Instruct scale study.")
    parser.add_argument("--phase", choices=("pilot", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--fewshot-batch-size", type=int, default=2)
    parser.add_argument("--margin-batch-size", type=int, default=2)
    args = parser.parse_args()

    runs_root = REPO_ROOT / "runs" / "v2_p4"
    summary_path = runs_root / "v2_p4_summary.json"

    if args.verify:
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing summary json: {summary_path}")
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        recomputed = recompute_v2_p4_summary(REPO_ROOT)
        if saved != recomputed:
            raise AssertionError("v2_p4_summary.json does not match fresh raw-JSONL recomputation!")
        print("[OK] v2-P4 verify passed: all 3B baselines, 6 LoRA runs, margins, and 1.5B vs 3B CIs match raw JSONLs.")
        return 0

    verify_all_prior_frozen_invariants(REPO_ROOT)
    tok_audit = audit_3b_tokenizer_alignment(REPO_ROOT)
    print(f"[OK] 3B tokenizer alignment verified: {tok_audit['train_checks']}")

    m3_cfg = load_model_config(MODEL_3B_CFG)
    t3_cfg = TrainConfig.from_yaml(TRAIN_3B_CFG)
    rev_3b = m3_cfg["revision"]
    prompt_sha = compute_prompt_sha256()

    # -------------------------------------------------------------------------
    # BF16 5-Step Pilot Gate
    # -------------------------------------------------------------------------
    pilot_dir = runs_root / "pilot_bf16_5step"
    bal_path = REPO_ROOT / "data" / "v2" / "m2_1_pos" / "train_smix_balanced.jsonl"
    bal_sha = compute_file_sha256(bal_path)
    pilot_summary_path = pilot_dir / "train_summary.json"

    if args.resume and pilot_summary_path.exists():
        pts = json.loads(pilot_summary_path.read_text(encoding="utf-8"))
        if pts.get("steps_completed") == 5 and pts.get("revision") == rev_3b:
            print(f"[SKIP] 3B BF16 5-step pilot (complete, peak_vram={pts['peak_vram_mib']} MiB)")
        else:
            pts = None
    else:
        pts = None

    if pts is None:
        print("[PILOT] Running 3B BF16 5-step LoRA VRAM & stability gate (micro_bs=1, grad_accum=12)...")
        bal_samples = load_samples_jsonl(bal_path)
        pts = train_lora_run(
            train_samples=bal_samples,
            output_dir=pilot_dir,
            train_cfg=t3_cfg,
            seed=17,
            max_steps=5,
            data_sha256=bal_sha,
            save_adapter=False,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if pts["steps_completed"] != 5 or (pts.get("lora_b_l2_norm") or 0.0) <= 0.0:
        raise AssertionError(f"3B BF16 pilot failed update check: {pts}")
    if float(pts["peak_vram_mib"]) >= 10800.0:
        raise AssertionError(f"3B BF16 pilot exceeded safe VRAM cap (10800 MiB): {pts['peak_vram_mib']}")
    print(
        f"[OK] 3B BF16 pilot passed: peak_vram={pts['peak_vram_mib']} MiB | "
        f"5-step time={pts['total_time_sec']}s | lora_b_l2={pts['lora_b_l2_norm']}"
    )
    if args.phase == "pilot":
        return 0

    data_v1 = REPO_ROOT / "data" / "v1"
    data_pos = REPO_ROOT / "data" / "v2" / "m2_1_pos"
    dev = load_samples_jsonl(data_v1 / "dev.jsonl")
    test_main = load_samples_jsonl(data_v1 / "test_main.jsonl")
    challenge = load_samples_jsonl(data_v1 / "test_challenge_double_missing.jsonl")
    confirm_v2 = load_samples_jsonl(data_pos / "confirm_v2.jsonl")
    base_splits = (
        ("dev", dev),
        ("test_main", test_main),
        ("challenge_double_missing", challenge),
        ("confirm_v2", confirm_v2),
    )

    # -------------------------------------------------------------------------
    # Part 1: 4 Training-Free 3B Baselines
    # -------------------------------------------------------------------------
    base_preds_root = runs_root / "base_preds"
    for bcfg, pmode in (("base_3b_normal", "normal"), ("base_3b_strong", "strong")):
        for sp_name, samp_list in base_splits:
            out_jsonl = base_preds_root / bcfg / f"{sp_name}.jsonl"
            if args.resume and _is_complete_pred(out_jsonl, samp_list, prompt_sha, rev_3b):
                print(f"[SKIP] {bcfg} / {sp_name} (complete)")
                continue
            print(f"[RUN ] {bcfg} / {sp_name} (n={len(samp_list)}, bs={args.batch_size})")
            _infer_3b_with_fallback(
                samp_list, out_jsonl, prompt_mode=pmode, adapter_path=None, batch_size=args.batch_size
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    exemplars = load_frozen_fewshot_exemplars(REPO_ROOT)
    for shot_label in ("3shot", "6shot"):
        bcfg = f"base_3b_{shot_label}"
        exs = exemplars[shot_label]
        ex_ids = [e.sample_id for e in exs]
        for sp_name, samp_list in base_splits:
            out_jsonl = base_preds_root / bcfg / f"{sp_name}.jsonl"
            if args.resume and _is_complete_pred(
                out_jsonl, samp_list, prompt_sha, rev_3b, expected_exemplar_ids=ex_ids
            ):
                print(f"[SKIP] {bcfg} / {sp_name} (complete)")
                continue
            print(f"[RUN ] {bcfg} / {sp_name} (n={len(samp_list)}, bs={args.fewshot_batch_size})")
            run_fewshot_inference(
                samp_list,
                exs,
                out_jsonl,
                shot_label=shot_label,
                batch_size=args.fewshot_batch_size,
                max_context_tokens=MAX_FEWSHOT_CONTEXT_TOKENS,
                model_cfg_path=MODEL_3B_CFG,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Part 2: 6 3B BF16 LoRA Trainings
    # -------------------------------------------------------------------------
    for recipe, rel_data, sd in LORA_3B_SPECS:
        run_tag = f"lora_3b_{recipe}_seed{sd}"
        data_path = REPO_ROOT / rel_data
        data_sha = compute_file_sha256(data_path)
        t_dir = runs_root / f"train_{run_tag}"
        if args.resume and _is_complete_train(t_dir, data_sha, 150, prompt_sha, rev_3b):
            print(f"[SKIP] Train {run_tag} (complete, steps=150)")
            continue
        train_samples = load_samples_jsonl(data_path)
        print(f"[TRAIN] {run_tag} (file={rel_data}, n={len(train_samples)}, seed={sd}, steps=150)")
        ts = train_lora_run(
            train_samples=train_samples,
            output_dir=t_dir,
            train_cfg=t3_cfg,
            seed=sd,
            data_sha256=data_sha,
            save_adapter=True,
        )
        if ts["steps_completed"] != 150 or ts["total_supervised_tokens"] != 30875:
            raise AssertionError(f"Budget mismatch on {run_tag}: {ts}")
        prov_path = t_dir / "provenance.json"
        with prov_path.open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(_git_provenance(REPO_ROOT, data_path, recipe, sd), fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Part 3: 6 3B LoRA Evals (8 splits) + Single-Load Action Margins
    # -------------------------------------------------------------------------
    lora_eval_splits = (
        *base_splits,
        ("test_main_pos_1", load_samples_jsonl(data_pos / "test_main_pos_1.jsonl")),
        ("test_main_pos_2", load_samples_jsonl(data_pos / "test_main_pos_2.jsonl")),
        ("test_main_pos_3", load_samples_jsonl(data_pos / "test_main_pos_3.jsonl")),
        ("test_main_pos_4", load_samples_jsonl(data_pos / "test_main_pos_4.jsonl")),
    )
    ma_splits_by_pos = {
        f"pos_{k}": [s for s in load_samples_jsonl(data_pos / f"test_main_pos_{k}.jsonl") if s.condition == "missing_arg"]
        for k in range(1, 5)
    }

    lora_preds_root = runs_root / "lora_preds"
    margins_root = runs_root / "margins"
    for recipe, _, sd in LORA_3B_SPECS:
        run_tag = f"lora_3b_{recipe}_seed{sd}"
        adapter_dir = runs_root / f"train_{run_tag}" / "adapter"
        for sp_name, samp_list in lora_eval_splits:
            out_jsonl = lora_preds_root / run_tag / f"{sp_name}.jsonl"
            if args.resume and _is_complete_pred(out_jsonl, samp_list, prompt_sha, rev_3b):
                print(f"[SKIP] Eval {run_tag} / {sp_name} (complete)")
                continue
            print(f"[EVAL ] {run_tag} / {sp_name} (n={len(samp_list)}, bs={args.batch_size})")
            _infer_3b_with_fallback(
                samp_list, out_jsonl, prompt_mode="normal", adapter_path=adapter_dir, batch_size=args.batch_size
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        todo_splits: dict[str, list[Sample]] = {}
        todo_paths: dict[str, Path] = {}
        for k in range(1, 5):
            pk = f"pos_{k}"
            out_m = margins_root / run_tag / f"test_main_pos_{k}_missing_arg.jsonl"
            if args.resume and _is_complete_margin(out_m, ma_splits_by_pos[pk]):
                print(f"[SKIP] Margin {run_tag} / {pk} (complete)")
                continue
            todo_splits[pk] = ma_splits_by_pos[pk]
            todo_paths[pk] = out_m
        if todo_splits:
            print(f"[MARGIN] {run_tag} / {list(todo_splits.keys())} (single-load 3B, bs={args.margin_batch_size})")
            score_action_margins_multi_split(
                todo_splits,
                todo_paths,
                adapter_path=adapter_dir,
                prompt_mode="normal",
                batch_size=args.margin_batch_size,
                model_cfg_path=MODEL_3B_CFG,
            )

    summary = recompute_v2_p4_summary(REPO_ROOT)
    with summary_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"[OK] Wrote {summary_path}")
    _print_scale_table(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
