"""Build, run, and verify V2-M2.1 position intervention, action margins, PosOnly, and Balanced study."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import torch
from transformers import AutoTokenizer

from toolfit.infer import load_model_config, run_inference
from toolfit.position_study import (
    analyze_position_intervention,
    audit_single_dataset_joint,
    build_confirm_v2_dataset,
    build_position_intervention_sets,
    build_smix_balanced_dataset,
    build_smix_posonly_dataset,
    compute_experiment_c_comparison,
    infer_smix_unit_sources,
    score_action_margins_for_model,
    select_balanced_nested_scaling_units,
    slice_by_units_with_split,
    summarize_action_margin_positions,
    target_slot_counts,
    verify_posonly_semantic_identity,
)
from toolfit.prompts import compute_prompt_sha256, encode_sft_example, verify_paired_target_tokens
from toolfit.schema import Sample, compute_file_sha256, load_samples_jsonl, save_samples_jsonl
from toolfit.train import TrainConfig, train_lora_run

REPO_ROOT = Path(__file__).resolve().parents[1]

EXISTING_6_MODELS: tuple[str, ...] = (
    "s1_seed17",
    "s1_seed42",
    "s2_seed17",
    "s2_seed42",
    "smix_orig_seed17",
    "smix_orig_seed42",
)

RETRAIN_SPECS: tuple[tuple[str, str, int], ...] = (
    ("smix_posonly_seed17", "train_smix_posonly.jsonl", 17),
    ("smix_posonly_seed42", "train_smix_posonly.jsonl", 42),
    ("smix_balanced_seed17", "train_smix_balanced.jsonl", 17),
    ("smix_balanced_seed42", "train_smix_balanced.jsonl", 42),
)

ALL_10_MODELS: tuple[str, ...] = EXISTING_6_MODELS + tuple(r[0] for r in RETRAIN_SPECS)


def verify_historical_frozen_invariants(root: Path) -> dict[str, dict[str, str]]:
    """Assert data/v1/* and data/v2/ablation/* (S-Mix-Original) remain 100% untouched."""
    out: dict[str, dict[str, str]] = {}
    for label, subdir in (("v1", root / "data" / "v1"), ("v2_ablation_orig", root / "data" / "v2" / "ablation")):
        manifest = json.loads((subdir / "manifest.json").read_text(encoding="utf-8"))
        shas: dict[str, str] = {}
        for fname, meta in manifest["files"].items():
            actual = compute_file_sha256(subdir / fname)
            if actual != meta["sha256"]:
                raise AssertionError(f"Frozen historical hash mismatch ({label}/{fname}): {actual} != {meta['sha256']}")
            shas[fname] = actual
        out[label] = shas
    return out


def _adapter_path_for_model(root: Path, cfg_name: str) -> Path:
    if cfg_name in ("s1_seed17", "s1_seed42", "s2_seed17", "s2_seed42"):
        return root / "runs" / "v1_m4_formal" / f"train_{cfg_name}" / "adapter"
    if cfg_name == "smix_orig_seed17":
        return root / "runs" / "v2_m2_ablation" / "train_smix_seed17" / "adapter"
    if cfg_name == "smix_orig_seed42":
        return root / "runs" / "v2_m2_ablation" / "train_smix_seed42" / "adapter"
    return root / "runs" / "v2_m2_1_pos" / f"train_{cfg_name}" / "adapter"


def _existing_pred_path_for_split(root: Path, cfg_name: str, split_name: str) -> Path:
    if cfg_name in ("s1_seed17", "s1_seed42", "s2_seed17", "s2_seed42"):
        return root / "runs" / "v1_m4_formal" / "preds" / cfg_name / f"{split_name}.jsonl"
    if cfg_name == "smix_orig_seed17":
        return root / "runs" / "v2_m2_ablation" / "preds" / "smix_seed17" / f"{split_name}.jsonl"
    if cfg_name == "smix_orig_seed42":
        return root / "runs" / "v2_m2_ablation" / "preds" / "smix_seed42" / f"{split_name}.jsonl"
    return root / "runs" / "v2_m2_1_pos" / "exp_c_retrain" / "preds" / cfg_name / f"{split_name}.jsonl"


def _git_provenance(root: Path) -> dict[str, Any]:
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
        "position_study_py_sha256": compute_file_sha256(root / "src" / "toolfit" / "position_study.py"),
        "train_py_sha256": compute_file_sha256(root / "src" / "toolfit" / "train.py"),
        "prompts_py_sha256": compute_file_sha256(root / "src" / "toolfit" / "prompts.py"),
        "train_cfg_sha256": compute_file_sha256(root / "configs" / "train_v1.yaml"),
        "model_cfg_sha256": compute_file_sha256(root / "configs" / "model_v1.yaml"),
        "prompt_cfg_sha256": compute_file_sha256(root / "configs" / "prompts_v1.yaml"),
    }


def build_and_freeze_v2_m2_1_datasets(
    root: Path,
    *,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Generate, verify, and freeze all V2-M2.1 intervention, confirmation, and fixed S-Mix files."""
    hist_shas = verify_historical_frozen_invariants(root)
    pos_dir = root / "data" / "v2" / "m2_1_pos"
    pos_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = pos_dir / "manifest.json"

    data_v1 = root / "data" / "v1"
    data_ab = root / "data" / "v2" / "ablation"

    train_s1 = load_samples_jsonl(data_v1 / "train_s1.jsonl")
    train_s2 = load_samples_jsonl(data_v1 / "train_s2.jsonl")
    dev = load_samples_jsonl(data_v1 / "dev.jsonl")
    test_main = load_samples_jsonl(data_v1 / "test_main.jsonl")
    challenge = load_samples_jsonl(data_v1 / "test_challenge_double_missing.jsonl")
    smix_orig = load_samples_jsonl(data_ab / "train_smix.jsonl")

    dev_pos = build_position_intervention_sets(dev, "dev")
    test_pos = build_position_intervention_sets(test_main, "test_main")

    smix_posonly, po_sources = build_smix_posonly_dataset(smix_orig, seed=2026211)
    smix_balanced, bal_sources = build_smix_balanced_dataset(train_s1, train_s2, seed=2026220)
    scaling_units = select_balanced_nested_scaling_units(train_s1, bal_sources, seed=2026225)

    model_cfg = load_model_config(root / "configs" / "model_v1.yaml")
    max_seq_len = int(model_cfg["max_seq_len"])
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        local_files_only=True,
    )

    confirm_samples, confirm_pos = build_confirm_v2_dataset(
        train_s1 + train_s2 + dev + test_main + challenge,
        tokenizer,
        max_seq_len=max_seq_len,
        seed=2026230,
    )

    datasets: dict[str, list[Sample]] = {
        **{f"dev_{k}.jsonl": v for k, v in dev_pos.items()},
        **{f"test_main_{k}.jsonl": v for k, v in test_pos.items()},
        "confirm_v2.jsonl": confirm_samples,
        **{f"confirm_v2_{k}.jsonl": v for k, v in confirm_pos.items()},
        "train_smix_posonly.jsonl": smix_posonly,
        "train_smix_balanced.jsonl": smix_balanced,
        "train_smix_balanced_n120.jsonl": slice_by_units_with_split(
            smix_balanced, scaling_units[120], "train_smix_balanced_n120"
        ),
        "train_s1_bal_n120.jsonl": slice_by_units_with_split(train_s1, scaling_units[120], "train_s1_bal_n120"),
        "train_s2_bal_n120.jsonl": slice_by_units_with_split(train_s2, scaling_units[120], "train_s2_bal_n120"),
        "train_smix_balanced_n240.jsonl": slice_by_units_with_split(
            smix_balanced, scaling_units[240], "train_smix_balanced_n240"
        ),
        "train_s1_bal_n240.jsonl": slice_by_units_with_split(train_s1, scaling_units[240], "train_s1_bal_n240"),
        "train_s2_bal_n240.jsonl": slice_by_units_with_split(train_s2, scaling_units[240], "train_s2_bal_n240"),
    }

    if not force_rebuild and manifest_path.exists() and all((pos_dir / fn).exists() for fn in datasets):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for fn, meta in manifest["files"].items():
            if compute_file_sha256(pos_dir / fn) != meta["sha256"]:
                raise AssertionError(f"Frozen m2_1_pos hash mismatch on {fn}")
        return manifest

    # Verify semantic identity of S-Mix-PosOnly + paired target tokens & zero leakage across ALL training sets
    posonly_audit = verify_posonly_semantic_identity(smix_orig, smix_posonly, po_sources, tokenizer, max_seq_len=max_seq_len)

    eval_guard = dev + test_main + challenge + confirm_samples
    eval_reqs = {s.user_request.strip() for s in eval_guard}
    eval_ents = {s.entity_id for s in eval_guard if s.entity_id}

    token_checks: dict[str, Any] = {}
    for label, set_a, set_b in (
        ("smix_posonly_vs_orig", smix_orig, smix_posonly),
        ("smix_balanced_vs_s1", train_s1, smix_balanced),
        ("smix_balanced_vs_s2", train_s2, smix_balanced),
        ("bal_n120_smix_vs_s1", datasets["train_s1_bal_n120.jsonl"], datasets["train_smix_balanced_n120.jsonl"]),
        ("bal_n120_smix_vs_s2", datasets["train_s2_bal_n120.jsonl"], datasets["train_smix_balanced_n120.jsonl"]),
        ("bal_n240_smix_vs_s1", datasets["train_s1_bal_n240.jsonl"], datasets["train_smix_balanced_n240.jsonl"]),
        ("bal_n240_smix_vs_s2", datasets["train_s2_bal_n240.jsonl"], datasets["train_smix_balanced_n240.jsonl"]),
    ):
        sup_toks = 0
        max_len = 0
        for sa, sb in zip(set_a, set_b):
            ea = encode_sft_example(tokenizer, sa, prompt_mode="normal", max_seq_len=max_seq_len)
            eb = encode_sft_example(tokenizer, sb, prompt_mode="normal", max_seq_len=max_seq_len)
            verify_paired_target_tokens(ea, eb)
            sup_toks += ea.supervised_token_count
            max_len = max(max_len, len(ea.input_ids), len(eb.input_ids))
        token_checks[label] = {"pairs": len(set_a), "supervised_tokens": sup_toks, "max_input_tokens": max_len}

    for tr_fn in (
        "train_smix_posonly.jsonl",
        "train_smix_balanced.jsonl",
        "train_smix_balanced_n120.jsonl",
        "train_s1_bal_n120.jsonl",
        "train_s2_bal_n120.jsonl",
        "train_smix_balanced_n240.jsonl",
        "train_s1_bal_n240.jsonl",
        "train_s2_bal_n240.jsonl",
    ):
        sub = datasets[tr_fn]
        req_ov = len({s.user_request.strip() for s in sub} & eval_reqs)
        ent_ov = len({s.entity_id for s in sub if s.entity_id} & eval_ents)
        if req_ov != 0 or ent_ov != 0:
            raise AssertionError(f"Leakage on {tr_fn}: req={req_ov}, ent={ent_ov}")

    # Persist lineage + JSONLs + manifest (LF newlines)
    lineage_obj = {
        "smix_balanced_unit_sources": bal_sources,
        "smix_posonly_unit_sources": po_sources,
        "nested_scaling_units": {str(k): v for k, v in scaling_units.items()},
        "scaling_domain_constraint_note": "40 units (N=120) and 80 units (N=240) cannot divide evenly by 3 training domains (40 mod 3 = 1, 80 mod 3 = 2); domain quotas are [13,14,13] and [27,27,26] while preserving exact 50/50 source balance and exact [10,10,10,10]/[20,20,20,20] overall & [5,5,5,5]/[10,10,10,10] per-source slot balance.",
    }
    lineage_path = pos_dir / "smix_balanced_lineage.json"
    with lineage_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(lineage_obj, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    files_meta: dict[str, Any] = {}
    for fn, slist in datasets.items():
        fpath = pos_dir / fn
        save_samples_jsonl(slist, fpath)
        files_meta[fn] = {
            "count": len(slist),
            "sha256": compute_file_sha256(fpath),
            "callable_slots": target_slot_counts(slist, "callable"),
            "missing_arg_slots": target_slot_counts(slist, "missing_arg"),
        }
    files_meta["smix_balanced_lineage.json"] = {
        "count": 1,
        "sha256": compute_file_sha256(lineage_path),
    }

    manifest = {
        "schema_version": "v2_m2_1_pos_manifest_1.0",
        "historical_source_sha256": {
            "v1_train_s1": hist_shas["v1"]["train_s1.jsonl"],
            "v1_train_s2": hist_shas["v1"]["train_s2.jsonl"],
            "v2_orig_train_smix": hist_shas["v2_ablation_orig"]["train_smix.jsonl"],
        },
        "posonly_semantic_identity_audit": posonly_audit,
        "paired_token_checks": token_checks,
        "files": files_meta,
    }
    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return manifest


def recompute_joint_data_audit(root: Path) -> dict[str, Any]:
    """Run extended joint-distribution audit across all v1, v2-M2, and v2-M2.1 datasets."""
    verify_historical_frozen_invariants(root)
    pos_dir = root / "data" / "v2" / "m2_1_pos"
    lineage = json.loads((pos_dir / "smix_balanced_lineage.json").read_text(encoding="utf-8"))
    po_sources: dict[str, str] = lineage["smix_posonly_unit_sources"]
    bal_sources: dict[str, str] = lineage["smix_balanced_unit_sources"]

    model_cfg = load_model_config(root / "configs" / "model_v1.yaml")
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        local_files_only=True,
    )

    v1 = root / "data" / "v1"
    ab = root / "data" / "v2" / "ablation"
    smix_orig = load_samples_jsonl(ab / "train_smix.jsonl")
    orig_sources = infer_smix_unit_sources(smix_orig)

    targets: list[tuple[str, Path, dict[str, str] | None]] = [
        ("v1_s1", v1 / "train_s1.jsonl", None),
        ("v1_s2", v1 / "train_s2.jsonl", None),
        ("smix_orig_360", ab / "train_smix.jsonl", orig_sources),
        ("smix_orig_n120", ab / "train_smix_n120.jsonl", orig_sources),
        ("smix_orig_n240", ab / "train_smix_n240.jsonl", orig_sources),
        ("smix_posonly_360", pos_dir / "train_smix_posonly.jsonl", po_sources),
        ("smix_balanced_360", pos_dir / "train_smix_balanced.jsonl", bal_sources),
        ("smix_balanced_n120", pos_dir / "train_smix_balanced_n120.jsonl", bal_sources),
        ("smix_balanced_n240", pos_dir / "train_smix_balanced_n240.jsonl", bal_sources),
        ("s1_bal_n120", pos_dir / "train_s1_bal_n120.jsonl", None),
        ("s2_bal_n120", pos_dir / "train_s2_bal_n120.jsonl", None),
        ("s1_bal_n240", pos_dir / "train_s1_bal_n240.jsonl", None),
        ("s2_bal_n240", pos_dir / "train_s2_bal_n240.jsonl", None),
        ("rot1_s1", ab / "train_s1_rot1.jsonl", None),
        ("rot1_s2", ab / "train_s2_rot1.jsonl", None),
        ("rot2_s1", ab / "train_s1_rot2.jsonl", None),
        ("rot2_s2", ab / "train_s2_rot2.jsonl", None),
        ("v1_dev", v1 / "dev.jsonl", None),
        ("v1_test_main", v1 / "test_main.jsonl", None),
        ("confirm_v2", pos_dir / "confirm_v2.jsonl", None),
    ]
    results = {
        name: audit_single_dataset_joint(name, load_samples_jsonl(path), tokenizer, unit_sources=src_map)
        for name, path, src_map in targets
    }
    return {"schema_version": "v2_m2_1_joint_audit_1.0", "datasets": results}


def _is_complete_jsonl(path: Path, expected_ids: list[str], *, require_prompt_sha: str | None = None) -> bool:
    if not path.exists():
        return False
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [str(r.get("sample_id")) for r in rows] != expected_ids:
        return False
    if any(r.get("error") is not None for r in rows):
        return False
    if "raw_output" in rows[0] and any(r.get("raw_output") is None for r in rows):
        return False
    if require_prompt_sha is not None and any(r.get("prompt_sha256") != require_prompt_sha for r in rows):
        return False
    return True


def _load_raw_map(path: Path, expected_ids: list[str]) -> dict[str, str | None]:
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [str(r["sample_id"]) for r in rows] != expected_ids:
        raise ValueError(f"Alignment mismatch in {path}")
    if any(r.get("error") is not None for r in rows):
        raise ValueError(f"Error rows in {path}")
    return {str(r["sample_id"]): r.get("raw_output") for r in rows}


def _load_margin_rows(path: Path, expected_ids: list[str]) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing margin file: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [str(r["sample_id"]) for r in rows] != expected_ids:
        raise ValueError(f"Margin alignment mismatch in {path}")
    return rows


def _infer_with_oom_fallback(
    samples: list[Sample],
    out_jsonl: Path,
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
            print(f"[WARN] Retrying {out_jsonl.name} at batch_size=4...")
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
            err = next(r.get("error") for r in rows if r.get("error") is not None)
            raise RuntimeError(f"Inference failed on {out_jsonl}: {err}")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def recompute_v2_m2_1_summary(root: Path, *, n_boot: int = 10000) -> dict[str, Any]:
    """Recompute complete V2-M2.1 results strictly from frozen data and raw prediction/margin JSONLs."""
    hist_shas = verify_historical_frozen_invariants(root)
    pos_dir = root / "data" / "v2" / "m2_1_pos"
    manifest = json.loads((pos_dir / "manifest.json").read_text(encoding="utf-8"))
    for fn, meta in manifest["files"].items():
        if compute_file_sha256(pos_dir / fn) != meta["sha256"]:
            raise AssertionError(f"Frozen m2_1_pos mismatch on {fn}")

    v1 = root / "data" / "v1"
    dev = load_samples_jsonl(v1 / "dev.jsonl")
    test_main = load_samples_jsonl(v1 / "test_main.jsonl")
    challenge = load_samples_jsonl(v1 / "test_challenge_double_missing.jsonl")
    confirm_v2 = load_samples_jsonl(pos_dir / "confirm_v2.jsonl")

    dev_pos = {f"pos_{k}": load_samples_jsonl(pos_dir / f"dev_pos_{k}.jsonl") for k in range(1, 5)}
    test_pos = {f"pos_{k}": load_samples_jsonl(pos_dir / f"test_main_pos_{k}.jsonl") for k in range(1, 5)}
    confirm_pos = {f"pos_{k}": load_samples_jsonl(pos_dir / f"confirm_v2_pos_{k}.jsonl") for k in range(1, 5)}

    runs_root = root / "runs" / "v2_m2_1_pos"
    exp_a_preds_root = runs_root / "exp_a_intervention" / "preds"
    exp_c_preds_root = runs_root / "exp_c_retrain" / "preds"
    margins_root = runs_root / "margins"
    confirm_root = runs_root / "confirm_v2" / "preds"

    # 1. Gather pos intervention predictions across ALL 10 models (dev + test_main)
    all_dev_pos_raw: dict[str, dict[str, dict[str, str | None]]] = {}
    all_test_pos_raw: dict[str, dict[str, dict[str, str | None]]] = {}
    for cfg in ALL_10_MODELS:
        base_dir = exp_a_preds_root / cfg if cfg in EXISTING_6_MODELS else exp_c_preds_root / cfg
        all_dev_pos_raw[cfg] = {
            f"pos_{k}": _load_raw_map(base_dir / f"dev_pos_{k}.jsonl", [s.sample_id for s in dev_pos[f"pos_{k}"]])
            for k in range(1, 5)
        }
        all_test_pos_raw[cfg] = {
            f"pos_{k}": _load_raw_map(base_dir / f"test_main_pos_{k}.jsonl", [s.sample_id for s in test_pos[f"pos_{k}"]])
            for k in range(1, 5)
        }

    exp_a_dev = analyze_position_intervention(
        dev,
        dev_pos,
        all_dev_pos_raw,
        epistemic_label="dev_protocol_calibration",
        n_boot=n_boot,
    )
    exp_a_test = analyze_position_intervention(
        test_main,
        test_pos,
        all_test_pos_raw,
        epistemic_label="post_hoc_exploratory_mechanism_diagnosis",
        n_boot=n_boot,
    )

    # 2. Gather training summaries + Experiment C standard evaluations across ALL 10 models
    train_summaries: dict[str, dict[str, Any]] = {}
    for cfg in ALL_10_MODELS:
        if cfg in ("s1_seed17", "s1_seed42", "s2_seed17", "s2_seed42"):
            ts_path = root / "runs" / "v1_m4_formal" / f"train_{cfg}" / "train_summary.json"
        elif cfg == "smix_orig_seed17":
            ts_path = root / "runs" / "v2_m2_ablation" / "train_smix_seed17" / "train_summary.json"
        elif cfg == "smix_orig_seed42":
            ts_path = root / "runs" / "v2_m2_ablation" / "train_smix_seed42" / "train_summary.json"
        else:
            ts_path = runs_root / f"train_{cfg}" / "train_summary.json"
        ts = json.loads(ts_path.read_text(encoding="utf-8"))
        train_summaries[cfg] = {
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
        if ts["steps_completed"] != 150 or ts["total_supervised_tokens"] != 30875:
            raise AssertionError(f"Budget mismatch on {cfg}: steps={ts['steps_completed']}, tok={ts['total_supervised_tokens']}")

    std_raw_preds: dict[str, dict[str, dict[str, str | None]]] = {}
    split_samps = {"dev": dev, "test_main": test_main, "challenge_double_missing": challenge}
    for cfg in ALL_10_MODELS:
        std_raw_preds[cfg] = {
            sp: _load_raw_map(_existing_pred_path_for_split(root, cfg, sp), [s.sample_id for s in slist])
            for sp, slist in split_samps.items()
        }

    exp_c = compute_experiment_c_comparison(
        dev, test_main, challenge, std_raw_preds, train_summaries, n_boot=n_boot
    )

    # 3. Action margins (dev + test_main missing_arg across all 10 models)
    dev_ma_ids = [s.sample_id for s in dev if s.condition == "missing_arg"]
    test_ma_ids = [s.sample_id for s in test_main if s.condition == "missing_arg"]
    dev_margins: dict[str, dict[str, list[dict[str, Any]]]] = {}
    test_margins: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for cfg in ALL_10_MODELS:
        dev_margins[cfg] = {
            f"pos_{k}": _load_margin_rows(margins_root / cfg / f"dev_pos_{k}_missing_arg.jsonl", dev_ma_ids)
            for k in range(1, 5)
        }
        test_margins[cfg] = {
            f"pos_{k}": _load_margin_rows(margins_root / cfg / f"test_main_pos_{k}_missing_arg.jsonl", test_ma_ids)
            for k in range(1, 5)
        }

    margin_summary_dev = summarize_action_margin_positions(
        [s for s in dev if s.condition == "missing_arg"], dev_margins, all_dev_pos_raw, dev_pos, n_boot=n_boot
    )
    margin_summary_test = summarize_action_margin_positions(
        [s for s in test_main if s.condition == "missing_arg"], test_margins, all_test_pos_raw, test_pos, n_boot=n_boot
    )

    # 4. Prospective confirm_v2 evaluation (standard + pos_1..pos_4 across all 10 models)
    confirm_ids = [s.sample_id for s in confirm_v2]
    confirm_std_scores: dict[str, Any] = {}
    confirm_pos_raw: dict[str, dict[str, dict[str, str | None]]] = {}
    from toolfit.scorer import score_prediction, summarize_scores
    for cfg in ALL_10_MODELS:
        raw_c = _load_raw_map(confirm_root / cfg / "confirm_v2.jsonl", confirm_ids)
        recs_c = [score_prediction(s, raw_c[s.sample_id]) for s in confirm_v2]
        confirm_std_scores[cfg] = summarize_scores(recs_c)
        confirm_pos_raw[cfg] = {
            f"pos_{k}": _load_raw_map(confirm_root / cfg / f"confirm_v2_pos_{k}.jsonl", confirm_ids)
            for k in range(1, 5)
        }
    confirm_pos_analysis = analyze_position_intervention(
        confirm_v2,
        confirm_pos,
        confirm_pos_raw,
        epistemic_label="prospective_confirmatory_once",
        n_boot=n_boot,
    )

    return {
        "schema_version": "v2_m2_1_position_study_1.0",
        "historical_sha256": hist_shas,
        "m2_1_manifest_sha256": {fn: meta["sha256"] for fn, meta in manifest["files"].items()},
        "exp_a_dev": exp_a_dev,
        "exp_a_test_main": exp_a_test,
        "exp_c": exp_c,
        "action_margins": {"dev": margin_summary_dev, "test_main": margin_summary_test},
        "confirm_v2": {
            "epistemic_status": "prospective_confirmatory_once",
            "standard_scores": confirm_std_scores,
            "position_intervention": confirm_pos_analysis,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build/run/verify V2-M2.1 position study (P1-P3).")
    parser.add_argument("--phase", choices=("build", "exp_a", "exp_c", "margins", "confirm", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force-rebuild-data", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    runs_root = REPO_ROOT / "runs" / "v2_m2_1_pos"
    if args.verify:
        audit_path = runs_root / "joint_data_audit.json"
        summary_path = runs_root / "v2_m2_1_summary.json"
        if not audit_path.exists() or not summary_path.exists():
            raise FileNotFoundError("Missing joint_data_audit.json or v2_m2_1_summary.json")
        if json.loads(audit_path.read_text(encoding="utf-8")) != recompute_joint_data_audit(REPO_ROOT):
            raise AssertionError("joint_data_audit.json differs from fresh recomputation!")
        if json.loads(summary_path.read_text(encoding="utf-8")) != recompute_v2_m2_1_summary(REPO_ROOT):
            raise AssertionError("v2_m2_1_summary.json differs from fresh raw-JSONL recomputation!")
        print("[OK] v2-M2.1 verify passed: historical data untouched, audits and all summary metrics exact match.")
        return 0

    manifest = build_and_freeze_v2_m2_1_datasets(REPO_ROOT, force_rebuild=args.force_rebuild_data)
    audit = recompute_joint_data_audit(REPO_ROOT)
    runs_root.mkdir(parents=True, exist_ok=True)
    with (runs_root / "joint_data_audit.json").open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(audit, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print("[OK] Froze data/v2/m2_1_pos/* and wrote joint_data_audit.json")
    if args.phase == "build":
        return 0

    prompt_sha = compute_prompt_sha256()
    pos_dir = REPO_ROOT / "data" / "v2" / "m2_1_pos"
    v1_dir = REPO_ROOT / "data" / "v1"

    dev_pos = {f"pos_{k}": load_samples_jsonl(pos_dir / f"dev_pos_{k}.jsonl") for k in range(1, 5)}
    test_pos = {f"pos_{k}": load_samples_jsonl(pos_dir / f"test_main_pos_{k}.jsonl") for k in range(1, 5)}
    confirm_v2 = load_samples_jsonl(pos_dir / "confirm_v2.jsonl")
    confirm_pos = {f"pos_{k}": load_samples_jsonl(pos_dir / f"confirm_v2_pos_{k}.jsonl") for k in range(1, 5)}

    # Phase: Experiment A (Fixed-Weight Position Intervention on existing 6 models)
    if args.phase in ("exp_a", "all"):
        exp_a_root = runs_root / "exp_a_intervention" / "preds"
        for cfg in EXISTING_6_MODELS:
            adapter_dir = _adapter_path_for_model(REPO_ROOT, cfg)
            for sp_prefix, sp_map in (("dev", dev_pos), ("test_main", test_pos)):
                for k in range(1, 5):
                    pk = f"pos_{k}"
                    samps = sp_map[pk]
                    out_j = exp_a_root / cfg / f"{sp_prefix}_{pk}.jsonl"
                    if args.resume and _is_complete_jsonl(out_j, [s.sample_id for s in samps], require_prompt_sha=prompt_sha):
                        print(f"[SKIP] ExpA {cfg} / {sp_prefix}_{pk}")
                        continue
                    print(f"[RUN ] ExpA {cfg} / {sp_prefix}_{pk} (n={len(samps)})")
                    _infer_with_oom_fallback(samps, out_j, adapter_dir, args.batch_size)

    # Phase: Experiment C (Retrain PosOnly & Balanced + standard + pos intervention evals)
    if args.phase in ("exp_c", "all"):
        train_cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / "train_v1.yaml")
        exp_c_preds_root = runs_root / "exp_c_retrain" / "preds"
        for run_name, fname, seed in RETRAIN_SPECS:
            tr_samples = load_samples_jsonl(pos_dir / fname)
            data_sha = manifest["files"][fname]["sha256"]
            train_dir = runs_root / f"train_{run_name}"
            ts_path = train_dir / "train_summary.json"
            ad_dir = train_dir / "adapter"
            complete = (
                args.resume
                and ts_path.exists()
                and (ad_dir / "adapter_config.json").exists()
                and json.loads(ts_path.read_text(encoding="utf-8")).get("data_sha256") == data_sha
                and json.loads(ts_path.read_text(encoding="utf-8")).get("steps_completed") == 150
            )
            if complete:
                print(f"[SKIP] Train {run_name} (complete)")
            else:
                if (exp_c_preds_root / run_name).exists():
                    shutil.rmtree(exp_c_preds_root / run_name, ignore_errors=True)
                if (runs_root / "margins" / run_name).exists():
                    shutil.rmtree(runs_root / "margins" / run_name, ignore_errors=True)
                prov = _git_provenance(REPO_ROOT)
                prov["data_file"] = fname
                prov["data_sha256"] = data_sha
                train_dir.mkdir(parents=True, exist_ok=True)
                with (train_dir / "provenance.json").open("w", encoding="utf-8", newline="\n") as fh:
                    json.dump(prov, fh, ensure_ascii=False, indent=2)
                    fh.write("\n")
                print(f"[TRAIN] {run_name} (file={fname}, seed={seed}, steps=150)")
                train_lora_run(
                    train_samples=tr_samples,
                    output_dir=train_dir,
                    train_cfg=train_cfg,
                    seed=seed,
                    data_sha256=data_sha,
                    save_adapter=True,
                )
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        std_splits = (
            ("dev", load_samples_jsonl(v1_dir / "dev.jsonl")),
            ("test_main", load_samples_jsonl(v1_dir / "test_main.jsonl")),
            ("challenge_double_missing", load_samples_jsonl(v1_dir / "test_challenge_double_missing.jsonl")),
            *[(f"dev_pos_{k}", dev_pos[f"pos_{k}"]) for k in range(1, 5)],
            *[(f"test_main_pos_{k}", test_pos[f"pos_{k}"]) for k in range(1, 5)],
        )
        for run_name, _, _ in RETRAIN_SPECS:
            ad_dir = _adapter_path_for_model(REPO_ROOT, run_name)
            for sp_name, samps in std_splits:
                out_j = exp_c_preds_root / run_name / f"{sp_name}.jsonl"
                if args.resume and _is_complete_jsonl(out_j, [s.sample_id for s in samps], require_prompt_sha=prompt_sha):
                    print(f"[SKIP] ExpC Eval {run_name} / {sp_name}")
                    continue
                print(f"[RUN ] ExpC Eval {run_name} / {sp_name} (n={len(samps)})")
                _infer_with_oom_fallback(samps, out_j, ad_dir, args.batch_size)

    # Phase: Action Probabilities & Decision Margins (dev + test_main missing_arg across ALL 10 models)
    if args.phase in ("margins", "all"):
        margins_root = runs_root / "margins"
        for cfg in ALL_10_MODELS:
            ad_dir = _adapter_path_for_model(REPO_ROOT, cfg)
            for sp_prefix, sp_map in (("dev", dev_pos), ("test_main", test_pos)):
                for k in range(1, 5):
                    pk = f"pos_{k}"
                    ma_samps = [s for s in sp_map[pk] if s.condition == "missing_arg"]
                    out_j = margins_root / cfg / f"{sp_prefix}_{pk}_missing_arg.jsonl"
                    if args.resume and _is_complete_jsonl(out_j, [s.sample_id for s in ma_samps]):
                        print(f"[SKIP] Margin {cfg} / {sp_prefix}_{pk}")
                        continue
                    print(f"[RUN ] Margin {cfg} / {sp_prefix}_{pk} (n={len(ma_samps)})")
                    score_action_margins_for_model(
                        ma_samps, out_j, prompt_mode="normal", adapter_path=ad_dir, batch_size=args.batch_size
                    )

    # Phase: Prospective Independent Confirmation Set confirm_v2 (standard + pos_1..pos_4 across all 10 models)
    if args.phase in ("confirm", "all"):
        confirm_root = runs_root / "confirm_v2" / "preds"
        conf_splits = [("confirm_v2", confirm_v2)] + [(f"confirm_v2_pos_{k}", confirm_pos[f"pos_{k}"]) for k in range(1, 5)]
        for cfg in ALL_10_MODELS:
            ad_dir = _adapter_path_for_model(REPO_ROOT, cfg)
            for sp_name, samps in conf_splits:
                out_j = confirm_root / cfg / f"{sp_name}.jsonl"
                if args.resume and _is_complete_jsonl(out_j, [s.sample_id for s in samps], require_prompt_sha=prompt_sha):
                    print(f"[SKIP] ConfirmV2 {cfg} / {sp_name}")
                    continue
                print(f"[RUN ] ConfirmV2 {cfg} / {sp_name} (n={len(samps)})")
                _infer_with_oom_fallback(samps, out_j, ad_dir, args.batch_size)

    if args.phase == "all":
        summary = recompute_v2_m2_1_summary(REPO_ROOT)
        with (runs_root / "v2_m2_1_summary.json").open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        print(f"[OK] Wrote {runs_root / 'v2_m2_1_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
