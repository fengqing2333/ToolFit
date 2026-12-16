"""Run and verify ToolFit v2-P6: 5-seed stability, data-seed variance, and blind test_natgen_v2 eval."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import gc
import json
from pathlib import Path
import statistics
import subprocess
from typing import Any, Sequence

import torch
from transformers import AutoTokenizer

from toolfit.domains import OOD_DOMAINS, TRAIN_DOMAINS
from toolfit.fewshot import fewshot_token_audit, run_fewshot_inference
from toolfit.infer import load_model_config, run_inference
from toolfit.natgen_v2 import (
    DATA_SEED_VARIANTS,
    build_and_freeze_p6_datasets,
)
from toolfit.prompts import compute_prompt_sha256, encode_sft_example
from toolfit.schema import Sample, compute_file_sha256, load_samples_jsonl
from toolfit.scorer import ScoreRecord, score_prediction, summarize_scores
from toolfit.stats import (
    build_group_clusters,
    group_pass_map,
    stratified_paired_cluster_bootstrap,
)
from toolfit.train import TrainConfig, train_lora_run

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_1_5B_CFG = REPO_ROOT / "configs" / "model_v1.yaml"
TRAIN_1_5B_CFG = REPO_ROOT / "configs" / "train_v1.yaml"
MODEL_3B_CFG = REPO_ROOT / "configs" / "model_3b_v2.yaml"

CORE_SEEDS: tuple[int, ...] = (17, 42, 73, 101, 2026)
NEW_CORE_SEEDS: tuple[int, ...] = (73, 101, 2026)
WEIGHTED_SEEDS: tuple[int, ...] = (17, 42, 73)
DATA_SEED_TRAIN_SEEDS: tuple[int, ...] = (17, 42)

CORE_RECIPES: tuple[tuple[str, str], ...] = (
    ("s1", "data/v1/train_s1.jsonl"),
    ("s2", "data/v1/train_s2.jsonl"),
    ("smix_orig", "data/v2/ablation/train_smix.jsonl"),
    ("smix_posonly", "data/v2/m2_1_pos/train_smix_posonly.jsonl"),
    ("smix_balanced", "data/v2/m2_1_pos/train_smix_balanced.jsonl"),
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
    out["v2_p0"] = {"fewshot_exemplars.json": compute_file_sha256(p0_path)}
    return out


def verify_p6_manifest(root: Path) -> dict[str, Any]:
    """Verify frozen data/v2/p6/manifest.json SHA256 hashes."""
    p6_dir = root / "data" / "v2" / "p6"
    mpath = p6_dir / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing P6 manifest: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    for fname, meta in manifest["files"].items():
        actual = compute_file_sha256(p6_dir / fname)
        if actual != meta["sha256"]:
            raise AssertionError(f"P6 frozen hash mismatch ({fname}): {actual} != {meta['sha256']}")
    return manifest


def _git_provenance(root: Path) -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        res = subprocess.run(
            ["git", "-c", f"safe.directory={root.as_posix()}", *args],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        return res.stdout.strip()

    return {
        "git_sha": _run(["rev-parse", "HEAD"]),
        "git_branch": _run(["rev-parse", "--abbrev-ref", "HEAD"]),
        "git_dirty": bool(_run(["status", "--porcelain"])),
    }


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _reused_train_dir(root: Path, key: str) -> Path:
    """Resolve exact train directory for every reused historical or newly trained P6 model."""
    # Core 1.5B seeds 17 & 42 (reused from historical frozen runs)
    if key.startswith("s1_seed") and key.endswith(("_seed17", "_seed42")):
        return root / "runs" / "v1_m4_formal" / f"train_{key}"
    if key.startswith("s2_seed") and key.endswith(("_seed17", "_seed42")):
        return root / "runs" / "v1_m4_formal" / f"train_{key}"
    if key in ("smix_orig_seed17", "smix_orig_seed42"):
        sd = key.split("_seed")[1]
        return root / "runs" / "v2_m2_ablation" / f"train_smix_seed{sd}"
    if key in ("smix_posonly_seed17", "smix_posonly_seed42", "smix_balanced_seed17", "smix_balanced_seed42"):
        return root / "runs" / "v2_m2_1_pos" / f"train_{key}"
    # P2 weighted seeds 17 & 42
    # Verified provenance (2026-12-16): P2 formal reused this exact 150-step screen
    # adapter (adapter_sha256=3e38ec1f..., data_sha256=9c253daa... [smix_balanced],
    # identical train_config to formal seed42). Both test_main (formal/preds/) and
    # test_natgen_v2 (p6/natgen_preds/) record this same adapter_path in their JSONL rows.
    if key == "smix_balanced_first_divergent_w2_seed17":
        return root / "runs" / "v2_p2" / "screen" / "train_first_divergent_w2_seed17"
    if key == "smix_balanced_first_divergent_w2_seed42":
        return root / "runs" / "v2_p2" / "formal" / "train_smix_balanced_first_divergent_w2_seed42"
    if key in ("smix_orig_full_action_w8_seed17", "smix_orig_full_action_w8_seed42"):
        return root / "runs" / "v2_p2" / "formal" / f"train_{key}"
    # 3B seeds 17 & 42 (reused from P4)
    if key.startswith("3b_"):
        sub = key[3:]
        return root / "runs" / "v2_p4" / f"train_lora_3b_{sub}"
    # Data-seed 2026220 is identical to smix_balanced
    if key == "smix_balanced_ds2026220_seed17":
        return root / "runs" / "v2_m2_1_pos" / "train_smix_balanced_seed17"
    if key == "smix_balanced_ds2026220_seed42":
        return root / "runs" / "v2_m2_1_pos" / "train_smix_balanced_seed42"
    # Newly trained in P6
    return root / "runs" / "v2_p6" / f"train_{key}"


def _reused_standard_pred_path(root: Path, key: str, split: str) -> Path:
    """Resolve prediction JSONL path for dev, test_main, challenge_double_missing, confirm_v2, test_natgen_v2."""
    if key == "smix_balanced_ds2026220_seed17":
        return _reused_standard_pred_path(root, "smix_balanced_seed17", split)
    if key == "smix_balanced_ds2026220_seed42":
        return _reused_standard_pred_path(root, "smix_balanced_seed42", split)

    if split == "test_natgen_v2":
        return root / "runs" / "v2_p6" / "natgen_preds" / key / "test_natgen_v2.jsonl"

    if key in ("s1_seed17", "s1_seed42", "s2_seed17", "s2_seed42"):
        if split == "confirm_v2":
            return root / "runs" / "v2_m2_1_pos" / "confirm_v2" / "preds" / key / "confirm_v2.jsonl"
        return root / "runs" / "v1_m4_formal" / "preds" / key / f"{split}.jsonl"

    if key in ("smix_orig_seed17", "smix_orig_seed42"):
        sd = key.split("_seed")[1]
        if split == "confirm_v2":
            return root / "runs" / "v2_m2_1_pos" / "confirm_v2" / "preds" / f"smix_orig_seed{sd}" / "confirm_v2.jsonl"
        return root / "runs" / "v2_m2_ablation" / "preds" / f"smix_seed{sd}" / f"{split}.jsonl"

    if key in ("smix_posonly_seed17", "smix_posonly_seed42", "smix_balanced_seed17", "smix_balanced_seed42"):
        if split == "confirm_v2":
            return root / "runs" / "v2_m2_1_pos" / "confirm_v2" / "preds" / key / "confirm_v2.jsonl"
        return root / "runs" / "v2_m2_1_pos" / "exp_c_retrain" / "preds" / key / f"{split}.jsonl"

    if key in (
        "smix_balanced_first_divergent_w2_seed17",
        "smix_balanced_first_divergent_w2_seed42",
        "smix_orig_full_action_w8_seed17",
        "smix_orig_full_action_w8_seed42",
    ):
        return root / "runs" / "v2_p2" / "formal" / "preds" / key / f"{split}.jsonl"

    if key.startswith("3b_"):
        sub = key[3:]
        return root / "runs" / "v2_p4" / "lora_preds" / f"lora_3b_{sub}" / f"{split}.jsonl"

    return root / "runs" / "v2_p6" / "preds" / key / f"{split}.jsonl"


def _find_error_rows(pred_path: Path) -> list[dict[str, Any]]:
    """Return rows whose inference failed (raw_output null / error set)."""
    errs: list[dict[str, Any]] = []
    with pred_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("error") is not None or row.get("raw_output") is None:
                errs.append(row)
    return errs


def _validate_pred_file(pred_path: Path, samples: Sequence[Sample]) -> None:
    """Raise if a prediction file is misaligned or contains inference error rows."""
    rows = [
        json.loads(line)
        for line in pred_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if [str(r.get("sample_id")) for r in rows] != [s.sample_id for s in samples]:
        raise ValueError(
            f"Prediction file misaligned with sample set: {pred_path} "
            f"({len(rows)} rows vs {len(samples)} samples)"
        )
    errs = [r for r in rows if r.get("error") is not None or r.get("raw_output") is None]
    if errs:
        raise ValueError(
            f"{len(errs)} inference error row(s) in {pred_path} "
            f"(first error: {errs[0].get('error')!r}); remove the file and re-run"
        )


def _run_inference_validated(
    samples: Sequence[Sample],
    out_jsonl: Path,
    *,
    model_cfg_path: Path,
    adapter_dir: Path | None,
    prompt_mode: str,
    batch_size: int,
) -> None:
    """Run inference, retry once at batch_size=4 on batch errors, then fail loudly.

    Mirrors run_v2_p3's _infer_with_oom_fallback: error rows must never be left on
    disk silently — they are scored as model failures downstream.
    """
    rows = run_inference(
        samples=samples,
        output_jsonl=out_jsonl,
        prompt_mode=prompt_mode,
        model_cfg_path=model_cfg_path,
        adapter_path=adapter_dir,
        batch_size=batch_size,
    )
    if any(r.get("error") is not None for r in rows):
        if batch_size > 4:
            print(f"[WARN] Retrying {out_jsonl.name} with batch_size=4 after batch error...")
            _cleanup_cuda()
            rows = run_inference(
                samples=samples,
                output_jsonl=out_jsonl,
                prompt_mode=prompt_mode,
                model_cfg_path=model_cfg_path,
                adapter_path=adapter_dir,
                batch_size=4,
            )
        if any(r.get("error") is not None for r in rows):
            first_err = next(r.get("error") for r in rows if r.get("error") is not None)
            raise RuntimeError(f"Inference failed on {out_jsonl}: {first_err}")


def _load_and_score(samples: Sequence[Sample], pred_path: Path) -> tuple[list[ScoreRecord], dict[str, Any]]:
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing prediction file: {pred_path}")
    # Inference error rows are model-independent pipeline failures; scoring them as
    # "missing_prediction" would silently deflate reported pass rates.
    errs = _find_error_rows(pred_path)
    if errs:
        raise ValueError(
            f"{len(errs)} inference error row(s) in {pred_path} "
            f"(first error: {errs[0].get('error')!r}); remove the file and re-run"
        )
    by_id: dict[str, str] = {}
    with pred_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                by_id[row["sample_id"]] = row["raw_output"]
    records = [score_prediction(s, by_id[s.sample_id]) for s in samples]
    return records, summarize_scores(records)


def _mean_sd_range(vals: Sequence[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "sd": 0.0, "min": 0.0, "max": 0.0, "n": 0}
    mean_v = sum(vals) / len(vals)
    sd_v = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {
        "n": len(vals),
        "mean": round(mean_v, 6),
        "sd": round(sd_v, 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
    }


def _train_single_p6(
    root: Path,
    key: str,
    train_rel: str,
    seed: int,
    *,
    action_weight_mode: str = "uniform",
    action_loss_weight: float = 1.0,
) -> Path:
    tcfg = replace(
        TrainConfig.from_yaml(TRAIN_1_5B_CFG),
        action_weight_mode=action_weight_mode,
        action_loss_weight=action_loss_weight,
    )
    out_dir = _reused_train_dir(root, key)
    adapter_dir = out_dir / "adapter"
    summary_path = out_dir / "train_summary.json"
    if adapter_dir.exists() and summary_path.exists():
        # Provenance check (mirrors run_v2_p3._is_complete_train): a leftover adapter
        # trained on different data / with a different seed must never be silently
        # reused and folded into the published snapshot.
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected_sha = compute_file_sha256(root / train_rel)
        got_sha = summary.get("data_sha256")
        got_seed = summary.get("seed")
        if got_sha is not None and got_sha != expected_sha:
            raise RuntimeError(
                f"[PROVENANCE] {key}: train_summary data_sha256 {got_sha} != expected "
                f"{expected_sha} for {train_rel}; refusing to reuse {out_dir}"
            )
        if got_seed is not None and got_seed != seed:
            raise RuntimeError(
                f"[PROVENANCE] {key}: train_summary seed {got_seed} != expected {seed}; "
                f"refusing to reuse {out_dir}"
            )
        if got_sha is None or got_seed is None:
            print(
                f"[WARN] {key}: legacy train_summary lacks data_sha256/seed provenance "
                f"fields; reusing without full verification"
            )
        if not (adapter_dir / "adapter_config.json").exists():
            raise RuntimeError(
                f"[PROVENANCE] {key}: adapter directory {adapter_dir} exists but "
                f"adapter_config.json is missing (incomplete artifact)"
            )
        print(f"[SKIP-TRAIN] {key} already trained at {out_dir}")
        return out_dir

    print(f"[TRAIN] {key} (data={train_rel}, seed={seed}, mode={action_weight_mode}, w={action_loss_weight})")
    train_samples = load_samples_jsonl(root / train_rel)
    train_lora_run(
        train_samples=train_samples,
        output_dir=out_dir,
        train_cfg=tcfg,
        seed=seed,
        data_sha256=compute_file_sha256(root / train_rel),
    )
    prov_path = out_dir / "provenance.json"
    prov_path.write_text(
        json.dumps(
            {
                "key": key,
                "train_data": train_rel,
                "train_sha256": compute_file_sha256(root / train_rel),
                "seed": seed,
                "action_weight_mode": action_weight_mode,
                "action_loss_weight": action_loss_weight,
                **_git_provenance(root),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    _cleanup_cuda()
    return out_dir


def _run_eval_splits(
    root: Path,
    key: str,
    model_cfg_path: Path,
    adapter_dir: Path | None,
    splits_to_eval: dict[str, Sequence[Sample]],
    *,
    prompt_mode: str = "normal",
    batch_size: int = 4,
) -> None:
    pending: list[tuple[str, Sequence[Sample], Path]] = []
    for split, samples in splits_to_eval.items():
        p = _reused_standard_pred_path(root, key, split)
        if not p.exists():
            pending.append((split, samples, p))
            continue
        # Existing files are only reusable when complete and error-free; a truncated or
        # error-containing file from a crashed run must be regenerated, not silently
        # scored (error rows count as model failures downstream).
        try:
            _validate_pred_file(p, samples)
        except ValueError as exc:
            print(f"[RE-RUN] {key} -> {split}: {exc}")
            pending.append((split, samples, p))
    if not pending:
        print(f"[SKIP-EVAL] {key} all {len(splits_to_eval)} splits exist")
        return

    for split, samples, p in pending:
        print(f"[EVAL] {key} -> {split} ({len(samples)} samples)")
        p.parent.mkdir(parents=True, exist_ok=True)
        _run_inference_validated(
            samples,
            p,
            model_cfg_path=model_cfg_path,
            adapter_dir=adapter_dir,
            prompt_mode=prompt_mode,
            batch_size=batch_size,
        )
    _cleanup_cuda()


def _load_frozen_6shot_exemplars(root: Path) -> list[Sample]:
    manifest = json.loads((root / "data" / "v2" / "p0" / "fewshot_exemplars.json").read_text(encoding="utf-8"))
    train_s1 = load_samples_jsonl(root / "data" / "v1" / "train_s1.jsonl")
    by_id = {s.sample_id: s for s in train_s1}
    return [by_id[e["sample_id"]] for e in manifest["exemplars"]["6shot"]]


def _run_6shot_natgen(
    root: Path,
    key: str,
    model_cfg_path: Path,
    natgen_samples: Sequence[Sample],
    exemplars_6shot: Sequence[Sample],
) -> None:
    p = _reused_standard_pred_path(root, key, "test_natgen_v2")
    if p.exists():
        try:
            _validate_pred_file(p, natgen_samples)
        except ValueError as exc:
            print(f"[RE-RUN] {key} -> test_natgen_v2: {exc}")
        else:
            print(f"[SKIP-EVAL] {key} -> test_natgen_v2 exists")
            return
    mcfg = load_model_config(model_cfg_path)
    tok = AutoTokenizer.from_pretrained(mcfg["model_id"], revision=mcfg["revision"], local_files_only=True)
    tok_audit = fewshot_token_audit(tok, natgen_samples, exemplars_6shot)
    if tok_audit["max"] > 4096:
        raise AssertionError(f"6-shot NatGen prompt exceeds 4096 tokens: {tok_audit}")
    print(f"[EVAL-6SHOT] {key} -> test_natgen_v2 ({len(natgen_samples)} samples, max_tok={tok_audit['max']})")
    run_fewshot_inference(
        samples=natgen_samples,
        exemplars=exemplars_6shot,
        output_jsonl=p,
        shot_label="6shot",
        batch_size=2,
        max_context_tokens=4096,
        model_cfg_path=model_cfg_path,
    )
    _cleanup_cuda()
    # Never leave an error-containing NatGen prediction file behind: it would be scored
    # as model failures in the published blind-test numbers.
    errs = _find_error_rows(p)
    if errs:
        raise RuntimeError(
            f"{len(errs)} inference error row(s) in {p} "
            f"(first error: {errs[0].get('error')!r}); remove the file and re-run"
        )


def _natgen_challenge_breakdown(
    natgen_samples: Sequence[Sample],
    records: Sequence[ScoreRecord],
    natgen_meta: dict[str, Any],
) -> dict[str, Any]:
    """Compute group strict pass rate broken down by domain, unseen vs seen, table size, slot, and challenge tag."""
    gmap = group_pass_map(records)
    groups = natgen_meta["meta"]["groups"]

    def _agg(filter_fn: Any) -> dict[str, Any]:
        gids = [g["group_id"] for g in groups if filter_fn(g)]
        passed = sum(1 for gid in gids if gmap[gid])
        return {
            "num_groups": len(gids),
            "passed": passed,
            "group_strict_pass_rate": round(passed / len(gids), 6) if gids else 0.0,
        }

    by_domain = {dom: _agg(lambda g, d=dom: g["domain"] == d) for dom in sorted({g["domain"] for g in groups})}
    by_seen = {
        "unseen_domains": _agg(lambda g: g["is_unseen_domain"]),
        "seen_domains_paraphrased": _agg(lambda g: not g["is_unseen_domain"]),
    }
    by_table_size = {
        str(sz): _agg(lambda g, s=sz: g["table_size"] == s)
        for sz in sorted({g["table_size"] for g in groups})
    }
    by_slot = {
        f"pos_{sl}": _agg(lambda g, s=sl: g["target_slot_1based"] == s)
        for sl in sorted({g["target_slot_1based"] for g in groups})
    }
    all_tags = sorted({t for g in groups for t in g["tags"] if not t.startswith("table_size_")})
    by_tag = {tag: _agg(lambda g, tg=tag: tg in g["tags"]) for tag in all_tags}

    # Condition breakdown
    cond_rates: dict[str, float] = {}
    for cond in ("callable", "missing_arg", "missing_tool"):
        sub = [r for r in records if r.condition == cond]
        cond_rates[cond] = round(sum(1 for r in sub if r.strict_pass) / len(sub), 6) if sub else 0.0

    # Pos-1 vs non-pos-1 missing_arg strict pass rate (checks shortcut persistence under variable table sizes)
    gid_to_slot = {g["group_id"]: g["target_slot_1based"] for g in groups}
    ma_by_slot: dict[str, float] = {}
    for sl in sorted({g["target_slot_1based"] for g in groups}):
        sub = [r for r in records if r.condition == "missing_arg" and gid_to_slot[r.group_id] == sl]
        ma_by_slot[f"pos_{sl}"] = round(sum(1 for r in sub if r.strict_pass) / len(sub), 6) if sub else 0.0

    return {
        "overall_group_strict_pass_rate": _agg(lambda g: True)["group_strict_pass_rate"],
        "condition_strict_pass_rate": cond_rates,
        "missing_arg_by_slot": ma_by_slot,
        "by_seen_vs_unseen": by_seen,
        "by_domain": by_domain,
        "by_table_size": by_table_size,
        "by_slot": by_slot,
        "by_tag": by_tag,
    }


def _seed_averaged_paired_bootstrap(
    samples: Sequence[Sample],
    records_a_by_seed: Sequence[Sequence[ScoreRecord]],
    records_b_by_seed: Sequence[Sequence[ScoreRecord]],
    *,
    seed: int = 20260610,
) -> dict[str, Any]:
    """Paired cluster bootstrap comparing mean(B) - mean(A) over swap blocks WITHOUT inflating test N."""
    if len(records_a_by_seed) != len(records_b_by_seed) or not records_a_by_seed:
        raise ValueError("Paired seed lists must be non-empty and equal length")
    clusters = build_group_clusters(samples, scheme="swap_block")
    gmaps_a = [group_pass_map(recs) for recs in records_a_by_seed]
    gmaps_b = [group_pass_map(recs) for recs in records_b_by_seed]
    return stratified_paired_cluster_bootstrap(
        clusters,
        gmaps_a,
        gmaps_b,
        n_boot=10000,
        seed=seed,
    )


def recompute_p6_summary(root: Path) -> dict[str, Any]:
    """Deterministically recompute runs/v2_p6/v2_p6_summary.json from raw prediction JSONLs."""
    prior_hashes = verify_all_prior_frozen_invariants(root)
    verify_p6_manifest(root)
    natgen_meta = json.loads((root / "data" / "v2" / "p6" / "natgen_v2_metadata.json").read_text(encoding="utf-8"))

    dev_s = load_samples_jsonl(root / "data" / "v1" / "dev.jsonl")
    tmain_s = load_samples_jsonl(root / "data" / "v1" / "test_main.jsonl")
    chal_s = load_samples_jsonl(root / "data" / "v1" / "test_challenge_double_missing.jsonl")
    cfv2_s = load_samples_jsonl(root / "data" / "v2" / "m2_1_pos" / "confirm_v2.jsonl")
    natgen_s = load_samples_jsonl(root / "data" / "v2" / "p6" / "test_natgen_v2.jsonl")

    def _eval_model_standard(key: str) -> tuple[dict[str, Any], dict[str, list[ScoreRecord]]]:
        recs_dev, sum_dev = _load_and_score(dev_s, _reused_standard_pred_path(root, key, "dev"))
        recs_main, sum_main = _load_and_score(tmain_s, _reused_standard_pred_path(root, key, "test_main"))
        recs_id = [r for r in recs_main if r.domain in TRAIN_DOMAINS]
        recs_ood = [r for r in recs_main if r.domain in OOD_DOMAINS]
        sum_id = summarize_scores(recs_id)
        sum_ood = summarize_scores(recs_ood)
        recs_chal, sum_chal = _load_and_score(chal_s, _reused_standard_pred_path(root, key, "challenge_double_missing"))
        recs_cfv2, sum_cfv2 = _load_and_score(cfv2_s, _reused_standard_pred_path(root, key, "confirm_v2"))
        recs_ng, sum_ng = _load_and_score(natgen_s, _reused_standard_pred_path(root, key, "test_natgen_v2"))
        ng_bd = _natgen_challenge_breakdown(natgen_s, recs_ng, natgen_meta)

        tdir = _reused_train_dir(root, key)
        tsum_path = tdir / "train_summary.json"
        train_meta: dict[str, Any] = {}
        if tsum_path.exists():
            ts = json.loads(tsum_path.read_text(encoding="utf-8"))
            train_meta = {
                "steps": ts.get("steps_completed"),
                "train_time_sec": round(float(ts.get("total_time_sec", 0.0)), 2),
                "peak_vram_mib": round(float(ts.get("peak_vram_mib", 0.0)), 1),
                "final_loss": round(float(ts.get("final_loss", 0.0)), 6),
                "final_action_loss": round(float(ts.get("final_action_loss", 0.0)), 6),
                "total_supervised_tokens": ts.get("total_supervised_tokens"),
            }

        metrics = {
            "dev_group_strict": sum_dev["group_strict_pass"]["rate"],
            "test_main_group_strict": sum_main["group_strict_pass"]["rate"],
            "test_id_group_strict": sum_id["group_strict_pass"]["rate"],
            "test_ood_group_strict": sum_ood["group_strict_pass"]["rate"],
            "test_main_callable": sum_main["condition_pass"]["callable"]["strict"]["rate"],
            "test_main_missing_arg": sum_main["condition_pass"]["missing_arg"]["strict"]["rate"],
            "test_main_missing_tool": sum_main["condition_pass"]["missing_tool"]["strict"]["rate"],
            "test_main_fab_rate": sum_main["diagnostics"]["fabricated_arg_call_on_missing_arg"]["rate"],
            "challenge_strict": sum_chal["condition_pass"]["double_missing"]["strict"]["rate"],
            "confirm_v2_group_strict": sum_cfv2["group_strict_pass"]["rate"],
            "natgen_v2_group_strict": sum_ng["group_strict_pass"]["rate"],
            "natgen_v2_unseen_group_strict": ng_bd["by_seen_vs_unseen"]["unseen_domains"]["group_strict_pass_rate"],
            "natgen_v2_seen_para_group_strict": ng_bd["by_seen_vs_unseen"]["seen_domains_paraphrased"]["group_strict_pass_rate"],
            "natgen_v2_breakdown": ng_bd,
            "train_meta": train_meta,
        }
        return metrics, {
            "test_main": recs_main,
            "test_id": recs_id,
            "test_ood": recs_ood,
            "confirm_v2": recs_cfv2,
            "test_natgen_v2": recs_ng,
        }

    # 1. Core 5-seed stability (1.5B)
    core_per_seed: dict[str, dict[str, Any]] = {}
    core_agg: dict[str, Any] = {}
    core_recs: dict[str, dict[str, list[list[ScoreRecord]]]] = {}

    for recipe, _ in CORE_RECIPES:
        core_per_seed[recipe] = {}
        core_recs[recipe] = {"test_main": [], "test_id": [], "test_ood": [], "test_natgen_v2": []}
        for sd in CORE_SEEDS:
            key = f"{recipe}_seed{sd}"
            m, rmap = _eval_model_standard(key)
            core_per_seed[recipe][f"seed{sd}"] = m
            for sp in ("test_main", "test_id", "test_ood", "test_natgen_v2"):
                core_recs[recipe][sp].append(rmap[sp])

        core_agg[recipe] = {
            "test_main_group_strict": _mean_sd_range([core_per_seed[recipe][f"seed{sd}"]["test_main_group_strict"] for sd in CORE_SEEDS]),
            "test_id_group_strict": _mean_sd_range([core_per_seed[recipe][f"seed{sd}"]["test_id_group_strict"] for sd in CORE_SEEDS]),
            "test_ood_group_strict": _mean_sd_range([core_per_seed[recipe][f"seed{sd}"]["test_ood_group_strict"] for sd in CORE_SEEDS]),
            "test_main_missing_arg": _mean_sd_range([core_per_seed[recipe][f"seed{sd}"]["test_main_missing_arg"] for sd in CORE_SEEDS]),
            "test_main_fab_rate": _mean_sd_range([core_per_seed[recipe][f"seed{sd}"]["test_main_fab_rate"] for sd in CORE_SEEDS]),
            "confirm_v2_group_strict": _mean_sd_range([core_per_seed[recipe][f"seed{sd}"]["confirm_v2_group_strict"] for sd in CORE_SEEDS]),
            "natgen_v2_group_strict": _mean_sd_range([core_per_seed[recipe][f"seed{sd}"]["natgen_v2_group_strict"] for sd in CORE_SEEDS]),
            "natgen_v2_unseen_group_strict": _mean_sd_range([core_per_seed[recipe][f"seed{sd}"]["natgen_v2_unseen_group_strict"] for sd in CORE_SEEDS]),
            "natgen_v2_seen_para_group_strict": _mean_sd_range([core_per_seed[recipe][f"seed{sd}"]["natgen_v2_seen_para_group_strict"] for sd in CORE_SEEDS]),
            "dev_group_strict": _mean_sd_range([core_per_seed[recipe][f"seed{sd}"]["dev_group_strict"] for sd in CORE_SEEDS]),
        }

    # 2. P2 Weighted-loss 3-seed stability (1.5B, seeds 17, 42, 73)
    weighted_per_seed: dict[str, dict[str, Any]] = {}
    weighted_agg: dict[str, Any] = {}
    weighted_recs: dict[str, dict[str, list[list[ScoreRecord]]]] = {}
    for w_name in ("smix_orig_full_action_w8", "smix_balanced_first_divergent_w2"):
        weighted_per_seed[w_name] = {}
        weighted_recs[w_name] = {"test_main": [], "test_natgen_v2": []}
        for sd in WEIGHTED_SEEDS:
            key = f"{w_name}_seed{sd}"
            m, rmap = _eval_model_standard(key)
            weighted_per_seed[w_name][f"seed{sd}"] = m
            weighted_recs[w_name]["test_main"].append(rmap["test_main"])
            weighted_recs[w_name]["test_natgen_v2"].append(rmap["test_natgen_v2"])
        weighted_agg[w_name] = {
            "test_main_group_strict": _mean_sd_range([weighted_per_seed[w_name][f"seed{sd}"]["test_main_group_strict"] for sd in WEIGHTED_SEEDS]),
            "test_main_missing_arg": _mean_sd_range([weighted_per_seed[w_name][f"seed{sd}"]["test_main_missing_arg"] for sd in WEIGHTED_SEEDS]),
            "natgen_v2_group_strict": _mean_sd_range([weighted_per_seed[w_name][f"seed{sd}"]["natgen_v2_group_strict"] for sd in WEIGHTED_SEEDS]),
            "confirm_v2_group_strict": _mean_sd_range([weighted_per_seed[w_name][f"seed{sd}"]["confirm_v2_group_strict"] for sd in WEIGHTED_SEEDS]),
        }

    # 3. Data-sampling-seed variance (S-Mix-Balanced across data_seed 2026220, 2026221, 2026222 × train seeds 17, 42)
    data_seed_all = (2026220, *DATA_SEED_VARIANTS)
    data_seed_results: dict[str, dict[str, Any]] = {}
    ds_means_main: list[float] = []
    ds_means_ng: list[float] = []
    for ds in data_seed_all:
        ds_key = f"ds{ds}"
        data_seed_results[ds_key] = {}
        for sd in DATA_SEED_TRAIN_SEEDS:
            key = f"smix_balanced_{ds_key}_seed{sd}"
            m, _ = _eval_model_standard(key)
            data_seed_results[ds_key][f"seed{sd}"] = m
        m_main = sum(data_seed_results[ds_key][f"seed{sd}"]["test_main_group_strict"] for sd in DATA_SEED_TRAIN_SEEDS) / len(DATA_SEED_TRAIN_SEEDS)
        m_ng = sum(data_seed_results[ds_key][f"seed{sd}"]["natgen_v2_group_strict"] for sd in DATA_SEED_TRAIN_SEEDS) / len(DATA_SEED_TRAIN_SEEDS)
        data_seed_results[ds_key]["seed_mean_test_main"] = round(m_main, 6)
        data_seed_results[ds_key]["seed_mean_natgen_v2"] = round(m_ng, 6)
        ds_means_main.append(m_main)
        ds_means_ng.append(m_ng)

    # 4. Base models (normal, strong, 6shot) & 3B LoRA models on test_natgen_v2
    natgen_baselines_and_3b: dict[str, Any] = {}
    for bkey in (
        "base_1.5b_normal",
        "base_1.5b_strong",
        "base_1.5b_6shot",
        "base_3b_normal",
        "base_3b_strong",
        "base_3b_6shot",
    ):
        recs_ng, sum_ng = _load_and_score(natgen_s, _reused_standard_pred_path(root, bkey, "test_natgen_v2"))
        natgen_baselines_and_3b[bkey] = {
            "natgen_v2_group_strict": sum_ng["group_strict_pass"]["rate"],
            "natgen_v2_breakdown": _natgen_challenge_breakdown(natgen_s, recs_ng, natgen_meta),
        }

    lora_3b_natgen: dict[str, Any] = {}
    lora_3b_recs_ng: dict[str, list[list[ScoreRecord]]] = {}
    for r3 in ("smix_orig", "smix_posonly", "smix_balanced"):
        lora_3b_natgen[r3] = {}
        lora_3b_recs_ng[r3] = []
        vals_all: list[float] = []
        vals_unseen: list[float] = []
        for sd in (17, 42):
            key = f"3b_{r3}_seed{sd}"
            recs_ng, sum_ng = _load_and_score(natgen_s, _reused_standard_pred_path(root, key, "test_natgen_v2"))
            bd = _natgen_challenge_breakdown(natgen_s, recs_ng, natgen_meta)
            lora_3b_natgen[r3][f"seed{sd}"] = {
                "natgen_v2_group_strict": sum_ng["group_strict_pass"]["rate"],
                "natgen_v2_breakdown": bd,
            }
            lora_3b_recs_ng[r3].append(recs_ng)
            vals_all.append(sum_ng["group_strict_pass"]["rate"])
            vals_unseen.append(bd["by_seen_vs_unseen"]["unseen_domains"]["group_strict_pass_rate"])
        lora_3b_natgen[r3]["mean_2seed"] = _mean_sd_range(vals_all)
        lora_3b_natgen[r3]["mean_2seed_unseen"] = _mean_sd_range(vals_unseen)

    # 5. Seed-averaged paired cluster bootstrap contrasts (WITHOUT inflating test N!)
    paired_contrasts = {
        "test_main_5seed_s2_minus_s1": _seed_averaged_paired_bootstrap(
            tmain_s, core_recs["s1"]["test_main"], core_recs["s2"]["test_main"], seed=20260611
        ),
        "test_main_5seed_posonly_minus_orig": _seed_averaged_paired_bootstrap(
            tmain_s, core_recs["smix_orig"]["test_main"], core_recs["smix_posonly"]["test_main"], seed=20260612
        ),
        "test_main_5seed_balanced_minus_orig": _seed_averaged_paired_bootstrap(
            tmain_s, core_recs["smix_orig"]["test_main"], core_recs["smix_balanced"]["test_main"], seed=20260613
        ),
        "test_main_5seed_balanced_minus_s1": _seed_averaged_paired_bootstrap(
            tmain_s, core_recs["s1"]["test_main"], core_recs["smix_balanced"]["test_main"], seed=20260614
        ),
        "test_main_5seed_balanced_minus_s2": _seed_averaged_paired_bootstrap(
            tmain_s, core_recs["s2"]["test_main"], core_recs["smix_balanced"]["test_main"], seed=20260615
        ),
        "test_main_3seed_orig_w8_minus_orig_uniform": _seed_averaged_paired_bootstrap(
            tmain_s, core_recs["smix_orig"]["test_main"][:3], weighted_recs["smix_orig_full_action_w8"]["test_main"], seed=20260616
        ),
        "test_main_3seed_bal_w2_minus_bal_uniform": _seed_averaged_paired_bootstrap(
            tmain_s, core_recs["smix_balanced"]["test_main"][:3], weighted_recs["smix_balanced_first_divergent_w2"]["test_main"], seed=20260617
        ),
        "natgen_v2_5seed_posonly_minus_orig": _seed_averaged_paired_bootstrap(
            natgen_s, core_recs["smix_orig"]["test_natgen_v2"], core_recs["smix_posonly"]["test_natgen_v2"], seed=20260618
        ),
        "natgen_v2_5seed_balanced_minus_orig": _seed_averaged_paired_bootstrap(
            natgen_s, core_recs["smix_orig"]["test_natgen_v2"], core_recs["smix_balanced"]["test_natgen_v2"], seed=20260619
        ),
        "natgen_v2_5seed_balanced_minus_s1": _seed_averaged_paired_bootstrap(
            natgen_s, core_recs["s1"]["test_natgen_v2"], core_recs["smix_balanced"]["test_natgen_v2"], seed=20260620
        ),
        "natgen_v2_5seed_s2_minus_s1": _seed_averaged_paired_bootstrap(
            natgen_s, core_recs["s1"]["test_natgen_v2"], core_recs["s2"]["test_natgen_v2"], seed=20260621
        ),
        "natgen_v2_2seed_3b_bal_minus_1.5b_bal": _seed_averaged_paired_bootstrap(
            natgen_s, core_recs["smix_balanced"]["test_natgen_v2"][:2], lora_3b_recs_ng["smix_balanced"], seed=20260622
        ),
        "natgen_v2_2seed_3b_orig_minus_1.5b_orig": _seed_averaged_paired_bootstrap(
            natgen_s, core_recs["smix_orig"]["test_natgen_v2"][:2], lora_3b_recs_ng["smix_orig"], seed=20260623
        ),
    }

    # 6. Variance decomposition summary (Pulling P0 rotation SD for direct comparison)
    p0_path = root / "runs" / "v2_p0" / "v2_p0_summary.json"
    p0_rot_sd = None
    if p0_path.exists():
        p0_sum = json.loads(p0_path.read_text(encoding="utf-8"))
        p0_rot_sd = p0_sum.get("rotation_3x2", {}).get("variance_decomposition")

    variance_decomposition = {
        "training_seed_5seed_sd_test_main": {
            recipe: core_agg[recipe]["test_main_group_strict"]["sd"] for recipe, _ in CORE_RECIPES
        },
        "training_seed_5seed_sd_natgen_v2": {
            recipe: core_agg[recipe]["natgen_v2_group_strict"]["sd"] for recipe, _ in CORE_RECIPES
        },
        "data_sampling_seed_3seed_smix_balanced": {
            "test_main": _mean_sd_range(ds_means_main),
            "natgen_v2": _mean_sd_range(ds_means_ng),
        },
        "p0_role_rotation_reference": p0_rot_sd,
    }

    # 7. Total new GPU compute cost for P6
    new_train_keys = (
        [f"{r}_seed{sd}" for r, _ in CORE_RECIPES for sd in NEW_CORE_SEEDS]
        + ["smix_orig_full_action_w8_seed73", "smix_balanced_first_divergent_w2_seed73"]
        + [f"smix_balanced_ds{ds}_seed{sd}" for ds in DATA_SEED_VARIANTS for sd in DATA_SEED_TRAIN_SEEDS]
    )
    total_train_sec = 0.0
    max_vram_mib = 0.0
    for k in new_train_keys:
        ts_path = _reused_train_dir(root, k) / "train_summary.json"
        if ts_path.exists():
            ts = json.loads(ts_path.read_text(encoding="utf-8"))
            total_train_sec += float(ts.get("total_time_sec", 0.0))
            max_vram_mib = max(max_vram_mib, float(ts.get("peak_vram_mib", 0.0)))

    return {
        "stage": "v2-P6",
        "prompt_sha256": compute_prompt_sha256(),
        "prior_frozen_manifest_keys": sorted(prior_hashes.keys()),
        "p6_manifest_sha256": compute_file_sha256(root / "data" / "v2" / "p6" / "manifest.json"),
        "natgen_v2_review_status": natgen_meta["meta"]["review_status"],
        "natgen_v2_scale": {
            "num_groups": natgen_meta["meta"]["num_groups"],
            "num_swap_blocks": natgen_meta["meta"]["num_swap_blocks"],
            "num_samples": natgen_meta["meta"]["num_samples"],
        },
        "core_5seed_agg": core_agg,
        "core_5seed_per_seed": core_per_seed,
        "weighted_3seed_agg": weighted_agg,
        "weighted_3seed_per_seed": weighted_per_seed,
        "data_seed_variance": data_seed_results,
        "natgen_v2_baselines": natgen_baselines_and_3b,
        "natgen_v2_3b_lora": lora_3b_natgen,
        "paired_bootstrap_contrasts": paired_contrasts,
        "variance_decomposition": variance_decomposition,
        "new_training_compute": {
            "num_new_runs": len(new_train_keys),
            "total_train_time_sec": round(total_train_sec, 2),
            "peak_vram_mib": round(max_vram_mib, 1),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ToolFit v2-P6 runner and verifier")
    parser.add_argument("--build-data-only", action="store_true", help="Build and freeze data/v2/p6/* only")
    parser.add_argument("--recompute-only", action="store_true", help="Recompute runs/v2_p6/v2_p6_summary.json only")
    parser.add_argument("--verify", action="store_true", help="Verify existing v2_p6_summary.json matches raw JSONLs")
    args = parser.parse_args()

    out_dir = REPO_ROOT / "runs" / "v2_p6"
    summary_path = out_dir / "v2_p6_summary.json"

    if args.verify:
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing {summary_path}")
        expected = json.loads(summary_path.read_text(encoding="utf-8"))
        actual = recompute_p6_summary(REPO_ROOT)
        if expected != actual:
            raise AssertionError("v2-P6 verify failed: recomputed summary differs from saved v2_p6_summary.json")
        print("[OK] v2-P6 verify passed: 5-seed, data-seed, 3-seed weighted, and blind NatGen-v2 match raw JSONLs.")
        return

    if args.recompute_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = recompute_p6_summary(REPO_ROOT)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"[OK] Recomputed {summary_path}")
        return

    # Step 1: Verify all prior frozen manifests
    verify_all_prior_frozen_invariants(REPO_ROOT)

    # Step 2: Build & freeze data/v2/p6/* if not already frozen
    p6_manifest_path = REPO_ROOT / "data" / "v2" / "p6" / "manifest.json"
    if not p6_manifest_path.exists():
        mcfg = load_model_config(MODEL_1_5B_CFG)
        tok = AutoTokenizer.from_pretrained(mcfg["model_id"], revision=mcfg["revision"], local_files_only=True)
        manifest = build_and_freeze_p6_datasets(REPO_ROOT, tok, max_seq_len=768)
        # Also verify 3B tokenizer respects max_seq_len <= 768 on test_natgen_v2
        mcfg3 = load_model_config(MODEL_3B_CFG)
        tok3 = AutoTokenizer.from_pretrained(mcfg3["model_id"], revision=mcfg3["revision"], local_files_only=True)
        natgen_s = load_samples_jsonl(REPO_ROOT / "data" / "v2" / "p6" / "test_natgen_v2.jsonl")
        from toolfit.prompts import encode_sft_example

        max_3b = max(
            max(
                len(encode_sft_example(tok3, s, prompt_mode="normal", max_seq_len=768).input_ids),
                len(encode_sft_example(tok3, s, prompt_mode="strong", max_seq_len=768).input_ids),
            )
            for s in natgen_s
        )
        print(f"[OK] Built and froze data/v2/p6/manifest.json (3B max_seq_len={max_3b} <= 768)")
        print(json.dumps(manifest["natgen_v2_audit"], ensure_ascii=False, indent=2))
    else:
        verify_p6_manifest(REPO_ROOT)
        print("[OK] Verified existing frozen data/v2/p6/manifest.json")

    if args.build_data_only:
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 3: Train 21 new LoRA runs (15 core 5-seed + 2 weighted seed73 + 4 data-seed variance)
    for recipe, train_rel in CORE_RECIPES:
        for sd in NEW_CORE_SEEDS:
            _train_single_p6(REPO_ROOT, f"{recipe}_seed{sd}", train_rel, sd)

    _train_single_p6(
        REPO_ROOT,
        "smix_orig_full_action_w8_seed73",
        "data/v2/ablation/train_smix.jsonl",
        73,
        action_weight_mode="full_action",
        action_loss_weight=8.0,
    )
    _train_single_p6(
        REPO_ROOT,
        "smix_balanced_first_divergent_w2_seed73",
        "data/v2/m2_1_pos/train_smix_balanced.jsonl",
        73,
        action_weight_mode="first_divergent",
        action_loss_weight=2.0,
    )

    for ds in DATA_SEED_VARIANTS:
        for sd in DATA_SEED_TRAIN_SEEDS:
            _train_single_p6(
                REPO_ROOT,
                f"smix_balanced_ds{ds}_seed{sd}",
                f"data/v2/p6/train_smix_balanced_ds{ds}.jsonl",
                sd,
            )

    # Step 4: Load frozen eval splits (including frozen test_natgen_v2 for single blind pass)
    std_splits = {
        "dev": load_samples_jsonl(REPO_ROOT / "data" / "v1" / "dev.jsonl"),
        "test_main": load_samples_jsonl(REPO_ROOT / "data" / "v1" / "test_main.jsonl"),
        "challenge_double_missing": load_samples_jsonl(REPO_ROOT / "data" / "v1" / "test_challenge_double_missing.jsonl"),
        "confirm_v2": load_samples_jsonl(REPO_ROOT / "data" / "v2" / "m2_1_pos" / "confirm_v2.jsonl"),
        "test_natgen_v2": load_samples_jsonl(REPO_ROOT / "data" / "v2" / "p6" / "test_natgen_v2.jsonl"),
    }
    natgen_only = {"test_natgen_v2": std_splits["test_natgen_v2"]}

    # Evaluate all 21 newly trained 1.5B adapters on all 5 splits
    new_keys = (
        [f"{r}_seed{sd}" for r, _ in CORE_RECIPES for sd in NEW_CORE_SEEDS]
        + ["smix_orig_full_action_w8_seed73", "smix_balanced_first_divergent_w2_seed73"]
        + [f"smix_balanced_ds{ds}_seed{sd}" for ds in DATA_SEED_VARIANTS for sd in DATA_SEED_TRAIN_SEEDS]
    )
    for k in new_keys:
        _run_eval_splits(REPO_ROOT, k, MODEL_1_5B_CFG, _reused_train_dir(REPO_ROOT, k) / "adapter", std_splits)

    # One-shot blind eval of reused 1.5B adapters (seeds 17 & 42) on test_natgen_v2
    reused_1_5b_keys = (
        [f"{r}_seed{sd}" for r, _ in CORE_RECIPES for sd in (17, 42)]
        + [
            "smix_orig_full_action_w8_seed17",
            "smix_orig_full_action_w8_seed42",
            "smix_balanced_first_divergent_w2_seed17",
            "smix_balanced_first_divergent_w2_seed42",
        ]
    )
    for k in reused_1_5b_keys:
        _run_eval_splits(REPO_ROOT, k, MODEL_1_5B_CFG, _reused_train_dir(REPO_ROOT, k) / "adapter", natgen_only)

    # One-shot blind eval of base models (1.5B & 3B: normal, strong, 6-shot) on test_natgen_v2
    ex_6shot = _load_frozen_6shot_exemplars(REPO_ROOT)
    _run_eval_splits(REPO_ROOT, "base_1.5b_normal", MODEL_1_5B_CFG, None, natgen_only, prompt_mode="normal")
    _run_eval_splits(REPO_ROOT, "base_1.5b_strong", MODEL_1_5B_CFG, None, natgen_only, prompt_mode="strong")
    _run_6shot_natgen(REPO_ROOT, "base_1.5b_6shot", MODEL_1_5B_CFG, std_splits["test_natgen_v2"], ex_6shot)
    _run_eval_splits(REPO_ROOT, "base_3b_normal", MODEL_3B_CFG, None, natgen_only, prompt_mode="normal")
    _run_eval_splits(REPO_ROOT, "base_3b_strong", MODEL_3B_CFG, None, natgen_only, prompt_mode="strong")
    _run_6shot_natgen(REPO_ROOT, "base_3b_6shot", MODEL_3B_CFG, std_splits["test_natgen_v2"], ex_6shot)

    # One-shot blind eval of 3B LoRA adapters (seeds 17 & 42) on test_natgen_v2
    for r3 in ("smix_orig", "smix_posonly", "smix_balanced"):
        for sd in (17, 42):
            k3 = f"3b_{r3}_seed{sd}"
            _run_eval_splits(REPO_ROOT, k3, MODEL_3B_CFG, _reused_train_dir(REPO_ROOT, k3) / "adapter", natgen_only)

    # Step 5: Compute deterministic summary and save
    summary = recompute_p6_summary(REPO_ROOT)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[OK] Saved {summary_path}")


if __name__ == "__main__":
    main()
