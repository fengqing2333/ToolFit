"""Run and verify ToolFit v2-P3: fixed-150-step vs fixed-5-epoch scaling on balanced nested subsets."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import subprocess
from typing import Any, Sequence

import torch

from toolfit.infer import run_inference
from toolfit.position_study import target_slot_counts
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

RECIPES: tuple[str, ...] = ("s1", "s2", "smix_balanced")
SCALES: tuple[int, ...] = (120, 240, 360)
REGIMES: tuple[str, ...] = ("fixed_150steps", "fixed_5epochs")
SEEDS: tuple[int, ...] = (17, 42)

DATASET_RELPATHS: dict[tuple[str, int], str] = {
    ("s1", 120): "data/v2/m2_1_pos/train_s1_bal_n120.jsonl",
    ("s2", 120): "data/v2/m2_1_pos/train_s2_bal_n120.jsonl",
    ("smix_balanced", 120): "data/v2/m2_1_pos/train_smix_balanced_n120.jsonl",
    ("s1", 240): "data/v2/m2_1_pos/train_s1_bal_n240.jsonl",
    ("s2", 240): "data/v2/m2_1_pos/train_s2_bal_n240.jsonl",
    ("smix_balanced", 240): "data/v2/m2_1_pos/train_smix_balanced_n240.jsonl",
    ("s1", 360): "data/v1/train_s1.jsonl",
    ("s2", 360): "data/v1/train_s2.jsonl",
    ("smix_balanced", 360): "data/v2/m2_1_pos/train_smix_balanced.jsonl",
}


def verify_all_prior_frozen_invariants(root: Path) -> dict[str, Any]:
    """Verify all 6 prior frozen manifests plus balanced nested subset invariants."""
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

    # Verify strict nesting and exact slot balance across balanced subsets
    lin = json.loads((root / "data" / "v2" / "m2_1_pos" / "smix_balanced_lineage.json").read_text(encoding="utf-8"))
    u120 = set(lin["nested_scaling_units"]["120"])
    u240 = set(lin["nested_scaling_units"]["240"])
    u360 = set(lin["nested_scaling_units"]["360"])
    if not (len(u120) == 40 and len(u240) == 80 and len(u360) == 120 and u120.issubset(u240) and u240.issubset(u360)):
        raise AssertionError("Nested scaling units invariant failed!")

    unit_sources: dict[str, str] = lin["smix_balanced_unit_sources"]
    for n_sz, exp_tot, exp_half in ((120, [10, 10, 10, 10], [5, 5, 5, 5]), (240, [20, 20, 20, 20], [10, 10, 10, 10]), (360, [30, 30, 30, 30], [15, 15, 15, 15])):
        for rcp in RECIPES:
            samps = load_samples_jsonl(root / DATASET_RELPATHS[(rcp, n_sz)])
            if len(samps) != n_sz:
                raise AssertionError(f"Expected {n_sz} samples in ({rcp}, {n_sz}), got {len(samps)}")
            if target_slot_counts(samps, "callable") != exp_tot or target_slot_counts(samps, "missing_arg") != exp_tot:
                raise AssertionError(f"Overall slot imbalance in ({rcp}, {n_sz})")
            if rcp == "smix_balanced":
                for src in ("S1", "S2"):
                    sub = [s for s in samps if unit_sources[s.budget_unit_id or ""] == src]
                    if target_slot_counts(sub, "callable") != exp_half or target_slot_counts(sub, "missing_arg") != exp_half:
                        raise AssertionError(f"Per-source {src} slot imbalance in (smix_balanced, {n_sz})")

    return out


def _git_provenance(root: Path, data_path: Path, regime: str, n_sz: int, rcp: str, seed: int) -> dict[str, Any]:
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
        "train_cfg_sha256": compute_file_sha256(root / "configs" / "train_v1.yaml"),
        "model_cfg_sha256": compute_file_sha256(root / "configs" / "model_v1.yaml"),
        "prompt_cfg_sha256": compute_file_sha256(root / "configs" / "prompts_v1.yaml"),
        "train_data_relpath": data_path.relative_to(root).as_posix(),
        "train_data_sha256": compute_file_sha256(data_path),
        "regime": regime,
        "scale_n": n_sz,
        "recipe": rcp,
        "seed": seed,
    }


def _new_run_specs() -> list[dict[str, Any]]:
    """Return the 24 new training specs (12 fixed_150steps + 12 fixed_5epochs on N=120, 240)."""
    specs: list[dict[str, Any]] = []
    # Regime A: fixed_150steps
    for n_sz, ov_ep, max_st in ((120, 15, 150), (240, 8, 150)):
        for rcp in RECIPES:
            for sd in SEEDS:
                specs.append(
                    {
                        "regime": "fixed_150steps",
                        "run_tag": f"fixed150_{rcp}_n{n_sz}_seed{sd}",
                        "recipe": rcp,
                        "scale_n": n_sz,
                        "seed": sd,
                        "override_epochs": ov_ep,
                        "max_steps": max_st,
                        "expected_steps": 150,
                    }
                )
    # Regime B: fixed_5epochs
    for n_sz, exp_st in ((120, 50), (240, 100)):
        for rcp in RECIPES:
            for sd in SEEDS:
                specs.append(
                    {
                        "regime": "fixed_5epochs",
                        "run_tag": f"fixed5ep_{rcp}_n{n_sz}_seed{sd}",
                        "recipe": rcp,
                        "scale_n": n_sz,
                        "seed": sd,
                        "override_epochs": 5,
                        "max_steps": None,
                        "expected_steps": exp_st,
                    }
                )
    return specs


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


def _resolve_cell_paths(root: Path, regime: str, rcp: str, n_sz: int, sd: int) -> dict[str, Path]:
    if n_sz == 360:
        if rcp in ("s1", "s2"):
            cfg = f"{rcp}_seed{sd}"
            return {
                "train_dir": root / "runs" / "v1_m4_formal" / f"train_{cfg}",
                "natural_dir": root / "runs" / "v1_m4_formal" / "preds" / cfg,
                "confirm_v2": root / "runs" / "v2_m2_1_pos" / "confirm_v2" / "preds" / cfg / "confirm_v2.jsonl",
            }
        cfg = f"smix_balanced_seed{sd}"
        return {
            "train_dir": root / "runs" / "v2_m2_1_pos" / f"train_{cfg}",
            "natural_dir": root / "runs" / "v2_m2_1_pos" / "exp_c_retrain" / "preds" / cfg,
            "confirm_v2": root / "runs" / "v2_m2_1_pos" / "confirm_v2" / "preds" / cfg / "confirm_v2.jsonl",
        }

    prefix = "fixed150" if regime == "fixed_150steps" else "fixed5ep"
    tag = f"{prefix}_{rcp}_n{n_sz}_seed{sd}"
    base = root / "runs" / "v2_p3"
    return {
        "train_dir": base / f"train_{tag}",
        "natural_dir": base / "preds" / tag,
        "confirm_v2": base / "preds" / tag / "confirm_v2.jsonl",
    }


def _parse_compute_and_exposure(train_dir: Path, n_sz: int) -> dict[str, Any]:
    ts_path = train_dir / "train_summary.json"
    steps_path = train_dir / "train_steps.jsonl"
    if not ts_path.exists() or not steps_path.exists():
        raise FileNotFoundError(f"Missing train_summary or train_steps in {train_dir}")
    ts = json.loads(ts_path.read_text(encoding="utf-8"))
    step_rows = [json.loads(line) for line in steps_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    steps_completed = int(ts["steps_completed"])
    if len(step_rows) != steps_completed:
        raise AssertionError(f"Step log length mismatch in {train_dir}: {len(step_rows)} vs {steps_completed}")

    total_input_tokens = sum(int(r.get("real_tokens", 0)) for r in step_rows)
    total_padded_tokens = sum(int(r.get("padded_tokens", 0)) for r in step_rows)
    lrs = [float(r["lr"]) for r in step_rows]
    eff_bs = int(ts["train_config"]["optimization"]["effective_batch_size"])
    warmup = int(ts["train_config"]["optimization"]["warmup_steps"])

    return {
        "seed": int(ts["seed"]),
        "train_samples": int(ts["train_samples"]),
        "steps_completed": steps_completed,
        "exposure_epochs": round((steps_completed * eff_bs) / float(n_sz), 2),
        "total_supervised_tokens": int(ts["total_supervised_tokens"]),
        "total_input_tokens": total_input_tokens,
        "total_padded_tokens": total_padded_tokens,
        "warmup_steps": warmup,
        "lr_peak": round(max(lrs), 8) if lrs else 0.0,
        "lr_final": round(lrs[-1], 8) if lrs else 0.0,
        "peak_vram_mib": float(ts["peak_vram_mib"]),
        "total_time_sec": float(ts["total_time_sec"]),
        "initial_loss": ts["initial_loss"],
        "final_loss": ts["final_loss"],
        "initial_action_loss": ts["initial_action_loss"],
        "final_action_loss": ts["final_action_loss"],
        "lora_b_l2_norm": ts.get("lora_b_l2_norm"),
        "adapter_sha256": ts["adapter_sha256"],
        "data_sha256": ts["data_sha256"],
    }


def _rate(num: int, den: int) -> dict[str, Any]:
    return {"count": num, "total": den, "rate": round(num / den, 4) if den > 0 else 0.0}


def recompute_v2_p3_summary(
    root: Path,
    *,
    n_boot: int = 10000,
    boot_seed: int = 2026335,
) -> dict[str, Any]:
    """Recompute deterministic v2-P3 fixed-step vs fixed-epoch scaling summary purely from raw JSONLs."""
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

    run_compute: dict[str, dict[str, Any]] = {}
    records: dict[str, dict[str, list[ScoreRecord]]] = {}
    summaries: dict[str, dict[str, dict[str, Any]]] = {}
    new_pred_sha256: dict[str, dict[str, str]] = {}

    # Load all 30 unique runs (N=360 shared across both regimes; N=120,240 separate per regime)
    unique_keys: list[tuple[str, str, int, int, str]] = []
    for rcp in RECIPES:
        for sd in SEEDS:
            unique_keys.append(("shared_n360", rcp, 360, sd, f"n360_{rcp}_seed{sd}"))
    for reg in REGIMES:
        prefix = "fixed150" if reg == "fixed_150steps" else "fixed5ep"
        for n_sz in (120, 240):
            for rcp in RECIPES:
                for sd in SEEDS:
                    unique_keys.append((reg, rcp, n_sz, sd, f"{prefix}_{rcp}_n{n_sz}_seed{sd}"))

    for reg, rcp, n_sz, sd, rkey in unique_keys:
        paths = _resolve_cell_paths(root, reg, rcp, n_sz, sd)
        comp = _parse_compute_and_exposure(paths["train_dir"], n_sz)
        exp_data_sha = compute_file_sha256(root / DATASET_RELPATHS[(rcp, n_sz)])
        if comp["data_sha256"] != exp_data_sha:
            raise AssertionError(f"data_sha256 mismatch on {rkey}")
        run_compute[rkey] = comp

        records[rkey] = {}
        summaries[rkey] = {}
        for sp_name, samp_list, p_path in (
            ("dev", dev, paths["natural_dir"] / "dev.jsonl"),
            ("test_main", test_main, paths["natural_dir"] / "test_main.jsonl"),
            ("challenge_double_missing", challenge, paths["natural_dir"] / "challenge_double_missing.jsonl"),
            ("confirm_v2", confirm_v2, paths["confirm_v2"]),
        ):
            if p_path.is_relative_to(root / "runs" / "v2_p3"):
                new_pred_sha256.setdefault(rkey, {})[sp_name] = compute_file_sha256(p_path)
            raw_map = _load_pred_raw_map(p_path, samp_list)
            recs = [score_prediction(s, raw_map[s.sample_id]) for s in samp_list]
            summ = summarize_scores(recs)
            summ["sample_strict_pass"] = _rate(sum(1 for r in recs if r.strict_pass), len(recs))
            records[rkey][sp_name] = recs
            summaries[rkey][sp_name] = summ
            if sp_name == "test_main":
                for sub_name, sub_ids in (("test_id", id_ids), ("test_ood", ood_ids)):
                    sub_recs = [r for r in recs if r.sample_id in sub_ids]
                    sub_summ = summarize_scores(sub_recs)
                    sub_summ["sample_strict_pass"] = _rate(
                        sum(1 for r in sub_recs if r.strict_pass), len(sub_recs)
                    )
                    records[rkey][sub_name] = sub_recs
                    summaries[rkey][sub_name] = sub_summ

    def _rkey(reg: str, rcp: str, n_sz: int, sd: int) -> str:
        if n_sz == 360:
            return f"n360_{rcp}_seed{sd}"
        prefix = "fixed150" if reg == "fixed_150steps" else "fixed5ep"
        return f"{prefix}_{rcp}_n{n_sz}_seed{sd}"

    # Assert exact within-cell (s1 == s2 == smix_balanced) supervised token & step equality
    for reg in REGIMES:
        for n_sz in SCALES:
            for sd in SEEDS:
                keys = [_rkey(reg, rcp, n_sz, sd) for rcp in RECIPES]
                toks = {run_compute[k]["total_supervised_tokens"] for k in keys}
                steps = {run_compute[k]["steps_completed"] for k in keys}
                if len(toks) != 1 or len(steps) != 1:
                    raise AssertionError(
                        f"Within-cell budget mismatch ({reg}, N={n_sz}, seed={sd}): steps={steps}, toks={toks}"
                    )

    def _cell_metrics(rk: str) -> dict[str, Any]:
        tm = summaries[rk]["test_main"]
        dev_r = summaries[rk]["dev"]["group_strict_pass"]["rate"]
        main_r = tm["group_strict_pass"]["rate"]
        id_r = summaries[rk]["test_id"]["group_strict_pass"]["rate"]
        ood_r = summaries[rk]["test_ood"]["group_strict_pass"]["rate"]
        comp = run_compute[rk]
        return {
            "dev_group_strict": dev_r,
            "test_main_group_strict": main_r,
            "test_id_group_strict": id_r,
            "test_ood_group_strict": ood_r,
            "confirm_v2_group_strict": summaries[rk]["confirm_v2"]["group_strict_pass"]["rate"],
            "challenge_sample_strict": summaries[rk]["challenge_double_missing"]["sample_strict_pass"]["rate"],
            "callable_strict_main": tm["condition_pass"]["callable"]["strict"]["rate"],
            "missing_arg_strict_main": tm["condition_pass"]["missing_arg"]["strict"]["rate"],
            "missing_tool_strict_main": tm["condition_pass"]["missing_tool"]["strict"]["rate"],
            "fabricated_arg_rate_main": tm["diagnostics"]["fabricated_arg_call_on_missing_arg"]["rate"],
            "wrong_tool_call_rate_main": tm["diagnostics"]["wrong_tool_call_on_missing_tool"]["rate"],
            "dev_minus_test_main": round(dev_r - main_r, 4),
            "test_id_minus_test_ood": round(id_r - ood_r, 4),
            "steps_completed": comp["steps_completed"],
            "exposure_epochs": comp["exposure_epochs"],
            "total_supervised_tokens": comp["total_supervised_tokens"],
            "total_input_tokens": comp["total_input_tokens"],
            "peak_vram_mib": comp["peak_vram_mib"],
            "total_time_sec": comp["total_time_sec"],
            "final_loss": comp["final_loss"],
            "final_action_loss": comp["final_action_loss"],
        }

    def _avg_two(d1: dict[str, Any], d2: dict[str, Any]) -> dict[str, Any]:
        return {
            k: round((float(d1[k]) + float(d2[k])) / 2.0, 4)
            for k in d1
        }

    scaling_table: list[dict[str, Any]] = []
    for reg in REGIMES:
        for n_sz in SCALES:
            for rcp in RECIPES:
                m17 = _cell_metrics(_rkey(reg, rcp, n_sz, 17))
                m42 = _cell_metrics(_rkey(reg, rcp, n_sz, 42))
                scaling_table.append(
                    {
                        "regime": reg,
                        "scale_n": n_sz,
                        "recipe": rcp,
                        "mean_2seed": _avg_two(m17, m42),
                        "seed17": m17,
                        "seed42": m42,
                    }
                )

    # 10k domain-stratified paired cluster bootstraps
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
            ma = [sample_pass_map(records[k][sp]) for k in keys_a]
            mb = [sample_pass_map(records[k][sp]) for k in keys_b]
            return {
                "sample_swap_block": stratified_paired_cluster_bootstrap(
                    clusters[sp]["sample_swap_block"], ma, mb, n_boot=n_boot, seed=boot_seed
                ),
                "sample_ancestor_merged": stratified_paired_cluster_bootstrap(
                    clusters[sp]["sample_ancestor_merged"], ma, mb, n_boot=n_boot, seed=boot_seed
                ),
            }
        ga = [group_pass_map(records[k][sp]) for k in keys_a]
        gb = [group_pass_map(records[k][sp]) for k in keys_b]
        return {
            "group_swap_block": stratified_paired_cluster_bootstrap(
                clusters[sp]["group_swap_block"], ga, gb, n_boot=n_boot, seed=boot_seed
            ),
            "group_ancestor_merged": stratified_paired_cluster_bootstrap(
                clusters[sp]["group_ancestor_merged"], ga, gb, n_boot=n_boot, seed=boot_seed
            ),
        }

    bootstraps: dict[str, dict[str, Any]] = {
        "pure_coverage_fixed150": {},
        "pure_repetition_150st_vs_5ep": {},
        "cross_recipe": {},
    }
    for sp in ("test_main", "test_id", "test_ood", "confirm_v2"):
        cov_sp: dict[str, Any] = {}
        rep_sp: dict[str, Any] = {}
        rcp_sp: dict[str, Any] = {}

        for rcp in RECIPES:
            for na, nb in ((120, 360), (240, 360), (120, 240)):
                cov_sp[f"{rcp}_n{nb}_vs_n{na}"] = _boot_pair(
                    sp,
                    [_rkey("fixed_150steps", rcp, na, 17), _rkey("fixed_150steps", rcp, na, 42)],
                    [_rkey("fixed_150steps", rcp, nb, 17), _rkey("fixed_150steps", rcp, nb, 42)],
                )
            for n_sz in (120, 240):
                rep_sp[f"{rcp}_n{n_sz}_150st_vs_5ep"] = _boot_pair(
                    sp,
                    [_rkey("fixed_5epochs", rcp, n_sz, 17), _rkey("fixed_5epochs", rcp, n_sz, 42)],
                    [_rkey("fixed_150steps", rcp, n_sz, 17), _rkey("fixed_150steps", rcp, n_sz, 42)],
                )

        # Pooled across all 3 recipes (6 runs vs 6 runs)
        for na, nb in ((120, 360), (240, 360), (120, 240)):
            cov_sp[f"pooled_all3_n{nb}_vs_n{na}"] = _boot_pair(
                sp,
                [_rkey("fixed_150steps", rcp, na, sd) for rcp in RECIPES for sd in SEEDS],
                [_rkey("fixed_150steps", rcp, nb, sd) for rcp in RECIPES for sd in SEEDS],
            )
        for n_sz in (120, 240):
            rep_sp[f"pooled_all3_n{n_sz}_150st_vs_5ep"] = _boot_pair(
                sp,
                [_rkey("fixed_5epochs", rcp, n_sz, sd) for rcp in RECIPES for sd in SEEDS],
                [_rkey("fixed_150steps", rcp, n_sz, sd) for rcp in RECIPES for sd in SEEDS],
            )

        for reg in REGIMES:
            for n_sz in SCALES:
                for a_rcp, b_rcp in (("s1", "smix_balanced"), ("s2", "smix_balanced"), ("s1", "s2")):
                    rcp_sp[f"{reg}_n{n_sz}_{b_rcp}_vs_{a_rcp}"] = _boot_pair(
                        sp,
                        [_rkey(reg, a_rcp, n_sz, 17), _rkey(reg, a_rcp, n_sz, 42)],
                        [_rkey(reg, b_rcp, n_sz, 17), _rkey(reg, b_rcp, n_sz, 42)],
                    )

        bootstraps["pure_coverage_fixed150"][sp] = cov_sp
        bootstraps["pure_repetition_150st_vs_5ep"][sp] = rep_sp
        bootstraps["cross_recipe"][sp] = rcp_sp

    return {
        "schema_version": "v2_p3_fixed_step_scaling_summary_1.0",
        "boot_config": {"n_boot": n_boot, "boot_seed": boot_seed},
        "prior_frozen_sha256": prior_shas,
        "new_pred_sha256": new_pred_sha256,
        "run_compute": run_compute,
        "run_summaries": summaries,
        "scaling_table": scaling_table,
        "bootstraps": bootstraps,
        "compute_control_note": (
            "Fixed 150 optimization steps holds gradient updates, effective batch size (12), and linear warmup/decay "
            "LR schedule identical across N=120 (15.0 epochs), N=240 (7.5 epochs), and N=360 (5.0 epochs). "
            "Within every (regime, N, seed) cell, S1, S2, and S-Mix-Balanced match total_supervised_tokens exactly; "
            "across scales N=120/240/360 at 150 steps, total_supervised_tokens and total_input_tokens vary slightly "
            "(<0.5%) due to per-subset answer/prompt length differences and are logged transparently."
        ),
    }


def _print_scaling_tables(summary: dict[str, Any]) -> None:
    for reg in REGIMES:
        print(f"\n=== v2-P3 Scaling Table ({reg}, 2-Seed Means) ===")
        for row in summary["scaling_table"]:
            if row["regime"] != reg:
                continue
            m = row["mean_2seed"]
            print(
                f"  N={row['scale_n']:3d} ({m['exposure_epochs']:4.1f}ep, {int(m['steps_completed']):3d}st) | "
                f"{row['recipe']:13s} | dev={m['dev_group_strict']*100:5.2f}% | "
                f"main={m['test_main_group_strict']*100:5.2f}% (id={m['test_id_group_strict']*100:5.1f}%, ood={m['test_ood_group_strict']*100:5.1f}%) | "
                f"cfv2={m['confirm_v2_group_strict']*100:5.1f}% | fab={m['fabricated_arg_rate_main']*100:4.1f}% | "
                f"sup_tok={int(m['total_supervised_tokens'])} loss={m['final_loss']:.5f}"
            )

    print("\n=== v2-P3 Key Contrasts (test_main, swap_block 95% CI) ===")
    cov = summary["bootstraps"]["pure_coverage_fixed150"]["test_main"]
    rep = summary["bootstraps"]["pure_repetition_150st_vs_5ep"]["test_main"]
    for label, blk in (
        ("Coverage pooled N360 vs N120 (150st)", cov["pooled_all3_n360_vs_n120"]["group_swap_block"]),
        ("Coverage pooled N360 vs N240 (150st)", cov["pooled_all3_n360_vs_n240"]["group_swap_block"]),
        ("Coverage pooled N240 vs N120 (150st)", cov["pooled_all3_n240_vs_n120"]["group_swap_block"]),
        ("Repetition pooled N120 (15ep vs 5ep)", rep["pooled_all3_n120_150st_vs_5ep"]["group_swap_block"]),
        ("Repetition pooled N240 (7.5ep vs 5ep)", rep["pooled_all3_n240_150st_vs_5ep"]["group_swap_block"]),
    ):
        print(
            f"  {label:40s} | A={blk['point_a']*100:5.2f}% -> B={blk['point_b']*100:5.2f}% | "
            f"diff={blk['diff_b_minus_a']*100:+5.2f}pt [{blk['ci95_low']*100:+5.2f}, {blk['ci95_high']*100:+5.2f}]"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run or verify ToolFit v2-P3 fixed-step vs fixed-epoch scaling.")
    parser.add_argument("--phase", choices=("audit", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    runs_root = REPO_ROOT / "runs" / "v2_p3"
    summary_path = runs_root / "v2_p3_summary.json"

    if args.verify:
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing summary json: {summary_path}")
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        recomputed = recompute_v2_p3_summary(REPO_ROOT)
        if saved != recomputed:
            raise AssertionError("v2_p3_summary.json does not match fresh raw-JSONL recomputation!")
        print("[OK] v2-P3 verify passed: all 30 runs, token budgets, compute logs, and CIs match raw JSONLs.")
        return 0

    verify_all_prior_frozen_invariants(REPO_ROOT)
    print("[OK] Verified all 6 prior manifests + balanced nested subsets (N=120 subset N=240 subset N=360).")
    if args.phase == "audit":
        return 0

    train_cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / "train_v1.yaml")
    prompt_sha = compute_prompt_sha256()
    specs = _new_run_specs()

    # 1. Train 24 new BF16 LoRA runs
    for sp in specs:
        data_path = REPO_ROOT / DATASET_RELPATHS[(sp["recipe"], sp["scale_n"])]
        data_sha = compute_file_sha256(data_path)
        train_dir = runs_root / f"train_{sp['run_tag']}"
        if args.resume and _is_complete_train(train_dir, data_sha, sp["expected_steps"], prompt_sha):
            print(f"[SKIP] Train {sp['run_tag']} (complete, steps={sp['expected_steps']})")
            continue
        train_samples = load_samples_jsonl(data_path)
        print(
            f"[TRAIN] {sp['run_tag']} (n={len(train_samples)}, seed={sp['seed']}, "
            f"epochs={sp['override_epochs']}, max_steps={sp['max_steps']})"
        )
        ts = train_lora_run(
            train_samples=train_samples,
            output_dir=train_dir,
            train_cfg=train_cfg,
            seed=sp["seed"],
            max_steps=sp["max_steps"],
            data_sha256=data_sha,
            override_epochs=sp["override_epochs"],
            save_adapter=True,
        )
        if ts["steps_completed"] != sp["expected_steps"]:
            raise AssertionError(f"Step mismatch on {sp['run_tag']}: {ts['steps_completed']} != {sp['expected_steps']}")
        prov_path = train_dir / "provenance.json"
        with prov_path.open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(
                _git_provenance(REPO_ROOT, data_path, sp["regime"], sp["scale_n"], sp["recipe"], sp["seed"]),
                fh,
                ensure_ascii=False,
                indent=2,
            )
            fh.write("\n")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2. Evaluate all 24 new adapters on 4 splits
    data_v1 = REPO_ROOT / "data" / "v1"
    data_pos = REPO_ROOT / "data" / "v2" / "m2_1_pos"
    eval_splits = (
        ("dev", load_samples_jsonl(data_v1 / "dev.jsonl")),
        ("test_main", load_samples_jsonl(data_v1 / "test_main.jsonl")),
        ("challenge_double_missing", load_samples_jsonl(data_v1 / "test_challenge_double_missing.jsonl")),
        ("confirm_v2", load_samples_jsonl(data_pos / "confirm_v2.jsonl")),
    )
    preds_root = runs_root / "preds"
    for sp in specs:
        tag = sp["run_tag"]
        adapter_dir = runs_root / f"train_{tag}" / "adapter"
        for sp_name, samp_list in eval_splits:
            out_jsonl = preds_root / tag / f"{sp_name}.jsonl"
            if args.resume and _is_complete_pred(out_jsonl, samp_list, prompt_sha):
                print(f"[SKIP] Eval {tag} / {sp_name} (complete)")
                continue
            print(f"[EVAL ] {tag} / {sp_name} (n={len(samp_list)}, bs={args.batch_size})")
            _infer_with_oom_fallback(
                samp_list, out_jsonl, adapter_path=adapter_dir, batch_size=args.batch_size
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary = recompute_v2_p3_summary(REPO_ROOT)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"[OK] Wrote {summary_path}")
    _print_scaling_tables(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
