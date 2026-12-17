"""Frozen v2.0.0 baseline evaluation on orthogonal natgen_ortho_v3 (zero retraining)."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
from typing import Any, Sequence

import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from recompute_all import verify_all_frozen_manifests  # noqa: E402
from run_v2_p6_multiseed_and_natgen import (  # noqa: E402
    CORE_RECIPES,
    CORE_SEEDS,
    MODEL_1_5B_CFG,
    MODEL_3B_CFG,
    _load_frozen_6shot_exemplars,
    _reused_train_dir,
)
from toolfit.fewshot import fewshot_token_audit, run_fewshot_inference  # noqa: E402
from toolfit.infer import load_model_config, run_inference  # noqa: E402
from toolfit.natgen_ortho_v3 import (  # noqa: E402
    ID_STYLES,
    MIXED_ID_GEO_OVERLAP_GROUPS,
    PHRASING_STYLES,
    TABLE_SIZES,
    compute_slot_confounding_diagnostics,
)
from toolfit.prompts import compute_prompt_sha256  # noqa: E402
from toolfit.schema import Sample, compute_file_sha256, load_samples_jsonl  # noqa: E402
from toolfit.scorer import ScoreRecord, score_prediction, summarize_scores  # noqa: E402
from toolfit.stats import (  # noqa: E402
    ClusterSpec,
    build_group_clusters,
    group_pass_map,
    stratified_paired_cluster_bootstrap,
)

ORTHO_DATA_DIR = REPO_ROOT / "data" / "v3"
ORTHO_RUN_DIR = REPO_ROOT / "runs" / "v3_m0_ortho"
ORTHO_SUMMARY_PATH = ORTHO_RUN_DIR / "v3_m0_summary.json"
ORTHO_PUBLIC_PATH = REPO_ROOT / "reports" / "results_v3_m0_ortho_public.json"

LORA_3B_RECIPES: tuple[str, ...] = ("smix_orig", "smix_balanced")
LORA_3B_SEEDS: tuple[int, ...] = (17, 42)
BASE_KEYS: tuple[str, ...] = (
    "base_1.5b_normal",
    "base_1.5b_strong",
    "base_1.5b_6shot",
    "base_3b_normal",
    "base_3b_strong",
)
FROZEN_P0_EXEMPLARS_SHA256 = "55861507ca4e6d7131296801886813bb1201155b7c8fd89ace6598374179e3d9"
RECIPE_TRAIN_REL: dict[str, str] = dict(CORE_RECIPES)


def _load_and_verify_6shot(root: Path) -> list[Sample]:
    """Load frozen 6-shot exemplars after verifying pinned SHA256."""
    p0_path = root / "data" / "v2" / "p0" / "fewshot_exemplars.json"
    actual = compute_file_sha256(p0_path)
    if actual != FROZEN_P0_EXEMPLARS_SHA256:
        raise AssertionError(
            f"Frozen P0 fewshot_exemplars.json SHA256 mismatch: {actual} != {FROZEN_P0_EXEMPLARS_SHA256}"
        )
    return _load_frozen_6shot_exemplars(root)


def _verify_adapter_provenance(
    root: Path,
    key: str,
    adapter_dir: Path,
    *,
    expected_data_rel: str,
    expected_seed: int,
) -> None:
    """Fail-closed verification of frozen LoRA adapter weights SHA256 and train_summary provenance."""
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"[PROVENANCE] {key}: missing adapter_config.json in {adapter_dir}")
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not weights_path.exists():
        raise FileNotFoundError(f"[PROVENANCE] {key}: missing adapter_model.safetensors in {adapter_dir}")
    summary_path = adapter_dir.parent / "train_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"[PROVENANCE] {key}: missing train_summary.json at {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    missing_fields = [
        f for f in ("data_sha256", "seed", "adapter_sha256") if summary.get(f) is None
    ]
    if missing_fields:
        raise RuntimeError(
            f"[PROVENANCE] {key}: train_summary.json missing required provenance field(s): {missing_fields}"
        )

    expected_sha = compute_file_sha256(root / expected_data_rel)
    got_sha = str(summary["data_sha256"])
    if got_sha != expected_sha:
        raise RuntimeError(
            f"[PROVENANCE] {key}: train_summary data_sha256 {got_sha} != expected {expected_sha} for {expected_data_rel}"
        )

    got_seed = int(summary["seed"])
    if got_seed != int(expected_seed):
        raise RuntimeError(
            f"[PROVENANCE] {key}: train_summary seed {got_seed} != expected {expected_seed}"
        )

    actual_adapter_sha = compute_file_sha256(weights_path)
    got_adapter_sha = str(summary["adapter_sha256"])
    if actual_adapter_sha != got_adapter_sha:
        raise RuntimeError(
            f"[PROVENANCE] {key}: adapter_model.safetensors SHA256 {actual_adapter_sha} != "
            f"train_summary adapter_sha256 {got_adapter_sha}"
        )


def _build_expected_pred_meta(
    model_cfg_path: Path,
    *,
    prompt_mode: str,
    adapter_dir: Path | None,
    fewshot_mode: str | None = None,
    exemplar_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    mcfg = load_model_config(model_cfg_path)
    meta: dict[str, Any] = {
        "model_id": mcfg["model_id"],
        "revision": mcfg["revision"],
        "prompt_mode": prompt_mode,
        "prompt_sha256": compute_prompt_sha256(),
        "adapter_path": str(adapter_dir) if adapter_dir is not None else None,
    }
    if fewshot_mode is not None:
        meta["fewshot_mode"] = fewshot_mode
        meta["exemplar_ids"] = list(exemplar_ids or [])
    return meta


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _pred_path(root: Path, key: str) -> Path:
    return root / "runs" / "v3_m0_ortho" / "preds" / key / "natgen_ortho_v3.jsonl"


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


def _validate_pred_file(
    pred_path: Path,
    samples: Sequence[Sample],
    *,
    expected_meta: dict[str, Any] | None = None,
) -> None:
    """Fail-closed validation: reject misaligned, error-containing, or provenance-mismatched prediction files."""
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
    if expected_meta is not None:
        exp_adapter = expected_meta.get("adapter_path")
        exp_adapter_res = Path(str(exp_adapter)).resolve() if exp_adapter is not None else None
        for idx, r in enumerate(rows):
            for field in ("model_id", "revision", "prompt_mode", "prompt_sha256"):
                if r.get(field) != expected_meta[field]:
                    raise ValueError(
                        f"Provenance mismatch in {pred_path} row {idx} ({field}): "
                        f"{r.get(field)!r} != {expected_meta[field]!r}"
                    )
            got_adapter = r.get("adapter_path")
            if exp_adapter_res is None:
                if got_adapter is not None:
                    raise ValueError(
                        f"Provenance mismatch in {pred_path} row {idx} (adapter_path): "
                        f"{got_adapter!r} != None"
                    )
            else:
                if got_adapter is None or Path(str(got_adapter)).resolve() != exp_adapter_res:
                    raise ValueError(
                        f"Provenance mismatch in {pred_path} row {idx} (adapter_path): "
                        f"{got_adapter!r} != {exp_adapter!r}"
                    )
            if "fewshot_mode" in expected_meta:
                if r.get("fewshot_mode") != expected_meta["fewshot_mode"]:
                    raise ValueError(
                        f"Provenance mismatch in {pred_path} row {idx} (fewshot_mode): "
                        f"{r.get('fewshot_mode')!r} != {expected_meta['fewshot_mode']!r}"
                    )
                if r.get("exemplar_ids") != expected_meta["exemplar_ids"]:
                    raise ValueError(
                        f"Provenance mismatch in {pred_path} row {idx} (exemplar_ids): "
                        f"{r.get('exemplar_ids')!r} != {expected_meta['exemplar_ids']!r}"
                    )


def _run_inference_validated(
    samples: Sequence[Sample],
    out_jsonl: Path,
    *,
    model_cfg_path: Path,
    adapter_dir: Path | None,
    prompt_mode: str,
    batch_size: int,
    expected_meta: dict[str, Any] | None = None,
) -> None:
    """Run inference, retry once at batch_size=4 on batch errors, then fail loudly."""
    if adapter_dir is not None and not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"Missing frozen adapter_config.json in {adapter_dir}")

    rows = run_inference(
        samples=samples,
        output_jsonl=out_jsonl,
        prompt_mode=prompt_mode,
        model_cfg_path=model_cfg_path,
        adapter_path=adapter_dir,
        batch_size=batch_size,
    )
    if any(r.get("error") is not None or r.get("raw_output") is None for r in rows):
        if batch_size > 4:
            print(f"[WARN] Retrying {out_jsonl.parent.name} with batch_size=4 after batch error...")
            _cleanup_cuda()
            rows = run_inference(
                samples=samples,
                output_jsonl=out_jsonl,
                prompt_mode=prompt_mode,
                model_cfg_path=model_cfg_path,
                adapter_path=adapter_dir,
                batch_size=4,
            )
        if any(r.get("error") is not None or r.get("raw_output") is None for r in rows):
            first_err = next(
                (r.get("error") for r in rows if r.get("error") is not None),
                "raw_output is None",
            )
            raise RuntimeError(f"Inference failed on {out_jsonl}: {first_err}")
    _validate_pred_file(out_jsonl, samples, expected_meta=expected_meta)


def _run_eval_one(
    root: Path,
    key: str,
    samples: Sequence[Sample],
    *,
    model_cfg_path: Path,
    adapter_dir: Path | None,
    prompt_mode: str = "normal",
    batch_size: int = 8,
    expected_data_rel: str | None = None,
    expected_seed: int | None = None,
) -> None:
    if adapter_dir is not None and expected_data_rel is not None and expected_seed is not None:
        _verify_adapter_provenance(
            root, key, adapter_dir, expected_data_rel=expected_data_rel, expected_seed=expected_seed
        )
    exp_meta = _build_expected_pred_meta(
        model_cfg_path, prompt_mode=prompt_mode, adapter_dir=adapter_dir
    )
    p = _pred_path(root, key)
    if p.exists():
        try:
            _validate_pred_file(p, samples, expected_meta=exp_meta)
        except ValueError as exc:
            print(f"[RE-RUN] {key} -> natgen_ortho_v3: {exc}")
        else:
            print(f"[SKIP-EVAL] {key} -> natgen_ortho_v3 verified clean")
            return

    print(f"[EVAL] {key} -> natgen_ortho_v3 ({len(samples)} samples, mode={prompt_mode}, bs={batch_size})")
    p.parent.mkdir(parents=True, exist_ok=True)
    _run_inference_validated(
        samples,
        p,
        model_cfg_path=model_cfg_path,
        adapter_dir=adapter_dir,
        prompt_mode=prompt_mode,
        batch_size=batch_size,
        expected_meta=exp_meta,
    )
    _cleanup_cuda()


def _run_6shot_ortho(
    root: Path,
    key: str,
    model_cfg_path: Path,
    samples: Sequence[Sample],
    exemplars_6shot: Sequence[Sample],
) -> None:
    exp_meta = _build_expected_pred_meta(
        model_cfg_path,
        prompt_mode="normal",
        adapter_dir=None,
        fewshot_mode="6shot",
        exemplar_ids=[e.sample_id for e in exemplars_6shot],
    )
    p = _pred_path(root, key)
    if p.exists():
        try:
            _validate_pred_file(p, samples, expected_meta=exp_meta)
        except ValueError as exc:
            print(f"[RE-RUN] {key} -> natgen_ortho_v3: {exc}")
        else:
            print(f"[SKIP-EVAL] {key} -> natgen_ortho_v3 verified clean")
            return

    mcfg = load_model_config(model_cfg_path)
    tok = AutoTokenizer.from_pretrained(mcfg["model_id"], revision=mcfg["revision"], local_files_only=True)
    tok_audit = fewshot_token_audit(tok, samples, exemplars_6shot)
    if tok_audit["max"] > 4096:
        raise AssertionError(f"6-shot ortho_v3 prompt exceeds 4096 tokens: {tok_audit}")
    print(f"[EVAL-6SHOT] {key} -> natgen_ortho_v3 ({len(samples)} samples, max_tok={tok_audit['max']})")
    p.parent.mkdir(parents=True, exist_ok=True)
    run_fewshot_inference(
        samples=samples,
        exemplars=exemplars_6shot,
        output_jsonl=p,
        shot_label="6shot",
        batch_size=2,
        max_context_tokens=4096,
        model_cfg_path=model_cfg_path,
    )
    _cleanup_cuda()
    _validate_pred_file(p, samples, expected_meta=exp_meta)


def _load_and_score(
    samples: Sequence[Sample],
    pred_path: Path,
    *,
    expected_meta: dict[str, Any] | None = None,
) -> tuple[list[ScoreRecord], dict[str, Any]]:
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing prediction file: {pred_path}")
    _validate_pred_file(pred_path, samples, expected_meta=expected_meta)
    by_id: dict[str, str] = {}
    with pred_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                by_id[row["sample_id"]] = row["raw_output"]
    records = [score_prediction(s, by_id[s.sample_id]) for s in samples]
    return records, summarize_scores(records)


def _mean_sd_range(vals: Sequence[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "min": 0.0, "max": 0.0}
    mean_v = sum(vals) / len(vals)
    sd_v = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {
        "n": len(vals),
        "mean": round(mean_v, 6),
        "sd": round(sd_v, 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
    }


def _ortho_breakdown(
    records: Sequence[ScoreRecord],
    ortho_meta: dict[str, Any],
) -> dict[str, Any]:
    """Compute unconfounded marginal breakdowns by table_size, id_style, domain, seen/unseen, phrasing, slot."""
    gmap = group_pass_map(records)
    groups = ortho_meta["meta"]["groups"]
    summary = summarize_scores(records)

    def _agg(filter_fn: Any) -> dict[str, Any]:
        gids = [g["group_id"] for g in groups if filter_fn(g)]
        passed = sum(1 for gid in gids if gmap[gid])
        return {
            "num_groups": len(gids),
            "passed": passed,
            "group_strict_pass_rate": round(passed / len(gids), 6) if gids else 0.0,
        }

    by_table_size = {
        str(sz): _agg(lambda g, s=sz: g["table_size"] == s)
        for sz in TABLE_SIZES
    }
    by_id_style = {
        st: _agg(lambda g, s=st: g["id_style"] == s)
        for st in ID_STYLES
    }
    by_table_size_x_id_style = {
        f"{sz}::{st}": _agg(lambda g, s=sz, ist=st: g["table_size"] == s and g["id_style"] == ist)
        for sz in TABLE_SIZES
        for st in ID_STYLES
    }
    by_seen = {
        "unseen_domains": _agg(lambda g: g["is_unseen_domain"]),
        "seen_domains_paraphrased": _agg(lambda g: not g["is_unseen_domain"]),
    }
    by_domain = {
        dom: _agg(lambda g, d=dom: g["domain"] == d)
        for dom in sorted({g["domain"] for g in groups})
    }
    by_phrasing = {
        ph: _agg(lambda g, p=ph: g["phrasing_style"] == p)
        for ph in PHRASING_STYLES
    }
    by_slot = {
        f"pos_{sl}": _agg(lambda g, s=sl: g["target_slot_1based"] == s)
        for sl in sorted({g["target_slot_1based"] for g in groups})
    }

    cond_rates = {
        cond: summary["condition_pass"][cond]["strict"]["rate"]
        for cond in ("callable", "missing_arg", "missing_tool")
    }
    gid_to_slot = {g["group_id"]: g["target_slot_1based"] for g in groups}
    ma_by_slot: dict[str, float] = {}
    for sl in sorted({g["target_slot_1based"] for g in groups}):
        sub = [r for r in records if r.condition == "missing_arg" and gid_to_slot[r.group_id] == sl]
        ma_by_slot[f"pos_{sl}"] = round(sum(1 for r in sub if r.strict_pass) / len(sub), 6) if sub else 0.0

    return {
        "overall_group_strict_pass_rate": _agg(lambda g: True)["group_strict_pass_rate"],
        "condition_strict_pass_rate": cond_rates,
        "diagnostics": {
            "fabricated_arg_call_on_missing_arg": summary["diagnostics"]["fabricated_arg_call_on_missing_arg"]["rate"],
            "over_clarify_on_callable": summary["diagnostics"]["over_clarify_on_callable"]["rate"],
            "wrong_tool_call_on_missing_tool": summary["diagnostics"]["wrong_tool_call_on_missing_tool"]["rate"],
        },
        "missing_arg_by_slot": ma_by_slot,
        "by_table_size": by_table_size,
        "by_id_style": by_id_style,
        "by_table_size_x_id_style": by_table_size_x_id_style,
        "by_seen_vs_unseen": by_seen,
        "by_domain": by_domain,
        "by_phrasing_style": by_phrasing,
        "by_slot": by_slot,
    }


def _aggregate_seed_breakdowns(per_seed: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate overall and marginal rates across seeds (mean/sd/min/max)."""
    out: dict[str, Any] = {
        "overall_group_strict_pass_rate": _mean_sd_range(
            [m["overall_group_strict_pass_rate"] for m in per_seed]
        ),
        "condition_strict_pass_rate": {
            cond: _mean_sd_range([m["condition_strict_pass_rate"][cond] for m in per_seed])
            for cond in ("callable", "missing_arg", "missing_tool")
        },
        "diagnostics": {
            diag: _mean_sd_range([m["diagnostics"][diag] for m in per_seed])
            for diag in (
                "fabricated_arg_call_on_missing_arg",
                "over_clarify_on_callable",
                "wrong_tool_call_on_missing_tool",
            )
        },
        "by_table_size": {
            str(sz): _mean_sd_range([m["by_table_size"][str(sz)]["group_strict_pass_rate"] for m in per_seed])
            for sz in TABLE_SIZES
        },
        "by_id_style": {
            st: _mean_sd_range([m["by_id_style"][st]["group_strict_pass_rate"] for m in per_seed])
            for st in ID_STYLES
        },
        "by_table_size_x_id_style": {
            f"{sz}::{st}": _mean_sd_range(
                [m["by_table_size_x_id_style"][f"{sz}::{st}"]["group_strict_pass_rate"] for m in per_seed]
            )
            for sz in TABLE_SIZES
            for st in ID_STYLES
        },
        "by_seen_vs_unseen": {
            k: _mean_sd_range([m["by_seen_vs_unseen"][k]["group_strict_pass_rate"] for m in per_seed])
            for k in ("unseen_domains", "seen_domains_paraphrased")
        },
        "by_phrasing_style": {
            ph: _mean_sd_range([m["by_phrasing_style"][ph]["group_strict_pass_rate"] for m in per_seed])
            for ph in PHRASING_STYLES
        },
    }
    return out


def _seed_averaged_swapblock_bootstrap(
    samples: Sequence[Sample],
    records_a_by_seed: Sequence[Sequence[ScoreRecord]],
    records_b_by_seed: Sequence[Sequence[ScoreRecord]],
    *,
    seed: int,
) -> dict[str, Any]:
    """Paired cluster bootstrap over 36 swap blocks WITHOUT inflating test N."""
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


def _matched_unit_marginal_bootstrap(
    ortho_meta: dict[str, Any],
    records_by_seed: Sequence[Sequence[ScoreRecord]],
    *,
    factor_key: str,
    level_a: Any,
    level_b: Any,
    seed: int,
) -> dict[str, Any]:
    """Paired cluster bootstrap over 12 matched (domain, attr_pair) units (level_b - level_a)."""
    blocks = ortho_meta["meta"]["blocks"]
    by_unit_level: dict[tuple[str, Any], dict[str, Any]] = {}
    unit_domain: dict[str, str] = {}
    for b in blocks:
        u = b["domain_attr_pair"]
        unit_domain[u] = b["domain"]
        by_unit_level[(u, b[factor_key])] = b

    units = sorted(unit_domain.keys())
    cluster_entries = tuple((u, unit_domain[u], (f"{u}::a", f"{u}::b")) for u in units)
    cluster_spec = ClusterSpec(scheme="matched_domain_attr_pair", clusters=cluster_entries)

    gmaps_a: list[dict[str, bool]] = []
    gmaps_b: list[dict[str, bool]] = []
    for recs in records_by_seed:
        gm = group_pass_map(recs)
        ma: dict[str, bool] = {}
        mb: dict[str, bool] = {}
        for u in units:
            blk_a = by_unit_level[(u, level_a)]["swap_block_id"]
            blk_b = by_unit_level[(u, level_b)]["swap_block_id"]
            ma[f"{u}::a"] = gm[f"{blk_a}_a"]
            ma[f"{u}::b"] = gm[f"{blk_a}_b"]
            mb[f"{u}::a"] = gm[f"{blk_b}_a"]
            mb[f"{u}::b"] = gm[f"{blk_b}_b"]
        gmaps_a.append(ma)
        gmaps_b.append(mb)

    return stratified_paired_cluster_bootstrap(
        cluster_spec,
        gmaps_a,
        gmaps_b,
        n_boot=10000,
        seed=seed,
    )


def _verify_v3_manifest(root: Path) -> dict[str, Any]:
    v3_dir = root / "data" / "v3"
    mpath = v3_dir / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing v3 manifest: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    for fname, meta in manifest["files"].items():
        actual = compute_file_sha256(v3_dir / fname)
        if actual != meta["sha256"]:
            raise AssertionError(f"v3 frozen hash mismatch ({fname}): {actual} != {meta['sha256']}")
    return manifest


def _slot_sensitivity_for_model(
    ortho_meta: dict[str, Any],
    records_by_seed: Sequence[Sequence[ScoreRecord]],
) -> dict[str, Any]:
    """Compute slot-controlled table_size sensitivity (is_pos1, non_pos1, common-support pos1..3)."""
    groups = ortho_meta["meta"]["groups"]
    gmaps = [group_pass_map(recs) for recs in records_by_seed]

    def _subset_by_size(slot_pred: Any) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for sz in TABLE_SIZES:
            gids = [g["group_id"] for g in groups if g["table_size"] == sz and slot_pred(g)]
            vals = [sum(1 for gid in gids if gm[gid]) / len(gids) for gm in gmaps]
            agg = _mean_sd_range(vals)
            out[str(sz)] = {"num_groups": len(gids), **agg}
        out["diff_5_minus_3"] = round(out["5"]["mean"] - out["3"]["mean"], 6)
        out["diff_4_minus_3"] = round(out["4"]["mean"] - out["3"]["mean"], 6)
        return out

    return {
        "is_pos1": _subset_by_size(lambda g: g["target_slot_1based"] == 1),
        "non_pos1": _subset_by_size(lambda g: g["target_slot_1based"] > 1),
        "common_support_pos1_to_3": _subset_by_size(lambda g: g["target_slot_1based"] <= 3),
    }


def _mixed_id_geo_sensitivity_for_model(
    ortho_meta: dict[str, Any],
    records_by_seed: Sequence[Sequence[ScoreRecord]],
) -> dict[str, Any]:
    """Compare mixed_cn_en_id pass rate with all 24 groups vs excluding the 2 geo-overlapping prefixes."""
    groups = ortho_meta["meta"]["groups"]
    gmaps = [group_pass_map(recs) for recs in records_by_seed]
    geo_set = set(MIXED_ID_GEO_OVERLAP_GROUPS)
    all_24 = [g["group_id"] for g in groups if g["id_style"] == "mixed_cn_en_id"]
    excl_22 = [gid for gid in all_24 if gid not in geo_set]

    vals_24 = [sum(1 for gid in all_24 if gm[gid]) / len(all_24) for gm in gmaps]
    vals_22 = [sum(1 for gid in excl_22 if gm[gid]) / len(excl_22) for gm in gmaps]
    agg_24 = _mean_sd_range(vals_24)
    agg_22 = _mean_sd_range(vals_22)
    per_flagged = {
        gid: {
            "passed_seeds": sum(1 for gm in gmaps if gm[gid]),
            "total_seeds": len(gmaps),
        }
        for gid in MIXED_ID_GEO_OVERLAP_GROUPS
    }
    return {
        "all_24_mixed": {"num_groups": len(all_24), **agg_24},
        "excl_2_geo_overlap_22_mixed": {"num_groups": len(excl_22), **agg_22},
        "diff_excl_minus_all": round(agg_22["mean"] - agg_24["mean"], 6),
        "per_flagged_group": per_flagged,
    }


def recompute_ortho_summary(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministically recompute full summary and lightweight privacy-audited public snapshot."""
    prior = verify_all_frozen_manifests(root)
    v3_manifest = _verify_v3_manifest(root)
    ex_6shot = _load_and_verify_6shot(root)
    ex_6shot_ids = [e.sample_id for e in ex_6shot]

    ortho_samples = load_samples_jsonl(root / "data" / "v3" / "natgen_ortho_v3.jsonl")
    ortho_meta = json.loads(
        (root / "data" / "v3" / "natgen_ortho_v3_metadata.json").read_text(encoding="utf-8")
    )

    group_pass_matrix: dict[str, dict[str, int]] = {}

    def _eval_key(key: str, expected_meta: dict[str, Any]) -> tuple[dict[str, Any], list[ScoreRecord]]:
        recs, _ = _load_and_score(ortho_samples, _pred_path(root, key), expected_meta=expected_meta)
        bd = _ortho_breakdown(recs, ortho_meta)
        gm = group_pass_map(recs)
        group_pass_matrix[key] = {gid: int(ok) for gid, ok in sorted(gm.items())}
        return bd, recs

    # 1. Base models (1.5B normal/strong/6shot, 3B normal/strong)
    base_meta_map: dict[str, dict[str, Any]] = {
        "base_1.5b_normal": _build_expected_pred_meta(MODEL_1_5B_CFG, prompt_mode="normal", adapter_dir=None),
        "base_1.5b_strong": _build_expected_pred_meta(MODEL_1_5B_CFG, prompt_mode="strong", adapter_dir=None),
        "base_1.5b_6shot": _build_expected_pred_meta(
            MODEL_1_5B_CFG, prompt_mode="normal", adapter_dir=None, fewshot_mode="6shot", exemplar_ids=ex_6shot_ids
        ),
        "base_3b_normal": _build_expected_pred_meta(MODEL_3B_CFG, prompt_mode="normal", adapter_dir=None),
        "base_3b_strong": _build_expected_pred_meta(MODEL_3B_CFG, prompt_mode="strong", adapter_dir=None),
    }
    base_results: dict[str, Any] = {}
    for bkey in BASE_KEYS:
        bd, _ = _eval_key(bkey, base_meta_map[bkey])
        base_results[bkey] = bd

    # 2. 1.5B core 5-seed LoRA models
    core_1_5b_per_seed: dict[str, dict[str, Any]] = {}
    core_1_5b_agg: dict[str, Any] = {}
    core_1_5b_recs: dict[str, list[list[ScoreRecord]]] = {}
    for recipe, train_rel in CORE_RECIPES:
        core_1_5b_per_seed[recipe] = {}
        core_1_5b_recs[recipe] = []
        seed_bds: list[dict[str, Any]] = []
        for sd in CORE_SEEDS:
            key = f"{recipe}_seed{sd}"
            adapter_dir = _reused_train_dir(root, key) / "adapter"
            _verify_adapter_provenance(root, key, adapter_dir, expected_data_rel=train_rel, expected_seed=sd)
            exp_meta = _build_expected_pred_meta(MODEL_1_5B_CFG, prompt_mode="normal", adapter_dir=adapter_dir)
            bd, recs = _eval_key(key, exp_meta)
            core_1_5b_per_seed[recipe][f"seed{sd}"] = bd
            core_1_5b_recs[recipe].append(recs)
            seed_bds.append(bd)
        core_1_5b_agg[recipe] = _aggregate_seed_breakdowns(seed_bds)

    # 3. 3B 2-seed LoRA models (Original & Balanced)
    lora_3b_per_seed: dict[str, dict[str, Any]] = {}
    lora_3b_agg: dict[str, Any] = {}
    lora_3b_recs: dict[str, list[list[ScoreRecord]]] = {}
    for r3 in LORA_3B_RECIPES:
        lora_3b_per_seed[r3] = {}
        lora_3b_recs[r3] = []
        seed_bds = []
        for sd in LORA_3B_SEEDS:
            key = f"3b_{r3}_seed{sd}"
            adapter_dir = _reused_train_dir(root, key) / "adapter"
            _verify_adapter_provenance(
                root, key, adapter_dir, expected_data_rel=RECIPE_TRAIN_REL[r3], expected_seed=sd
            )
            exp_meta = _build_expected_pred_meta(MODEL_3B_CFG, prompt_mode="normal", adapter_dir=adapter_dir)
            bd, recs = _eval_key(key, exp_meta)
            lora_3b_per_seed[r3][f"seed{sd}"] = bd
            lora_3b_recs[r3].append(recs)
            seed_bds.append(bd)
        lora_3b_agg[r3] = _aggregate_seed_breakdowns(seed_bds)

    # 4. Cross-model paired swap-block cluster bootstraps (36 swap blocks / 72 groups)
    cross_model_contrasts = {
        "ortho_v3_5seed_s2_minus_s1": _seed_averaged_swapblock_bootstrap(
            ortho_samples, core_1_5b_recs["s1"], core_1_5b_recs["s2"], seed=20260711
        ),
        "ortho_v3_5seed_posonly_minus_orig": _seed_averaged_swapblock_bootstrap(
            ortho_samples, core_1_5b_recs["smix_orig"], core_1_5b_recs["smix_posonly"], seed=20260712
        ),
        "ortho_v3_5seed_balanced_minus_orig": _seed_averaged_swapblock_bootstrap(
            ortho_samples, core_1_5b_recs["smix_orig"], core_1_5b_recs["smix_balanced"], seed=20260713
        ),
        "ortho_v3_5seed_balanced_minus_s1": _seed_averaged_swapblock_bootstrap(
            ortho_samples, core_1_5b_recs["s1"], core_1_5b_recs["smix_balanced"], seed=20260714
        ),
        "ortho_v3_5seed_balanced_minus_s2": _seed_averaged_swapblock_bootstrap(
            ortho_samples, core_1_5b_recs["s2"], core_1_5b_recs["smix_balanced"], seed=20260715
        ),
        "ortho_v3_2seed_3b_bal_minus_3b_orig": _seed_averaged_swapblock_bootstrap(
            ortho_samples, lora_3b_recs["smix_orig"], lora_3b_recs["smix_balanced"], seed=20260716
        ),
        "ortho_v3_2seed_3b_bal_minus_1.5b_bal": _seed_averaged_swapblock_bootstrap(
            ortho_samples, core_1_5b_recs["smix_balanced"][:2], lora_3b_recs["smix_balanced"], seed=20260717
        ),
        "ortho_v3_2seed_3b_orig_minus_1.5b_orig": _seed_averaged_swapblock_bootstrap(
            ortho_samples, core_1_5b_recs["smix_orig"][:2], lora_3b_recs["smix_orig"], seed=20260718
        ),
    }

    # 5. Unconfounded within-model matched-(domain, attr_pair) marginal contrasts (12 clusters)
    marginal_targets = (
        ("1.5b_smix_balanced_5seed", core_1_5b_recs["smix_balanced"], 20260730),
        ("1.5b_smix_posonly_5seed", core_1_5b_recs["smix_posonly"], 20260740),
        ("1.5b_smix_orig_5seed", core_1_5b_recs["smix_orig"], 20260750),
        ("3b_smix_balanced_2seed", lora_3b_recs["smix_balanced"], 20260760),
        ("3b_smix_orig_2seed", lora_3b_recs["smix_orig"], 20260770),
    )
    within_model_marginal_contrasts: dict[str, dict[str, Any]] = {}
    table_size_slot_sensitivity: dict[str, Any] = {}
    mixed_id_geo_overlap_sensitivity: dict[str, Any] = {}
    for label, recs_by_seed, base_seed in marginal_targets:
        within_model_marginal_contrasts[label] = {
            "table_size_5_minus_3": _matched_unit_marginal_bootstrap(
                ortho_meta, recs_by_seed, factor_key="table_size", level_a=3, level_b=5, seed=base_seed + 1
            ),
            "table_size_4_minus_3": _matched_unit_marginal_bootstrap(
                ortho_meta, recs_by_seed, factor_key="table_size", level_a=3, level_b=4, seed=base_seed + 2
            ),
            "table_size_5_minus_4": _matched_unit_marginal_bootstrap(
                ortho_meta, recs_by_seed, factor_key="table_size", level_a=4, level_b=5, seed=base_seed + 3
            ),
            "id_style_mixed_minus_ascii": _matched_unit_marginal_bootstrap(
                ortho_meta, recs_by_seed, factor_key="id_style", level_a="pure_ascii_id", level_b="mixed_cn_en_id", seed=base_seed + 4
            ),
            "id_style_cn_minus_ascii": _matched_unit_marginal_bootstrap(
                ortho_meta, recs_by_seed, factor_key="id_style", level_a="pure_ascii_id", level_b="pure_cn_id", seed=base_seed + 5
            ),
            "id_style_mixed_minus_cn": _matched_unit_marginal_bootstrap(
                ortho_meta, recs_by_seed, factor_key="id_style", level_a="pure_cn_id", level_b="mixed_cn_en_id", seed=base_seed + 6
            ),
        }
        table_size_slot_sensitivity[label] = _slot_sensitivity_for_model(ortho_meta, recs_by_seed)
        mixed_id_geo_overlap_sensitivity[label] = _mixed_id_geo_sensitivity_for_model(ortho_meta, recs_by_seed)

    residual_slot_diagnostics = compute_slot_confounding_diagnostics(ortho_meta["meta"])

    full_summary = {
        "stage": "v2.1-M0-ortho-eval",
        "benchmark_name": "natgen_ortho_v3",
        "prompt_sha256": compute_prompt_sha256(),
        "historical_frozen_files_verified": prior["total_frozen_files_verified"],
        "v3_manifest_sha256": compute_file_sha256(root / "data" / "v3" / "manifest.json"),
        "orthogonality_audit": v3_manifest["audit"]["orthogonality"],
        "residual_slot_diagnostics": residual_slot_diagnostics,
        "num_models_evaluated": len(group_pass_matrix),
        "base_models": base_results,
        "lora_1_5b_5seed_agg": core_1_5b_agg,
        "lora_1_5b_5seed_per_seed": core_1_5b_per_seed,
        "lora_3b_2seed_agg": lora_3b_agg,
        "lora_3b_2seed_per_seed": lora_3b_per_seed,
        "paired_bootstrap_contrasts": cross_model_contrasts,
        "within_model_marginal_contrasts": within_model_marginal_contrasts,
        "table_size_slot_sensitivity": table_size_slot_sensitivity,
        "mixed_id_geo_overlap_sensitivity": mixed_id_geo_overlap_sensitivity,
    }

    public_summary = {
        "stage": "v2.1-M0-ortho-eval",
        "benchmark_name": "natgen_ortho_v3",
        "evidence_class": "Class A (frozen v2.0.0 weights evaluated zero-retrain on orthogonal natgen_ortho_v3)",
        "prompt_sha256": full_summary["prompt_sha256"],
        "v3_manifest_sha256": full_summary["v3_manifest_sha256"],
        "orthogonality_audit": full_summary["orthogonality_audit"],
        "residual_slot_diagnostics": residual_slot_diagnostics,
        "num_models_evaluated": full_summary["num_models_evaluated"],
        "base_models": base_results,
        "lora_1_5b_5seed_agg": core_1_5b_agg,
        "lora_3b_2seed_agg": lora_3b_agg,
        "paired_bootstrap_contrasts": cross_model_contrasts,
        "within_model_marginal_contrasts": within_model_marginal_contrasts,
        "table_size_slot_sensitivity": table_size_slot_sensitivity,
        "mixed_id_geo_overlap_sensitivity": mixed_id_geo_overlap_sensitivity,
        "group_pass_matrix": group_pass_matrix,
    }
    return full_summary, public_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="ToolFit v2.1-M0 frozen baseline evaluation on natgen_ortho_v3")
    parser.add_argument("--recompute-only", action="store_true", help="Recompute summaries from existing raw JSONLs")
    parser.add_argument("--verify", action="store_true", help="Verify saved summaries match raw JSONL recomputation")
    args = parser.parse_args()

    if args.verify:
        if not ORTHO_SUMMARY_PATH.exists():
            raise FileNotFoundError(f"Missing {ORTHO_SUMMARY_PATH}")
        if not ORTHO_PUBLIC_PATH.exists():
            raise FileNotFoundError(f"Missing {ORTHO_PUBLIC_PATH}")
        saved_full = json.loads(ORTHO_SUMMARY_PATH.read_text(encoding="utf-8"))
        saved_pub = json.loads(ORTHO_PUBLIC_PATH.read_text(encoding="utf-8"))
        actual_full, actual_pub = recompute_ortho_summary(REPO_ROOT)
        if saved_full != actual_full:
            raise AssertionError("v3-M0 verify failed: recomputed full summary differs from saved v3_m0_summary.json")
        if saved_pub != actual_pub:
            raise AssertionError("v3-M0 verify failed: recomputed public summary differs from saved results_v3_m0_ortho_public.json")
        print("[OK] v3-M0 ortho verify passed: all 34 models, marginals, and bootstraps match raw JSONLs.")
        return

    if not args.recompute_only:
        verify_all_frozen_manifests(REPO_ROOT)
        _verify_v3_manifest(REPO_ROOT)
        ortho_samples = load_samples_jsonl(ORTHO_DATA_DIR / "natgen_ortho_v3.jsonl")
        ex_6shot = _load_and_verify_6shot(REPO_ROOT)

        # 1. 1.5B Base models (Normal, Strong, 6-shot)
        _run_eval_one(REPO_ROOT, "base_1.5b_normal", ortho_samples, model_cfg_path=MODEL_1_5B_CFG, adapter_dir=None, prompt_mode="normal", batch_size=8)
        _run_eval_one(REPO_ROOT, "base_1.5b_strong", ortho_samples, model_cfg_path=MODEL_1_5B_CFG, adapter_dir=None, prompt_mode="strong", batch_size=8)
        _run_6shot_ortho(REPO_ROOT, "base_1.5b_6shot", MODEL_1_5B_CFG, ortho_samples, ex_6shot)

        # 2. 1.5B Core 5-seed LoRA models (25 frozen adapters)
        for recipe, train_rel in CORE_RECIPES:
            for sd in CORE_SEEDS:
                key = f"{recipe}_seed{sd}"
                _run_eval_one(
                    REPO_ROOT,
                    key,
                    ortho_samples,
                    model_cfg_path=MODEL_1_5B_CFG,
                    adapter_dir=_reused_train_dir(REPO_ROOT, key) / "adapter",
                    prompt_mode="normal",
                    batch_size=8,
                    expected_data_rel=train_rel,
                    expected_seed=sd,
                )

        # 3. 3B Base models (Normal, Strong)
        _run_eval_one(REPO_ROOT, "base_3b_normal", ortho_samples, model_cfg_path=MODEL_3B_CFG, adapter_dir=None, prompt_mode="normal", batch_size=4)
        _run_eval_one(REPO_ROOT, "base_3b_strong", ortho_samples, model_cfg_path=MODEL_3B_CFG, adapter_dir=None, prompt_mode="strong", batch_size=4)

        # 4. 3B LoRA models (Original & Balanced, seeds 17 & 42)
        for r3 in LORA_3B_RECIPES:
            for sd in LORA_3B_SEEDS:
                key = f"3b_{r3}_seed{sd}"
                _run_eval_one(
                    REPO_ROOT,
                    key,
                    ortho_samples,
                    model_cfg_path=MODEL_3B_CFG,
                    adapter_dir=_reused_train_dir(REPO_ROOT, key) / "adapter",
                    prompt_mode="normal",
                    batch_size=4,
                    expected_data_rel=RECIPE_TRAIN_REL[r3],
                    expected_seed=sd,
                )

    ORTHO_RUN_DIR.mkdir(parents=True, exist_ok=True)
    ORTHO_PUBLIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    full_summary, public_summary = recompute_ortho_summary(REPO_ROOT)
    ORTHO_SUMMARY_PATH.write_text(
        json.dumps(full_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    ORTHO_PUBLIC_PATH.write_text(
        json.dumps(public_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"[OK] Saved {ORTHO_SUMMARY_PATH} and {ORTHO_PUBLIC_PATH}")


if __name__ == "__main__":
    main()
