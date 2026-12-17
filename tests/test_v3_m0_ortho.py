"""Unit and integrity tests for ToolFit v2.1-M0 orthogonal benchmark (natgen_ortho_v3)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import shutil
import statistics

import pytest
from transformers import AutoTokenizer

from toolfit.infer import load_model_config
from toolfit.natgen_ortho_v3 import (
    ID_STYLES,
    MIXED_ID_GEO_OVERLAP_GROUPS,
    NATGEN_ORTHO_V3_SEED,
    PHRASING_STYLES,
    TABLE_SIZES,
    audit_natgen_ortho_v3_dataset,
    build_natgen_ortho_v3_dataset,
    compute_orthogonality_audit,
    compute_slot_confounding_diagnostics,
    load_all_historical_samples,
)
from toolfit.prompts import encode_sft_example
from toolfit.schema import compute_file_sha256, load_samples_jsonl
from toolfit.stats import (
    ClusterSpec,
    build_group_clusters,
    stratified_paired_cluster_bootstrap,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V3_DATA_DIR = REPO_ROOT / "data" / "v3"
ORTHO_SUMMARY_PATH = REPO_ROOT / "runs" / "v3_m0_ortho" / "v3_m0_summary.json"
ORTHO_PUBLIC_PATH = REPO_ROOT / "reports" / "results_v3_m0_ortho_public.json"
M0_EXEC_REPORT_PATH = REPO_ROOT / "reports" / "v2_1_m0_execution_report.md"
HUMAN_REVIEW_LOG_PATH = REPO_ROOT / "data" / "v2" / "p6" / "human_review_log.json"
M0_1_SUMMARY_PATH = REPO_ROOT / "runs" / "v3_m0_1_diag" / "v3_m0_1_summary.json"
M0_1_PUBLIC_PATH = REPO_ROOT / "reports" / "results_v3_m0_1_diag_public.json"
M0_1_REPORT_PATH = REPO_ROOT / "reports" / "v3_m0_1_anomaly_diagnosis.md"

FROZEN_P0_EXEMPLARS_SHA256 = "55861507ca4e6d7131296801886813bb1201155b7c8fd89ace6598374179e3d9"

_PRIV_PAT = re.compile(
    r"(?<![A-Za-z0-9_])(?:PROJECT\.md|PLAN\.md)|启动提示词|EvalFlow|企业研发|求职|实习|简历|ecnu",
    re.IGNORECASE,
)
path_pat = re.compile(r"D:\\Projects|C:\\Users|D:/Projects|C:/Users")


def _load_script_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_eval_module():
    return _load_script_module("run_v3_m0_ortho_eval", "scripts/run_v3_m0_ortho_eval.py")


def test_v3_ortho_manifest_and_historical_manifests_untouched() -> None:
    """data/v3/manifest.json and all 56 historical v1/v2 frozen files (including pinned P0 SHA256) match."""
    v3_manifest = json.loads((V3_DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    for fname, meta in v3_manifest["files"].items():
        assert compute_file_sha256(V3_DATA_DIR / fname) == meta["sha256"], (
            f"Hash mismatch on data/v3/{fname}"
        )

    total_hist = 0
    for rel_dir in (
        "data/v1",
        "data/v2/stress",
        "data/v2/ablation",
        "data/v2/m2_1_pos",
        "data/v2/p1",
        "data/v2/p6",
    ):
        d = REPO_ROOT / rel_dir
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        for fname, meta in manifest["files"].items():
            assert compute_file_sha256(d / fname) == meta["sha256"], (
                f"Historical frozen hash mismatch on {rel_dir}/{fname}"
            )
            total_hist += 1
    p0_path = REPO_ROOT / "data" / "v2" / "p0" / "fewshot_exemplars.json"
    assert compute_file_sha256(p0_path) == FROZEN_P0_EXEMPLARS_SHA256, "Frozen P0 exemplars SHA256 mismatch"
    total_hist += 1
    assert total_hist == 56


def test_v3_ortho_structure_orthogonality_and_cramers_v() -> None:
    """Verify 72 groups / 36 swap blocks / 216 samples, symmetric swap blocks, Cramér's V == 0.0, and slot diagnostics."""
    samples = load_samples_jsonl(V3_DATA_DIR / "natgen_ortho_v3.jsonl")
    meta_doc = json.loads((V3_DATA_DIR / "natgen_ortho_v3_metadata.json").read_text(encoding="utf-8"))
    meta = meta_doc["meta"]

    assert len(samples) == 216
    assert meta["num_groups"] == 72
    assert meta["num_swap_blocks"] == 36
    assert meta["table_size_group_counts"] == {"3": 24, "4": 24, "5": 24}
    assert meta["id_style_group_counts"] == {st: 24 for st in ID_STYLES}
    assert meta["phrasing_style_group_counts"] == {ph: 24 for ph in PHRASING_STYLES}

    by_blk: dict[str, dict[str, dict[str, object]]] = {}
    for s in samples:
        side = s.group_id.rsplit("_", 1)[-1]
        by_blk.setdefault(s.swap_block_id, {}).setdefault(side, {})[s.condition] = s

    assert len(by_blk) == 36
    for blk_id, sides in by_blk.items():
        assert set(sides.keys()) == {"a", "b"}, f"Block {blk_id} missing side"
        for side in ("a", "b"):
            assert set(sides[side].keys()) == {"callable", "missing_arg", "missing_tool"}
        a_call = sides["a"]["callable"]
        a_mt = sides["a"]["missing_tool"]
        b_call = sides["b"]["callable"]
        b_mt = sides["b"]["missing_tool"]
        assert a_call.tool_table.tool_names() == b_mt.tool_table.tool_names()
        assert b_call.tool_table.tool_names() == a_mt.tool_table.tool_names()
        diffs = [
            i
            for i, (ta, tb) in enumerate(
                zip(a_call.tool_table.tool_names(), b_call.tool_table.tool_names())
            )
            if ta != tb
        ]
        assert len(diffs) == 1, f"Block {blk_id} should differ at exactly 1 slot, got {diffs}"

    ortho_audit = compute_orthogonality_audit(meta)
    for key, val in ortho_audit["cramers_v"].items():
        assert val == 0.0, f"Non-zero Cramér's V for {key}: {val}"
    for sz in TABLE_SIZES:
        for st in ID_STYLES:
            assert ortho_audit["table_size_x_id_style_blocks"][f"{sz}::{st}"] == 4
            assert ortho_audit["table_size_x_id_style_groups"][f"{sz}::{st}"] == 8
    assert ortho_audit["pos1_blocks_by_id_style"] == {st: 3 for st in ID_STYLES}

    # Explicitly verify residual slot confounding diagnostics
    slot_diag = compute_slot_confounding_diagnostics(meta)
    assert slot_diag["pos1_blocks_by_table_size"] == {"3": 4, "4": 3, "5": 2}
    assert slot_diag["slot_group_counts"] == {"pos_1": 18, "pos_2": 20, "pos_3": 20, "pos_4": 10, "pos_5": 4}
    assert slot_diag["table_size_x_is_pos1_cramers_v"] == pytest.approx(0.1571, abs=1e-4)


def test_v3_ortho_zero_leakage_collisions_and_mock_exec() -> None:
    """Independently verify zero leakage vs all v1/v2/pilot, 0 collisions, 100% exec, and full determinism."""
    frozen_samples = load_samples_jsonl(V3_DATA_DIR / "natgen_ortho_v3.jsonl")
    meta_doc = json.loads((V3_DATA_DIR / "natgen_ortho_v3_metadata.json").read_text(encoding="utf-8"))
    historical = load_all_historical_samples(REPO_ROOT)

    audit = audit_natgen_ortho_v3_dataset(
        frozen_samples,
        meta_doc["meta"],
        historical,
        tokenizer_1_5b=None,
        tokenizer_3b=None,
    )
    assert audit["req_overlaps"] == 0
    assert audit["skel_overlaps"] == 0
    assert audit["ent_overlaps"] == 0
    assert audit["fam_overlaps"] == 0
    assert audit["mock_world_collisions"] == 0
    assert audit["callable_exec_failures"] == 0

    # Full determinism check: regenerated samples AND metadata match frozen files identically
    regen_samples, regen_meta = build_natgen_ortho_v3_dataset(seed=NATGEN_ORTHO_V3_SEED)
    assert [s.to_dict() for s in regen_samples] == [s.to_dict() for s in frozen_samples]
    assert regen_meta == meta_doc["meta"]


def test_v3_ortho_eval_validator_fails_closed_on_error_and_provenance(tmp_path: Path) -> None:
    """Verify _validate_pred_file and _load_and_score reject error, misaligned, and provenance-mismatched files."""
    mod = _load_eval_module()
    samples = load_samples_jsonl(V3_DATA_DIR / "natgen_ortho_v3.jsonl")[:3]

    # 1. Error row -> ValueError
    p_err = tmp_path / "pred_err.jsonl"
    rows_err = [
        {"sample_id": samples[0].sample_id, "raw_output": '{"action": "unavailable"}', "error": None},
        {"sample_id": samples[1].sample_id, "raw_output": None, "error": "RuntimeError('CUDA OOM')"},
        {"sample_id": samples[2].sample_id, "raw_output": '{"action": "unavailable"}', "error": None},
    ]
    p_err.write_text("\n".join(json.dumps(r) for r in rows_err) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inference error row"):
        mod._validate_pred_file(p_err, samples)
    with pytest.raises(ValueError, match="inference error row"):
        mod._load_and_score(samples, p_err)

    # 2. Misaligned / truncated file -> ValueError
    p_trunc = tmp_path / "pred_trunc.jsonl"
    p_trunc.write_text(json.dumps(rows_err[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="misaligned"):
        mod._validate_pred_file(p_trunc, samples)

    # 3. Provenance mismatch checks (prompt_mode, prompt_sha256, adapter_path, 6-shot exemplar_ids)
    good_adapter = tmp_path / "adapter_good"
    bad_adapter = tmp_path / "adapter_bad"
    good_adapter.mkdir()
    bad_adapter.mkdir()
    exp_meta = {
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "prompt_mode": "normal",
        "prompt_sha256": "abc123",
        "adapter_path": str(good_adapter),
    }
    valid_rows = [
        {
            "sample_id": s.sample_id,
            "raw_output": '{"action": "unavailable"}',
            "error": None,
            **exp_meta,
        }
        for s in samples
    ]
    p_ok = tmp_path / "pred_ok.jsonl"
    p_ok.write_text("\n".join(json.dumps(r) for r in valid_rows) + "\n", encoding="utf-8")
    mod._validate_pred_file(p_ok, samples, expected_meta=exp_meta)

    for bad_field, bad_val in (
        ("prompt_mode", "strong"),
        ("prompt_sha256", "wrong_sha"),
        ("adapter_path", str(bad_adapter)),
    ):
        bad_meta = dict(exp_meta, **{bad_field: bad_val})
        with pytest.raises(ValueError, match=f"Provenance mismatch.*{bad_field}"):
            mod._validate_pred_file(p_ok, samples, expected_meta=bad_meta)

    # 6-shot exemplar order mismatch
    exp_6shot = {
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "prompt_mode": "normal",
        "prompt_sha256": "abc123",
        "adapter_path": None,
        "fewshot_mode": "6shot",
        "exemplar_ids": ["ex1", "ex2"],
    }
    rows_6s = [
        {
            "sample_id": s.sample_id,
            "raw_output": '{"action": "unavailable"}',
            "error": None,
            **exp_6shot,
            "exemplar_ids": ["ex2", "ex1"],
        }
        for s in samples
    ]
    p_6s = tmp_path / "pred_6s_bad.jsonl"
    p_6s.write_text("\n".join(json.dumps(r) for r in rows_6s) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Provenance mismatch.*exemplar_ids"):
        mod._validate_pred_file(p_6s, samples, expected_meta=exp_6shot)


def test_v3_ortho_adapter_provenance_fails_closed(tmp_path: Path) -> None:
    """Verify _verify_adapter_provenance fails closed on missing fields or tampered adapter_model.safetensors."""
    mod = _load_eval_module()
    fake_root = tmp_path / "repo"
    data_rel = "data/v1/train.jsonl"
    data_path = fake_root / data_rel
    data_path.parent.mkdir(parents=True)
    data_path.write_text('{"sample_id": "s1"}\n', encoding="utf-8")
    data_sha = compute_file_sha256(data_path)

    run_dir = fake_root / "runs" / "fake_run"
    adapter_dir = run_dir / "adapter"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapter_config.json").write_text("{}\n", encoding="utf-8")
    weights_path = adapter_dir / "adapter_model.safetensors"
    weights_path.write_bytes(b"fake-safetensors-weights-v1")
    adapter_sha = compute_file_sha256(weights_path)

    base_summary = {
        "seed": 42,
        "data_sha256": data_sha,
        "adapter_sha256": adapter_sha,
    }
    summary_path = run_dir / "train_summary.json"
    summary_path.write_text(json.dumps(base_summary), encoding="utf-8")

    # 1. Valid provenance passes
    mod._verify_adapter_provenance(
        fake_root, "fake_key", adapter_dir, expected_data_rel=data_rel, expected_seed=42
    )

    # 2. Missing any required field must fail closed (no warning-and-continue)
    for field in ("seed", "data_sha256", "adapter_sha256"):
        mutated = {k: v for k, v in base_summary.items() if k != field}
        summary_path.write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(RuntimeError, match="missing required provenance field"):
            mod._verify_adapter_provenance(
                fake_root, "fake_key", adapter_dir, expected_data_rel=data_rel, expected_seed=42
            )

    # 3. Tampered adapter_model.safetensors must fail closed on SHA256 mismatch
    summary_path.write_text(json.dumps(base_summary), encoding="utf-8")
    weights_path.write_bytes(b"tampered-safetensors-weights-v2")
    with pytest.raises(RuntimeError, match="adapter_model.safetensors SHA256"):
        mod._verify_adapter_provenance(
            fake_root, "fake_key", adapter_dir, expected_data_rel=data_rel, expected_seed=42
        )

    # 4. Missing adapter_model.safetensors must fail closed
    weights_path.unlink()
    with pytest.raises(FileNotFoundError, match="missing adapter_model.safetensors"):
        mod._verify_adapter_provenance(
            fake_root, "fake_key", adapter_dir, expected_data_rel=data_rel, expected_seed=42
        )


@pytest.mark.requires_tokenizer(scale="both")
def test_v3_ortho_dual_tokenizer_max_seq_len() -> None:
    """Both Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct satisfy max_seq_len <= 768 in normal & strong modes."""
    samples = load_samples_jsonl(V3_DATA_DIR / "natgen_ortho_v3.jsonl")
    for cfg_name in ("model_v1.yaml", "model_3b_v2.yaml"):
        cfg = load_model_config(REPO_ROOT / "configs" / cfg_name)
        tok = AutoTokenizer.from_pretrained(
            cfg["model_id"], revision=cfg["revision"], local_files_only=True
        )
        for mode in ("normal", "strong"):
            max_len = max(
                len(encode_sft_example(tok, s, prompt_mode=mode, max_seq_len=768).input_ids)
                for s in samples
            )
            assert max_len <= 768, f"{cfg_name} ({mode}) exceeded 768: {max_len}"


@pytest.mark.requires_runs
def test_v3_ortho_summary_recomputes_and_preserves_cluster_n() -> None:
    """Verify runs/v3_m0_ortho/v3_m0_summary.json matches raw JSONL recomputation, cluster N, and privacy hygiene."""
    assert ORTHO_SUMMARY_PATH.exists(), f"Missing {ORTHO_SUMMARY_PATH}"

    mod = _load_eval_module()
    saved_full = json.loads(ORTHO_SUMMARY_PATH.read_text(encoding="utf-8"))
    saved_pub = json.loads(ORTHO_PUBLIC_PATH.read_text(encoding="utf-8"))
    actual_full, actual_pub = mod.recompute_ortho_summary(REPO_ROOT)
    assert saved_full == actual_full
    assert saved_pub == actual_pub

    for cname, cval in saved_full["paired_bootstrap_contrasts"].items():
        assert cval["num_clusters"] == 36, f"{cname} num_clusters != 36"
        assert cval["num_units"] == 72, f"{cname} num_units != 72"

    for mlabel, mdict in saved_full["within_model_marginal_contrasts"].items():
        for cname, cval in mdict.items():
            assert cval["num_clusters"] == 12, f"{mlabel}.{cname} num_clusters != 12"
            assert cval["num_units"] == 24, f"{mlabel}.{cname} num_units != 24"

    pub_text = ORTHO_PUBLIC_PATH.read_text(encoding="utf-8")
    assert not path_pat.search(pub_text)
    assert not _PRIV_PAT.search(pub_text)


def test_v3_ortho_public_snapshot_self_consistent_and_clean() -> None:
    """Pure-public check: recompute ALL 34 models, 8 cross-model & 30 within-model bootstraps, and sensitivities."""
    assert ORTHO_PUBLIC_PATH.exists(), f"Missing {ORTHO_PUBLIC_PATH}"
    pub_text = ORTHO_PUBLIC_PATH.read_text(encoding="utf-8")
    assert not path_pat.search(pub_text), "Absolute local path leaked into results_v3_m0_ortho_public.json"
    assert not _PRIV_PAT.search(pub_text), "Private keyword leaked into results_v3_m0_ortho_public.json"

    pub = json.loads(pub_text)
    assert pub["num_models_evaluated"] == 34
    assert pub["v3_manifest_sha256"] == compute_file_sha256(V3_DATA_DIR / "manifest.json")

    gmat = pub["group_pass_matrix"]
    assert len(gmat) == 34
    meta_doc = json.loads((V3_DATA_DIR / "natgen_ortho_v3_metadata.json").read_text(encoding="utf-8"))
    groups = meta_doc["meta"]["groups"]
    blocks = meta_doc["meta"]["blocks"]
    samples = load_samples_jsonl(V3_DATA_DIR / "natgen_ortho_v3.jsonl")

    def _rate(model_key: str, gids: list[str]) -> float:
        return sum(gmat[model_key][gid] for gid in gids) / len(gids)

    all_gids = [g["group_id"] for g in groups]
    gids_by_sz = {str(sz): [g["group_id"] for g in groups if g["table_size"] == sz] for sz in TABLE_SIZES}
    gids_by_st = {st: [g["group_id"] for g in groups if g["id_style"] == st] for st in ID_STYLES}
    gids_by_cell = {
        f"{sz}::{st}": [g["group_id"] for g in groups if g["table_size"] == sz and g["id_style"] == st]
        for sz in TABLE_SIZES
        for st in ID_STYLES
    }
    gids_by_seen = {
        "unseen_domains": [g["group_id"] for g in groups if g["is_unseen_domain"]],
        "seen_domains_paraphrased": [g["group_id"] for g in groups if not g["is_unseen_domain"]],
    }
    gids_by_ph = {ph: [g["group_id"] for g in groups if g["phrasing_style"] == ph] for ph in PHRASING_STYLES}

    # 1. Verify ALL 5 base models
    for bkey, bdict in pub["base_models"].items():
        assert bdict["overall_group_strict_pass_rate"] == pytest.approx(_rate(bkey, all_gids), abs=1e-6)
        for sz, gids in gids_by_sz.items():
            assert bdict["by_table_size"][sz]["group_strict_pass_rate"] == pytest.approx(_rate(bkey, gids), abs=1e-6)
        for st, gids in gids_by_st.items():
            assert bdict["by_id_style"][st]["group_strict_pass_rate"] == pytest.approx(_rate(bkey, gids), abs=1e-6)
        for cell, gids in gids_by_cell.items():
            assert bdict["by_table_size_x_id_style"][cell]["group_strict_pass_rate"] == pytest.approx(_rate(bkey, gids), abs=1e-6)
        for sk, gids in gids_by_seen.items():
            assert bdict["by_seen_vs_unseen"][sk]["group_strict_pass_rate"] == pytest.approx(_rate(bkey, gids), abs=1e-6)
        for ph, gids in gids_by_ph.items():
            assert bdict["by_phrasing_style"][ph]["group_strict_pass_rate"] == pytest.approx(_rate(bkey, gids), abs=1e-6)

    # 2. Verify ALL 5 1.5B 5-seed LoRA aggregates + ALL 2 3B 2-seed LoRA aggregates
    def _check_agg(agg_dict: dict[str, object], keys: list[str]) -> None:
        def _mean_sd(gids: list[str]) -> tuple[float, float]:
            vals = [_rate(k, gids) for k in keys]
            return sum(vals) / len(vals), (statistics.stdev(vals) if len(vals) >= 2 else 0.0)

        m, sd = _mean_sd(all_gids)
        assert agg_dict["overall_group_strict_pass_rate"]["mean"] == pytest.approx(m, abs=1e-6)
        assert agg_dict["overall_group_strict_pass_rate"]["sd"] == pytest.approx(sd, abs=1e-6)
        for bucket_name, mapping in (
            ("by_table_size", gids_by_sz),
            ("by_id_style", gids_by_st),
            ("by_table_size_x_id_style", gids_by_cell),
            ("by_seen_vs_unseen", gids_by_seen),
            ("by_phrasing_style", gids_by_ph),
        ):
            for sub_k, gids in mapping.items():
                m, sd = _mean_sd(gids)
                assert agg_dict[bucket_name][sub_k]["mean"] == pytest.approx(m, abs=1e-6)
                assert agg_dict[bucket_name][sub_k]["sd"] == pytest.approx(sd, abs=1e-6)

    for rec in ("s1", "s2", "smix_orig", "smix_posonly", "smix_balanced"):
        _check_agg(pub["lora_1_5b_5seed_agg"][rec], [f"{rec}_seed{sd}" for sd in (17, 42, 73, 101, 2026)])
    for r3 in ("smix_orig", "smix_balanced"):
        _check_agg(pub["lora_3b_2seed_agg"][r3], [f"3b_{r3}_seed{sd}" for sd in (17, 42)])

    # 3. Verify ALL 8 cross-model paired swap-block bootstraps (36 clusters / 72 units)
    clusters_36 = build_group_clusters(samples, scheme="swap_block")

    def _maps(keys: list[str]) -> list[dict[str, bool]]:
        return [{gid: bool(v) for gid, v in gmat[k].items()} for k in keys]

    s1_5 = [f"s1_seed{sd}" for sd in (17, 42, 73, 101, 2026)]
    s2_5 = [f"s2_seed{sd}" for sd in (17, 42, 73, 101, 2026)]
    orig_5 = [f"smix_orig_seed{sd}" for sd in (17, 42, 73, 101, 2026)]
    pos_5 = [f"smix_posonly_seed{sd}" for sd in (17, 42, 73, 101, 2026)]
    bal_5 = [f"smix_balanced_seed{sd}" for sd in (17, 42, 73, 101, 2026)]
    orig_3b = ["3b_smix_orig_seed17", "3b_smix_orig_seed42"]
    bal_3b = ["3b_smix_balanced_seed17", "3b_smix_balanced_seed42"]

    cross_specs = (
        ("ortho_v3_5seed_s2_minus_s1", s1_5, s2_5, 20260711),
        ("ortho_v3_5seed_posonly_minus_orig", orig_5, pos_5, 20260712),
        ("ortho_v3_5seed_balanced_minus_orig", orig_5, bal_5, 20260713),
        ("ortho_v3_5seed_balanced_minus_s1", s1_5, bal_5, 20260714),
        ("ortho_v3_5seed_balanced_minus_s2", s2_5, bal_5, 20260715),
        ("ortho_v3_2seed_3b_bal_minus_3b_orig", orig_3b, bal_3b, 20260716),
        ("ortho_v3_2seed_3b_bal_minus_1.5b_bal", bal_5[:2], bal_3b, 20260717),
        ("ortho_v3_2seed_3b_orig_minus_1.5b_orig", orig_5[:2], orig_3b, 20260718),
    )
    assert len(pub["paired_bootstrap_contrasts"]) == len(cross_specs)
    for cname, ka, kb, bseed in cross_specs:
        recomp = stratified_paired_cluster_bootstrap(clusters_36, _maps(ka), _maps(kb), n_boot=10000, seed=bseed)
        saved = pub["paired_bootstrap_contrasts"][cname]
        assert recomp["num_clusters"] == 36 and recomp["num_units"] == 72
        assert recomp["diff_b_minus_a"] == pytest.approx(saved["diff_b_minus_a"], abs=1e-6)
        assert recomp["ci95_low"] == pytest.approx(saved["ci95_low"], abs=1e-6)
        assert recomp["ci95_high"] == pytest.approx(saved["ci95_high"], abs=1e-6)

    # 4. Verify ALL 30 within-model matched-unit bootstraps (5 models x 6 contrasts) + slot & geo sensitivities
    by_unit_size = {(b["domain_attr_pair"], b["table_size"]): b["swap_block_id"] for b in blocks}
    by_unit_style = {(b["domain_attr_pair"], b["id_style"]): b["swap_block_id"] for b in blocks}
    unit_dom = {b["domain_attr_pair"]: b["domain"] for b in blocks}
    units = sorted(unit_dom.keys())
    cspec_12 = ClusterSpec(
        scheme="matched_domain_attr_pair",
        clusters=tuple((u, unit_dom[u], (f"{u}::a", f"{u}::b")) for u in units),
    )

    within_targets = (
        ("1.5b_smix_balanced_5seed", bal_5, 20260730),
        ("1.5b_smix_posonly_5seed", pos_5, 20260740),
        ("1.5b_smix_orig_5seed", orig_5, 20260750),
        ("3b_smix_balanced_2seed", bal_3b, 20260760),
        ("3b_smix_orig_2seed", orig_3b, 20260770),
    )
    contrast_defs = (
        ("table_size_5_minus_3", by_unit_size, 3, 5, 1),
        ("table_size_4_minus_3", by_unit_size, 3, 4, 2),
        ("table_size_5_minus_4", by_unit_size, 4, 5, 3),
        ("id_style_mixed_minus_ascii", by_unit_style, "pure_ascii_id", "mixed_cn_en_id", 4),
        ("id_style_cn_minus_ascii", by_unit_style, "pure_ascii_id", "pure_cn_id", 5),
        ("id_style_mixed_minus_cn", by_unit_style, "pure_cn_id", "mixed_cn_en_id", 6),
    )
    geo_set = set(MIXED_ID_GEO_OVERLAP_GROUPS)
    mixed_all_24 = gids_by_st["mixed_cn_en_id"]
    mixed_excl_22 = [gid for gid in mixed_all_24 if gid not in geo_set]

    for mlabel, mkeys, base_seed in within_targets:
        for cname, lookup, lvl_a, lvl_b, offset in contrast_defs:
            maps_a, maps_b = [], []
            for k in mkeys:
                ma, mb = {}, {}
                for u in units:
                    ba = lookup[(u, lvl_a)]
                    bb = lookup[(u, lvl_b)]
                    ma[f"{u}::a"] = bool(gmat[k][f"{ba}_a"])
                    ma[f"{u}::b"] = bool(gmat[k][f"{ba}_b"])
                    mb[f"{u}::a"] = bool(gmat[k][f"{bb}_a"])
                    mb[f"{u}::b"] = bool(gmat[k][f"{bb}_b"])
                maps_a.append(ma)
                maps_b.append(mb)
            recomp = stratified_paired_cluster_bootstrap(cspec_12, maps_a, maps_b, n_boot=10000, seed=base_seed + offset)
            saved = pub["within_model_marginal_contrasts"][mlabel][cname]
            assert recomp["num_clusters"] == 12 and recomp["num_units"] == 24
            assert recomp["diff_b_minus_a"] == pytest.approx(saved["diff_b_minus_a"], abs=1e-6)
            assert recomp["ci95_low"] == pytest.approx(saved["ci95_low"], abs=1e-6)
            assert recomp["ci95_high"] == pytest.approx(saved["ci95_high"], abs=1e-6)

        # Verify slot-controlled sensitivity
        slot_s = pub["table_size_slot_sensitivity"][mlabel]
        for subset_name, pred in (
            ("is_pos1", lambda g: g["target_slot_1based"] == 1),
            ("non_pos1", lambda g: g["target_slot_1based"] > 1),
            ("common_support_pos1_to_3", lambda g: g["target_slot_1based"] <= 3),
        ):
            for sz in TABLE_SIZES:
                gids = [g["group_id"] for g in groups if g["table_size"] == sz and pred(g)]
                vals = [_rate(k, gids) for k in mkeys]
                assert slot_s[subset_name][str(sz)]["mean"] == pytest.approx(sum(vals) / len(vals), abs=1e-6)

        # Verify mixed_id geo-overlap sensitivity
        geo_s = pub["mixed_id_geo_overlap_sensitivity"][mlabel]
        v24 = [_rate(k, mixed_all_24) for k in mkeys]
        v22 = [_rate(k, mixed_excl_22) for k in mkeys]
        assert geo_s["all_24_mixed"]["mean"] == pytest.approx(sum(v24) / len(v24), abs=1e-6)
        assert geo_s["excl_2_geo_overlap_22_mixed"]["mean"] == pytest.approx(sum(v22) / len(v22), abs=1e-6)


def test_natgen_v2_human_review_log_validator(tmp_path: Path) -> None:
    """Verify scripts/record_natgen_v2_human_review.py fails closed on tampered source, AI IDs, bad UTC, and missing fields."""
    mod = _load_script_module("record_natgen_v2_human_review", "scripts/record_natgen_v2_human_review.py")
    p6_samples = load_samples_jsonl(REPO_ROOT / "data" / "v2" / "p6" / "test_natgen_v2.jsonl")
    all_gids = sorted({s.group_id for s in p6_samples})
    assert len(all_gids) == 72

    valid_verdicts = {gid: {"verdict": "approved", "note": ""} for gid in all_gids}
    valid_verdicts[all_gids[0]] = {"verdict": "flagged_minor", "note": "minor classifier phrasing"}

    # 1. Valid synthetic human log (including normal name "alice") passes verification
    out_ok = tmp_path / "human_review_log.json"
    mod.record_human_review_log(
        REPO_ROOT,
        reviewer_id="alice",
        verdicts_by_gid=valid_verdicts,
        out_path=out_ok,
        reviewed_at_utc="2026-12-16T17:00:00Z",
    )
    res = mod.verify_human_review_log(REPO_ROOT, log_path=out_ok)
    assert res["summary_counts"] == {
        "total_groups": 72,
        "approved": 71,
        "flagged_minor": 1,
        "flagged_ambiguous": 0,
    }

    # 2. Rejects AI / automated reviewer IDs (including multi-word / compound variants)
    for bad_reviewer in ("ai", "Claude AI", "ChatGPT", "OpenAI", "assistant_reviewer", "auto-bot"):
        with pytest.raises(ValueError, match="Forbidden automated/AI reviewer_id"):
            mod.record_human_review_log(
                REPO_ROOT,
                reviewer_id=bad_reviewer,
                verdicts_by_gid=valid_verdicts,
                out_path=tmp_path / "bad_ai.json",
            )

    # 3. Rejects non-UTC or malformed timestamps
    for bad_ts in ("2026-12-17", "not-a-timestamp", "2026-12-17T08:00:00+08:00"):
        with pytest.raises(ValueError, match="reviewed_at_utc"):
            mod.record_human_review_log(
                REPO_ROOT,
                reviewer_id="researcher_primary",
                verdicts_by_gid=valid_verdicts,
                out_path=tmp_path / "bad_ts.json",
                reviewed_at_utc=bad_ts,
            )

    # 4. Rejects tampered metadata fields in existing log
    base_payload = json.loads(out_ok.read_text(encoding="utf-8"))
    for field, bad_val in (
        ("benchmark_name", "wrong_bench"),
        ("review_status", "automated_audit_only_pending_human_review"),
        ("frozen_data_untouched", False),
    ):
        mutated = dict(base_payload, **{field: bad_val})
        with pytest.raises(ValueError):
            mod.validate_review_payload(REPO_ROOT, mutated)

    # 5. Rejects missing group & flagged verdict without note
    incomplete = dict(valid_verdicts)
    incomplete.pop(all_gids[-1])
    with pytest.raises(ValueError, match="Missing human verdict"):
        mod.record_human_review_log(
            REPO_ROOT,
            reviewer_id="researcher_primary",
            verdicts_by_gid=incomplete,
            out_path=tmp_path / "bad_inc.json",
        )
    no_note = dict(valid_verdicts)
    no_note[all_gids[1]] = {"verdict": "flagged_ambiguous", "note": ""}
    with pytest.raises(ValueError, match="must include a non-empty note"):
        mod.record_human_review_log(
            REPO_ROOT,
            reviewer_id="researcher_primary",
            verdicts_by_gid=no_note,
            out_path=tmp_path / "bad_note.json",
        )

    # 6. Rejects tampered frozen test_natgen_v2.jsonl in a temporary root copy
    fake_root = tmp_path / "fake_repo"
    fake_p6 = fake_root / "data" / "v2" / "p6"
    fake_p6.mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "data" / "v2" / "p6" / "manifest.json", fake_p6 / "manifest.json")
    tampered_text = (REPO_ROOT / "data" / "v2" / "p6" / "test_natgen_v2.jsonl").read_text(encoding="utf-8") + "\n"
    (fake_p6 / "test_natgen_v2.jsonl").write_text(tampered_text, encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        mod.record_human_review_log(
            fake_root,
            reviewer_id="researcher_primary",
            verdicts_by_gid=valid_verdicts,
            out_path=fake_p6 / "human_review_log.json",
        )
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        mod.verify_human_review_log(fake_root, log_path=out_ok)

    # 7. If real human_review_log.json exists in repo, it must pass strict verification
    if HUMAN_REVIEW_LOG_PATH.exists():
        mod.verify_human_review_log(REPO_ROOT)


def test_v2_1_m0_execution_report_privacy_and_consistency() -> None:
    """Verify reports/v2_1_m0_execution_report.md is privacy-clean and all 5 AUTO_TABLEs match public JSON."""
    assert M0_EXEC_REPORT_PATH.exists(), f"Missing {M0_EXEC_REPORT_PATH}"
    text = M0_EXEC_REPORT_PATH.read_text(encoding="utf-8")
    assert not path_pat.search(text), "Absolute local path leaked into v2_1_m0_execution_report.md"
    assert not _PRIV_PAT.search(text), "Private keyword leaked into v2_1_m0_execution_report.md"

    for marker in (
        "Class A",
        "Class C",
        "data/v3/manifest.json",
        "reports/results_v3_m0_ortho_public.json",
        "feat/v2.1-m0-human-audit-ortho",
    ):
        assert marker in text, f"Missing expected marker {marker!r} in v2_1_m0_execution_report.md"

    if not HUMAN_REVIEW_LOG_PATH.exists():
        assert "automated_audit_only_pending_human_review" in text
    else:
        assert "human_reviewed" in text
        assert "p = 0.125" in text

    # Exact byte-for-byte AUTO_TABLE verification against reports/results_v3_m0_ortho_public.json
    rep_mod = _load_script_module("build_v3_m0_public_report", "scripts/build_v3_m0_public_report.py")
    rep_mod.verify_v3_m0_report(REPO_ROOT)


def test_v3_m0_1_diag_artifacts_privacy_and_consistency() -> None:
    """Pure-public check: verify M0.1 public JSON & report are privacy-clean, retain all 5 seeds, and disclose Class C."""
    assert M0_1_PUBLIC_PATH.exists(), f"Missing {M0_1_PUBLIC_PATH}"
    assert M0_1_REPORT_PATH.exists(), f"Missing {M0_1_REPORT_PATH}"

    pub_text = M0_1_PUBLIC_PATH.read_text(encoding="utf-8")
    rep_text = M0_1_REPORT_PATH.read_text(encoding="utf-8")
    for label, txt in (("results_v3_m0_1_diag_public.json", pub_text), ("v3_m0_1_anomaly_diagnosis.md", rep_text)):
        assert not path_pat.search(txt), f"Absolute local path leaked into {label}"
        assert not _PRIV_PAT.search(txt), f"Private keyword leaked into {label}"

    pub = json.loads(pub_text)
    assert pub["all_seeds_retained"] == [17, 42, 73, 101, 2026]
    assert "Class C" in pub["evidence_class"]
    assert "NOT be claimed as unobserved independent blind tests" in pub["blind_test_status_disclosure"]
    assert pub["v3_manifest_sha256"] == compute_file_sha256(V3_DATA_DIR / "manifest.json")

    expected_passed = {"17": 62, "42": 65, "73": 68, "101": 63, "2026": 42}
    for sd, cnt in expected_passed.items():
        assert pub["ortho_v3_summary_by_seed"][sd]["group_passed"] == cnt
        assert pub["cross_split_rates"][sd]["dev"] > 0.0
        assert pub["training_and_weight_diagnostics"]["adapter_pairwise_cosine"][sd][sd] == 1.0

    # Verify M0.1 revisions: token-weighted epoch means, equal-weight bootstrap, 3-row consistency audit
    t2026 = pub["training_and_weight_diagnostics"]["per_seed"]["2026"]
    assert t2026["epoch_weighted_mean_action_loss"] == {
        "1": 0.632487,
        "2": 0.420553,
        "3": 0.290141,
        "4": 0.121848,
        "5": 0.010281,
    }
    assert t2026["epoch_5_weighted_action_loss_rank"] > 1

    ew2026 = pub["fixed_weight_position_intervention"]["2026"]["equal_weight_missing_arg"]
    assert ew2026["num_clusters"] == 36
    assert ew2026["pos_1_pass_rate"] == pytest.approx(35 / 72, abs=1e-5)
    assert ew2026["non_pos_1_pass_rate"] == pytest.approx(0.673611, abs=1e-5)
    assert ew2026["diff_pp"] == pytest.approx(-18.75, abs=0.01)

    cons = pub["m0_vs_m0_1_consistency"]
    assert cons["total_compared"] == 720
    assert cons["raw_output_diff_count"] == 3
    assert cons["strict_pass_flip_count"] == 2
    assert cons["seed2026_diff_count"] == 0

    for marker in ("Class C", "seed2026", "未观察的独立盲测集", "0.632487", "-18.75 pp", "待验证假设", "48.61%", "67.36%"):
        assert marker in rep_text, f"Missing expected marker {marker!r} in v3_m0_1_anomaly_diagnosis.md"
    for forbidden in ("触发决策失稳", "唯一可追溯训练动力学差异", "过自信收敛"):
        assert forbidden not in rep_text, f"Retracted over-claim {forbidden!r} still in v3_m0_1_anomaly_diagnosis.md"


@pytest.mark.requires_runs
def test_v3_m0_1_diag_summary_recomputes() -> None:
    """Verify M0.1 full and public summaries match raw intervention/margin JSONLs."""
    assert M0_1_SUMMARY_PATH.exists(), f"Missing {M0_1_SUMMARY_PATH}"
    diag_mod = _load_script_module("run_v3_m0_1_seed_anomaly_diag", "scripts/run_v3_m0_1_seed_anomaly_diag.py")
    saved_full = json.loads(M0_1_SUMMARY_PATH.read_text(encoding="utf-8"))
    saved_pub = json.loads(M0_1_PUBLIC_PATH.read_text(encoding="utf-8"))
    actual_full, actual_pub = diag_mod.run_m0_1_diagnosis(REPO_ROOT, recompute_only=True)
    assert saved_full == actual_full
    assert saved_pub == actual_pub
