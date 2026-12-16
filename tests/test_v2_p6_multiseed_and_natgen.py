"""Regression tests for ToolFit v2-P6: multi-seed stability, data-seed variance, and test_natgen_v2."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from toolfit.domains import PILOT_ENTITIES, normalize_skeleton
from toolfit.mock_runtime import execute_mock_call, validate_mock_world_no_collisions
from toolfit.natgen_v2 import DATA_SEED_VARIANTS, NATGEN_DOMAINS
from toolfit.position_study import target_slot_counts
from toolfit.schema import compute_file_sha256, load_samples_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]
P6_DATA_DIR = REPO_ROOT / "data" / "v2" / "p6"
P6_SUMMARY_PATH = REPO_ROOT / "runs" / "v2_p6" / "v2_p6_summary.json"


def test_p6_manifest_and_prior_manifests_untouched() -> None:
    """All 6 historical manifests and the frozen P6 manifest match their SHA256 hashes."""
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
            assert compute_file_sha256(d / fname) == meta["sha256"], f"Hash mismatch on {rel_dir}/{fname}"


def test_natgen_v2_leakage_collisions_and_structure() -> None:
    """test_natgen_v2 has 72 groups (216 samples), zero leakage, zero collisions, 100% exec, and honest review label."""
    natgen = load_samples_jsonl(P6_DATA_DIR / "test_natgen_v2.jsonl")
    meta_doc = json.loads((P6_DATA_DIR / "natgen_v2_metadata.json").read_text(encoding="utf-8"))
    meta = meta_doc["meta"]
    audit = meta_doc["audit"]

    assert len(natgen) == 216
    assert meta["num_groups"] == 72
    assert meta["num_swap_blocks"] == 36
    assert meta["review_status"] == "automated_audit_only_pending_human_review"
    assert audit["max_seq_len_normal"] <= 768
    assert audit["max_seq_len_strong"] <= 768

    # Check balanced variable table sizes (3, 4, 5) and unseen/seen split
    assert meta["table_size_group_counts"] == {"3": 24, "4": 24, "5": 24}
    unseen_groups = sum(1 for g in meta["groups"] if g["is_unseen_domain"])
    seen_groups = sum(1 for g in meta["groups"] if not g["is_unseen_domain"])
    assert unseen_groups == 36 and seen_groups == 36
    assert set(meta["domain_group_counts"].keys()) == set(NATGEN_DOMAINS.keys())

    # Independently verify zero leakage against v1 + confirm_v2 + pilot
    historical = []
    for rel in (
        "data/v1/train_s1.jsonl",
        "data/v1/train_s2.jsonl",
        "data/v1/dev.jsonl",
        "data/v1/test_main.jsonl",
        "data/v1/test_challenge_double_missing.jsonl",
        "data/v2/m2_1_pos/confirm_v2.jsonl",
    ):
        historical.extend(load_samples_jsonl(REPO_ROOT / rel))

    hist_reqs = {s.user_request.strip() for s in historical}
    hist_skels = {normalize_skeleton(s.user_request, s.entity_id) for s in historical}
    hist_ents = {s.entity_id for s in historical if s.entity_id} | set(PILOT_ENTITIES)
    hist_fams = {s.expression_family_id for s in historical}

    for s in natgen:
        assert s.user_request.strip() not in hist_reqs
        assert normalize_skeleton(s.user_request, s.entity_id) not in hist_skels
        if s.entity_id:
            assert s.entity_id not in hist_ents
        assert s.expression_family_id not in hist_fams
        if s.mock_world is not None:
            assert validate_mock_world_no_collisions(s) == []
        if s.condition == "callable":
            res = execute_mock_call(s, s.expected.tool or "", s.expected.arguments or {})
            assert res.ok and res.payload == s.expected_exec_result

    # Review packet exists and clearly states pending human review
    packet_text = (P6_DATA_DIR / "natgen_v2_review_packet.md").read_text(encoding="utf-8")
    assert "automated_audit_only_pending_human_review" in packet_text


def test_p6_data_seed_variants_balanced_and_distinct() -> None:
    """ds2026221 and ds2026222 have exact [30,30,30,30] overall slots and distinct unit assignments."""
    manifest = json.loads((P6_DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    for ds in DATA_SEED_VARIANTS:
        samples = load_samples_jsonl(P6_DATA_DIR / f"train_smix_balanced_ds{ds}.jsonl")
        assert len(samples) == 360
        assert target_slot_counts(samples, "callable") == [30, 30, 30, 30]
        assert target_slot_counts(samples, "missing_arg") == [30, 30, 30, 30]
        ds_audit = manifest["data_seed_audits"][str(ds)]
        assert ds_audit["supervised_tokens"] == 6175
        assert ds_audit["per_source_slots"]["S1"]["missing_arg"] == [15, 15, 15, 15]
        assert ds_audit["per_source_slots"]["S2"]["missing_arg"] == [15, 15, 15, 15]
        assert ds_audit["units_flipped_vs_ds2026220"] >= 40


def test_p6_summary_recomputes_and_preserves_cluster_n() -> None:
    """If runs/v2_p6/v2_p6_summary.json exists, verify exact raw-JSONL recomputation and non-inflated N."""
    if not P6_SUMMARY_PATH.exists():
        pytest.skip("runs/v2_p6/v2_p6_summary.json not present locally")

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_v2_p6_multiseed_and_natgen",
        REPO_ROOT / "scripts" / "run_v2_p6_multiseed_and_natgen.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    saved = json.loads(P6_SUMMARY_PATH.read_text(encoding="utf-8"))
    recomputed = mod.recompute_p6_summary(REPO_ROOT)
    assert saved == recomputed

    # Verify cluster counts are NOT inflated by multi-seed averaging
    contrasts = saved["paired_bootstrap_contrasts"]
    assert contrasts["test_main_5seed_balanced_minus_orig"]["num_clusters"] == 50
    assert contrasts["test_main_5seed_balanced_minus_orig"]["num_units"] == 100
    assert contrasts["natgen_v2_5seed_balanced_minus_orig"]["num_clusters"] == 36
    assert contrasts["natgen_v2_5seed_balanced_minus_orig"]["num_units"] == 72
