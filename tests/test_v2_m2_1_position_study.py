"""Comprehensive audit, semantic-identity, BPE-boundary, and reproducibility tests for V2-M2.1."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from transformers import AutoTokenizer

from toolfit.infer import load_model_config
from toolfit.position_study import (
    ACTION_PREFIX_STR,
    CANONICAL_ACTION_TAILS,
    target_slot_counts,
    verify_posonly_semantic_identity,
)
from toolfit.prompts import build_messages
from toolfit.schema import load_samples_jsonl

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_v2_m2_1_position_study  # noqa: E402


def test_historical_v1_and_smix_original_untouched() -> None:
    shas = run_v2_m2_1_position_study.verify_historical_frozen_invariants(ROOT)
    assert "train_smix.jsonl" in shas["v2_ablation_orig"]
    assert "test_main.jsonl" in shas["v1"]


def test_m2_1_manifest_posonly_balanced_and_confirm_v2() -> None:
    pos_dir = ROOT / "data" / "v2" / "m2_1_pos"
    manifest_path = pos_dir / "manifest.json"
    assert manifest_path.exists(), "Run scripts/run_v2_m2_1_position_study.py --phase build first"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Verify PosOnly semantic identity audit & per-source balance
    po_audit = manifest["posonly_semantic_identity_audit"]
    assert po_audit["pairs_checked"] == 360
    assert po_audit["s2_table_correspondence_units"] == 60
    assert po_audit["overall_slots"]["callable"] == [30, 30, 30, 30]
    assert po_audit["overall_slots"]["missing_arg"] == [30, 30, 30, 30]
    assert po_audit["per_source_slots"]["S1"]["missing_arg"] == [15, 15, 15, 15]
    assert po_audit["per_source_slots"]["S2"]["missing_arg"] == [15, 15, 15, 15]

    # Verify paired tokens all match (30,875 / 5 epochs = 6,175 per epoch on N=360)
    assert manifest["paired_token_checks"]["smix_posonly_vs_orig"]["supervised_tokens"] == 6175
    assert manifest["paired_token_checks"]["smix_balanced_vs_s1"]["supervised_tokens"] == 6175
    assert manifest["paired_token_checks"]["smix_balanced_vs_s2"]["supervised_tokens"] == 6175
    for chk in manifest["paired_token_checks"].values():
        assert chk["max_input_tokens"] <= 768

    # Verify S-Mix-Balanced overall & within-source balance across N=360, N=240, N=120
    lineage = json.loads((pos_dir / "smix_balanced_lineage.json").read_text(encoding="utf-8"))
    bal_sources = lineage["smix_balanced_unit_sources"]
    u120 = lineage["nested_scaling_units"]["120"]
    u240 = lineage["nested_scaling_units"]["240"]
    assert len(u120) == 40 and len(u240) == 80 and set(u120).issubset(u240)

    for fn, exp_total, exp_half in (
        ("train_smix_balanced.jsonl", [30, 30, 30, 30], [15, 15, 15, 15]),
        ("train_smix_balanced_n240.jsonl", [20, 20, 20, 20], [10, 10, 10, 10]),
        ("train_smix_balanced_n120.jsonl", [10, 10, 10, 10], [5, 5, 5, 5]),
    ):
        samps = load_samples_jsonl(pos_dir / fn)
        assert target_slot_counts(samps, "callable") == exp_total
        assert target_slot_counts(samps, "missing_arg") == exp_total
        for src in ("S1", "S2"):
            sub = [s for s in samps if bal_sources[s.budget_unit_id or ""] == src]
            assert target_slot_counts(sub, "callable") == exp_half
            assert target_slot_counts(sub, "missing_arg") == exp_half

    # Verify controlled position intervention files & confirm_v2
    for split, exp_n in (("dev", 40), ("test_main", 100), ("confirm_v2", 20)):
        for k in range(1, 5):
            ps = load_samples_jsonl(pos_dir / f"{split}_pos_{k}.jsonl")
            exp_vec = [0, 0, 0, 0]
            exp_vec[k - 1] = exp_n
            assert target_slot_counts(ps, "callable") == exp_vec
            assert target_slot_counts(ps, "missing_arg") == exp_vec

    # Verify semantic equivalence of pos_1..pos_4 against orig
    orig_dev = load_samples_jsonl(ROOT / "data" / "v1" / "dev.jsonl")
    p1_dev = load_samples_jsonl(pos_dir / "dev_pos_1.jsonl")
    for o, p in zip(orig_dev, p1_dev):
        assert o.sample_id == p.sample_id and o.user_request == p.user_request and o.expected == p.expected
        assert sorted(t.name for t in o.tool_table.tools) == sorted(t.name for t in p.tool_table.tools)


@pytest.mark.requires_tokenizer
def test_qwen_canonical_action_bpe_boundaries() -> None:
    mcfg = load_model_config(ROOT / "configs" / "model_v1.yaml")
    tok = AutoTokenizer.from_pretrained(mcfg["model_id"], revision=mcfg["revision"], local_files_only=True)
    dev_samps = load_samples_jsonl(ROOT / "data" / "v1" / "dev.jsonl")[:6]
    for s in dev_samps:
        ptxt = tok.apply_chat_template(
            build_messages(s, prompt_mode="normal", include_assistant=False),
            tokenize=False,
            add_generation_prompt=True,
        )
        pids = tok(ptxt, add_special_tokens=False)["input_ids"]
        pref_ids = tok(ptxt + ACTION_PREFIX_STR, add_special_tokens=False)["input_ids"]
        assert pref_ids[: len(pids)] == pids
        for act, tail in CANONICAL_ACTION_TAILS.items():
            full_ids = tok(ptxt + ACTION_PREFIX_STR + tail, add_special_tokens=False)["input_ids"]
            assert full_ids[: len(pref_ids)] == pref_ids
            tail_ids = full_ids[len(pref_ids) :]
            if act == "call":
                assert len(tail_ids) == 2
            else:
                assert len(tail_ids) == 3


@pytest.mark.requires_runs
@pytest.mark.requires_tokenizer  # also loads the pinned Qwen2.5 model; skip when uncached+offline
def test_v2_m2_1_runs_and_reproducibility() -> None:
    runs_root = ROOT / "runs" / "v2_m2_1_pos"
    summary_path = runs_root / "v2_m2_1_summary.json"
    audit_path = runs_root / "joint_data_audit.json"
    assert summary_path.exists() and audit_path.exists(), "Run scripts/run_v2_m2_1_position_study.py --phase all first"

    saved_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert saved_audit == run_v2_m2_1_position_study.recompute_joint_data_audit(ROOT)

    saved_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    recomputed = run_v2_m2_1_position_study.recompute_v2_m2_1_summary(ROOT)
    assert saved_summary == recomputed
    assert len(saved_summary["exp_c"]["train_summaries"]) == 10
