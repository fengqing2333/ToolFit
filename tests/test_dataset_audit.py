"""Verification tests for frozen data/v1/ integrity, leakage, token pairing, and shortcuts."""

from __future__ import annotations

import json
from pathlib import Path
import pytest
import yaml
from transformers import AutoTokenizer

from toolfit.data_gen import audit_v1_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "v1"
PILOT_JSONL = REPO_ROOT / "data" / "pilot" / "pilot_v1.jsonl"
MODEL_CFG_PATH = REPO_ROOT / "configs" / "model_v1.yaml"


@pytest.fixture(scope="module")
def v1_audit():
    with MODEL_CFG_PATH.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_id"],
        revision=cfg["revision"],
        local_files_only=True,
    )
    return audit_v1_dataset(
        DATA_DIR,
        PILOT_JSONL,
        tokenizer,
        max_seq_len=int(cfg["max_seq_len"]),
    )


@pytest.mark.requires_tokenizer
def test_v1_manifest_counts_and_zero_collisions(v1_audit) -> None:
    counts = v1_audit["manifest"]["counts"]
    assert counts["train_s1"] == 360
    assert counts["train_s2"] == 360
    assert counts["dev"] == 120
    assert counts["dev_groups"] == 40
    assert counts["test_main"] == 300
    assert counts["test_id"] == 180
    assert counts["test_ood"] == 120
    assert counts["test_groups"] == 100
    assert counts["test_challenge_double_missing"] == 100
    assert counts["total_samples"] == 1240

    assert v1_audit["mock_collisions"] == 0
    assert v1_audit["paired_target_tokens_verified"] == 360
    assert v1_audit["max_tokens_normal"] <= v1_audit["max_seq_len_limit"]
    assert v1_audit["max_tokens_strong"] <= v1_audit["max_seq_len_limit"]


@pytest.mark.requires_tokenizer
def test_v1_zero_cross_split_leakage(v1_audit) -> None:
    leak = v1_audit["leakage"]
    assert leak["pilot_entity_overlap"] == []
    assert leak["ood_domains_in_train_dev"] == []

    for metric in (
        "exact_request_overlaps",
        "skeleton_overlaps",
        "entity_overlaps",
        "expression_family_overlaps",
        "swap_block_overlaps",
    ):
        for pair_key, val in leak[metric].items():
            assert val == 0, f"Leakage in {metric}[{pair_key}]: {val}"

    for pair_key, sim in leak["max_trigram_jaccard"].items():
        assert sim < 0.80, f"High trigram similarity in {pair_key}: {sim}"


@pytest.mark.requires_tokenizer
def test_v1_shortcut_resistance_dev_and_test(v1_audit) -> None:
    for split_key in ("shortcut_dev", "shortcut_test_main"):
        sc = v1_audit[split_key]
        assert sc["request_only_rule"]["swap_pair_flip"]["action_flip_rate"] == 0.0
        assert sc["tools_only_rule"]["swap_pair_flip"]["action_flip_rate"] == 0.0
        assert sc["lexical_matcher"]["group_strict_pass"]["rate"] < 0.50

        tfidf = sc["tfidf_group_cv"]
        assert tfidf["request_only"]["swap_pair_action_flip_rate"] == 0.0
        assert tfidf["tools_only"]["swap_pair_action_flip_rate"] == 0.0
        assert tfidf["joint"]["swap_pair_action_flip_rate"] < 0.50


def test_v1_recipe_contrast_manifest_exists() -> None:
    manifest_path = DATA_DIR / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["dataset_version"] == "v1.0"
    assert len(manifest["files"]) == 6
