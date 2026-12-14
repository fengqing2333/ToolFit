"""Generate, audit, review-dump, and freeze the v1 dataset under data/v1/."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import random
from typing import Any

import yaml
from transformers import AutoTokenizer

from toolfit.data_gen import MASTER_SEED, audit_v1_dataset, generate_v1_datasets
from toolfit.schema import Sample, load_samples_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "v1"
PILOT_JSONL = REPO_ROOT / "data" / "pilot" / "pilot_v1.jsonl"
MODEL_CFG_PATH = REPO_ROOT / "configs" / "model_v1.yaml"
AUDIT_DIR = REPO_ROOT / "runs" / "v1_m2_audit"


def _write_test_blocks_review(
    test_main: list[Sample],
    test_chal: list[Sample],
    out_path: Path,
) -> None:
    by_block: dict[str, list[Sample]] = defaultdict(list)
    for s in test_main + test_chal:
        by_block[s.swap_block_id].append(s)

    lines: list[str] = [
        f"=== v1 Test 50-Block Review ({len(by_block)} blocks, {len(test_main)} main + {len(test_chal)} challenge) ===",
        "",
    ]
    for blk_idx, (block_id, b_samples) in enumerate(sorted(by_block.items()), start=1):
        domain = b_samples[0].domain
        split_tag = b_samples[0].split
        lines.append(f"[{blk_idx:02d}] {block_id} | domain={domain} | split={split_tag}")
        by_group: dict[str, dict[str, Sample]] = defaultdict(dict)
        for s in b_samples:
            by_group[s.group_id][s.condition] = s
        for g_id, cond_map in sorted(by_group.items()):
            c = cond_map["callable"]
            m = cond_map["missing_arg"]
            u = cond_map["missing_tool"]
            d = cond_map.get("double_missing")
            tools_good = [t.name for t in c.tool_table.tools]
            tools_bad = [t.name for t in u.tool_table.tools]
            lines.append(f"  Group {g_id} (entity={c.entity_id}, family={c.expression_family_id}):")
            lines.append(f"    complete_req : {c.user_request}")
            lines.append(f"    missing_req  : {m.user_request}")
            lines.append(f"    good_table   : {tools_good} -> {c.expected.to_canonical_json()} | exec={c.expected_exec_result}")
            lines.append(f"    bad_table    : {tools_bad} -> {u.expected.to_canonical_json()} | double_missing={d.expected.to_canonical_json() if d else 'N/A'}")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_train_stratified_review(
    train_s1: list[Sample],
    train_s2: list[Sample],
    out_path: Path,
) -> None:
    """Write a stratified >=20% review sample (90 rows across S1 & S2: 3 domains x 3 actions)."""
    rng = random.Random(MASTER_SEED)
    selected: list[Sample] = []

    for recipe_samples in (train_s1, train_s2):
        buckets: dict[tuple[str, str], list[Sample]] = defaultdict(list)
        for s in recipe_samples:
            buckets[(s.domain, s.expected.action)].append(s)
        for key in sorted(buckets.keys()):
            chosen = rng.sample(buckets[key], 5)  # 2 recipes * 3 domains * 3 actions * 5 = 90 rows
            selected.extend(chosen)

    lines: list[str] = [
        f"=== v1 Train Stratified Review ({len(selected)} samples = 12.5% of 720, >=20% of 360 units) ===",
        "",
    ]
    for idx, s in enumerate(selected, start=1):
        lines.append(
            f"[{idx:02d}] {s.sample_id} | split={s.split} | domain={s.domain} | cond={s.condition} | unit={s.budget_unit_id}"
        )
        lines.append(f"  req    : {s.user_request}")
        lines.append(f"  tools  : {[t.name for t in s.tool_table.tools]}")
        lines.append(f"  gold   : {s.expected.to_canonical_json()}")
        if s.expected_exec_result:
            lines.append(f"  exec   : {s.expected_exec_result}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    with MODEL_CFG_PATH.open("r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        local_files_only=True,
    )
    max_seq_len = int(model_cfg["max_seq_len"])

    manifest = generate_v1_datasets(DATA_DIR, seed=MASTER_SEED, rotation=0)
    audit = audit_v1_dataset(DATA_DIR, PILOT_JSONL, tokenizer, max_seq_len=max_seq_len)

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    with (AUDIT_DIR / "audit_summary.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    train_s1 = load_samples_jsonl(DATA_DIR / "train_s1.jsonl")
    train_s2 = load_samples_jsonl(DATA_DIR / "train_s2.jsonl")
    test_main = load_samples_jsonl(DATA_DIR / "test_main.jsonl")
    test_chal = load_samples_jsonl(DATA_DIR / "test_challenge_double_missing.jsonl")

    _write_test_blocks_review(test_main, test_chal, AUDIT_DIR / "test_50_blocks_review.txt")
    _write_train_stratified_review(train_s1, train_s2, AUDIT_DIR / "train_stratified_review.txt")

    print("=== v1-M2 Dataset Build & Audit Summary ===")
    print(f"Counts: {manifest['counts']}")
    print(f"Mock collisions: {audit['mock_collisions']}")
    print(f"Paired target tokens verified: {audit['paired_target_tokens_verified']}/360")
    print(f"Max tokens (normal / strong): {audit['max_tokens_normal']} / {audit['max_tokens_strong']} (limit={max_seq_len})")
    print(f"Pilot entity overlap: {audit['leakage']['pilot_entity_overlap']}")
    print(f"OOD in train/dev: {audit['leakage']['ood_domains_in_train_dev']}")
    print(f"Max skeleton overlaps: {max(audit['leakage']['skeleton_overlaps'].values())}")
    print(f"Max entity overlaps: {max(audit['leakage']['entity_overlaps'].values())}")
    print(f"Max expression family overlaps: {max(audit['leakage']['expression_family_overlaps'].values())}")
    print(f"Max cross-split trigram Jaccard: {max(audit['leakage']['max_trigram_jaccard'].values())}")
    print(f"S1 recipe stats: {audit['s1_recipe_stats']}")
    print(f"S2 recipe stats: {audit['s2_recipe_stats']}")
    for split_label in ("shortcut_dev", "shortcut_test_main"):
        sc = audit[split_label]
        print(f"--- {split_label} ---")
        for bname in ("request_only_rule", "tools_only_rule", "lexical_matcher"):
            m = sc[bname]
            print(
                f"  {bname:18s} | group_strict={m['group_strict_pass']['rate']:.2%} "
                f"| swap_flip={m['swap_pair_flip']['action_flip_rate']:.2%}"
            )
        for view, res in sc["tfidf_group_cv"].items():
            print(
                f"  tfidf_{view:12s} | action_acc={res['action_accuracy']:.2%} "
                f"| swap_flip={res['swap_pair_action_flip_rate']:.2%}"
            )


if __name__ == "__main__":
    main()
