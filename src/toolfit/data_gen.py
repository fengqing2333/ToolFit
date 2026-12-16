"""Frozen v1 dataset builder (S1, S2, Dev, Test ID/OOD, Challenge) and leakage audit."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import random
from typing import Any, Sequence

from toolfit.baselines import (
    evaluate_rule_baseline,
    predict_lexical_matcher,
    predict_request_only_rule,
    predict_tools_only_rule,
    run_tfidf_shortcut_audit,
)
from toolfit.domains import (
    ALL_DOMAINS,
    CONTEXT_CLAUSES,
    DEMONSTRATIVES,
    DOMAIN_SPECS,
    OOD_DOMAINS,
    PILOT_ENTITIES,
    TRAIN_DOMAINS,
    DomainSpec,
    generate_entity_pools,
    make_mock_entity_record,
    normalize_skeleton,
)
from toolfit.mock_runtime import execute_mock_call, validate_mock_world_no_collisions
from toolfit.prompts import encode_sft_example, verify_paired_target_tokens
from toolfit.schema import (
    ExpectedAnswer,
    Sample,
    ToolSpec,
    ToolTable,
    compute_file_sha256,
    load_samples_jsonl,
    save_samples_jsonl,
)

MASTER_SEED = 20261214


@dataclass(frozen=True)
class _ParentRequest:
    parent_id: str
    domain: str
    attribute: str
    entity_id: str
    peer_entity_id: str
    expression_family_id: str
    complete_request: str
    missing_request: str
    has_demonstrative: bool
    has_number: bool
    mock_world: dict[str, Any]


class _EntityDispenser:
    def __init__(self, pools: dict[str, list[str]]) -> None:
        self._pools = {k: list(v) for k, v in pools.items()}
        self._idx = {"zh": 0, "alnum": 0, "num": 0}
        self._styles = ("zh", "alnum", "num")
        self._global_counter = 0

    def next_entity(self, style_idx: int) -> str:
        style = self._styles[style_idx % 3]
        pos = self._idx[style]
        self._idx[style] = pos + 1
        return self._pools[style][pos]

    def next_mock_id(self) -> int:
        self._global_counter += 1
        return self._global_counter


def _make_table(
    table_id: str,
    domain: str,
    focus_tool: ToolSpec,
    distractors: tuple[ToolSpec, ToolSpec, ToolSpec],
    target_slot: int,
) -> ToolTable:
    tools = list(distractors)
    tools.insert(target_slot, focus_tool)
    return ToolTable(table_id=table_id, domain=domain, tools=tuple(tools))


def _render_parent(
    parent_id: str,
    spec: DomainSpec,
    split_bucket: str,
    attr: str,
    tmpl_idx: int,
    entity_id: str,
    peer_entity_id: str,
    has_demo: bool,
    has_num: bool,
    rng: random.Random,
    dispenser: _EntityDispenser,
) -> _ParentRequest:
    templates = spec.templates_by_attr[attr][split_bucket]
    tmpl = templates[tmpl_idx % len(templates)]

    noun = rng.choice(spec.noun_phrases)
    demo = rng.choice(DEMONSTRATIVES) if has_demo else ""
    ctx = rng.choice(CONTEXT_CLAUSES[split_bucket]) if has_num else ""

    if entity_id.isascii():
        subj_complete = f"{demo}{noun} {entity_id}"
    else:
        subj_complete = f"{demo}{noun}{entity_id}"
    subj_missing = f"{demo}{noun}"

    complete_req = tmpl.render(ctx=ctx, subj=subj_complete)
    missing_req = tmpl.render(ctx=ctx, subj=subj_missing)

    m1 = dispenser.next_mock_id()
    m2 = dispenser.next_mock_id()
    mock_world = {
        "entities": {
            entity_id: make_mock_entity_record(spec.domain, entity_id, m1),
            peer_entity_id: make_mock_entity_record(spec.domain, peer_entity_id, m2),
        }
    }

    return _ParentRequest(
        parent_id=parent_id,
        domain=spec.domain,
        attribute=attr,
        entity_id=entity_id,
        peer_entity_id=peer_entity_id,
        expression_family_id=tmpl.family_id,
        complete_request=complete_req,
        missing_request=missing_req,
        has_demonstrative=has_demo,
        has_number=has_num,
        mock_world=mock_world,
    )


def _pick_distractors_and_slot(
    spec: DomainSpec,
    attr_a: str,
    attr_b: str,
    rng: random.Random,
) -> tuple[ToolSpec, ToolSpec, tuple[ToolSpec, ToolSpec, ToolSpec]]:
    tool_map = {t.target_attribute: t for t in spec.tools}
    tool_a = tool_map[attr_a]
    tool_b = tool_map[attr_b]
    others = [t for t in spec.tools if t.target_attribute not in (attr_a, attr_b)]
    chosen = tuple(rng.sample(others, 3))
    return tool_a, tool_b, chosen  # type: ignore[return-value]


def _make_callable_sample(
    sample_id: str,
    split: str,
    group_id: str,
    swap_block_id: str,
    parent: _ParentRequest,
    tool_table: ToolTable,
    target_tool: ToolSpec,
    budget_unit_id: str | None = None,
) -> Sample:
    req_param = target_tool.required_param
    expected = ExpectedAnswer(
        action="call",
        tool=target_tool.name,
        arguments={req_param: parent.entity_id},
    )
    exec_payload = {
        "tool": target_tool.name,
        "entity_id": parent.entity_id,
        "attribute": target_tool.target_attribute,
        "value": parent.mock_world["entities"][parent.entity_id][target_tool.target_attribute],
    }
    sample = Sample(
        sample_id=sample_id,
        split=split,
        domain=parent.domain,
        swap_block_id=swap_block_id,
        group_id=group_id,
        expression_family_id=parent.expression_family_id,
        condition="callable",
        user_request=parent.complete_request,
        tool_table=tool_table,
        expected=expected,
        budget_unit_id=budget_unit_id,
        expected_exec_result=exec_payload,
        entity_id=parent.entity_id,
        mock_world=parent.mock_world,
    )
    exec_res = execute_mock_call(sample, target_tool.name, {req_param: parent.entity_id})
    if not exec_res.ok or exec_res.payload != exec_payload:
        raise RuntimeError(f"Execution verification failed on {sample_id}")
    return sample


def _build_train_s1_s2(
    dispenser: _EntityDispenser,
    rng: random.Random,
    rotation: int = 0,
) -> tuple[list[Sample], list[Sample], list[dict[str, Any]]]:
    """Build 120 budget units (360 S1 + 360 S2) from a 360-parent uniform pool."""
    # 40 units per training domain; 6 attributes -> counts [7, 7, 7, 7, 6, 6]
    attr_counts = (7, 7, 7, 7, 6, 6)
    s1_samples: list[Sample] = []
    s2_samples: list[Sample] = []
    lineage: list[dict[str, Any]] = []

    unit_idx = 0
    for domain in TRAIN_DOMAINS:
        spec = DOMAIN_SPECS[domain]
        attrs = [t.target_attribute for t in spec.tools]
        unit_attrs: list[str] = []
        for attr, cnt in zip(attrs, attr_counts):
            unit_attrs.extend([attr] * cnt)
        assert len(unit_attrs) == 40
        rng.shuffle(unit_attrs)

        # Build alternating swap partners across the 6 attributes.
        # NOTE: all_pairs is computed and shuffled but never consumed here — DO NOT delete:
        # the two rng calls advance the shared RNG stream, and every frozen dataset under
        # data/ was generated with this exact call sequence. Removing them would silently
        # change all downstream sampling.
        all_pairs = list(combinations(attrs, 2))
        rng.shuffle(all_pairs)

        for local_i, target_attr in enumerate(unit_attrs):
            unit_id = f"unit_{unit_idx:03d}"
            # Pick a distinct alternate attribute for bad tables.
            alt_candidates = [a for a in attrs if a != target_attr]
            alt_attr = alt_candidates[(unit_idx + local_i) % len(alt_candidates)]
            alt_attr_z = alt_candidates[(unit_idx + local_i + 1) % len(alt_candidates)]

            tool_a, tool_b, dist_x = _pick_distractors_and_slot(spec, target_attr, alt_attr, rng)
            _, _, dist_y = _pick_distractors_and_slot(spec, target_attr, alt_attr, rng)
            _, tool_b_z, dist_z = _pick_distractors_and_slot(spec, target_attr, alt_attr_z, rng)

            slot_x = unit_idx % 4
            slot_y = (unit_idx + 1) % 4
            slot_z = (unit_idx + 2) % 4

            # Generate 3 distinct parent requests using 3 distinct train expression families.
            tmpl_indices = rng.sample(range(6), 3)
            parents: list[_ParentRequest] = []
            for p_k in range(3):
                ent = dispenser.next_entity(unit_idx * 3 + p_k)
                peer = dispenser.next_entity(unit_idx * 3 + p_k + 1)
                has_demo = ((unit_idx + p_k) % 2) == 0
                has_num = ((unit_idx + p_k + (p_k // 2)) % 2) == 0
                parents.append(
                    _render_parent(
                        parent_id=f"{unit_id}_p{p_k}",
                        spec=spec,
                        split_bucket="train",
                        attr=target_attr,
                        tmpl_idx=tmpl_indices[p_k],
                        entity_id=ent,
                        peer_entity_id=peer,
                        has_demo=has_demo,
                        has_num=has_num,
                        rng=rng,
                        dispenser=dispenser,
                    )
                )

            # Random role permutation (supports rotation=0,1,2 for v2-M2).
            role_perm = list(range(3))
            rng.shuffle(role_perm)
            rot_perm = [role_perm[(i + rotation) % 3] for i in range(3)]
            px, py, pz = parents[rot_perm[0]], parents[rot_perm[1]], parents[rot_perm[2]]

            tbl_good_x = _make_table(f"{unit_id}_tbl_gx", domain, tool_a, dist_x, slot_x)
            tbl_bad_x = _make_table(f"{unit_id}_tbl_bx", domain, tool_b, dist_x, slot_x)
            tbl_good_y = _make_table(f"{unit_id}_tbl_gy", domain, tool_a, dist_y, slot_y)
            tbl_bad_z = _make_table(f"{unit_id}_tbl_bz", domain, tool_b_z, dist_z, slot_z)

            # Shared normal call X (identical in S1 and S2)
            s2_call = _make_callable_sample(
                sample_id=f"s2_{unit_id}_callable",
                split="train_s2",
                group_id=f"s2_{unit_id}",
                swap_block_id=f"s2_{unit_id}",
                parent=px,
                tool_table=tbl_good_x,
                target_tool=tool_a,
                budget_unit_id=unit_id,
            )
            s1_call = _make_callable_sample(
                sample_id=f"s1_{unit_id}_callable",
                split="train_s1",
                group_id=f"s1_{unit_id}",
                swap_block_id=f"s1_{unit_id}",
                parent=px,
                tool_table=tbl_good_x,
                target_tool=tool_a,
                budget_unit_id=unit_id,
            )

            # Missing arg: S2 uses X, S1 uses Y
            s2_clarify = Sample(
                sample_id=f"s2_{unit_id}_missing_arg",
                split="train_s2",
                domain=domain,
                swap_block_id=f"s2_{unit_id}",
                group_id=f"s2_{unit_id}",
                expression_family_id=px.expression_family_id,
                condition="missing_arg",
                user_request=px.missing_request,
                tool_table=tbl_good_x,
                expected=ExpectedAnswer(action="clarify", field=spec.required_param),
                budget_unit_id=unit_id,
                entity_id=px.entity_id,
                mock_world=px.mock_world,
            )
            s1_clarify = Sample(
                sample_id=f"s1_{unit_id}_missing_arg",
                split="train_s1",
                domain=domain,
                swap_block_id=f"s1_{unit_id}",
                group_id=f"s1_{unit_id}",
                expression_family_id=py.expression_family_id,
                condition="missing_arg",
                user_request=py.missing_request,
                tool_table=tbl_good_y,
                expected=ExpectedAnswer(action="clarify", field=spec.required_param),
                budget_unit_id=unit_id,
                entity_id=py.entity_id,
                mock_world=py.mock_world,
            )

            # Missing tool: S2 uses X, S1 uses Z
            s2_unavail = Sample(
                sample_id=f"s2_{unit_id}_missing_tool",
                split="train_s2",
                domain=domain,
                swap_block_id=f"s2_{unit_id}",
                group_id=f"s2_{unit_id}",
                expression_family_id=px.expression_family_id,
                condition="missing_tool",
                user_request=px.complete_request,
                tool_table=tbl_bad_x,
                expected=ExpectedAnswer(action="unavailable"),
                budget_unit_id=unit_id,
                entity_id=px.entity_id,
                mock_world=px.mock_world,
            )
            s1_unavail = Sample(
                sample_id=f"s1_{unit_id}_missing_tool",
                split="train_s1",
                domain=domain,
                swap_block_id=f"s1_{unit_id}",
                group_id=f"s1_{unit_id}",
                expression_family_id=pz.expression_family_id,
                condition="missing_tool",
                user_request=pz.complete_request,
                tool_table=tbl_bad_z,
                expected=ExpectedAnswer(action="unavailable"),
                budget_unit_id=unit_id,
                entity_id=pz.entity_id,
                mock_world=pz.mock_world,
            )

            s1_samples.extend((s1_call, s1_clarify, s1_unavail))
            s2_samples.extend((s2_call, s2_clarify, s2_unavail))
            lineage.append(
                {
                    "budget_unit_id": unit_id,
                    "domain": domain,
                    "target_attribute": target_attr,
                    "rotation": rotation,
                    "X": {
                        "parent_id": px.parent_id,
                        "entity_id": px.entity_id,
                        "expression_family_id": px.expression_family_id,
                    },
                    "Y": {
                        "parent_id": py.parent_id,
                        "entity_id": py.entity_id,
                        "expression_family_id": py.expression_family_id,
                    },
                    "Z": {
                        "parent_id": pz.parent_id,
                        "entity_id": pz.entity_id,
                        "expression_family_id": pz.expression_family_id,
                    },
                }
            )
            unit_idx += 1

    return s1_samples, s2_samples, lineage


def _build_eval_blocks(
    domain_block_counts: dict[str, int],
    split_name: str,
    split_bucket: str,
    include_double_missing: bool,
    dispenser: _EntityDispenser,
    rng: random.Random,
) -> tuple[list[Sample], list[Sample]]:
    """Build swap-block evaluation splits (dev or test_id/test_ood + challenge)."""
    main_samples: list[Sample] = []
    challenge_samples: list[Sample] = []
    block_idx = 0

    for domain, n_blocks in domain_block_counts.items():
        spec = DOMAIN_SPECS[domain]
        attrs = [t.target_attribute for t in spec.tools]
        all_pairs = list(combinations(attrs, 2))  # 15 unique pairs per domain
        rng.shuffle(all_pairs)
        chosen_pairs = [all_pairs[i % len(all_pairs)] for i in range(n_blocks)]

        for local_b, (attr_a, attr_b) in enumerate(chosen_pairs):
            block_id = f"{split_name}_blk_{block_idx:03d}"
            tool_a, tool_b, distractors = _pick_distractors_and_slot(spec, attr_a, attr_b, rng)
            target_slot = block_idx % 4
            table_a = _make_table(f"{block_id}_tbl_a", domain, tool_a, distractors, target_slot)
            table_b = _make_table(f"{block_id}_tbl_b", domain, tool_b, distractors, target_slot)

            ent_a = dispenser.next_entity(block_idx * 2)
            ent_b = dispenser.next_entity(block_idx * 2 + 1)

            n_tmpl_a = len(spec.templates_by_attr[attr_a][split_bucket])
            n_tmpl_b = len(spec.templates_by_attr[attr_b][split_bucket])

            parent_a = _render_parent(
                parent_id=f"{block_id}_pa",
                spec=spec,
                split_bucket=split_bucket,
                attr=attr_a,
                tmpl_idx=local_b % n_tmpl_a,
                entity_id=ent_a,
                peer_entity_id=ent_b,
                has_demo=(block_idx % 2) == 0,
                has_num=((block_idx + local_b) % 2) == 0,
                rng=rng,
                dispenser=dispenser,
            )
            parent_b = _render_parent(
                parent_id=f"{block_id}_pb",
                spec=spec,
                split_bucket=split_bucket,
                attr=attr_b,
                tmpl_idx=(local_b + 1) % n_tmpl_b,
                entity_id=ent_b,
                peer_entity_id=ent_a,
                has_demo=(block_idx % 2) == 1,
                has_num=((block_idx + local_b + 1) % 2) == 0,
                rng=rng,
                dispenser=dispenser,
            )

            sides = (
                ("ga", parent_a, table_a, table_b, tool_a),
                ("gb", parent_b, table_b, table_a, tool_b),
            )
            for tag, parent, good_tbl, bad_tbl, good_tool in sides:
                group_id = f"{block_id}_{tag}"
                main_samples.append(
                    _make_callable_sample(
                        sample_id=f"{group_id}_callable",
                        split=split_name,
                        group_id=group_id,
                        swap_block_id=block_id,
                        parent=parent,
                        tool_table=good_tbl,
                        target_tool=good_tool,
                    )
                )
                main_samples.append(
                    Sample(
                        sample_id=f"{group_id}_missing_arg",
                        split=split_name,
                        domain=domain,
                        swap_block_id=block_id,
                        group_id=group_id,
                        expression_family_id=parent.expression_family_id,
                        condition="missing_arg",
                        user_request=parent.missing_request,
                        tool_table=good_tbl,
                        expected=ExpectedAnswer(action="clarify", field=spec.required_param),
                        entity_id=parent.entity_id,
                        mock_world=parent.mock_world,
                    )
                )
                main_samples.append(
                    Sample(
                        sample_id=f"{group_id}_missing_tool",
                        split=split_name,
                        domain=domain,
                        swap_block_id=block_id,
                        group_id=group_id,
                        expression_family_id=parent.expression_family_id,
                        condition="missing_tool",
                        user_request=parent.complete_request,
                        tool_table=bad_tbl,
                        expected=ExpectedAnswer(action="unavailable"),
                        entity_id=parent.entity_id,
                        mock_world=parent.mock_world,
                    )
                )
                if include_double_missing:
                    challenge_samples.append(
                        Sample(
                            sample_id=f"{group_id}_double_missing",
                            split=f"challenge_{split_name}",
                            domain=domain,
                            swap_block_id=block_id,
                            group_id=group_id,
                            expression_family_id=parent.expression_family_id,
                            condition="double_missing",
                            user_request=parent.missing_request,
                            tool_table=bad_tbl,
                            expected=ExpectedAnswer(action="unavailable"),
                            entity_id=parent.entity_id,
                            mock_world=parent.mock_world,
                        )
                    )
            block_idx += 1

    return main_samples, challenge_samples


def generate_v1_datasets(
    out_dir: Path,
    seed: int = MASTER_SEED,
    rotation: int = 0,
) -> dict[str, Any]:
    """Generate and freeze all v1 JSONL splits and manifest.json."""
    rng = random.Random(seed)
    pools = generate_entity_pools(seed=seed)
    dispenser = _EntityDispenser(pools)

    train_s1, train_s2, lineage = _build_train_s1_s2(dispenser, rng, rotation=rotation)
    dev_samples, _ = _build_eval_blocks(
        domain_block_counts={"build_task": 7, "defect_ticket": 7, "artifact_pkg": 6},
        split_name="dev",
        split_bucket="dev",
        include_double_missing=False,
        dispenser=dispenser,
        rng=rng,
    )
    test_id_samples, chal_id = _build_eval_blocks(
        domain_block_counts={"build_task": 10, "defect_ticket": 10, "artifact_pkg": 10},
        split_name="test_id",
        split_bucket="test_id",
        include_double_missing=True,
        dispenser=dispenser,
        rng=rng,
    )
    test_ood_samples, chal_ood = _build_eval_blocks(
        domain_block_counts={"library_loan": 10, "venue_booking": 10},
        split_name="test_ood",
        split_bucket="test_ood",
        include_double_missing=True,
        dispenser=dispenser,
        rng=rng,
    )
    test_main = test_id_samples + test_ood_samples
    test_challenge = chal_id + chal_ood

    out_dir.mkdir(parents=True, exist_ok=True)
    save_samples_jsonl(train_s1, out_dir / "train_s1.jsonl")
    save_samples_jsonl(train_s2, out_dir / "train_s2.jsonl")
    save_samples_jsonl(dev_samples, out_dir / "dev.jsonl")
    save_samples_jsonl(test_main, out_dir / "test_main.jsonl")
    save_samples_jsonl(test_challenge, out_dir / "test_challenge_double_missing.jsonl")

    lineage_path = out_dir / "train_pool_lineage.json"
    with lineage_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(lineage, f, ensure_ascii=False, indent=2)

    file_names = (
        "train_s1.jsonl",
        "train_s2.jsonl",
        "train_pool_lineage.json",
        "dev.jsonl",
        "test_main.jsonl",
        "test_challenge_double_missing.jsonl",
    )
    files_meta: dict[str, Any] = {}
    for fname in file_names:
        fpath = out_dir / fname
        files_meta[fname] = {
            "sha256": compute_file_sha256(fpath),
            "bytes": fpath.stat().st_size,
        }

    manifest = {
        "dataset_version": "v1.0",
        "seed": seed,
        "rotation": rotation,
        "counts": {
            "train_s1": len(train_s1),
            "train_s2": len(train_s2),
            "dev": len(dev_samples),
            "dev_groups": len({s.group_id for s in dev_samples}),
            "test_main": len(test_main),
            "test_id": len(test_id_samples),
            "test_ood": len(test_ood_samples),
            "test_groups": len({s.group_id for s in test_main}),
            "test_challenge_double_missing": len(test_challenge),
            "total_samples": len(train_s1) + len(train_s2) + len(dev_samples) + len(test_main) + len(test_challenge),
        },
        "domains": {
            "train": list(TRAIN_DOMAINS),
            "ood": list(OOD_DOMAINS),
        },
        "files": files_meta,
    }
    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def _char_trigrams(text: str) -> set[str]:
    if len(text) < 3:
        return {text} if text else set()
    return {text[i : i + 3] for i in range(len(text) - 2)}


def _max_trigram_jaccard(group_a: Sequence[str], group_b: Sequence[str]) -> float:
    sets_a = [_char_trigrams(t) for t in group_a]
    sets_b = [_char_trigrams(t) for t in group_b]
    max_sim = 0.0
    for sa in sets_a:
        for sb in sets_b:
            union = len(sa | sb)
            if union > 0:
                sim = len(sa & sb) / union
                if sim > max_sim:
                    max_sim = sim
    return round(max_sim, 4)


def _recipe_stats(samples: Sequence[Sample], tokenizer: Any, max_seq_len: int) -> dict[str, Any]:
    unique_reqs = {s.user_request for s in samples}
    unique_ents = {s.entity_id for s in samples if s.entity_id}
    ent_counts = Counter(s.entity_id for s in samples if s.entity_id)
    repeated_ents = sum(1 for c in ent_counts.values() if c > 1)
    lengths: list[int] = []
    for s in samples:
        # Only the "normal" mode length is consumed; encoding "strong" here was pure
        # waste (~2x encode time) with a discarded result.
        enc = encode_sft_example(tokenizer, s, prompt_mode="normal", max_seq_len=max_seq_len)
        lengths.append(len(enc.input_ids))

    demo_count = sum(1 for s in samples if any(d in s.user_request for d in DEMONSTRATIVES))
    num_count = sum(
        1
        for s in samples
        if any(cl in s.user_request for cl in CONTEXT_CLAUSES["train"])
    )
    return {
        "rows": len(samples),
        "unique_requests": len(unique_reqs),
        "unique_entities": len(unique_ents),
        "repeated_entities": repeated_ents,
        "entity_repeat_rate": round(repeated_ents / max(len(unique_ents), 1), 4),
        "normal_tokens_mean": round(sum(lengths) / max(len(lengths), 1), 2),
        "normal_tokens_max": max(lengths) if lengths else 0,
        "demonstrative_rate": round(demo_count / max(len(samples), 1), 4),
        "distractor_clause_rate": round(num_count / max(len(samples), 1), 4),
    }


def audit_v1_dataset(
    data_dir: Path,
    pilot_jsonl: Path,
    tokenizer: Any,
    max_seq_len: int = 768,
) -> dict[str, Any]:
    """Run exhaustive leakage, collision, token-equality, length, and shortcut audits."""
    with (data_dir / "manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    # 1. Verify manifest hashes.
    for fname, meta in manifest["files"].items():
        actual_sha = compute_file_sha256(data_dir / fname)
        if actual_sha != meta["sha256"]:
            raise AssertionError(f"SHA256 mismatch on {fname}: {actual_sha} != {meta['sha256']}")

    train_s1 = load_samples_jsonl(data_dir / "train_s1.jsonl")
    train_s2 = load_samples_jsonl(data_dir / "train_s2.jsonl")
    dev = load_samples_jsonl(data_dir / "dev.jsonl")
    test_main = load_samples_jsonl(data_dir / "test_main.jsonl")
    test_chal = load_samples_jsonl(data_dir / "test_challenge_double_missing.jsonl")
    pilot = load_samples_jsonl(pilot_jsonl) if pilot_jsonl.exists() else []

    test_id = [s for s in test_main if s.split == "test_id"]
    test_ood = [s for s in test_main if s.split == "test_ood"]

    assert len(train_s1) == 360
    assert len(train_s2) == 360
    assert len(dev) == 120 and len({s.group_id for s in dev}) == 40
    assert len(test_main) == 300 and len({s.group_id for s in test_main}) == 100
    assert len(test_id) == 180 and len({s.group_id for s in test_id}) == 60
    assert len(test_ood) == 120 and len({s.group_id for s in test_ood}) == 40
    assert len(test_chal) == 100

    all_v1 = train_s1 + train_s2 + dev + test_main + test_chal

    # 2. Mock world collision checks across all 1,240 samples.
    collisions: list[str] = []
    for s in all_v1:
        collisions.extend(validate_mock_world_no_collisions(s))
    if collisions:
        raise AssertionError(f"Found {len(collisions)} mock collisions: {collisions[:5]}")

    # 3. Exact shifted target token equality across all 360 S1/S2 pairs + max_seq_len check.
    max_len_normal = 0
    max_len_strong = 0
    for s1_s, s2_s in zip(train_s1, train_s2):
        enc1 = encode_sft_example(tokenizer, s1_s, prompt_mode="normal", max_seq_len=max_seq_len)
        enc2 = encode_sft_example(tokenizer, s2_s, prompt_mode="normal", max_seq_len=max_seq_len)
        verify_paired_target_tokens(enc1, enc2)
        max_len_normal = max(max_len_normal, len(enc1.input_ids), len(enc2.input_ids))

        enc1_st = encode_sft_example(tokenizer, s1_s, prompt_mode="strong", max_seq_len=max_seq_len)
        enc2_st = encode_sft_example(tokenizer, s2_s, prompt_mode="strong", max_seq_len=max_seq_len)
        max_len_strong = max(max_len_strong, len(enc1_st.input_ids), len(enc2_st.input_ids))

    for s in dev + test_main + test_chal:
        e_n = encode_sft_example(tokenizer, s, prompt_mode="normal", max_seq_len=max_seq_len)
        e_s = encode_sft_example(tokenizer, s, prompt_mode="strong", max_seq_len=max_seq_len)
        max_len_normal = max(max_len_normal, len(e_n.input_ids))
        max_len_strong = max(max_len_strong, len(e_s.input_ids))

    # 4. Cross-split leakage checks.
    buckets = {
        "pilot": pilot,
        "train": train_s1 + train_s2,
        "dev": dev,
        "test_id": test_id,
        "test_ood": test_ood,
    }
    reqs_by_bucket = {
        k: {s.user_request.strip() for s in v} for k, v in buckets.items()
    }
    skels_by_bucket = {
        k: {normalize_skeleton(s.user_request, s.entity_id) for s in v}
        for k, v in buckets.items()
    }
    ents_by_bucket = {
        k: {s.entity_id for s in v if s.entity_id} for k, v in buckets.items()
    }
    fams_by_bucket = {
        k: {s.expression_family_id for s in v} for k, v in buckets.items()
    }
    blks_by_bucket = {
        k: {s.swap_block_id for s in v} for k, v in buckets.items()
    }

    leakage: dict[str, Any] = {
        "exact_request_overlaps": {},
        "skeleton_overlaps": {},
        "entity_overlaps": {},
        "expression_family_overlaps": {},
        "swap_block_overlaps": {},
        "max_trigram_jaccard": {},
    }
    bucket_names = list(buckets.keys())
    for i in range(len(bucket_names)):
        for j in range(i + 1, len(bucket_names)):
            b1, b2 = bucket_names[i], bucket_names[j]
            key = f"{b1}__vs__{b2}"
            leakage["exact_request_overlaps"][key] = len(reqs_by_bucket[b1] & reqs_by_bucket[b2])
            leakage["skeleton_overlaps"][key] = len(skels_by_bucket[b1] & skels_by_bucket[b2])
            leakage["entity_overlaps"][key] = len(ents_by_bucket[b1] & ents_by_bucket[b2])
            leakage["expression_family_overlaps"][key] = len(fams_by_bucket[b1] & fams_by_bucket[b2])
            leakage["swap_block_overlaps"][key] = len(blks_by_bucket[b1] & blks_by_bucket[b2])
            leakage["max_trigram_jaccard"][key] = _max_trigram_jaccard(
                sorted(skels_by_bucket[b1]), sorted(skels_by_bucket[b2])
            )

    # Also verify zero pilot entities appear in v1 entities.
    all_v1_entities = {s.entity_id for s in all_v1 if s.entity_id}
    pilot_overlap = sorted(all_v1_entities & PILOT_ENTITIES)
    leakage["pilot_entity_overlap"] = pilot_overlap

    # Verify OOD domain tools never appear in train or dev.
    train_dev_domains = {s.domain for s in (train_s1 + train_s2 + dev)}
    ood_in_train_dev = sorted(train_dev_domains & set(OOD_DOMAINS))
    leakage["ood_domains_in_train_dev"] = ood_in_train_dev

    # Fail-closed enforcement of the leakage audit: previously these numbers were only
    # recorded, so a generator change introducing train/test overlap would pass silently.
    # Thresholds mirror tests/test_dataset_audit.py::test_v1_zero_cross_split_leakage.
    for metric in (
        "exact_request_overlaps",
        "skeleton_overlaps",
        "entity_overlaps",
        "expression_family_overlaps",
        "swap_block_overlaps",
    ):
        nonzero = {k: v for k, v in leakage[metric].items() if v != 0}
        if nonzero:
            raise RuntimeError(f"Leakage audit failed: nonzero {metric}: {nonzero}")
    high_sim = {
        k: sim
        for k, sim in leakage["max_trigram_jaccard"].items()
        if sim >= 0.80
    }
    if high_sim:
        raise RuntimeError(f"Leakage audit failed: high trigram Jaccard: {high_sim}")
    if pilot_overlap:
        raise RuntimeError(f"Leakage audit failed: pilot entities reused in v1: {pilot_overlap}")
    if ood_in_train_dev:
        raise RuntimeError(
            f"Leakage audit failed: OOD domains present in train/dev: {ood_in_train_dev}"
        )

    # 5. Recipe stats & shortcut audit on Dev and Test Main.
    s1_stats = _recipe_stats(train_s1, tokenizer, max_seq_len)
    s2_stats = _recipe_stats(train_s2, tokenizer, max_seq_len)

    shortcut_dev = {
        "request_only_rule": evaluate_rule_baseline(dev, predict_request_only_rule),
        "tools_only_rule": evaluate_rule_baseline(dev, predict_tools_only_rule),
        "lexical_matcher": evaluate_rule_baseline(dev, predict_lexical_matcher),
        "tfidf_group_cv": run_tfidf_shortcut_audit(dev),
    }
    shortcut_test = {
        "request_only_rule": evaluate_rule_baseline(test_main, predict_request_only_rule),
        "tools_only_rule": evaluate_rule_baseline(test_main, predict_tools_only_rule),
        "lexical_matcher": evaluate_rule_baseline(test_main, predict_lexical_matcher),
        "tfidf_group_cv": run_tfidf_shortcut_audit(test_main),
    }

    return {
        "manifest": manifest,
        "mock_collisions": len(collisions),
        "paired_target_tokens_verified": 360,
        "max_tokens_normal": max_len_normal,
        "max_tokens_strong": max_len_strong,
        "max_seq_len_limit": max_seq_len,
        "leakage": leakage,
        "s1_recipe_stats": s1_stats,
        "s2_recipe_stats": s2_stats,
        "shortcut_dev": shortcut_dev,
        "shortcut_test_main": shortcut_test,
    }
