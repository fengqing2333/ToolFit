"""v2-M2 dataset builders (X/Y/Z rotations, S-Mix, nested scaling) and statistical comparison."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import random
from typing import Any, Sequence

from toolfit.data_gen import (
    MASTER_SEED,
    _EntityDispenser,
    _build_train_s1_s2,
)
from toolfit.domains import generate_entity_pools, normalize_skeleton
from toolfit.prompts import encode_sft_example, verify_paired_target_tokens
from toolfit.schema import Sample
from toolfit.scorer import ScoreRecord, score_prediction, summarize_scores
from toolfit.stats import (
    build_group_clusters,
    build_sample_clusters,
    compute_paired_transitions,
    group_pass_map,
    sample_pass_map,
    stratified_paired_cluster_bootstrap,
)


def build_rotation_datasets(
    rotation: int,
    *,
    seed: int = MASTER_SEED,
    v1_lineage_path: Path | None = None,
) -> tuple[list[Sample], list[Sample], list[dict[str, Any]]]:
    """Build deterministic S1/S2 rotation (rot1 or rot2) from the exact 360-parent v1 pool."""
    if rotation not in (0, 1, 2):
        raise ValueError(f"rotation must be 0, 1, or 2; got {rotation!r}")

    rng = random.Random(seed)
    pools = generate_entity_pools(seed=seed)
    dispenser = _EntityDispenser(pools)
    s1_raw, s2_raw, lineage = _build_train_s1_s2(dispenser, rng, rotation=rotation)

    if len(s1_raw) != 360 or len(s2_raw) != 360:
        raise AssertionError(f"Expected 360 samples each, got {len(s1_raw)} and {len(s2_raw)}")

    if v1_lineage_path is not None:
        v1_lin = json.loads(v1_lineage_path.read_text(encoding="utf-8"))
        if len(v1_lin) != len(lineage):
            raise AssertionError("Rotation lineage length mismatch vs v1")
        for u0, ur in zip(v1_lin, lineage):
            triples_0 = {
                (u0[r]["parent_id"], u0[r]["entity_id"], u0[r]["expression_family_id"])
                for r in ("X", "Y", "Z")
            }
            triples_r = {
                (ur[r]["parent_id"], ur[r]["entity_id"], ur[r]["expression_family_id"])
                for r in ("X", "Y", "Z")
            }
            if triples_0 != triples_r:
                raise AssertionError(f"Rotation parent pool diverged on {u0['budget_unit_id']}")

    if rotation == 0:
        return s1_raw, s2_raw, lineage

    s1_out = [
        Sample(
            sample_id=s.sample_id,
            split=f"train_s1_rot{rotation}",
            domain=s.domain,
            swap_block_id=s.swap_block_id,
            group_id=s.group_id,
            expression_family_id=s.expression_family_id,
            condition=s.condition,
            user_request=s.user_request,
            tool_table=s.tool_table,
            expected=s.expected,
            budget_unit_id=s.budget_unit_id,
            expected_exec_result=s.expected_exec_result,
            entity_id=s.entity_id,
            mock_world=s.mock_world,
        )
        for s in s1_raw
    ]
    s2_out = [
        Sample(
            sample_id=s.sample_id,
            split=f"train_s2_rot{rotation}",
            domain=s.domain,
            swap_block_id=s.swap_block_id,
            group_id=s.group_id,
            expression_family_id=s.expression_family_id,
            condition=s.condition,
            user_request=s.user_request,
            tool_table=s.tool_table,
            expected=s.expected,
            budget_unit_id=s.budget_unit_id,
            expected_exec_result=s.expected_exec_result,
            entity_id=s.entity_id,
            mock_world=s.mock_world,
        )
        for s in s2_raw
    ]
    return s1_out, s2_out, lineage


def build_smix_dataset(
    train_s1: Sequence[Sample],
    train_s2: Sequence[Sample],
) -> list[Sample]:
    """Construct exact 50% S1 (even unit idx within domain) + 50% S2 (odd unit idx) dataset."""
    if len(train_s1) != 360 or len(train_s2) != 360:
        raise ValueError(f"Expected 360 samples in S1 and S2, got {len(train_s1)}/{len(train_s2)}")

    s1_by_unit: dict[str, list[Sample]] = defaultdict(list)
    s2_by_unit: dict[str, list[Sample]] = defaultdict(list)
    ordered_units: list[str] = []
    seen_units: set[str] = set()

    for s1_s, s2_s in zip(train_s1, train_s2):
        u1 = s1_s.budget_unit_id
        u2 = s2_s.budget_unit_id
        if not u1 or u1 != u2:
            raise AssertionError(f"Paired budget_unit_id mismatch: {u1!r} vs {u2!r}")
        if u1 not in seen_units:
            seen_units.add(u1)
            ordered_units.append(u1)
        s1_by_unit[u1].append(s1_s)
        s2_by_unit[u1].append(s2_s)

    smix: list[Sample] = []
    s1_unit_cnt = 0
    s2_unit_cnt = 0
    for uid in ordered_units:
        unit_num = int(uid.split("_")[1])
        local_idx = unit_num % 40
        use_s1 = (local_idx % 2) == 0
        src_list = s1_by_unit[uid] if use_s1 else s2_by_unit[uid]
        if use_s1:
            s1_unit_cnt += 1
        else:
            s2_unit_cnt += 1
        for src in src_list:
            smix.append(
                Sample(
                    sample_id=f"smix_{uid}_{src.condition}",
                    split="train_smix",
                    domain=src.domain,
                    swap_block_id=f"smix_{uid}",
                    group_id=f"smix_{uid}",
                    expression_family_id=src.expression_family_id,
                    condition=src.condition,
                    user_request=src.user_request,
                    tool_table=src.tool_table,
                    expected=src.expected,
                    budget_unit_id=uid,
                    expected_exec_result=src.expected_exec_result,
                    entity_id=src.entity_id,
                    mock_world=src.mock_world,
                )
            )
    assert s1_unit_cnt == 60 and s2_unit_cnt == 60
    assert len(smix) == 360
    return smix


def select_nested_scaling_units() -> dict[int, list[str]]:
    """Return nested unit ID lists for N=120 (40 units) and N=240 (80 units) with exact 50/50 S-Mix balance."""
    # build_task: 0..39 -> 14 units (0..13: 7 even/7 odd), 27 units (0..26: 14 even/13 odd)
    # defect_ticket: 40..79 -> 13 units (40..52: 7 even/6 odd), 26 units (40..65: 13 even/13 odd)
    # artifact_pkg: 80..119 -> 13 units (81..93: 6 even/7 odd), 27 units (81..107: 13 even/14 odd)
    u120 = (
        [f"unit_{i:03d}" for i in range(0, 14)]
        + [f"unit_{i:03d}" for i in range(40, 53)]
        + [f"unit_{i:03d}" for i in range(81, 94)]
    )
    u240 = (
        [f"unit_{i:03d}" for i in range(0, 27)]
        + [f"unit_{i:03d}" for i in range(40, 66)]
        + [f"unit_{i:03d}" for i in range(81, 108)]
    )
    u360 = [f"unit_{i:03d}" for i in range(120)]
    assert len(u120) == 40 and len(u240) == 80 and len(u360) == 120
    assert set(u120).issubset(u240) and set(u240).issubset(u360)
    return {120: u120, 240: u240, 360: u360}


def slice_by_units(
    samples: Sequence[Sample],
    unit_ids: Sequence[str],
    *,
    split_tag: str | None = None,
) -> list[Sample]:
    """Slice samples preserving exact unit_ids order and condition sequence."""
    by_unit: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        if s.budget_unit_id is None:
            raise ValueError(f"Sample {s.sample_id} missing budget_unit_id")
        by_unit[s.budget_unit_id].append(s)

    out: list[Sample] = []
    for uid in unit_ids:
        for s in by_unit[uid]:
            if split_tag is None:
                out.append(s)
            else:
                out.append(
                    Sample(
                        sample_id=s.sample_id,
                        split=split_tag,
                        domain=s.domain,
                        swap_block_id=s.swap_block_id,
                        group_id=s.group_id,
                        expression_family_id=s.expression_family_id,
                        condition=s.condition,
                        user_request=s.user_request,
                        tool_table=s.tool_table,
                        expected=s.expected,
                        budget_unit_id=s.budget_unit_id,
                        expected_exec_result=s.expected_exec_result,
                        entity_id=s.entity_id,
                        mock_world=s.mock_world,
                    )
                )
    return out


def verify_paired_sets_and_leakage(
    paired_groups: Sequence[tuple[str, Sequence[Sample], Sequence[Sample]]],
    eval_samples: Sequence[Sample],
    tokenizer: Any,
    *,
    max_seq_len: int = 768,
) -> dict[str, Any]:
    """Assert 100% shifted target_token_id equality across paired recipes and 0 eval leakage."""
    eval_reqs = {s.user_request.strip() for s in eval_samples}
    eval_skels = {normalize_skeleton(s.user_request, s.entity_id) for s in eval_samples}
    eval_ents = {s.entity_id for s in eval_samples if s.entity_id}

    token_reports: dict[str, Any] = {}
    leakage_reports: dict[str, Any] = {}

    for label, set_a, set_b in paired_groups:
        if len(set_a) != len(set_b):
            raise AssertionError(f"Paired set length mismatch on {label}: {len(set_a)} vs {len(set_b)}")

        max_tok_a = 0
        max_tok_b = 0
        total_sup = 0
        for sa, sb in zip(set_a, set_b):
            enc_a = encode_sft_example(tokenizer, sa, prompt_mode="normal", max_seq_len=max_seq_len)
            enc_b = encode_sft_example(tokenizer, sb, prompt_mode="normal", max_seq_len=max_seq_len)
            verify_paired_target_tokens(enc_a, enc_b)
            max_tok_a = max(max_tok_a, len(enc_a.input_ids))
            max_tok_b = max(max_tok_b, len(enc_b.input_ids))
            total_sup += sum(1 for lbl in enc_a.labels[1:] if lbl != -100)

        token_reports[label] = {
            "pairs_verified": len(set_a),
            "supervised_tokens": total_sup,
            "max_input_tokens_a": max_tok_a,
            "max_input_tokens_b": max_tok_b,
        }

        for sub_name, sub in ((f"{label}_a", set_a), (f"{label}_b", set_b)):
            reqs = {s.user_request.strip() for s in sub}
            skels = {normalize_skeleton(s.user_request, s.entity_id) for s in sub}
            ents = {s.entity_id for s in sub if s.entity_id}
            overlap = {
                "exact_request": len(reqs & eval_reqs),
                "skeleton": len(skels & eval_skels),
                "entity": len(ents & eval_ents),
            }
            if any(v != 0 for v in overlap.values()):
                raise AssertionError(f"Cross-split leakage detected on {sub_name}: {overlap}")
            leakage_reports[sub_name] = overlap

    return {
        "paired_token_checks": token_reports,
        "leakage_checks": leakage_reports,
    }


def _sample_strict_block(records: Sequence[ScoreRecord]) -> dict[str, Any]:
    total = len(records)
    passed = sum(1 for r in records if r.strict_pass)
    return {
        "count": passed,
        "total": total,
        "rate": round(passed / total, 4) if total else 0.0,
    }


def _score_splits(
    raw_preds: dict[str, dict[str, dict[str, str | None]]],
    dev_samples: Sequence[Sample],
    test_main_samples: Sequence[Sample],
    challenge_samples: Sequence[Sample],
) -> tuple[dict[str, dict[str, list[ScoreRecord]]], dict[str, dict[str, dict[str, Any]]]]:
    id_ids = {s.sample_id for s in test_main_samples if s.split == "test_id"}
    ood_ids = {s.sample_id for s in test_main_samples if s.split == "test_ood"}

    records: dict[str, dict[str, list[ScoreRecord]]] = {}
    summaries: dict[str, dict[str, dict[str, Any]]] = {}

    for run_name, split_map in raw_preds.items():
        records[run_name] = {}
        summaries[run_name] = {}

        for sp_key, samp_list in (
            ("dev", dev_samples),
            ("test_main", test_main_samples),
            ("challenge_double_missing", challenge_samples),
        ):
            recs = [score_prediction(s, split_map[sp_key][s.sample_id]) for s in samp_list]
            summ = summarize_scores(recs)
            summ["sample_strict_pass"] = _sample_strict_block(recs)
            records[run_name][sp_key] = recs
            summaries[run_name][sp_key] = summ

        id_recs = [r for r in records[run_name]["test_main"] if r.sample_id in id_ids]
        ood_recs = [r for r in records[run_name]["test_main"] if r.sample_id in ood_ids]
        for sub_name, sub_recs in (("test_id", id_recs), ("test_ood", ood_recs)):
            sub_summ = summarize_scores(sub_recs)
            sub_summ["sample_strict_pass"] = _sample_strict_block(sub_recs)
            records[run_name][sub_name] = sub_recs
            summaries[run_name][sub_name] = sub_summ

    return records, summaries


def compute_v2_m2_metrics(
    dev_samples: Sequence[Sample],
    test_main_samples: Sequence[Sample],
    challenge_samples: Sequence[Sample],
    raw_preds: dict[str, dict[str, dict[str, str | None]]],
    train_summaries: dict[str, dict[str, Any]],
    *,
    n_boot: int = 10000,
    boot_seed: int = 202635,
) -> dict[str, Any]:
    """Compute rotation, S-Mix vs S1/S2, and 120/240/360 scaling comparisons from raw JSONLs."""
    records, summaries = _score_splits(raw_preds, dev_samples, test_main_samples, challenge_samples)

    test_id_samples = [s for s in test_main_samples if s.split == "test_id"]
    test_ood_samples = [s for s in test_main_samples if s.split == "test_ood"]

    clusters = {
        "test_main": {
            "group_swap_block": build_group_clusters(test_main_samples, scheme="swap_block"),
            "group_ancestor_merged": build_group_clusters(test_main_samples, scheme="ancestor_merged"),
        },
        "test_id": {
            "group_swap_block": build_group_clusters(test_id_samples, scheme="swap_block"),
            "group_ancestor_merged": build_group_clusters(test_id_samples, scheme="ancestor_merged"),
        },
        "test_ood": {
            "group_swap_block": build_group_clusters(test_ood_samples, scheme="swap_block"),
            "group_ancestor_merged": build_group_clusters(test_ood_samples, scheme="ancestor_merged"),
        },
        "challenge_double_missing": {
            "sample_swap_block": build_sample_clusters(challenge_samples, scheme="swap_block"),
            "sample_ancestor_merged": build_sample_clusters(challenge_samples, scheme="ancestor_merged"),
        },
    }

    def _boot_group_pair(sp: str, a_runs: list[str], b_runs: list[str]) -> dict[str, Any]:
        if sp == "challenge_double_missing":
            ma = [sample_pass_map(records[r][sp]) for r in a_runs]
            mb = [sample_pass_map(records[r][sp]) for r in b_runs]
            return {
                "sample_swap_block": stratified_paired_cluster_bootstrap(
                    clusters[sp]["sample_swap_block"], ma, mb, n_boot=n_boot, seed=boot_seed
                ),
                "sample_ancestor_merged": stratified_paired_cluster_bootstrap(
                    clusters[sp]["sample_ancestor_merged"], ma, mb, n_boot=n_boot, seed=boot_seed
                ),
            }
        ga = [group_pass_map(records[r][sp]) for r in a_runs]
        gb = [group_pass_map(records[r][sp]) for r in b_runs]
        return {
            "group_swap_block": stratified_paired_cluster_bootstrap(
                clusters[sp]["group_swap_block"], ga, gb, n_boot=n_boot, seed=boot_seed
            ),
            "group_ancestor_merged": stratified_paired_cluster_bootstrap(
                clusters[sp]["group_ancestor_merged"], ga, gb, n_boot=n_boot, seed=boot_seed
            ),
        }

    splits = ("test_main", "test_id", "test_ood", "challenge_double_missing")

    # 1. Rotation summary (rot0, rot1, rot2 at seed=17 + pooled mean)
    rotation_analysis: dict[str, Any] = {
        "per_rotation": {},
        "pooled_3rot": {},
    }
    for rot_name, s1_r, s2_r in (
        ("rot0", "s1_seed17", "s2_seed17"),
        ("rot1", "s1_rot1_seed17", "s2_rot1_seed17"),
        ("rot2", "s1_rot2_seed17", "s2_rot2_seed17"),
    ):
        rotation_analysis["per_rotation"][rot_name] = {
            sp: {
                "s1_rate": (
                    summaries[s1_r][sp]["sample_strict_pass"]["rate"]
                    if sp == "challenge_double_missing"
                    else summaries[s1_r][sp]["group_strict_pass"]["rate"]
                ),
                "s2_rate": (
                    summaries[s2_r][sp]["sample_strict_pass"]["rate"]
                    if sp == "challenge_double_missing"
                    else summaries[s2_r][sp]["group_strict_pass"]["rate"]
                ),
                "s2_vs_s1_boot": _boot_group_pair(sp, [s1_r], [s2_r]),
            }
            for sp in splits
        }

    for sp in splits:
        rotation_analysis["pooled_3rot"][sp] = _boot_group_pair(
            sp,
            ["s1_seed17", "s1_rot1_seed17", "s1_rot2_seed17"],
            ["s2_seed17", "s2_rot1_seed17", "s2_rot2_seed17"],
        )

    # 2. S-Mix (2-seed mean across seeds 17 & 42) vs S1 and S2
    smix_analysis: dict[str, Any] = {
        "seed_means": {},
        "bootstraps": {},
        "transitions": {},
    }
    for recipe, c17, c42 in (
        ("s1_mean", "s1_seed17", "s1_seed42"),
        ("s2_mean", "s2_seed17", "s2_seed42"),
        ("smix_mean", "smix_seed17", "smix_seed42"),
    ):
        smix_analysis["seed_means"][recipe] = {
            "dev_group_strict_rate": round(
                (summaries[c17]["dev"]["group_strict_pass"]["rate"] + summaries[c42]["dev"]["group_strict_pass"]["rate"]) / 2.0,
                4,
            ),
            "test_main_group_strict_rate": round(
                (summaries[c17]["test_main"]["group_strict_pass"]["rate"] + summaries[c42]["test_main"]["group_strict_pass"]["rate"]) / 2.0,
                4,
            ),
            "test_id_group_strict_rate": round(
                (summaries[c17]["test_id"]["group_strict_pass"]["rate"] + summaries[c42]["test_id"]["group_strict_pass"]["rate"]) / 2.0,
                4,
            ),
            "test_ood_group_strict_rate": round(
                (summaries[c17]["test_ood"]["group_strict_pass"]["rate"] + summaries[c42]["test_ood"]["group_strict_pass"]["rate"]) / 2.0,
                4,
            ),
            "challenge_sample_strict_rate": round(
                (summaries[c17]["challenge_double_missing"]["sample_strict_pass"]["rate"] + summaries[c42]["challenge_double_missing"]["sample_strict_pass"]["rate"]) / 2.0,
                4,
            ),
        }

    for sp in splits:
        smix_analysis["bootstraps"][sp] = {
            "smix_vs_s1_mean": _boot_group_pair(sp, ["s1_seed17", "s1_seed42"], ["smix_seed17", "smix_seed42"]),
            "smix_vs_s2_mean": _boot_group_pair(sp, ["s2_seed17", "s2_seed42"], ["smix_seed17", "smix_seed42"]),
        }
    for sp in ("test_main", "test_id", "test_ood"):
        smix_analysis["transitions"][sp] = {
            "s1_to_smix_seed17": compute_paired_transitions(
                group_pass_map(records["s1_seed17"][sp]),
                group_pass_map(records["smix_seed17"][sp]),
            ),
            "s1_to_smix_seed42": compute_paired_transitions(
                group_pass_map(records["s1_seed42"][sp]),
                group_pass_map(records["smix_seed42"][sp]),
            ),
            "s2_to_smix_seed17": compute_paired_transitions(
                group_pass_map(records["s2_seed17"][sp]),
                group_pass_map(records["smix_seed17"][sp]),
            ),
            "s2_to_smix_seed42": compute_paired_transitions(
                group_pass_map(records["s2_seed42"][sp]),
                group_pass_map(records["smix_seed42"][sp]),
            ),
        }

    # 3. Scaling curve (120 / 240 / 360 at seed=17)
    scaling_map = {
        120: ("s1_n120_seed17", "s2_n120_seed17", "smix_n120_seed17"),
        240: ("s1_n240_seed17", "s2_n240_seed17", "smix_n240_seed17"),
        360: ("s1_seed17", "s2_seed17", "smix_seed17"),
    }
    scaling_analysis: dict[str, Any] = {}
    for n_str, (r_s1, r_s2, r_mix) in ((str(k), v) for k, v in scaling_map.items()):
        scaling_analysis[n_str] = {
            "rates": {
                sp: {
                    "s1": (
                        summaries[r_s1][sp]["sample_strict_pass"]["rate"]
                        if sp == "challenge_double_missing"
                        else summaries[r_s1][sp]["group_strict_pass"]["rate"]
                    ),
                    "s2": (
                        summaries[r_s2][sp]["sample_strict_pass"]["rate"]
                        if sp == "challenge_double_missing"
                        else summaries[r_s2][sp]["group_strict_pass"]["rate"]
                    ),
                    "smix": (
                        summaries[r_mix][sp]["sample_strict_pass"]["rate"]
                        if sp == "challenge_double_missing"
                        else summaries[r_mix][sp]["group_strict_pass"]["rate"]
                    ),
                }
                for sp in ("dev", "test_main", "test_id", "test_ood", "challenge_double_missing")
            },
            "bootstraps": {
                sp: {
                    "s2_vs_s1": _boot_group_pair(sp, [r_s1], [r_s2]),
                    "smix_vs_s1": _boot_group_pair(sp, [r_s1], [r_mix]),
                    "smix_vs_s2": _boot_group_pair(sp, [r_s2], [r_mix]),
                }
                for sp in ("test_main", "test_id", "test_ood", "challenge_double_missing")
            },
        }

    return {
        "schema_version": "v2_m2_ablation_1.0",
        "boot_config": {"n_boot": n_boot, "boot_seed": boot_seed},
        "train_summaries": train_summaries,
        "run_summaries": summaries,
        "rotation_analysis": rotation_analysis,
        "smix_analysis": smix_analysis,
        "scaling_analysis": scaling_analysis,
    }
