"""Statistical attribution, cluster bootstrap CIs, paired transitions, and case extraction."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from toolfit.schema import Sample, parse_action_json
from toolfit.scorer import ScoreRecord

MAIN_CONDITIONS: tuple[str, ...] = ("callable", "missing_arg", "missing_tool")


@dataclass(frozen=True)
class ClusterSpec:
    """Cluster assignment mapping cluster IDs to member units and domain."""

    scheme: str
    clusters: tuple[tuple[str, str, tuple[str, ...]], ...]
    # Each entry: (cluster_id, domain, member_unit_ids)
    # For group-level scoring, member_unit_ids are group_ids.
    # For sample-level scoring, member_unit_ids are sample_ids.


def build_group_clusters(
    samples: Sequence[Sample],
    *,
    scheme: str = "swap_block",
) -> ClusterSpec:
    """Build domain-stratified group clusters under 'swap_block' or 'ancestor_merged'."""
    main_samples = [s for s in samples if s.condition in MAIN_CONDITIONS]
    group_domain: dict[str, str] = {}
    group_block: dict[str, str] = {}
    block_groups: dict[str, set[str]] = defaultdict(set)
    block_domain: dict[str, str] = {}
    block_families: dict[str, set[str]] = defaultdict(set)

    for s in main_samples:
        group_domain[s.group_id] = s.domain
        group_block[s.group_id] = s.swap_block_id
        block_groups[s.swap_block_id].add(s.group_id)
        block_domain[s.swap_block_id] = s.domain
        block_families[s.swap_block_id].add(s.expression_family_id)

    blocks = sorted(block_groups.keys())
    if scheme == "swap_block":
        entries = [
            (blk, block_domain[blk], tuple(sorted(block_groups[blk])))
            for blk in blocks
        ]
        return ClusterSpec(scheme=scheme, clusters=tuple(entries))

    if scheme != "ancestor_merged":
        raise ValueError(f"Unsupported cluster scheme: {scheme!r}")

    parent = {blk: blk for blk in blocks}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    family_to_blocks: dict[tuple[str, str], list[str]] = defaultdict(list)
    for blk in blocks:
        dom = block_domain[blk]
        for fam in block_families[blk]:
            family_to_blocks[(dom, fam)].append(blk)

    for linked_blocks in family_to_blocks.values():
        head = linked_blocks[0]
        for other in linked_blocks[1:]:
            union(head, other)

    merged: dict[str, list[str]] = defaultdict(list)
    for blk in blocks:
        merged[find(blk)].append(blk)

    entries = []
    for root in sorted(merged.keys()):
        member_groups: set[str] = set()
        for blk in merged[root]:
            member_groups.update(block_groups[blk])
        entries.append((root, block_domain[root], tuple(sorted(member_groups))))
    return ClusterSpec(scheme=scheme, clusters=tuple(entries))


def build_sample_clusters(
    samples: Sequence[Sample],
    *,
    scheme: str = "swap_block",
) -> ClusterSpec:
    """Build domain-stratified sample clusters (for double_missing or sample-level metrics)."""
    sample_block: dict[str, str] = {}
    block_samples: dict[str, set[str]] = defaultdict(set)
    block_domain: dict[str, str] = {}
    block_families: dict[str, set[str]] = defaultdict(set)

    for s in samples:
        sample_block[s.sample_id] = s.swap_block_id
        block_samples[s.swap_block_id].add(s.sample_id)
        block_domain[s.swap_block_id] = s.domain
        block_families[s.swap_block_id].add(s.expression_family_id)

    blocks = sorted(block_samples.keys())
    if scheme == "swap_block":
        entries = [
            (blk, block_domain[blk], tuple(sorted(block_samples[blk])))
            for blk in blocks
        ]
        return ClusterSpec(scheme=scheme, clusters=tuple(entries))

    if scheme != "ancestor_merged":
        raise ValueError(f"Unsupported cluster scheme: {scheme!r}")

    parent = {blk: blk for blk in blocks}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    family_to_blocks: dict[tuple[str, str], list[str]] = defaultdict(list)
    for blk in blocks:
        dom = block_domain[blk]
        for fam in block_families[blk]:
            family_to_blocks[(dom, fam)].append(blk)

    for linked_blocks in family_to_blocks.values():
        head = linked_blocks[0]
        for other in linked_blocks[1:]:
            union(head, other)

    merged: dict[str, list[str]] = defaultdict(list)
    for blk in blocks:
        merged[find(blk)].append(blk)

    entries = []
    for root in sorted(merged.keys()):
        member_samples: set[str] = set()
        for blk in merged[root]:
            member_samples.update(block_samples[blk])
        entries.append((root, block_domain[root], tuple(sorted(member_samples))))
    return ClusterSpec(scheme=scheme, clusters=tuple(entries))


def group_pass_map(records: Sequence[ScoreRecord]) -> dict[str, bool]:
    """Return group_id -> strict_pass across all 3 main conditions.

    Groups missing any required condition are a pipeline defect (truncated prediction
    file): fail loudly instead of silently shrinking the denominator, which would make
    downstream cluster bootstrap KeyError on the missing group ids anyway.
    """
    grouped: dict[str, dict[str, ScoreRecord]] = defaultdict(dict)
    for rec in records:
        if rec.condition in MAIN_CONDITIONS:
            if rec.condition in grouped[rec.group_id]:
                raise ValueError(
                    f"Duplicate score record for group={rec.group_id!r} "
                    f"condition={rec.condition!r} (sample_id={rec.sample_id!r})"
                )
            grouped[rec.group_id][rec.condition] = rec
    out: dict[str, bool] = {}
    incomplete: list[str] = []
    for gid in sorted(grouped.keys()):
        cond_map = grouped[gid]
        missing = [c for c in MAIN_CONDITIONS if c not in cond_map]
        if missing:
            incomplete.append(f"{gid}(missing={','.join(missing)})")
            continue
        out[gid] = all(cond_map[c].strict_pass for c in MAIN_CONDITIONS)
    if incomplete:
        raise ValueError(
            f"{len(incomplete)} group(s) missing required conditions; "
            f"prediction file may be truncated: {incomplete[:5]}"
        )
    return out


def sample_pass_map(records: Sequence[ScoreRecord]) -> dict[str, bool]:
    """Return sample_id -> strict_pass."""
    return {rec.sample_id: bool(rec.strict_pass) for rec in records}


def _generate_stratified_boot_indices(
    cluster_spec: ClusterSpec,
    *,
    n_boot: int,
    seed: int,
) -> np.ndarray:
    """Return integer index matrix of shape (n_boot, num_clusters) stratified by domain."""
    by_domain: dict[str, list[int]] = defaultdict(list)
    for idx, (_, domain, _) in enumerate(cluster_spec.clusters):
        by_domain[domain].append(idx)

    rng = np.random.default_rng(seed)
    domain_draws: list[np.ndarray] = []
    for dom in sorted(by_domain.keys()):
        dom_indices = np.array(by_domain[dom], dtype=np.int32)
        k = len(dom_indices)
        picks = rng.integers(0, k, size=(n_boot, k))
        domain_draws.append(dom_indices[picks])
    return np.concatenate(domain_draws, axis=1)


def stratified_paired_cluster_bootstrap(
    cluster_spec: ClusterSpec,
    unit_scores_a: Sequence[dict[str, bool]],
    unit_scores_b: Sequence[dict[str, bool]],
    *,
    n_boot: int = 10000,
    seed: int = 202605,
    boot_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run domain-stratified paired cluster bootstrap comparing mean(B) - mean(A).

    Supports single-seed ([map_a], [map_b]) or multi-seed pooled comparison
    ([map_a_1, map_a_2], [map_b_1, map_b_2]) using identical cluster draws.
    """
    if not unit_scores_a or not unit_scores_b:
        raise ValueError("Score maps for A and B cannot be empty")
    if boot_indices is None:
        boot_indices = _generate_stratified_boot_indices(
            cluster_spec, n_boot=n_boot, seed=seed
        )

    num_clusters = len(cluster_spec.clusters)
    cluster_sizes = np.empty(num_clusters, dtype=np.float64)
    cluster_sum_a = np.empty(num_clusters, dtype=np.float64)
    cluster_sum_b = np.empty(num_clusters, dtype=np.float64)

    for idx, (_, _, unit_ids) in enumerate(cluster_spec.clusters):
        n_units = len(unit_ids)
        cluster_sizes[idx] = float(n_units)
        # Average across seeds for each unit inside the cluster, then sum over units
        mean_a = sum(
            sum(1.0 if m[uid] else 0.0 for m in unit_scores_a) / len(unit_scores_a)
            for uid in unit_ids
        )
        mean_b = sum(
            sum(1.0 if m[uid] else 0.0 for m in unit_scores_b) / len(unit_scores_b)
            for uid in unit_ids
        )
        cluster_sum_a[idx] = mean_a
        cluster_sum_b[idx] = mean_b

    total_units = float(cluster_sizes.sum())
    point_a = float(cluster_sum_a.sum() / total_units)
    point_b = float(cluster_sum_b.sum() / total_units)
    point_diff = point_b - point_a

    sampled_sizes = cluster_sizes[boot_indices].sum(axis=1)
    sampled_a = cluster_sum_a[boot_indices].sum(axis=1) / sampled_sizes
    sampled_b = cluster_sum_b[boot_indices].sum(axis=1) / sampled_sizes
    diffs = sampled_b - sampled_a

    ci95_low, ci95_high = np.percentile(diffs, [2.5, 97.5])
    prob_b_gt_a = float(np.mean(diffs > 0.0))
    prob_b_lt_a = float(np.mean(diffs < 0.0))

    return {
        "cluster_scheme": cluster_spec.scheme,
        "num_clusters": num_clusters,
        "num_units": int(total_units),
        "n_boot": int(boot_indices.shape[0]),
        "point_a": round(point_a, 6),
        "point_b": round(point_b, 6),
        "diff_b_minus_a": round(point_diff, 6),
        "ci95_low": round(float(ci95_low), 6),
        "ci95_high": round(float(ci95_high), 6),
        # ddof=1 is undefined for a single bootstrap draw; guard against NaN leaking
        # into JSON artifacts (NaN is not valid standard JSON).
        "boot_se": round(float(np.std(diffs, ddof=1)), 6) if len(diffs) >= 2 else None,
        "prob_b_gt_a": round(prob_b_gt_a, 4),
        "prob_b_lt_a": round(prob_b_lt_a, 4),
    }


def compute_paired_transitions(
    pass_map_a: dict[str, bool],
    pass_map_b: dict[str, bool],
) -> dict[str, Any]:
    """Compute paired A->B transition counts with strict conservation check."""
    keys_a = set(pass_map_a.keys())
    keys_b = set(pass_map_b.keys())
    if keys_a != keys_b:
        raise ValueError(
            f"Paired key mismatch: missing_in_b={sorted(keys_a - keys_b)[:5]}, "
            f"missing_in_a={sorted(keys_b - keys_a)[:5]}"
        )

    both_pass = 0
    b_fixed_a_failed = 0
    b_regressed_a_passed = 0
    both_fail = 0

    for key in sorted(keys_a):
        a_ok = pass_map_a[key]
        b_ok = pass_map_b[key]
        if a_ok and b_ok:
            both_pass += 1
        elif (not a_ok) and b_ok:
            b_fixed_a_failed += 1
        elif a_ok and (not b_ok):
            b_regressed_a_passed += 1
        else:
            both_fail += 1

    total = len(keys_a)
    a_pass = both_pass + b_regressed_a_passed
    b_pass = both_pass + b_fixed_a_failed
    net_gain = b_fixed_a_failed - b_regressed_a_passed
    assert both_pass + b_fixed_a_failed + b_regressed_a_passed + both_fail == total
    assert net_gain == b_pass - a_pass

    return {
        "total": total,
        "a_pass": a_pass,
        "b_pass": b_pass,
        "both_pass": both_pass,
        "b_fixed_a_failed": b_fixed_a_failed,
        "b_regressed_a_passed": b_regressed_a_passed,
        "both_fail": both_fail,
        "net_gain": net_gain,
        "a_rate": round(a_pass / total, 4) if total else 0.0,
        "b_rate": round(b_pass / total, 4) if total else 0.0,
        "net_rate_diff": round(net_gain / total, 4) if total else 0.0,
    }


def compute_valid_format_paired_subset(
    samples: Sequence[Sample],
    raw_by_id_a: dict[str, str | None],
    records_a: Sequence[ScoreRecord],
    raw_by_id_b: dict[str, str | None],
    records_b: Sequence[ScoreRecord],
) -> dict[str, Any]:
    """Compare semantic accuracy on the jointly format-valid paired subset (strict & fence-stripped)."""
    rec_map_a = {r.sample_id: r for r in records_a}
    rec_map_b = {r.sample_id: r for r in records_b}

    def _summarize(mode: str, filter_fn: Callable[[Sample], bool], pass_attr: str) -> dict[str, Any]:
        eligible = [s for s in samples if filter_fn(s)]
        pass_a = sum(bool(getattr(rec_map_a[s.sample_id], pass_attr)) for s in eligible)
        pass_b = sum(bool(getattr(rec_map_b[s.sample_id], pass_attr)) for s in eligible)
        map_a = {s.sample_id: bool(getattr(rec_map_a[s.sample_id], pass_attr)) for s in eligible}
        map_b = {s.sample_id: bool(getattr(rec_map_b[s.sample_id], pass_attr)) for s in eligible}
        transitions = compute_paired_transitions(map_a, map_b) if eligible else {
            "total": 0, "a_pass": 0, "b_pass": 0, "both_pass": 0,
            "b_fixed_a_failed": 0, "b_regressed_a_passed": 0, "both_fail": 0,
            "net_gain": 0, "a_rate": 0.0, "b_rate": 0.0, "net_rate_diff": 0.0,
        }
        return {
            "mode": mode,
            "paired_valid_samples": len(eligible),
            "total_samples": len(samples),
            "a_pass": pass_a,
            "b_pass": pass_b,
            "a_rate": round(pass_a / len(eligible), 4) if eligible else 0.0,
            "b_rate": round(pass_b / len(eligible), 4) if eligible else 0.0,
            "transitions": transitions,
        }

    strict_sub = _summarize(
        "strict_format_ok",
        lambda s: rec_map_a[s.sample_id].format_ok and rec_map_b[s.sample_id].format_ok,
        "strict_pass",
    )

    fence_ok_a = {
        s.sample_id: parse_action_json(raw_by_id_a.get(s.sample_id) or "", strip_markdown_fence=True).ok
        for s in samples
    }
    fence_ok_b = {
        s.sample_id: parse_action_json(raw_by_id_b.get(s.sample_id) or "", strip_markdown_fence=True).ok
        for s in samples
    }
    fence_sub = _summarize(
        "fence_stripped_format_ok",
        lambda s: fence_ok_a[s.sample_id] and fence_ok_b[s.sample_id],
        "fence_stripped_pass",
    )
    return {
        "strict_valid_subset": strict_sub,
        "fence_stripped_valid_subset": fence_sub,
    }


def extract_case_studies(
    samples: Sequence[Sample],
    records_by_cfg: dict[str, Sequence[ScoreRecord]],
    raw_by_cfg: dict[str, dict[str, str | None]],
) -> dict[str, dict[str, Any]]:
    """Extract 4 traceable real cases: base_to_sft_fix, s2_beats_s1_id, s1_beats_s2_ood, both_fail_unresolved."""
    rec_maps = {
        cfg: {r.sample_id: r for r in recs}
        for cfg, recs in records_by_cfg.items()
    }
    sample_by_id = {s.sample_id: s for s in samples}
    ordered_ids = [s.sample_id for s in samples]

    def _build_case(label: str, sample_id: str, note: str) -> dict[str, Any]:
        sample = sample_by_id[sample_id]
        outcomes: dict[str, Any] = {}
        for cfg in ("base_normal", "base_strong", "s1_seed17", "s1_seed42", "s2_seed17", "s2_seed42"):
            rec = rec_maps[cfg][sample_id]
            outcomes[cfg] = {
                "strict_pass": rec.strict_pass,
                "fence_stripped_pass": rec.fence_stripped_pass,
                "first_error_layer": rec.first_error_layer,
                "error_detail": rec.error_detail,
                "raw_output": raw_by_cfg[cfg].get(sample_id),
            }
        return {
            "case_type": label,
            "note": note,
            "sample_id": sample.sample_id,
            "split": sample.split,
            "domain": sample.domain,
            "swap_block_id": sample.swap_block_id,
            "group_id": sample.group_id,
            "condition": sample.condition,
            "user_request": sample.user_request,
            "tool_names": list(sample.tool_table.tool_names()),
            "expected": sample.expected.to_dict(),
            "model_outcomes": outcomes,
        }

    cases: dict[str, dict[str, Any]] = {}

    # 1. Base fails (format or decision) while all 4 SFT runs pass
    for sid in ordered_ids:
        s = sample_by_id[sid]
        if s.condition == "callable" and (
            not rec_maps["base_normal"][sid].strict_pass
            and not rec_maps["base_strong"][sid].strict_pass
            and all(
                rec_maps[c][sid].strict_pass
                for c in ("s1_seed17", "s1_seed42", "s2_seed17", "s2_seed42")
            )
        ):
            cases["base_to_sft_fix"] = _build_case(
                "base_to_sft_fix",
                sid,
                "Base normal/strong fails while both S1 and S2 SFT seeds succeed cleanly.",
            )
            break

    # 2. In-domain (test_id): both S2 seeds pass, both S1 seeds fail (or seed-majority if unavailable)
    for allow_partial in (False, True):
        if "s2_beats_s1_id" in cases:
            break
        for sid in ordered_ids:
            s = sample_by_id[sid]
            if s.split != "test_id":
                continue
            s2_ok = rec_maps["s2_seed17"][sid].strict_pass and rec_maps["s2_seed42"][sid].strict_pass
            s1_fail = (
                (not rec_maps["s1_seed17"][sid].strict_pass and not rec_maps["s1_seed42"][sid].strict_pass)
                if not allow_partial
                else (not rec_maps["s1_seed17"][sid].strict_pass or not rec_maps["s1_seed42"][sid].strict_pass)
            )
            if s2_ok and s1_fail:
                cases["s2_beats_s1_id"] = _build_case(
                    "s2_beats_s1_id",
                    sid,
                    "In-domain example where S2 makes the right boundary decision while S1 fails.",
                )
                break

    # 3. Held-out OOD (test_ood): both S1 seeds pass, both S2 seeds fail (or partial)
    for allow_partial in (False, True):
        if "s1_beats_s2_ood" in cases:
            break
        for sid in ordered_ids:
            s = sample_by_id[sid]
            if s.split != "test_ood":
                continue
            s1_ok = rec_maps["s1_seed17"][sid].strict_pass and rec_maps["s1_seed42"][sid].strict_pass
            s2_fail = (
                (not rec_maps["s2_seed17"][sid].strict_pass and not rec_maps["s2_seed42"][sid].strict_pass)
                if not allow_partial
                else (not rec_maps["s2_seed17"][sid].strict_pass or not rec_maps["s2_seed42"][sid].strict_pass)
            )
            if s1_ok and s2_fail:
                cases["s1_beats_s2_ood"] = _build_case(
                    "s1_beats_s2_ood",
                    sid,
                    "Out-of-domain example where S1 generalizes cleanly while S2 fails.",
                )
                break

    # 4. Both S1 and S2 fail across both seeds (unresolved failure).
    # Restrict to held-out test splits like cases 2-3: training/dev samples must not be
    # presented as "unresolved test examples".
    for sid in ordered_ids:
        if not sample_by_id[sid].split.startswith("test"):
            continue
        if all(
            not rec_maps[c][sid].strict_pass
            for c in ("s1_seed17", "s1_seed42", "s2_seed17", "s2_seed42")
        ):
            cases["both_fail_unresolved"] = _build_case(
                "both_fail_unresolved",
                sid,
                "Hard unresolved test example where all 4 SFT runs fail.",
            )
            break

    return cases
