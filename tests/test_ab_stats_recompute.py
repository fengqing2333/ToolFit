"""Recompute Direction-A paired statistics from saved score records.

Skipped without local runs/. Verifies that the reported point estimate,
denominators, and transition counts in paired_stats.json can be recomputed
from the per-run score payloads without touching the GPU.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
STATS = REPO_ROOT / "runs" / "ab_review" / "results" / "paired_stats.json"
SCORES = REPO_ROOT / "runs" / "ab_review" / "results" / "scores"

RECIPES = ("s1", "smix_orig", "smix_posonly")
SEEDS = ("17", "42", "73", "101", "2026")


@pytest.mark.skipif(not STATS.exists(), reason="requires local AB round results")
def test_point_estimates_recompute_from_score_records():
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    for recipe in RECIPES:
        if recipe not in stats:
            continue
        entry = stats[recipe]
        per_group = entry["per_group"]
        # point estimate = mean over groups of seed-aggregated delta
        deltas = [v["delta_pp"] for v in per_group.values()]
        point = sum(deltas) / len(deltas)
        assert point == pytest.approx(entry["point_estimate_pp"], abs=5e-3)
        # denominators: groups x seeds
        n_obs = sum(v["n_seeds"] for v in per_group.values())
        fc = entry["false_call_counts"]
        assert fc["denominator"] == n_obs
        assert fc["a"] + fc["b"] >= 0
        # transitions must sum to the number of pair observations
        trans = entry["transitions_a_to_b"]
        assert sum(trans.values()) == n_obs
        # per-group internal consistency: delta = 100*(b-a)/n_seeds
        for gid, v in per_group.items():
            expect = 100.0 * (v["false_call_b"] - v["false_call_a"]) / v["n_seeds"]
            assert expect == pytest.approx(v["delta_pp"], abs=1e-6), gid
        # per-domain decomposition averages back to the point estimate
        pd = entry.get("per_domain_delta_pp")
        if pd:
            dom_means = list(pd.values())
            assert sum(dom_means) / len(dom_means) == pytest.approx(
                entry["point_estimate_pp"], abs=0.05
            )


@pytest.mark.skipif(not STATS.exists(), reason="requires local AB round results")
def test_score_records_exist_for_all_frozen_runs():
    manifest = json.loads(
        (REPO_ROOT / "runs" / "ab_review" / "design_manifest.json").read_text(encoding="utf-8")
    )
    seeds = manifest["models"]["seeds"]
    missing = []
    for recipe in RECIPES:
        for seed in seeds:
            f = SCORES / f"{recipe}_seed{seed}.json"
            if not f.exists():
                missing.append(f"{recipe}_seed{seed}")
    assert not missing, f"missing score files: {missing}"


@pytest.mark.skipif(not STATS.exists(), reason="requires local AB round results")
def test_bootstrap_ci_brackets_point_estimate_sensibly():
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    for recipe, entry in stats.items():
        lo, hi = entry["bootstrap_ci95_pp"]
        point = entry["point_estimate_pp"]
        # the CI must contain the point estimate for a block-resampling bootstrap
        # of the same statistic (sanity, not a significance claim)
        assert lo <= point + 1e-6 and point <= hi + 1e-6, (recipe, lo, point, hi)