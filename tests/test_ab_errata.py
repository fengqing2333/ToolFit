"""Regression tests for the 2026-12-18 P0 errata (see reports/positional_shortcuts.md, seed_sensitivity.md).

These tests recompute the corrected numbers from the raw local run artifacts when
present (skipped on public checkouts without runs/), and always verify that the
bilingual report prose carries the corrected figures and no longer carries the
superseded ones.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

POS_ZH = REPO_ROOT / "reports" / "positional_shortcuts.md"
POS_EN = REPO_ROOT / "reports" / "positional_shortcuts.en.md"
SEED_ZH = REPO_ROOT / "reports" / "seed_sensitivity.md"
SEED_EN = REPO_ROOT / "reports" / "seed_sensitivity.en.md"
POS_SUMMARY = REPO_ROOT / "runs" / "v2_m2_1_pos" / "v2_m2_1_summary.json"

RECIPES_2SEED = {
    "s1": ["s1_seed17", "s1_seed42"],
    "s2": ["s2_seed17", "s2_seed42"],
    "smix_posonly": ["smix_posonly_seed17", "smix_posonly_seed42"],
    "smix_balanced": ["smix_balanced_seed17", "smix_balanced_seed42"],
}
SLOTS = ("pos_1", "pos_2", "pos_3", "pos_4")


def _slot_rates(per_model: dict, keys: list[str]) -> list[float]:
    """Two-seed mean strict pass rate per slot, in slot order."""
    vals = []
    for slot in SLOTS:
        seed_vals = [
            per_model[key]["missing_arg"]["per_position"][slot]["strict_pass_rate"] for key in keys
        ]
        vals.append(sum(seed_vals) / len(seed_vals))
    return vals


@pytest.mark.skipif(not POS_SUMMARY.exists(), reason="requires local runs/ artifacts")
def test_positional_slot_range_is_910_to_995() -> None:
    """Recompute the fixed-weight slot range from the raw summary: 91.0%-99.5%, not 94%-99.5%."""
    summary = json.loads(POS_SUMMARY.read_text(encoding="utf-8"))
    per_model = summary["exp_a_test_main"]["per_model"]
    all_vals: list[float] = []
    for keys in RECIPES_2SEED.values():
        all_vals.extend(_slot_rates(per_model, keys))
    lo, hi = min(all_vals), max(all_vals)
    assert lo == pytest.approx(0.910, abs=1e-9)
    assert hi == pytest.approx(0.995, abs=1e-9)
    # S2 slot 4 is the binding minimum.
    s2 = _slot_rates(per_model, RECIPES_2SEED["s2"])
    assert s2[-1] == pytest.approx(0.910, abs=1e-9)


@pytest.mark.skipif(not POS_SUMMARY.exists(), reason="requires local runs/ artifacts")
def test_action_weight_shares_recompute_from_train_summaries() -> None:
    """full_action w=8: 3000/30875 = 9.72% unweighted, 24000/51875 = 46.27% weighted."""
    import glob

    summaries = [
        json.loads(Path(p).read_text(encoding="utf-8"))
        for p in glob.glob(str(REPO_ROOT / "runs" / "v2_p2" / "**" / "train_summary.json"), recursive=True)
        if "full_action_w8" in p
    ]
    assert len(summaries) >= 5
    for d in summaries:
        assert d["action_loss_weight"] == 8.0
        assert d["total_supervised_tokens"] == 30875
        assert d["total_effective_weight_sum"] == pytest.approx(51875.0)
        action_tokens = (d["total_effective_weight_sum"] - d["total_supervised_tokens"]) / 7.0
        assert action_tokens == pytest.approx(3000.0)
        assert action_tokens / d["total_supervised_tokens"] == pytest.approx(0.0972, abs=1e-4)
        assert 8.0 * action_tokens / d["total_effective_weight_sum"] == pytest.approx(0.4627, abs=1e-4)
        assert 0.4655 <= d["mean_action_weight_share"] <= 0.4659


def test_positional_reports_carry_corrected_range() -> None:
    zh = POS_ZH.read_text(encoding="utf-8")
    en = POS_EN.read_text(encoding="utf-8")
    for text in (zh, en):
        assert "91.0%" in text or "91.0%–99.5%" in text
        # Superseded claim must be gone from the live prose (it may only appear
        # inside an explicit erratum note quoting the old value).
        assert "remain flat at `94%–99.5%`" not in text
        assert "通过率均在 94%–99.5%" not in text
    # Per-slot numbers for all four non-Original recipes must be present.
    for frag in ("92.0/91.5/92.0/91.0", "92.5/94.5/94.5/95.0", "97.5/99.5/98.5/97.5", "99.0/99.0/97.5/97.0"):
        assert frag in zh and frag in en


def test_weight_share_prose_corrected() -> None:
    zh = POS_ZH.read_text(encoding="utf-8")
    en = POS_EN.read_text(encoding="utf-8")
    assert "9.72%" in zh and "46.27%" in zh
    assert "9.72%" in en and "46.27%" in en
    assert "由约 8.5% 升至 42.5%" not in zh
    # The superseded numbers may only survive inside explicit erratum notes.
    for line in en.splitlines():
        if "~8.5% -> 42.5%" in line:
            assert "erratum" in line, "superseded weight-share numbers outside an erratum note"


def test_seed_sensitivity_distinguishes_scores_from_logits() -> None:
    zh = SEED_ZH.read_text(encoding="utf-8")
    en = SEED_EN.read_text(encoding="utf-8")
    for text in (zh, en):
        assert "gen.scores" in text
        assert "repetition_penalty" in text
        assert "1.1" in text and "1.05" in text
        # The old unqualified ULP claim must be gone.
        assert "BF16 单个 ULP 步长约为" not in text
        assert "the observed changes near 0.1136 are consistent" not in text