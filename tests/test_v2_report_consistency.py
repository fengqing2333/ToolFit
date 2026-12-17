"""Strict consistency tests between reports/results_v2_public.json, reports/positional_shortcuts.md, README.md, figures, and raw runs/."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_JSON = REPO_ROOT / "reports" / "results_v2_public.json"
V2_REPORT = REPO_ROOT / "reports" / "positional_shortcuts.md"
README = REPO_ROOT / "README.md"
FULL_NATGEN_PACKET = REPO_ROOT / "docs" / "natgen_v2_full_review_packet.md"


def _load_builder_mod():
    spec = importlib.util.spec_from_file_location(
        "build_v2_public_artifacts",
        REPO_ROOT / "scripts" / "build_v2_public_artifacts.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_public_snapshot_exists_and_passes_privacy_and_path_audit() -> None:
    """reports/results_v2_public.json exists and contains zero private keywords or absolute local paths."""
    assert PUBLIC_JSON.exists()
    raw = PUBLIC_JSON.read_text(encoding="utf-8")
    priv_pat = re.compile(r"PROJECT\.md|PLAN\.md|启动提示词|EvalFlow|企业研发|求职|实习|简历")
    path_pat = re.compile(r"D:\\Projects|C:\\Users|D:/Projects|C:/Users")
    assert not priv_pat.search(raw)
    assert not path_pat.search(raw)

    snap = json.loads(raw)
    assert snap["privacy_audited"] is True
    assert snap["release"] == "v2.0.0"
    assert snap["p6_multiseed_and_natgen"]["natgen_v2_review_status"] == "automated_audit_only_pending_human_review"


@pytest.mark.requires_runs
def test_public_snapshot_matches_raw_runs_when_present() -> None:
    """When local runs/ exist, reports/results_v2_public.json must match raw prediction JSONLs exactly."""
    mod = _load_builder_mod()
    saved = json.loads(PUBLIC_JSON.read_text(encoding="utf-8"))
    fresh = mod.build_public_snapshot_from_runs(REPO_ROOT)
    assert saved == fresh


def test_public_bootstraps_recompute_without_runs() -> None:
    """Headline paired cluster bootstrap CIs recompute cleanly from desensitized public pass matrices without runs/."""
    mod = _load_builder_mod()
    snap = json.loads(PUBLIC_JSON.read_text(encoding="utf-8"))
    verified = mod.verify_public_bootstraps(REPO_ROOT, snap)
    assert len(verified) == 13


def test_v2_report_auto_tables_exact_match_and_key_prose_numbers() -> None:
    """All 9 auto-rendered tables in reports/positional_shortcuts.md match results_v2_public.json byte-for-byte, and key audited numbers agree."""
    mod = _load_builder_mod()
    snap = json.loads(PUBLIC_JSON.read_text(encoding="utf-8"))
    tables = mod.render_all_auto_tables(snap)
    report_text = V2_REPORT.read_text(encoding="utf-8")
    expected = mod.inject_auto_tables(report_text, tables)
    assert report_text == expected, "reports/positional_shortcuts.md auto-tables are out of sync with results_v2_public.json"

    # Spot-check all P7.1 external-audit fixed numbers directly against snapshot
    by_base = {(r["scale"], r["config"]): r for r in snap["base_and_prompting"]}
    b3s = by_base[("3b", "base_strong")]
    assert b3s["format_valid_main"] == pytest.approx(0.9667, abs=1e-4)
    assert b3s["callable_strict_main"] == pytest.approx(0.38, abs=1e-4)
    assert b3s["missing_arg_strict_main"] == pytest.approx(0.22, abs=1e-4)
    assert b3s["missing_tool_strict_main"] == pytest.approx(0.98, abs=1e-4)
    assert b3s["fabricated_arg_rate_main"] == pytest.approx(0.03, abs=1e-4)
    assert b3s["natgen_v2_passed"] == 8 and b3s["natgen_v2_total"] == 72
    assert b3s["missing_arg_actions"]["unavailable"] == 65
    assert b3s["callable_actions"]["unavailable"] == 44

    b3_6 = by_base[("3b", "base_6shot")]
    assert b3_6["natgen_v2_passed"] == 1 and b3_6["natgen_v2_total"] == 72

    b15s = by_base[("1.5b", "base_strong")]
    assert b15s["fabricated_arg_rate_main"] == pytest.approx(0.68, abs=1e-4)

    sd3 = snap["p4_scale_3b"]["lora_3b_test_main_seed_stats"]
    assert sd3["smix_balanced"]["sd"] == pytest.approx(0.021213, abs=1e-4)
    assert sd3["smix_orig"]["sd"] == pytest.approx(0.0, abs=1e-6)
    assert snap["p6_multiseed_and_natgen"]["natgen_v2_3b_lora"]["smix_orig"]["mean_2seed"]["sd"] == pytest.approx(0.068731, abs=1e-4)

    mix_tag = snap["p6_multiseed_and_natgen"]["natgen_v2_challenge_tags"]["mixed_cn_en_id"]
    assert mix_tag["3b_balanced_seed17_passed"] == 23
    assert mix_tag["3b_balanced_seed42_passed"] == 17
    assert mix_tag["3b_balanced_2seed_pooled_passed"] == 40
    assert mix_tag["3b_balanced_2seed_pooled_total"] == 68

    # Check unrounded Balanced NatGen 5-seed SD (3.48608pp -> 3.49%)
    bal_ng = snap["p6_multiseed_and_natgen"]["core_5seed"]["smix_balanced"]
    assert bal_ng["natgen_v2_passed_counts"] == [49, 49, 52, 54, 48]
    assert bal_ng["natgen_v2_group_strict"]["mean"] == pytest.approx(0.700000, abs=1e-6)
    assert bal_ng["natgen_v2_group_strict"]["sd"] == pytest.approx(0.034861, abs=1e-5)

    # Check P1 moved_sample_count unit (0, 30, 60, 90, 120, 150, 150)
    assert [r["moved_sample_count"] for r in snap["p1_bias_curve"]] == [0, 30, 60, 90, 120, 150, 150]

    # Verify both Chinese default README.md and English README.en.md reflect audited numbers & cross-link cleanly
    readme_text = README.read_text(encoding="utf-8")
    readme_en_path = REPO_ROOT / "README.en.md"
    assert readme_en_path.exists(), "Missing English README.en.md"
    readme_en_text = readme_en_path.read_text(encoding="utf-8")
    assert "README.en.md" in readme_text and "README.md" in readme_en_text

    # Compare each recipe's three scores in order, not isolated numbers anywhere on the page.
    ortho = json.loads((PUBLIC_JSON.parent / "results_v3_m0_ortho_public.json").read_text(encoding="utf-8"))
    recipes = {
        "S1": "s1", "S2": "s2", "S-Mix-Original": "smix_orig",
        "S-Mix-PosOnly": "smix_posonly", "S-Mix-Balanced": "smix_balanced",
    }
    for label, key in recipes.items():
        core = snap["p6_multiseed_and_natgen"]["core_5seed"][key]
        scores = (
            core["test_main_group_strict"]["mean"],
            core["natgen_v2_group_strict"]["mean"],
            ortho["lora_1_5b_5seed_agg"][key]["overall_group_strict_pass_rate"]["mean"],
        )
        row = "| " + " | ".join([label, *(f"{score:.2%}" for score in scores)]) + " |"
        for page in (readme_text, readme_en_text):
            assert row in page.splitlines(), f"Missing or inaccurate README result: {row}"

    shared_tokens = ("results_v2_public.json", "results_v3_m0_ortho_public.json", "natgen_v2_full_review_packet.md",
                     "docs/REPRODUCIBILITY.md")
    for token in shared_tokens:
        assert token in readme_text, f"README.md missing audited token {token!r}"
        assert token in readme_en_text, f"README.en.md missing audited token {token!r}"

    # Verify standard open-source repository files exist
    for rel in ("LICENSE", "CHANGELOG.md", "CONTRIBUTING.md", "CITATION.cff", "docs/ROADMAP_V3.md", ".github/workflows/ci.yml"):
        assert (REPO_ROOT / rel).exists(), f"Missing standard OSS file: {rel}"


def test_full_72_group_natgen_review_packet_completeness() -> None:
    """docs/natgen_v2_full_review_packet.md covers all 72 groups, sizes 3/4/5, pending status, and confounding disclosure."""
    assert FULL_NATGEN_PACKET.exists()
    text = FULL_NATGEN_PACKET.read_text(encoding="utf-8")
    assert "automated_audit_only_pending_human_review" in text
    assert "Confounding Disclosure" in text
    for sz in ("table_size=3", "table_size=4", "table_size=5"):
        assert sz in text
    group_headers = re.findall(r"^### Group `(ngv2_blk_\d{3}_[ab])`", text, flags=re.MULTILINE)
    assert len(group_headers) == 72
    assert len(set(group_headers)) == 72


def test_zero_absolute_local_paths_across_all_tracked_files() -> None:
    """No tracked file (or exported public archive file) may contain absolute local paths."""
    if (REPO_ROOT / ".git").exists():
        files = subprocess.check_output(
            ["git", "-c", f"safe.directory={REPO_ROOT.as_posix()}", "ls-files"],
            cwd=str(REPO_ROOT),
            text=True,
        ).splitlines()
        candidates = [REPO_ROOT / f for f in files]
    else:
        skip_dirs = {".venv", ".cache", ".pytest_cache", "__pycache__", "runs", ".git"}
        candidates = [
            p
            for p in REPO_ROOT.rglob("*")
            if p.is_file() and not (set(p.relative_to(REPO_ROOT).parts) & skip_dirs)
        ]

    path_pat = re.compile(r"D:\\Projects|C:\\Users|D:/Projects|C:/Users")
    hits: list[tuple[str, int, str]] = []
    for p in candidates:
        if not p.exists() or p.suffix in (".jsonl", ".svg", ".png"):
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        for idx, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if path_pat.search(line) and not (rel.startswith("tests/") and "path_pat" in line):
                hits.append((rel, idx, line.strip()[:100]))
    assert hits == [], f"Absolute local paths found in public files: {hits}"
