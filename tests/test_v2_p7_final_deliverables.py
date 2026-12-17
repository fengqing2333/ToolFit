"""Final release verification tests for ToolFit v2-P7 deliverables and privacy hygiene."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "reports" / "figures"
V2_REPORT = REPO_ROOT / "reports" / "positional_shortcuts.md"
LOCAL_GUIDE = REPO_ROOT / "docs" / "INTERVIEW_GUIDE.local.md"
MASTER_AUDIT = REPO_ROOT / "runs" / "v2_p7_master_audit.json"

EXPECTED_FIGURES: tuple[str, ...] = (
    "fig1_bias_strength_curve.svg",
    "fig2_data_repair_vs_weighted_loss.svg",
    "fig3_fixed_step_vs_fixed_epoch_scaling.svg",
    "fig4_scale_1.5b_vs_3b.svg",
    "fig5_mechanistic_logit_lens_and_patching.svg",
    "fig6_multiseed_and_natgen_v2.svg",
)


def test_all_six_v2_svg_figures_exist_valid_and_deterministic() -> None:
    """All 6 SVG figures exist, contain valid <svg> markup, and regenerate deterministically."""
    for fname in EXPECTED_FIGURES:
        p = FIG_DIR / fname
        assert p.exists(), f"Missing figure: {p}"
        content = p.read_text(encoding="utf-8")
        assert content.startswith("<svg ") and content.strip().endswith("</svg>")
        assert len(content) > 2000

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "generate_v2_figures", REPO_ROOT / "scripts" / "generate_v2_figures.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    before = {fname: (FIG_DIR / fname).read_bytes() for fname in EXPECTED_FIGURES}
    mod.generate_all_figures(REPO_ROOT)
    after = {fname: (FIG_DIR / fname).read_bytes() for fname in EXPECTED_FIGURES}
    assert before == after


def test_v2_report_structure_evidence_and_privacy_hygiene() -> None:
    """reports/positional_shortcuts.md exists, references all 6 figures, distinguishes interventions and limitations, and has zero private/path leaks."""
    assert V2_REPORT.exists()
    text = V2_REPORT.read_text(encoding="utf-8")

    # Epistemic classes & key sections
    for marker in (
        "固定权重，只移动目标工具",
        "只修复位置",
        "解释边界",
        "human_review_log.json",
        "scripts/recompute_all.py --verify",
        "Decision Margin",
        "Activation Patching",
        "test_natgen_v2",
    ):
        assert marker in text, f"Missing expected marker {marker!r} in reports/positional_shortcuts.md"

    for fname in EXPECTED_FIGURES:
        assert f"figures/{fname}" in text, f"Report missing figure link: figures/{fname}"

    # Strict privacy & absolute-path hygiene
    priv_pat = re.compile(r"PROJECT\.md|PLAN\.md|启动提示词|EvalFlow|企业研发|求职|实习|简历")
    path_pat = re.compile(r"D:\\Projects|C:\\Users|D:/Projects|C:/Users")
    assert not priv_pat.search(text), "Private keyword leaked into reports/positional_shortcuts.md"
    assert not path_pat.search(text), "Absolute local path leaked into reports/positional_shortcuts.md"


def test_local_interview_guide_is_gitignored() -> None:
    """docs/INTERVIEW_GUIDE.local.md must never be tracked in git or shipped in exported archives."""
    if not (REPO_ROOT / ".git").exists():
        assert not LOCAL_GUIDE.exists(), "Private local guide must not exist in exported public archive!"
        return
    proc = subprocess.run(
        ["git", "-c", f"safe.directory={REPO_ROOT.as_posix()}", "ls-files", "docs/INTERVIEW_GUIDE.local.md"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.stdout.strip() == "", "docs/INTERVIEW_GUIDE.local.md MUST NOT be tracked in git!"
    if LOCAL_GUIDE.exists():
        ig = subprocess.run(
            ["git", "-c", f"safe.directory={REPO_ROOT.as_posix()}", "check-ignore", "docs/INTERVIEW_GUIDE.local.md"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert ig.returncode == 0


@pytest.mark.requires_runs
def test_master_audit_if_present_all_11_stages_pass() -> None:
    """Confirm runs/v2_p7_master_audit.json passes all 11 stages and verifies 56 frozen files."""
    assert MASTER_AUDIT.exists(), f"Missing {MASTER_AUDIT}"
    audit = json.loads(MASTER_AUDIT.read_text(encoding="utf-8"))
    assert audit["all_stages_verified"] is True
    assert audit["num_stages_verified"] == 11
    assert audit["frozen_manifests"]["total_frozen_files_verified"] == 56
    assert audit["compute_telemetry"]["total_lora_train_runs"] == 111
