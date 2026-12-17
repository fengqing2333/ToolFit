"""Unit, mathematical identity, counterfactual, and reproducibility tests for ToolFit v3.0-M1."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re

import numpy as np
import pytest
import torch
import torch.nn as nn

from toolfit.causal_subspace import (
    assign_cohorts,
    build_cross_sample_derangement,
    compute_2x2_factorial_effects,
    compute_dev_split_half_stability,
    fit_subspace_bases,
    project_subspace_patch,
    spearman_rank_corr,
    stratified_paired_cluster_bootstrap_continuous,
    summarize_cohort_intervention,
)
from toolfit.schema import load_samples_jsonl
from toolfit.stats import ClusterSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
M1_SUMMARY_PATH = REPO_ROOT / "runs" / "v3_m1_causal" / "v3_m1_summary.json"
M1_PUBLIC_PATH = REPO_ROOT / "reports" / "results_v3_m1_public.json"
M1_REPORT_PATH = REPO_ROOT / "reports" / "causal_interventions.md"

_PRIV_PAT = re.compile(
    r"(?<![A-Za-z0-9_])(?:PROJECT\.md|PLAN\.md)|启动提示词|EvalFlow|企业研发|求职|实习|简历|ecnu",
    re.IGNORECASE,
)
path_pat = re.compile(r"D:\\Projects|C:\\Users|D:/Projects|C:/Users")


def _load_script_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_subspace_full_rank_identity_exact() -> None:
    """When k = d_model, subspace projection replacement equals full residual replacement (< 1e-5)."""
    rng = np.random.default_rng(20261201)
    d = 32
    D = rng.standard_normal((64, d)) + 0.5
    bases = fit_subspace_bases(D, ranks=(1, 4, 16, d), n_random=3, seed=123)

    h_recip = rng.standard_normal(d)
    h_donor = rng.standard_normal(d)

    for key in ("rank_k_uncentered", "rank_k_centered"):
        U_full = bases[key][d]
        assert U_full.shape == (d, d)
        # Orthonormality check
        assert np.allclose(U_full.T @ U_full, np.eye(d), atol=1e-10)
        patched = project_subspace_patch(h_recip, h_donor, U_full)
        err = float(np.max(np.abs(patched - h_donor)))
        assert err < 1e-5, f"{key} full-rank error {err} >= 1e-5"

    # Random orthogonal full-rank basis must also satisfy exact identity
    U_rand = bases["random_orth_k"][d][0]
    patched_rand = project_subspace_patch(h_recip, h_donor, U_rand)
    assert float(np.max(np.abs(patched_rand - h_donor))) < 1e-5


def test_mean_diff_vs_centered_pca_separation() -> None:
    """Verify mean_diff_1d and centered_pca_pc1 separate orthogonal mean-shift vs variance axes."""
    rng = np.random.default_rng(20261202)
    n, d = 80, 16
    # Axis 0 carries pure constant mean shift (+10.0), Axis 1 carries large zero-mean variance (sd=5.0)
    D = rng.normal(0.0, 0.01, size=(n, d))
    D[:, 0] += 10.0
    v1 = rng.normal(0.0, 5.0, size=n)
    v1 -= v1.mean()
    D[:, 1] += v1

    bases = fit_subspace_bases(D, ranks=(1, 2, 4), n_random=2, seed=42)
    e0 = np.zeros(d)
    e0[0] = 1.0
    e1 = np.zeros(d)
    e1[1] = 1.0

    # mean_diff_1d aligns with axis 0; centered_pca_pc1 aligns with axis 1 (orthogonal!)
    assert abs(float(np.dot(bases["mean_diff_1d"], e0))) > 0.999
    assert abs(float(np.dot(bases["centered_pca_pc1"], e1))) > 0.999
    assert bases["mean_vs_pc1_abs_cos"] < 0.02

    stab = compute_dev_split_half_stability(D, n_splits=6, seed=7)
    assert stab["mean_diff_1d_cos_mean"] > 0.99
    assert stab["centered_pca_pc1_abs_cos_mean"] > 0.99


def test_2x2_factorial_decomposition_and_identity_control() -> None:
    """Verify exact 2x2 factorial arithmetic and zero-delta paired identity control."""
    # Synthetic ground truth: m = mu + alpha_pos * I(pos2) + beta_act * I(ma) + gamma * I(pos2 & ma)
    mu, alpha_pos, beta_act, gamma = 1.0, 2.0, 3.0, -1.5
    m_a = [mu] * 10
    m_b = [mu + alpha_pos] * 10
    m_c = [mu + beta_act] * 10
    m_d = [mu + alpha_pos + beta_act + gamma] * 10

    eff = compute_2x2_factorial_effects(m_a, m_b, m_c, m_d)
    assert np.mean(eff["simple_pos_in_callable"]) == pytest.approx(alpha_pos, abs=1e-10)
    assert np.mean(eff["simple_pos_in_missing_arg"]) == pytest.approx(alpha_pos + gamma, abs=1e-10)
    assert np.mean(eff["pos_main"]) == pytest.approx(alpha_pos + 0.5 * gamma, abs=1e-10)
    assert np.mean(eff["act_main"]) == pytest.approx(beta_act + 0.5 * gamma, abs=1e-10)
    assert np.mean(eff["interaction"]) == pytest.approx(gamma, abs=1e-10)

    # Paired identity control: C = recipient -> D - C == D - baseline, C - baseline == 0
    eff_zero = compute_2x2_factorial_effects(m_c, m_c, m_c, m_c)
    for k, vals in eff_zero.items():
        assert all(abs(v) < 1e-12 for v in vals), f"Expected 0 for {k}"


def test_synthetic_path_patching_direct_vs_total_effect_distinction() -> None:
    """Verify residual decomposition identity and non-trivial distinction between Total and Direct Path Patching."""
    torch.manual_seed(20261203)
    d = 8

    class Tiny2Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_a0 = nn.Linear(d, d, bias=False)
            self.w_m0 = nn.Linear(d, d, bias=False)
            self.w_a1 = nn.Linear(d, d, bias=False)
            self.w_m1 = nn.Linear(d, d, bias=False)
            self.head = nn.Linear(d, 2, bias=False)

        def run_all(self, h0: torch.Tensor) -> dict[str, torch.Tensor]:
            a0 = self.w_a0(h0)
            m0 = torch.relu(self.w_m0(h0 + a0))
            h1 = h0 + a0 + m0
            a1 = self.w_a1(h1)
            m1 = torch.relu(self.w_m1(h1 + a1))
            hf = h1 + a1 + m1
            return {"h0": h0, "a0": a0, "m0": m0, "h1": h1, "a1": a1, "m1": m1, "hf": hf, "logits": self.head(hf)}

    net = Tiny2Layer().eval()
    h_clean = torch.randn(d)
    h_donor = torch.randn(d)
    c = net.run_all(h_clean)
    dn = net.run_all(h_donor)

    # 1. Exact residual-stream sum identity
    sum_diffs = (dn["a0"] - c["a0"]) + (dn["m0"] - c["m0"]) + (dn["a1"] - c["a1"]) + (dn["m1"] - c["m1"])
    assert torch.allclose(sum_diffs, (dn["hf"] - c["hf"]) - (dn["h0"] - c["h0"]), atol=1e-5)

    # 2. Component Activation Replacement (Total Effect) for a0: propagates through m0, a1, m1
    delta_a0 = dn["a0"] - c["a0"]
    m0_tot = torch.relu(net.w_m0(c["h0"] + c["a0"] + delta_a0))
    h1_tot = c["h0"] + c["a0"] + delta_a0 + m0_tot
    a1_tot = net.w_a1(h1_tot)
    m1_tot = torch.relu(net.w_m1(h1_tot + a1_tot))
    hf_tot = h1_tot + a1_tot + m1_tot
    logits_total = net.head(hf_tot)

    # 3. True Path Patching Direct-to-Logits (a0 -> Unembed): holds m0, a1, m1 at clean
    logits_direct = net.head(c["hf"] + delta_a0)

    # 4. True Path Patching 1-hop (a0 -> a1 -> Unembed): holds m0, m1 and direct a0 edge at clean
    delta_a1_via_a0 = net.w_a1(c["h1"] + delta_a0) - c["a1"]
    logits_1hop = net.head(c["hf"] + delta_a1_via_a0)

    # Direct vs Total must genuinely differ when downstream nonlinear/linear paths exist
    assert not torch.allclose(logits_total, logits_direct, atol=1e-4)
    # Zero delta yields exact clean logits
    assert torch.allclose(net.head(c["hf"] + torch.zeros_like(delta_a0)), c["logits"], atol=1e-6)
    assert not torch.allclose(logits_1hop, c["logits"], atol=1e-4)


def test_dev_test_zero_overlap_and_cross_sample_derangement() -> None:
    """Verify Dev (40 groups) and Test (100 groups) have zero overlap, and cross-sample derangement separates domains."""
    dev_p1 = load_samples_jsonl(REPO_ROOT / "data" / "v2" / "m2_1_pos" / "dev_pos_1.jsonl")
    test_p1 = load_samples_jsonl(REPO_ROOT / "data" / "v2" / "m2_1_pos" / "test_main_pos_1.jsonl")

    dev_gids = {s.group_id for s in dev_p1}
    test_gids = {s.group_id for s in test_p1}
    assert len(dev_gids) == 40
    assert len(test_gids) == 100
    assert dev_gids.isdisjoint(test_gids), "Dev and Test group_ids must be 100% disjoint"

    test_ma = [s for s in test_p1 if s.condition == "missing_arg"]
    partner = build_cross_sample_derangement(test_ma)
    assert len(partner) == 100
    for i, j in enumerate(partner):
        assert i != j
        assert test_ma[i].domain != test_ma[j].domain
        assert test_ma[i].swap_block_id != test_ma[j].swap_block_id


def test_cohort_metrics_bootstrap_and_spearman() -> None:
    """Verify cohort assignment, recovery/degradation/net_gain, continuous bootstrap, and Spearman correlation."""
    p1 = [False, True, False, True]
    p2 = [True, True, False, False]
    cohorts = assign_cohorts(p1, p2)
    assert cohorts == {
        "all": [0, 1, 2, 3],
        "pos_flip": [0],
        "stably_correct": [1],
        "always_fail": [2],
        "other_flip": [3],
    }

    patched_ok = [True, False, False, True]
    s_all = summarize_cohort_intervention(
        cohorts["all"], p1, patched_ok, [-2.0, 2.0, -3.0, 1.0], [1.5, -0.5, -1.0, 1.2], target_margins=[3.0, 3.0, -1.0, -1.0]
    )
    assert s_all["recovery_rate"] == 0.5  # 1 of 2 baseline-fail recovered
    assert s_all["degradation_rate"] == 0.5  # 1 of 2 baseline-pass degraded
    assert s_all["net_gain"] == 0.0

    cspec = ClusterSpec(
        scheme="test",
        clusters=(("c1", "d1", ("u1", "u2")), ("c2", "d1", ("u3", "u4"))),
    )
    boot = stratified_paired_cluster_bootstrap_continuous(
        cspec, {"u1": 0.2, "u2": 0.4, "u3": 0.6, "u4": 0.8}, {"u1": 1.2, "u2": 1.4, "u3": 1.6, "u4": 1.8}, n_boot=500, seed=1
    )
    assert boot["diff_b_minus_a"] == pytest.approx(1.0, abs=1e-6)
    assert spearman_rank_corr([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0, abs=1e-6)
    assert spearman_rank_corr([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0, abs=1e-6)


def test_v3_m1_public_artifacts_privacy_and_consistency() -> None:
    """Pure-public check: verify M1 public JSON, auto-rendered report, and 4 SVGs are clean and consistent."""
    if not M1_PUBLIC_PATH.exists():
        pytest.skip("M1 public snapshot not yet generated")
    assert M1_REPORT_PATH.exists(), f"Missing {M1_REPORT_PATH}"

    pub_text = M1_PUBLIC_PATH.read_text(encoding="utf-8")
    rep_text = M1_REPORT_PATH.read_text(encoding="utf-8")
    for label, txt in (("results_v3_m1_public.json", pub_text), ("causal_interventions.md", rep_text)):
        assert not path_pat.search(txt), f"Absolute local path leaked into {label}"
        assert not _PRIV_PAT.search(txt), f"Private keyword leaked into {label}"

    pub = json.loads(pub_text)
    assert pub["all_balanced_seeds_retained"] == [17, 42, 73, 101, 2026]
    assert pub["dev_test_group_overlap"] == 0
    assert pub["kv_cache_equivalence"]["max_abs_diff"] < 0.15

    # Verify auto-rendered report tables match public JSON
    rep_mod = _load_script_module("build_v3_m1_public_report", "scripts/build_v3_m1_public_report.py")
    rep_mod.verify_v3_m1_report(REPO_ROOT)

    # Verify all 4 SVGs exist and are privacy-clean
    for fname in (
        "fig_v3_m1_1_2x2_factorial.svg",
        "fig_v3_m1_2_subspace_rank_k.svg",
        "fig_v3_m1_3_head_vs_path_patching.svg",
        "fig_v3_m1_4_seed2026_and_scale.svg",
    ):
        p = REPO_ROOT / "reports" / "figures" / fname
        assert p.exists(), f"Missing M1 SVG: {p}"
        stxt = p.read_text(encoding="utf-8")
        assert "<svg" in stxt and "</svg>" in stxt
        assert not path_pat.search(stxt)
        assert not _PRIV_PAT.search(stxt)


@pytest.mark.requires_runs
def test_v3_m1_summary_recomputes() -> None:
    """Verify M1 full and public summaries match raw runs/v3_m1_causal/ recomputation."""
    assert M1_SUMMARY_PATH.exists(), f"Missing {M1_SUMMARY_PATH}"
    mod = _load_script_module("run_v3_m1_causal_subspace", "scripts/run_v3_m1_causal_subspace.py")
    saved_full = json.loads(M1_SUMMARY_PATH.read_text(encoding="utf-8"))
    saved_pub = json.loads(M1_PUBLIC_PATH.read_text(encoding="utf-8"))
    actual_full, actual_pub = mod.run_m1_pipeline(REPO_ROOT, recompute_only=True)
    assert saved_full == actual_full
    assert saved_pub == actual_pub
