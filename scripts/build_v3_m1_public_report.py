"""Auto-render and byte-verify AUTO_TABLE blocks in reports/causal_interventions.md from reports/results_v3_m1_public.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_JSON_PATH = REPO_ROOT / "reports" / "results_v3_m1_public.json"
REPORT_MD_PATH = REPO_ROOT / "reports" / "causal_interventions.md"


def _fmt_pct(v: float | None) -> str:
    return "—" if v is None else f"{100.0 * v:.1f}%"


def _fmt_num(v: float | None, digits: int = 2, signed: bool = True) -> str:
    if v is None:
        return "—"
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def _fmt_ci(d: dict[str, Any]) -> str:
    return f"`{d['diff_b_minus_a']:+.2f} [{d['ci95_low']:+.2f}, {d['ci95_high']:+.2f}]`"


def render_m1_tables(pub: dict[str, Any]) -> dict[str, str]:
    core = pub["core_models"]

    # Table 1: M1.1 2x2 Factorial Decomposition (Paired vs Cross-Sample, Dev-selected ell*)
    t1 = [
        "| 模型 (`ell* / L`) | 队列 (`flip/stable/fail/other`) | 模式 | 位置主效应 (`95% CI`) | 动作主效应 (`95% CI`) | 交互效应 (`95% CI`) | 反向 `ma2←ma1` 退化 | `callable←ma2` 副作用退化 |",
        "|---|---|---|---|---|---|---:|---:|",
    ]
    for mkey in (
        "smix_orig_seed17",
        "smix_orig_seed42",
        "smix_balanced_seed17",
        "smix_posonly_seed17",
        "reverse_bias_seed17",
        "3b_smix_orig_seed17",
        "3b_smix_balanced_seed17",
    ):
        d = core[mkey]
        m1 = d["m1_1_2x2_factorial"]
        ell = m1["dev_peak_layer"]
        L = d["num_layers"]
        c = d["baseline_test_cohorts"]
        c_str = f"`{c['pos_flip']}/{c['stably_correct']}/{c['always_fail']}/{c['other_flip']}`"
        rev_deg = _fmt_pct(m1["reverse_ma2_from_ma1_at_peak"]["all"]["degradation_rate"])
        ca_deg = _fmt_pct(m1["callable_pos1_side_effects_at_peak"]["ma_p2"]["degradation_rate"])
        for mode_k, mode_zh in (("paired", "同题"), ("cross_sample", "跨样本")):
            fb = m1[mode_k]["peak_factorial_bootstrap"]
            t1.append(
                f"| `{mkey}` (`L{ell}/{L}`) | {c_str} | {mode_zh} | {_fmt_ci(fb['pos_main'])} | "
                f"{_fmt_ci(fb['act_main'])} | {_fmt_ci(fb['interaction'])} | `{rev_deg}` | `{ca_deg}` |"
            )

    # Table 2: M1.1 Cohort-Stratified Donor A/B/C/D Outcomes on 1.5B Original (seed17 & seed42, paired)
    t2 = [
        "| 模型 | Donor（固定 Recipient=`missing_arg(pos_1)`） | 全体通过率 | 全体净收益 / `ΔMargin` | `pos_flip` 恢复率 / `NormR` | `stably_correct` 退化率 | `always_fail` 恢复率 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    donor_labels = {
        "A": "`A: callable(pos_1)`",
        "B": "`B: callable(pos_2)`",
        "C": "`C: missing_arg(pos_1)` (恒等)",
        "D": "`D: missing_arg(pos_2)`",
    }
    for mkey in ("smix_orig_seed17", "smix_orig_seed42"):
        pbc = core[mkey]["m1_1_2x2_factorial"]["paired"]["peak_by_donor_and_cohort"]
        for dk in ("A", "B", "C", "D"):
            ca = pbc[dk]["all"]
            cf = pbc[dk]["pos_flip"]
            cs = pbc[dk]["stably_correct"]
            caf = pbc[dk]["always_fail"]
            t2.append(
                f"| `{mkey}` | {donor_labels[dk]} | `{_fmt_pct(ca['patched_acc'])}` | "
                f"`{_fmt_num(ca['net_gain'], 2)}` / `{_fmt_num(ca['delta_margin'], 2)}` | "
                f"`{_fmt_pct(cf['recovery_rate'])}` / `{_fmt_num(cf['normalized_restoration'], 3, signed=False)}` | "
                f"`{_fmt_pct(cs['degradation_rate'])}` | `{_fmt_pct(caf['recovery_rate'])}` |"
            )

    # Table 3: M1.2 Dev-Fit Low-Rank Subspace & Additive Steering on 1.5B Original (seed17 & seed42)
    t3 = [
        "| 模型 (`ell*`) | 方法（仅 Dev 拟合） | 正向全体 `ΔMargin` / 通过率 | `pos_flip` 恢复率 / `NormR` | `stably_correct` 退化率 | 反向全体 `ΔMargin` / 退化率 | `callable(pos_1)` 副作用退化率 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for mkey in ("smix_orig_seed17", "smix_orig_seed42"):
        m2 = core[mkey]["m1_2_subspace"]
        ell = m2["dev_peak_layer"]
        pf = m2["peak_forward_subspace"]
        pr = m2["peak_reverse_subspace"]
        for nm, label in (
            ("mean_diff_1d", "`mean_diff_1d` (`k=1`)"),
            ("centered_pca_pc1", "`centered_pca_pc1` (`k=1`)"),
            ("rank_k_uncentered_4", "`rank_k_uncentered` (`k=4`)"),
            ("rank_k_centered_4", "`rank_k_centered` (`k=4`)"),
            ("rank_k_centered_16", "`rank_k_centered` (`k=16`)"),
        ):
            fa, ff, fs = pf[nm]["all"], pf[nm]["pos_flip"], pf[nm]["stably_correct"]
            ra = pr[nm]["all"]
            t3.append(
                f"| `{mkey}` (`L{ell}`) | {label} | `{_fmt_num(fa['delta_margin'], 2)}` / `{_fmt_pct(fa['patched_acc'])}` | "
                f"`{_fmt_pct(ff['recovery_rate'])}` / `{_fmt_num(ff['normalized_restoration'], 3, signed=False)}` | "
                f"`{_fmt_pct(fs['degradation_rate'])}` | `{_fmt_num(ra['delta_margin'], 2)}` / `{_fmt_pct(ra['degradation_rate'])}` | — |"
            )
        rk1 = pf["random_orth_k"]["1"]["all"]
        rk32 = pf["random_orth_k"]["32"]["all"]
        t3.append(
            f"| `{mkey}` (`L{ell}`) | `random_orth_k=1` (10 组均值) | `{_fmt_num(rk1['delta_margin_mean'], 3)} ± {rk1['delta_margin_sd']:.3f}` | "
            f"`{_fmt_pct(pf['random_orth_k']['1']['pos_flip']['recovery_rate_mean'])}` / — | "
            f"`{_fmt_pct(pf['random_orth_k']['1']['stably_correct']['degradation_rate_mean'])}` | — | — |"
        )
        t3.append(
            f"| `{mkey}` (`L{ell}`) | `random_orth_k=32` (10 组均值) | `{_fmt_num(rk32['delta_margin_mean'], 3)} ± {rk32['delta_margin_sd']:.3f}` | "
            f"`{_fmt_pct(pf['random_orth_k']['32']['pos_flip']['recovery_rate_mean'])}` / — | "
            f"`{_fmt_pct(pf['random_orth_k']['32']['stably_correct']['degradation_rate_mean'])}` | — | — |"
        )
        st = m2["additive_1d_steering_at_peak"]
        for ak, albl in (("alpha_0.5", "Additive 1D Steering (`α=0.5`)"), ("alpha_1.0", "Additive 1D Steering (`α=1.0`)"), ("alpha_1.5", "Additive 1D Steering (`α=1.5`)")):
            fa, ff, fs = st["forward_ma_pos1"][ak]["all"], st["forward_ma_pos1"][ak]["pos_flip"], st["forward_ma_pos1"][ak]["stably_correct"]
            ra = st["reverse_ma_pos2"][ak]["all"]
            cs = st["side_effect_callable_pos1"][ak]
            t3.append(
                f"| `{mkey}` (`L{ell}`) | {albl} | `{_fmt_num(fa['delta_margin'], 2)}` / `{_fmt_pct(fa['patched_acc'])}` | "
                f"`{_fmt_pct(ff['recovery_rate'])}` / `{_fmt_num(ff['normalized_restoration'], 3, signed=False)}` | "
                f"`{_fmt_pct(fs['degradation_rate'])}` | `{_fmt_num(ra['delta_margin'], 2)}` / `{_fmt_pct(ra['degradation_rate'])}` | "
                f"`{_fmt_pct(cs['degradation_rate'])}` (`{_fmt_num(cs['delta_margin'], 2)}`) |"
            )

    # Table 4: M1.3 Component Activation Replacement (Total) vs True Path Patching (Direct & 1-hop)
    t4 = [
        "| 模型 | 364 组件 `Total vs Direct` Spearman `ρ` | Top-5 组件激活替换（Total Effect，含对应 Direct） | Top-5 真正 Path Patching（Direct-to-Logits，含对应 Total） | Top-3 Dev Sender 的最强 1-Hop 下游路径 |",
        "|---|---:|---|---|---|",
    ]
    for mkey in ("smix_orig_seed17", "smix_orig_seed42"):
        m3 = core[mkey]["m1_3_component_vs_path"]
        dm = m3["donor_missing_arg_pos2"]
        top_tot = "、".join(
            f"`{e['component']}` (`{e['total_all']:+.2f}` / dir `{e['direct_all']:+.2f}`)"
            for e in dm["top15_by_total"][:5]
        )
        top_dir = "、".join(
            f"`{e['component']}` (`{e['direct_all']:+.2f}` / tot `{e['total_all']:+.2f}`)"
            for e in dm["top15_by_direct"][:5]
        )
        top_1hop = "；".join(
            f"`{x['sender']}` → `{x['top5_downstream_1hop_paths'][0]['receiver']}` (`{x['top5_downstream_1hop_paths'][0]['delta_margin']:+.2f}`)"
            for x in m3["true_path_patching_1hop_top10_senders"][:3]
            if x["top5_downstream_1hop_paths"]
        )
        t4.append(
            f"| `{mkey}` | `{dm['spearman_total_vs_direct_all364']:.4f}` | {top_tot} | {top_dir} | {top_1hop} |"
        )

    # Table 5: M1.4 Balanced 5-Seed Layer Evolution (natgen_ortho_v3, all 5 seeds retained)
    t5 = [
        "| 种子 (`1.5B Balanced`) | `L0` (`pos_1`) | `L14` (`pos_1`) | `L20` (`pos_1`) | `L24` (`pos_1 / pos_2`) | `L28` 最终 (`pos_1 / pos_2`) | `L28` 差值 (`pos_1 − pos_2`) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sd in ("17", "42", "73", "101", "2026"):
        r4 = pub["m1_4_balanced_5seed_evolution"][sd]
        p1, p2 = r4["ortho_v3_pos1_ll_29"], r4["ortho_v3_pos2_ll_29"]
        lbl = f"**`{sd}`**" if sd == "2026" else f"`{sd}`"
        t5.append(
            f"| {lbl} | `{p1[0]:+.2f}` | `{p1[14]:+.2f}` | `{p1[20]:+.2f}` | "
            f"`{p1[24]:+.2f} / {p2[24]:+.2f}` | `{p1[28]:+.2f} / {p2[28]:+.2f}` | `{p1[28] - p2[28]:+.2f}` |"
        )

    return {
        "m1_1_factorial_summary": "\n".join(t1),
        "m1_1_cohort_donors": "\n".join(t2),
        "m1_2_subspace_and_steering": "\n".join(t3),
        "m1_3_component_vs_path": "\n".join(t4),
        "m1_4_balanced_5seed_ll": "\n".join(t5),
    }


def _replace_blocks(text: str, tables: dict[str, str]) -> str:
    out = text
    for name, content in tables.items():
        start = f"<!-- AUTO_TABLE:{name}:START -->"
        end = f"<!-- AUTO_TABLE:{name}:END -->"
        i = out.find(start)
        j = out.find(end)
        if i == -1 or j == -1 or j < i:
            raise ValueError(f"Missing AUTO_TABLE block markers for {name!r} in reports/causal_interventions.md")
        out = out[: i + len(start)] + "\n" + content + "\n" + out[j:]
    return out


def verify_v3_m1_report(root: Path) -> None:
    pub = json.loads((root / "reports" / "results_v3_m1_public.json").read_text(encoding="utf-8"))
    report_path = root / "reports" / "causal_interventions.md"
    current = report_path.read_text(encoding="utf-8")
    tables = render_m1_tables(pub)
    expected = _replace_blocks(current, tables)
    if current != expected:
        raise AssertionError(
            "reports/causal_interventions.md AUTO_TABLE blocks do not match reports/results_v3_m1_public.json; "
            "run scripts/build_v3_m1_public_report.py to regenerate."
        )
    print(f"[OK] Verified all {len(tables)} AUTO_TABLE blocks in reports/causal_interventions.md match public JSON.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render or verify AUTO_TABLE blocks in reports/causal_interventions.md.")
    parser.add_argument("--verify-report", action="store_true", help="Verify existing report matches public JSON.")
    args = parser.parse_args()
    if args.verify_report:
        verify_v3_m1_report(REPO_ROOT)
        return
    pub = json.loads(PUBLIC_JSON_PATH.read_text(encoding="utf-8"))
    current = REPORT_MD_PATH.read_text(encoding="utf-8")
    updated = _replace_blocks(current, render_m1_tables(pub))
    REPORT_MD_PATH.write_text(updated, encoding="utf-8", newline="\n")
    print(f"[OK] Updated {len(render_m1_tables(pub))} AUTO_TABLE blocks in {REPORT_MD_PATH}")


if __name__ == "__main__":
    main()
