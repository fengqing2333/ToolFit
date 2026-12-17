"""Pure-Python auto-table renderer and verifier for reports/generalization_evaluation.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_JSON_PATH = REPO_ROOT / "reports" / "results_v3_m0_ortho_public.json"
REPORT_PATH = REPO_ROOT / "reports" / "generalization_evaluation.md"


def _pct(x: float, digits: int = 1) -> str:
    return f"{x * 100.0:.{digits}f}%"


def _pct_sd(agg: dict[str, Any], digits: int = 2) -> str:
    return f"{agg['mean'] * 100.0:.{digits}f}% ± {agg['sd'] * 100.0:.{digits}f}%"


def _pp_ci(c: dict[str, Any]) -> str:
    return f"`{c['diff_b_minus_a'] * 100.0:+.2f} pp [{c['ci95_low'] * 100.0:+.2f}, {c['ci95_high'] * 100.0:+.2f}]`"


def render_v3_m0_auto_tables(pub: dict[str, Any]) -> dict[str, str]:
    """Deterministically render all 5 Markdown tables from reports/results_v3_m0_ortho_public.json."""
    # 1. Main summary table (34 models)
    t1 = [
        "| 模型 / 配方（种子数） | Overall | `size=3` | `size=4` | `size=5` | `pure_cn` | `pure_ascii` | `mixed_cn_en` | Unseen / Seen |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    base_labels = (
        ("base_1.5b_normal", "`base_1.5b_normal`"),
        ("base_1.5b_strong", "`base_1.5b_strong`"),
        ("base_1.5b_6shot", "`base_1.5b_6shot`"),
        ("base_3b_normal", "`base_3b_normal`"),
        ("base_3b_strong", "`base_3b_strong`"),
    )
    for key, label in base_labels:
        m = pub["base_models"][key]
        t1.append(
            f"| {label} | `{_pct(m['overall_group_strict_pass_rate'], 2)}` "
            f"| `{_pct(m['by_table_size']['3']['group_strict_pass_rate'])}` "
            f"| `{_pct(m['by_table_size']['4']['group_strict_pass_rate'])}` "
            f"| `{_pct(m['by_table_size']['5']['group_strict_pass_rate'])}` "
            f"| `{_pct(m['by_id_style']['pure_cn_id']['group_strict_pass_rate'])}` "
            f"| `{_pct(m['by_id_style']['pure_ascii_id']['group_strict_pass_rate'])}` "
            f"| `{_pct(m['by_id_style']['mixed_cn_en_id']['group_strict_pass_rate'])}` "
            f"| `{_pct(m['by_seen_vs_unseen']['unseen_domains']['group_strict_pass_rate'])} / {_pct(m['by_seen_vs_unseen']['seen_domains_paraphrased']['group_strict_pass_rate'])}` |"
        )
    lora_15_labels = (
        ("smix_orig", "`1.5B S-Mix-Original` (5 seeds)"),
        ("s2", "`1.5B S2` (5 seeds)"),
        ("smix_posonly", "`1.5B S-Mix-PosOnly` (5 seeds)"),
        ("s1", "`1.5B S1` (5 seeds)"),
        ("smix_balanced", "`1.5B S-Mix-Balanced` (5 seeds)"),
    )
    for key, label in lora_15_labels:
        m = pub["lora_1_5b_5seed_agg"][key]
        t1.append(
            f"| {label} | `{_pct_sd(m['overall_group_strict_pass_rate'])}` "
            f"| `{_pct(m['by_table_size']['3']['mean'])}` "
            f"| `{_pct(m['by_table_size']['4']['mean'])}` "
            f"| `{_pct(m['by_table_size']['5']['mean'])}` "
            f"| `{_pct(m['by_id_style']['pure_cn_id']['mean'])}` "
            f"| `{_pct(m['by_id_style']['pure_ascii_id']['mean'])}` "
            f"| `{_pct(m['by_id_style']['mixed_cn_en_id']['mean'])}` "
            f"| `{_pct(m['by_seen_vs_unseen']['unseen_domains']['mean'])} / {_pct(m['by_seen_vs_unseen']['seen_domains_paraphrased']['mean'])}` |"
        )
    lora_3b_labels = (
        ("smix_orig", "`3B S-Mix-Original` (2 seeds)"),
        ("smix_balanced", "`3B S-Mix-Balanced` (2 seeds)"),
    )
    for key, label in lora_3b_labels:
        m = pub["lora_3b_2seed_agg"][key]
        t1.append(
            f"| {label} | `{_pct_sd(m['overall_group_strict_pass_rate'])}` "
            f"| `{_pct(m['by_table_size']['3']['mean'])}` "
            f"| `{_pct(m['by_table_size']['4']['mean'])}` "
            f"| `{_pct(m['by_table_size']['5']['mean'])}` "
            f"| `{_pct(m['by_id_style']['pure_cn_id']['mean'])}` "
            f"| `{_pct(m['by_id_style']['pure_ascii_id']['mean'])}` "
            f"| `{_pct(m['by_id_style']['mixed_cn_en_id']['mean'])}` "
            f"| `{_pct(m['by_seen_vs_unseen']['unseen_domains']['mean'])} / {_pct(m['by_seen_vs_unseen']['seen_domains_paraphrased']['mean'])}` |"
        )

    # 2. Cross-model paired swap-block bootstraps (36 clusters / 72 units)
    t2 = [
        "| 跨模型对比（36 互换块 / 72 组，领域分层） | 差值与 95% CI | 0 是否在 CI 外 |",
        "|---|---|---|",
    ]
    cross_order = (
        ("ortho_v3_5seed_balanced_minus_orig", "`1.5B Balanced − Original` (5 seeds)"),
        ("ortho_v3_5seed_posonly_minus_orig", "`1.5B PosOnly − Original` (5 seeds)"),
        ("ortho_v3_5seed_balanced_minus_s1", "`1.5B Balanced − S1` (5 seeds)"),
        ("ortho_v3_5seed_balanced_minus_s2", "`1.5B Balanced − S2` (5 seeds)"),
        ("ortho_v3_5seed_s2_minus_s1", "`1.5B S2 − S1` (5 seeds)"),
        ("ortho_v3_2seed_3b_bal_minus_3b_orig", "`3B Balanced − 3B Original` (2 seeds)"),
        ("ortho_v3_2seed_3b_bal_minus_1.5b_bal", "`3B Balanced − 1.5B Balanced` (matched 2 seeds `17, 42`)"),
        ("ortho_v3_2seed_3b_orig_minus_1.5b_orig", "`3B Original − 1.5B Original` (matched 2 seeds `17, 42`)"),
    )
    for k, label in cross_order:
        c = pub["paired_bootstrap_contrasts"][k]
        sig = "是（严格非 0）" if (c["ci95_low"] > 0 or c["ci95_high"] < 0) else "否（CI 跨 0）"
        t2.append(f"| {label} | {_pp_ci(c)} | {sig} |")

    # 3. Complete within-model matched-unit marginals (ALL 5 models x ALL 6 contrasts)
    t3 = [
        "| 模型（匹配 12 单元 / 24 组） | `size 5−3` | `size 4−3` | `size 5−4` | `mixed − ascii` | `cn − ascii` | `mixed − cn` |",
        "|---|---|---|---|---|---|---|",
    ]
    model_order = (
        ("1.5b_smix_balanced_5seed", "`1.5B Balanced` (5 seeds)"),
        ("1.5b_smix_posonly_5seed", "`1.5B PosOnly` (5 seeds)"),
        ("1.5b_smix_orig_5seed", "`1.5B Original` (5 seeds)"),
        ("3b_smix_balanced_2seed", "`3B Balanced` (2 seeds)"),
        ("3b_smix_orig_2seed", "`3B Original` (2 seeds)"),
    )
    for k, label in model_order:
        d = pub["within_model_marginal_contrasts"][k]
        t3.append(
            f"| {label} | {_pp_ci(d['table_size_5_minus_3'])} "
            f"| {_pp_ci(d['table_size_4_minus_3'])} "
            f"| {_pp_ci(d['table_size_5_minus_4'])} "
            f"| {_pp_ci(d['id_style_mixed_minus_ascii'])} "
            f"| {_pp_ci(d['id_style_cn_minus_ascii'])} "
            f"| {_pp_ci(d['id_style_mixed_minus_cn'])} |"
        )

    # 4. Slot-controlled table_size sensitivity table
    t4 = [
        "| 模型 | `pos_1` (`sz 3/4/5`, `n=8/6/4`) | `non_pos_1` (`sz 3/4/5`, `n=16/18/20`) | `non_pos_1` (`5−3`) | 共同支持 `pos_1..3` (`sz 3/4/5`, `n=24/18/16`) | `pos_1..3` (`5−3`) |",
        "|---|---|---|---|---|---|",
    ]
    for k, label in model_order:
        s = pub["table_size_slot_sensitivity"][k]
        p1 = s["is_pos1"]
        np1 = s["non_pos1"]
        cs = s["common_support_pos1_to_3"]
        t4.append(
            f"| {label} "
            f"| `{_pct(p1['3']['mean'])} / {_pct(p1['4']['mean'])} / {_pct(p1['5']['mean'])}` "
            f"| `{_pct(np1['3']['mean'])} / {_pct(np1['4']['mean'])} / {_pct(np1['5']['mean'])}` "
            f"| `{np1['diff_5_minus_3'] * 100.0:+.2f} pp` "
            f"| `{_pct(cs['3']['mean'])} / {_pct(cs['4']['mean'])} / {_pct(cs['5']['mean'])}` "
            f"| `{cs['diff_5_minus_3'] * 100.0:+.2f} pp` |"
        )

    # 5. Mixed-ID geo-overlap prefix sensitivity table (24 vs 22 groups)
    t5 = [
        "| 模型 | 全部 24 组 `mixed_cn_en_id` | 剔除 `龙泉-PL63`/`开阳-TR81` 后 22 组 | 差值（22 组 − 24 组） | `龙泉-PL63` 通过种子 | `开阳-TR81` 通过种子 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, label in model_order:
        g = pub["mixed_id_geo_overlap_sensitivity"][k]
        lq = g["per_flagged_group"]["ortho3_blk_023_a"]
        ky = g["per_flagged_group"]["ortho3_blk_031_a"]
        t5.append(
            f"| {label} "
            f"| `{_pct_sd(g['all_24_mixed'])}` "
            f"| `{_pct_sd(g['excl_2_geo_overlap_22_mixed'])}` "
            f"| `{g['diff_excl_minus_all'] * 100.0:+.2f} pp` "
            f"| `{lq['passed_seeds']}/{lq['total_seeds']}` "
            f"| `{ky['passed_seeds']}/{ky['total_seeds']}` |"
        )

    return {
        "main_summary": "\n".join(t1),
        "cross_model_bootstraps": "\n".join(t2),
        "within_model_marginals": "\n".join(t3),
        "slot_sensitivity": "\n".join(t4),
        "mixed_id_geo_sensitivity": "\n".join(t5),
    }


def inject_v3_m0_auto_tables(report_text: str, tables: dict[str, str]) -> str:
    """Replace all <!-- AUTO_TABLE:<name>:START --> ... <!-- AUTO_TABLE:<name>:END --> blocks."""
    out = report_text
    for name, body in tables.items():
        pat = re.compile(
            rf"(<!-- AUTO_TABLE:{re.escape(name)}:START -->\r?\n)(.*?)(\r?\n<!-- AUTO_TABLE:{re.escape(name)}:END -->)",
            re.DOTALL,
        )
        if not pat.search(out):
            raise ValueError(f"Missing AUTO_TABLE block {name!r} in reports/generalization_evaluation.md")
        out = pat.sub(lambda m: f"{m.group(1)}{body}{m.group(3)}", out, count=1)
    return out


def verify_v3_m0_report(root: Path) -> None:
    """Assert every AUTO_TABLE in reports/generalization_evaluation.md matches results_v3_m0_ortho_public.json."""
    pub = json.loads((root / "reports" / "results_v3_m0_ortho_public.json").read_text(encoding="utf-8"))
    report_path = root / "reports" / "generalization_evaluation.md"
    current = report_path.read_text(encoding="utf-8")
    expected = inject_v3_m0_auto_tables(current, render_v3_m0_auto_tables(pub))
    if current != expected:
        raise AssertionError(
            "reports/generalization_evaluation.md AUTO_TABLE blocks are out of sync with "
            "reports/results_v3_m0_ortho_public.json; run scripts/build_v3_m0_public_report.py --update-report"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Update or verify v2.1-M0 execution report auto-tables")
    parser.add_argument("--update-report", action="store_true", help="Inject rendered auto-tables into report")
    parser.add_argument("--verify-report", action="store_true", help="Verify report auto-tables match public JSON")
    args = parser.parse_args()

    if args.update_report:
        pub = json.loads(PUBLIC_JSON_PATH.read_text(encoding="utf-8"))
        current = REPORT_PATH.read_text(encoding="utf-8")
        updated = inject_v3_m0_auto_tables(current, render_v3_m0_auto_tables(pub))
        REPORT_PATH.write_text(updated, encoding="utf-8", newline="\n")
        print(f"[OK] Updated 5 AUTO_TABLE blocks in {REPORT_PATH}")
        return

    if args.verify_report:
        verify_v3_m0_report(REPO_ROOT)
        print("[OK] Verified all 5 AUTO_TABLE blocks in reports/generalization_evaluation.md match public JSON.")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
