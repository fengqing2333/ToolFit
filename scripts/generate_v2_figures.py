"""Deterministic pure-Python SVG figure generator reading exclusively from reports/results_v2_public.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_JSON_PATH = REPO_ROOT / "reports" / "results_v2_public.json"

C_BLUE = "#2563eb"
C_RED = "#dc2626"
C_GREEN = "#16a34a"
C_ORANGE = "#ea580c"
C_PURPLE = "#7c3aed"
C_TEAL = "#0d9488"
C_GRAY = "#64748b"
C_DARK = "#1e293b"
C_GRID = "#e2e8f0"
C_BG = "#ffffff"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _svg_wrap(width: int, height: int, body: list[str], title: str) -> str:
    header = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f"  <title>{_esc(title)}</title>",
        "  <style>",
        '    text { font-family: "Segoe UI", "Microsoft YaHei", Arial, sans-serif; fill: #1e293b; }',
        "    .title { font-size: 16px; font-weight: 700; }",
        "    .subtitle { font-size: 11.5px; fill: #475569; }",
        "    .panel-title { font-size: 13px; font-weight: 700; }",
        "    .axis-label { font-size: 11px; font-weight: 600; fill: #334155; }",
        "    .tick { font-size: 10px; fill: #475569; }",
        "    .legend { font-size: 10.5px; }",
        "    .val { font-size: 9.5px; font-weight: 600; }",
        "  </style>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="{C_BG}" />',
    ]
    return "\n".join(header + body + ["</svg>", ""])


def _draw_grid_and_axes(
    body: list[str],
    x0: float,
    y0: float,
    w: float,
    h: float,
    y_min: float,
    y_max: float,
    y_ticks: Sequence[float],
    y_fmt: str = "{:.0f}%",
) -> None:
    body.append(f'  <rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" />')
    for yt in y_ticks:
        frac = (yt - y_min) / (y_max - y_min)
        yy = y0 + h * (1.0 - frac)
        stroke = "#94a3b8" if abs(yt) < 1e-9 else C_GRID
        dash = "" if abs(yt) < 1e-9 else ' stroke-dasharray="3,3"'
        body.append(f'  <line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0 + w:.1f}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"{dash} />')
        body.append(f'  <text x="{x0 - 7:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{_esc(y_fmt.format(yt))}</text>')
    body.append(f'  <line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0:.1f}" y2="{y0 + h:.1f}" stroke="{C_DARK}" stroke-width="1.2" />')
    body.append(f'  <line x1="{x0:.1f}" y1="{y0 + h:.1f}" x2="{x0 + w:.1f}" y2="{y0 + h:.1f}" stroke="{C_DARK}" stroke-width="1.2" />')


def _map_y(val: float, y0: float, h: float, y_min: float, y_max: float) -> float:
    return y0 + h * (1.0 - (val - y_min) / (y_max - y_min))


def build_fig1_bias_curve(snap: dict[str, Any]) -> str:
    rows = snap["p1_bias_curve"]
    labels = ["B-0\n(0/360)", "B-20\n(30)", "B-40\n(60)", "B-60\n(90)", "B-80\n(120)", "B-100\n(150)", "Rev\n(150)"]
    W, H = 980, 440
    body: list[str] = [
        '  <text x="490" y="26" text-anchor="middle" class="title">Figure 1: Positional Bias Strength Curve (P1: Bias-0..100 &amp; Reverse-Bias, 1.5B 2-Seed [17,42])</text>',
        '  <text x="490" y="44" text-anchor="middle" class="subtitle">Labels show moved_sample_count (of 360); pos_1 Decision Margin erodes monotonically (+5.90 -&gt; +4.02 -&gt; +2.19) before collapsing at B-80/100</text>',
    ]
    pos_specs = [
        ("pos_1", "Pos 1 (uncov in B-100)", C_RED),
        ("pos_2", "Pos 2 (cov in B-100)", C_BLUE),
        ("pos_3", "Pos 3 (uncov in B-100)", C_ORANGE),
        ("pos_4", "Pos 4 (cov in B-100)", C_TEAL),
    ]

    lx, ly, lw, lh = 65.0, 82.0, 400.0, 255.0
    body.append(f'  <text x="{lx + lw / 2:.1f}" y="70" text-anchor="middle" class="panel-title">(A) missing_arg Strict Accuracy by Target Slot (%)</text>')
    _draw_grid_and_axes(body, lx, ly, lw, lh, 0.0, 105.0, [0, 20, 40, 60, 80, 100], "{:.0f}%")
    xs = [lx + 24.0 + i * ((lw - 48.0) / (len(rows) - 1)) for i in range(len(rows))]
    sep_x = (xs[-2] + xs[-1]) / 2.0
    body.append(f'  <line x1="{sep_x:.1f}" y1="{ly:.1f}" x2="{sep_x:.1f}" y2="{ly + lh:.1f}" stroke="#94a3b8" stroke-dasharray="4,4" />')

    for pk, _, col in pos_specs:
        pts = [(xs[i], _map_y(rows[i]["pos_missing_arg_strict"][pk] * 100.0, ly, lh, 0.0, 105.0)) for i in range(len(rows))]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts[:-1])
        body.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.2" points="{poly}" />')
        body.append(f'  <line x1="{pts[-2][0]:.1f}" y1="{pts[-2][1]:.1f}" x2="{pts[-1][0]:.1f}" y2="{pts[-1][1]:.1f}" stroke="{col}" stroke-width="1.4" stroke-dasharray="3,3" />')
        for x, y in pts:
            body.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{col}" stroke="#fff" stroke-width="1" />')
    for i, lab in enumerate(labels):
        for li, part in enumerate(lab.split("\n")):
            body.append(f'  <text x="{xs[i]:.1f}" y="{ly + lh + 14 + li * 12:.1f}" text-anchor="middle" class="tick">{_esc(part)}</text>')
    body.append(f'  <text x="{lx + lw / 2:.1f}" y="{ly + lh + 42:.1f}" text-anchor="middle" class="axis-label">Bias Level (moved_sample_count of 360)</text>')

    rx, ry, rw, rh = 540.0, 82.0, 400.0, 255.0
    body.append(f'  <text x="{rx + rw / 2:.1f}" y="70" text-anchor="middle" class="panel-title">(B) Teacher-Forced Decision Margin: log P(clarify) - log P(call)</text>')
    _draw_grid_and_axes(body, rx, ry, rw, rh, -4.0, 8.0, [-4, -2, 0, 2, 4, 6, 8], "{:+.0f}")
    rxs = [rx + 24.0 + i * ((rw - 48.0) / (len(rows) - 1)) for i in range(len(rows))]
    rsep_x = (rxs[-2] + rxs[-1]) / 2.0
    body.append(f'  <line x1="{rsep_x:.1f}" y1="{ry:.1f}" x2="{rsep_x:.1f}" y2="{ry + rh:.1f}" stroke="#94a3b8" stroke-dasharray="4,4" />')
    for pk, _, col in pos_specs:
        pts = [(rxs[i], _map_y(rows[i]["margin_seq_by_pos"][pk], ry, rh, -4.0, 8.0)) for i in range(len(rows))]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts[:-1])
        body.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.2" points="{poly}" />')
        body.append(f'  <line x1="{pts[-2][0]:.1f}" y1="{pts[-2][1]:.1f}" x2="{pts[-1][0]:.1f}" y2="{pts[-1][1]:.1f}" stroke="{col}" stroke-width="1.4" stroke-dasharray="3,3" />')
        for x, y in pts:
            body.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{col}" stroke="#fff" stroke-width="1" />')
    for i, lab in enumerate(labels):
        for li, part in enumerate(lab.split("\n")):
            body.append(f'  <text x="{rxs[i]:.1f}" y="{ry + rh + 14 + li * 12:.1f}" text-anchor="middle" class="tick">{_esc(part)}</text>')
    body.append(f'  <text x="{rx + rw / 2:.1f}" y="{ry + rh + 42:.1f}" text-anchor="middle" class="axis-label">Bias Level (moved_sample_count of 360)</text>')

    leg_x = 120.0
    for _, lname, col in pos_specs:
        body.append(f'  <line x1="{leg_x:.1f}" y1="418" x2="{leg_x + 22:.1f}" y2="418" stroke="{col}" stroke-width="2.6" />')
        body.append(f'  <circle cx="{leg_x + 11:.1f}" cy="418" r="3.5" fill="{col}" />')
        body.append(f'  <text x="{leg_x + 28:.1f}" y="422" class="legend">{_esc(lname)}</text>')
        leg_x += 205.0

    return _svg_wrap(W, H, body, "ToolFit v2-P1 Positional Bias Strength Curve")


def build_fig2_weighted_loss(snap: dict[str, Any]) -> str:
    by_key = {(r["dataset"], r["method"]): r for r in snap["p2_weighted_loss_2seed"]["interaction_table"]}
    datasets = [("smix_orig", "S-Mix-Original\n(Biased)"), ("smix_posonly", "S-Mix-PosOnly\n(Pos Repaired)"), ("smix_balanced", "S-Mix-Balanced\n(Stratified Clean)")]
    methods = [("uniform_w1", "Uniform SFT (w=1)", C_BLUE), ("first_divergent_w2", "First-Divergent (w=2)", C_ORANGE), ("full_action_w8", "Full-Action (w=8)", C_PURPLE)]

    W, H = 900, 420
    body: list[str] = [
        '  <text x="450" y="26" text-anchor="middle" class="title">Figure 2: Data Repair vs. Action-Weighted SFT Loss Interaction (P2, 1.5B 2-Seed [17,42])</text>',
        '  <text x="450" y="44" text-anchor="middle" class="subtitle">Loss weighting partially helps biased data (+13.0pp 2-seed; +8.0pp 3-seed) but trails plain data repair by 17-20pp</text>',
    ]
    x0, y0, w, h = 70.0, 74.0, 790.0, 265.0
    _draw_grid_and_axes(body, x0, y0, w, h, 0.0, 105.0, [0, 20, 40, 60, 80, 100], "{:.0f}%")

    grp_w = w / len(datasets)
    bar_w = 54.0
    gap = 12.0
    for gi, (dkey, dlabel) in enumerate(datasets):
        cx = x0 + grp_w * (gi + 0.5)
        start_x = cx - (3 * bar_w + 2 * gap) / 2.0
        for mi, (mkey, _, col) in enumerate(methods):
            val = by_key[(dkey, mkey)]["test_main_group_strict"] * 100.0
            bx = start_x + mi * (bar_w + gap)
            by = _map_y(val, y0, h, 0.0, 105.0)
            bh = (y0 + h) - by
            body.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{col}" rx="3" opacity="0.9" />')
            body.append(f'  <text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" class="val">{val:.1f}%</text>')
        for li, part in enumerate(dlabel.split("\n")):
            body.append(f'  <text x="{cx:.1f}" y="{y0 + h + 18 + li * 14:.1f}" text-anchor="middle" class="axis-label">{_esc(part)}</text>')

    lx = 185.0
    for _, mlabel, col in methods:
        body.append(f'  <rect x="{lx:.1f}" y="388" width="14" height="12" fill="{col}" rx="2" />')
        body.append(f'  <text x="{lx + 20:.1f}" y="398" class="legend">{_esc(mlabel)}</text>')
        lx += 195.0

    return _svg_wrap(W, H, body, "ToolFit v2-P2 Data Repair vs Action-Weighted SFT Loss")


def build_fig3_scaling(snap: dict[str, Any]) -> str:
    by_key = {(r["regime"], r["scale_n"], r["recipe"]): r["test_main_group_strict"] * 100.0 for r in snap["p3_scaling"]["scaling_table"]}
    scales = [120, 240, 360]
    recipes = [("s1", "S1 (3-req/unit)", C_BLUE), ("s2", "S2 (1-req/unit)", C_RED), ("smix_balanced", "S-Mix-Balanced", C_GREEN)]

    W, H = 960, 420
    body: list[str] = [
        '  <text x="480" y="26" text-anchor="middle" class="title">Figure 3: Deconfounded Data Scaling — Fixed 5 Epochs vs. Fixed 150 Steps (P3, 1.5B 2-Seed [17,42])</text>',
        '  <text x="480" y="44" text-anchor="middle" class="subtitle">Fixing optimizer steps separates coverage (+16.3pp) from repetition (+53.5pp at N=120) and reveals S2 +25.0pp low-data advantage</text>',
    ]
    panels = [
        ("fixed_5epochs", "(A) Fixed 5 Epochs (50 / 100 / 150 steps)", 65.0),
        ("fixed_150steps", "(B) Fixed 150 Steps (15 / 7.5 / 5 epochs)", 535.0),
    ]
    pw, ph, py = 385.0, 255.0, 82.0
    for reg, ptitle, px in panels:
        body.append(f'  <text x="{px + pw / 2:.1f}" y="70" text-anchor="middle" class="panel-title">{_esc(ptitle)}</text>')
        _draw_grid_and_axes(body, px, py, pw, ph, 0.0, 105.0, [0, 20, 40, 60, 80, 100], "{:.0f}%")
        xs = [px + 55.0 + i * ((pw - 110.0) / 2.0) for i in range(3)]
        for rkey, _, col in recipes:
            pts = [(xs[i], _map_y(by_key[(reg, scales[i], rkey)], py, ph, 0.0, 105.0)) for i in range(3)]
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            body.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.5" points="{poly}" />')
            for i, (x, y) in enumerate(pts):
                val = by_key[(reg, scales[i], rkey)]
                body.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{col}" stroke="#fff" stroke-width="1.2" />')
                dy = -9 if rkey != "s1" or i != 0 else 14
                body.append(f'  <text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" class="val" style="fill:{col}">{val:.1f}%</text>')
        for i, n in enumerate(scales):
            body.append(f'  <text x="{xs[i]:.1f}" y="{py + ph + 17:.1f}" text-anchor="middle" class="tick">N={n}</text>')
        body.append(f'  <text x="{px + pw / 2:.1f}" y="{py + ph + 35:.1f}" text-anchor="middle" class="axis-label">Training Samples (Balanced Nested Units)</text>')

    lx = 240.0
    for _, rlab, col in recipes:
        body.append(f'  <line x1="{lx:.1f}" y1="398" x2="{lx + 24:.1f}" y2="398" stroke="{col}" stroke-width="2.8" />')
        body.append(f'  <circle cx="{lx + 12:.1f}" cy="398" r="3.8" fill="{col}" />')
        body.append(f'  <text x="{lx + 30:.1f}" y="402" class="legend">{_esc(rlab)}</text>')
        lx += 180.0

    return _svg_wrap(W, H, body, "ToolFit v2-P3 Fixed-Step vs Fixed-Epoch Scaling")


def build_fig4_scale_3b(snap: dict[str, Any]) -> str:
    by_cs = {(r["config"], r["scale"]): r for r in snap["p4_scale_3b"]["scale_comparison_table"]}
    cfgs = [
        ("base_normal", "Base\nNormal"),
        ("base_strong", "Base\nStrong"),
        ("base_6shot", "Base\n6-shot"),
        ("lora_smix_orig", "LoRA\nOrig"),
        ("lora_smix_posonly", "LoRA\nPosOnly"),
        ("lora_smix_balanced", "LoRA\nBalanced"),
    ]

    W, H = 980, 430
    body: list[str] = [
        '  <text x="490" y="26" text-anchor="middle" class="title">Figure 4: Model Scale Comparison — Qwen2.5-1.5B vs. 3B-Instruct (P4, Matched 2-Seed [17,42])</text>',
        '  <text x="490" y="44" text-anchor="middle" class="subtitle">1.5B Balanced (92.5%) beats 3B Strong (9.0%, over-refusal) by +83.5pp; 3B Orig resists collapse (95.0%) yet shows -2.12 logit pos_1 erosion</text>',
    ]

    lx, ly, lw, lh = 60.0, 82.0, 520.0, 255.0
    body.append(f'  <text x="{lx + lw / 2:.1f}" y="70" text-anchor="middle" class="panel-title">(A) test_main Strict Group Pass Rate (%)</text>')
    _draw_grid_and_axes(body, lx, ly, lw, lh, 0.0, 105.0, [0, 20, 40, 60, 80, 100], "{:.0f}%")
    gw = lw / len(cfgs)
    bw = 26.0
    for i, (ck, clab) in enumerate(cfgs):
        cx = lx + gw * (i + 0.5)
        for si, (sc, col) in enumerate((("1.5b", C_BLUE), ("3b", C_TEAL))):
            val = by_cs[(ck, sc)]["test_main_group_strict"] * 100.0
            bx = cx - bw - 2 if si == 0 else cx + 2
            by = _map_y(val, ly, lh, 0.0, 105.0)
            bh = (ly + lh) - by
            body.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(bh, 1.0):.1f}" fill="{col}" rx="2" />')
            body.append(f'  <text x="{bx + bw / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" class="val">{val:.1f}</text>')
        for li, part in enumerate(clab.split("\n")):
            body.append(f'  <text x="{cx:.1f}" y="{ly + lh + 15 + li * 12:.1f}" text-anchor="middle" class="tick">{_esc(part)}</text>')

    rx, ry, rw, rh = 635.0, 82.0, 310.0, 255.0
    body.append(f'  <text x="{rx + rw / 2:.1f}" y="70" text-anchor="middle" class="panel-title">(B) pos_1 Decision Margin (Logits)</text>')
    _draw_grid_and_axes(body, rx, ry, rw, rh, -5.0, 12.0, [-4, -2, 0, 2, 4, 6, 8, 10, 12], "{:+.0f}")
    mcfgs = [("lora_smix_orig", "Orig"), ("lora_smix_posonly", "PosOnly"), ("lora_smix_balanced", "Balanced")]
    mgw = rw / 3.0
    mbw = 32.0
    y_zero = _map_y(0.0, ry, rh, -5.0, 12.0)
    for i, (ck, clab) in enumerate(mcfgs):
        cx = rx + mgw * (i + 0.5)
        for si, (sc, col) in enumerate((("1.5b", C_BLUE), ("3b", C_TEAL))):
            val = float(by_cs[(ck, sc)]["margin_pos_1"])
            bx = cx - mbw - 3 if si == 0 else cx + 3
            yv = _map_y(val, ry, rh, -5.0, 12.0)
            top = min(yv, y_zero)
            bh = abs(yv - y_zero)
            body.append(f'  <rect x="{bx:.1f}" y="{top:.1f}" width="{mbw:.1f}" height="{bh:.1f}" fill="{col}" rx="2" />')
            ty = top - 5 if val >= 0 else top + bh + 12
            body.append(f'  <text x="{bx + mbw / 2:.1f}" y="{ty:.1f}" text-anchor="middle" class="val">{val:+.2f}</text>')
        body.append(f'  <text x="{cx:.1f}" y="{ry + rh + 16:.1f}" text-anchor="middle" class="axis-label">{clab}</text>')

    body.append(f'  <rect x="190" y="394" width="14" height="12" fill="{C_BLUE}" rx="2" />')
    body.append('  <text x="210" y="404" class="legend">Qwen2.5-1.5B-Instruct (4,530 MiB peak VRAM, ~538s/run)</text>')
    body.append(f'  <rect x="555" y="394" width="14" height="12" fill="{C_TEAL}" rx="2" />')
    body.append('  <text x="575" y="404" class="legend">Qwen2.5-3B-Instruct (7,043 MiB peak VRAM, ~845s/run)</text>')

    return _svg_wrap(W, H, body, "ToolFit v2-P4 Model Scale Comparison 1.5B vs 3B")


def build_fig5_mech_interp(snap: dict[str, Any]) -> str:
    ll = snap["p5_mechanistic"]["logit_lens"]
    ap17 = snap["p5_mechanistic"]["activation_patching"]["smix_orig_seed17"]["conditions"]
    ap_bal = snap["p5_mechanistic"]["activation_patching"]["smix_balanced_seed17"]["conditions"]

    W, H = 980, 435
    body: list[str] = [
        '  <text x="490" y="26" text-anchor="middle" class="title">Figure 5: Exploratory Mechanistic Probing — Logit Lens &amp; Full-Residual Activation Patching (P5)</text>',
        '  <text x="490" y="44" text-anchor="middle" class="subtitle">Logit Lens diverges at L19-L24 (-9.54 logits); full-residual patching reaches ~102% normalized margin restoration (cross-sample may inject action preference)</text>',
    ]

    lx, ly, lw, lh = 65.0, 82.0, 405.0, 255.0
    body.append(f'  <text x="{lx + lw / 2:.1f}" y="70" text-anchor="middle" class="panel-title">(A) Logit Lens Readout Gap: pos_1 - pos_2 (Logits)</text>')
    _draw_grid_and_axes(body, lx, ly, lw, lh, -11.0, 2.0, [-10, -8, -6, -4, -2, 0, 2], "{:+.0f}")
    x_l19 = lx + 12.0 + (19 / 28.0) * (lw - 24.0)
    x_l24 = lx + 12.0 + (24 / 28.0) * (lw - 24.0)
    body.append(f'  <rect x="{x_l19:.1f}" y="{ly:.1f}" width="{x_l24 - x_l19:.1f}" height="{lh:.1f}" fill="#fee2e2" opacity="0.55" />')
    body.append(f'  <text x="{(x_l19 + x_l24) / 2:.1f}" y="{ly + 14:.1f}" text-anchor="middle" class="tick" style="fill:{C_RED}">L19-L24</text>')

    ll_specs = [
        ("smix_orig_mean", "S-Mix-Original", C_RED),
        ("smix_posonly_mean", "S-Mix-PosOnly", C_ORANGE),
        ("smix_balanced_mean", "S-Mix-Balanced", C_GREEN),
        ("base_1.5b", "Base 1.5B", C_GRAY),
    ]
    for rk, _, col in ll_specs:
        layers = ll[rk]["layers"]
        diffs = ll[rk]["diff_pos1_minus_pos2_mean"]
        pts = [(lx + 12.0 + (layers[i] / 28.0) * (lw - 24.0), _map_y(diffs[i], ly, lh, -11.0, 2.0)) for i in range(len(layers))]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        sw = "2.6" if rk == "smix_orig_mean" else "1.8"
        body.append(f'  <polyline fill="none" stroke="{col}" stroke-width="{sw}" points="{poly}" />')
    for tick_l in (0, 7, 14, 21, 28):
        tx = lx + 12.0 + (tick_l / 28.0) * (lw - 24.0)
        body.append(f'  <text x="{tx:.1f}" y="{ly + lh + 16:.1f}" text-anchor="middle" class="tick">L{tick_l}</text>')
    body.append(f'  <text x="{lx + lw / 2:.1f}" y="{ly + lh + 34:.1f}" text-anchor="middle" class="axis-label">Transformer Layer (0=Emb, 28=Final)</text>')

    rx, ry, rw, rh = 540.0, 82.0, 405.0, 255.0
    body.append(f'  <text x="{rx + rw / 2:.1f}" y="70" text-anchor="middle" class="panel-title">(B) Full-Residual Normalized Margin Restoration (%, s17)</text>')
    ap_specs = [
        (ap17["paired_pos2_patch"]["per_layer"], "Orig: Paired pos2-&gt;pos1", C_RED, ""),
        (ap17["cross_sample_pos2_control"]["per_layer"], "Orig: Cross-sample pos2", C_PURPLE, ' stroke-dasharray="5,3"'),
        (ap17["random_norm_matched_control"]["per_layer"], "Orig: Random norm-matched", C_GRAY, ' stroke-dasharray="2,2"'),
        (ap_bal["cross_sample_pos2_control"]["per_layer"], "Balanced: Cross-sample", C_GREEN, ""),
    ]
    # Data-driven lower bound + matching negative ticks: the old fixed -10% let
    # control-condition values as low as ~-32% render outside the panel (no SVG clipping),
    # crossing the tick labels; adding negative 25%-step ticks keeps the lower band readable.
    ap_min_pct = min(r["restoration_mean"] for rows, _, _, _ in ap_specs for r in rows) * 100.0
    y_min_b = min(-10.0, (int(ap_min_pct // 5) - 1) * 5.0)
    neg_ticks = [t for t in range(-25, int(y_min_b) - 1, -25) if t >= y_min_b]
    y_ticks_b = sorted(neg_ticks) + [0, 25, 50, 75, 100]
    _draw_grid_and_axes(body, rx, ry, rw, rh, y_min_b, 115.0, y_ticks_b, "{:.0f}%")
    for rows, _, col, dash in ap_specs:
        pts = [(rx + 12.0 + (r["layer"] / 27.0) * (rw - 24.0), _map_y(r["restoration_mean"] * 100.0, ry, rh, y_min_b, 115.0)) for r in rows]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        body.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.2"{dash} points="{poly}" />')
    for tick_l in (0, 6, 12, 18, 24, 27):
        tx = rx + 12.0 + (tick_l / 27.0) * (rw - 24.0)
        body.append(f'  <text x="{tx:.1f}" y="{ry + rh + 16:.1f}" text-anchor="middle" class="tick">L{tick_l}</text>')
    body.append(f'  <text x="{rx + rw / 2:.1f}" y="{ry + rh + 34:.1f}" text-anchor="middle" class="axis-label">Patched Residual Layer (L0..L27)</text>')

    lx0 = 65.0
    for _, lname, col in ll_specs:
        body.append(f'  <line x1="{lx0:.1f}" y1="406" x2="{lx0 + 18:.1f}" y2="406" stroke="{col}" stroke-width="2.5" />')
        body.append(f'  <text x="{lx0 + 23:.1f}" y="410" class="legend">{_esc(lname)}</text>')
        lx0 += 105.0
    rx0 = 515.0
    for idx, (_, lname, col, dash) in enumerate(ap_specs):
        row_y = 398 if idx < 2 else 416
        col_x = rx0 + (idx % 2) * 215.0
        body.append(f'  <line x1="{col_x:.1f}" y1="{row_y}" x2="{col_x + 20:.1f}" y2="{row_y}" stroke="{col}" stroke-width="2.2"{dash} />')
        body.append(f'  <text x="{col_x + 26:.1f}" y="{row_y + 4}" class="legend">{lname}</text>')

    return _svg_wrap(W, H, body, "ToolFit v2-P5 Exploratory Mechanistic Probing")


def build_fig6_multiseed_natgen(snap: dict[str, Any]) -> str:
    c5 = snap["p6_multiseed_and_natgen"]["core_5seed"]
    b3_main = snap["p4_scale_3b"]["lora_3b_test_main_seed_stats"]["smix_balanced"]
    b3_ng = snap["p6_multiseed_and_natgen"]["natgen_v2_3b_lora"]["smix_balanced"]["mean_2seed"]
    tag_sum = snap["p6_multiseed_and_natgen"]["natgen_v2_challenge_tags"]

    W, H = 980, 435
    body: list[str] = [
        '  <text x="490" y="26" text-anchor="middle" class="title">Figure 6: Multi-Seed Sensitivity &amp; Blind Natural-Language Generalization (P6: test_natgen_v2, 72 Groups)</text>',
        '  <text x="490" y="44" text-anchor="middle" class="subtitle">Data repair holds across 5 seeds (+31.4pp test_main, +32.8pp NatGen-v2); 3B Balanced reaches 79.9% (mixed CN-EN ID 58.8% = 40/68)</text>',
    ]

    lx, ly, lw, lh = 60.0, 82.0, 455.0, 255.0
    body.append(f'  <text x="{lx + lw / 2:.1f}" y="70" text-anchor="middle" class="panel-title">(A) Mean +/- 1 SD: test_main vs. Blind test_natgen_v2</text>')
    _draw_grid_and_axes(body, lx, ly, lw, lh, 0.0, 105.0, [0, 20, 40, 60, 80, 100], "{:.0f}%")
    items = [
        ("S1", c5["s1"]["test_main_group_strict"], c5["s1"]["natgen_v2_group_strict"]),
        ("S2", c5["s2"]["test_main_group_strict"], c5["s2"]["natgen_v2_group_strict"]),
        ("Orig", c5["smix_orig"]["test_main_group_strict"], c5["smix_orig"]["natgen_v2_group_strict"]),
        ("PosOnly", c5["smix_posonly"]["test_main_group_strict"], c5["smix_posonly"]["natgen_v2_group_strict"]),
        ("Bal\n1.5B", c5["smix_balanced"]["test_main_group_strict"], c5["smix_balanced"]["natgen_v2_group_strict"]),
        ("Bal\n3B*", {"mean": b3_main["mean"], "sd": b3_main["sd"]}, b3_ng),
    ]
    gw = lw / len(items)
    bw = 26.0
    for i, (lab, m_main, m_ng) in enumerate(items):
        cx = lx + gw * (i + 0.5)
        for si, (metric, col) in enumerate(((m_main, C_BLUE), (m_ng, C_ORANGE))):
            val = metric["mean"] * 100.0
            sd = metric["sd"] * 100.0
            bx = cx - bw - 2 if si == 0 else cx + 2
            by = _map_y(val, ly, lh, 0.0, 105.0)
            bh = (ly + lh) - by
            body.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="2" opacity="0.9" />')
            y_hi = _map_y(min(104.0, val + sd), ly, lh, 0.0, 105.0)
            y_lo = _map_y(max(0.0, val - sd), ly, lh, 0.0, 105.0)
            ex = bx + bw / 2.0
            body.append(f'  <line x1="{ex:.1f}" y1="{y_hi:.1f}" x2="{ex:.1f}" y2="{y_lo:.1f}" stroke="{C_DARK}" stroke-width="1.3" />')
            body.append(f'  <line x1="{ex - 4:.1f}" y1="{y_hi:.1f}" x2="{ex + 4:.1f}" y2="{y_hi:.1f}" stroke="{C_DARK}" stroke-width="1.3" />')
            body.append(f'  <line x1="{ex - 4:.1f}" y1="{y_lo:.1f}" x2="{ex + 4:.1f}" y2="{y_lo:.1f}" stroke="{C_DARK}" stroke-width="1.3" />')
            body.append(f'  <text x="{ex:.1f}" y="{y_hi - 4:.1f}" text-anchor="middle" class="val">{val:.1f}</text>')
        for li, part in enumerate(lab.split("\n")):
            body.append(f'  <text x="{cx:.1f}" y="{ly + lh + 15 + li * 12:.1f}" text-anchor="middle" class="tick">{_esc(part)}</text>')

    rx, ry, rw, rh = 575.0, 82.0, 370.0, 255.0
    body.append(f'  <text x="{rx + rw / 2:.1f}" y="70" text-anchor="middle" class="panel-title">(B) NatGen-v2 Challenge Tag Pass Rate (%)</text>')
    tags = [
        ("adjacent_ascii_id", "Adjacent ASCII ID"),
        ("ellipsis_inversion", "Ellipsis / Inversion"),
        ("colloquial", "Colloquial Chinese"),
        ("paraphrased_tool_desc", "Paraphrased Desc"),
        ("unseen_domain", "2 Unseen Domains"),
        ("multi_distractor_nums", "Multi Distractor Nums"),
        ("mixed_cn_en_id", "Mixed CN-EN ID"),
    ]
    body.append(f'  <rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" />')
    for xt in (0, 25, 50, 75, 100):
        xx = rx + 118.0 + (xt / 100.0) * (rw - 135.0)
        body.append(f'  <line x1="{xx:.1f}" y1="{ry:.1f}" x2="{xx:.1f}" y2="{ry + rh:.1f}" stroke="{C_GRID}" stroke-dasharray="3,3" />')
        body.append(f'  <text x="{xx:.1f}" y="{ry + rh + 14:.1f}" text-anchor="middle" class="tick">{xt}%</text>')

    row_h = rh / len(tags)
    max_bar = rw - 135.0
    for ti, (tk, tlab) in enumerate(tags):
        yc = ry + ti * row_h + row_h / 2.0
        body.append(f'  <text x="{rx + 112:.1f}" y="{yc + 3.5:.1f}" text-anchor="end" class="tick">{_esc(tlab)}</text>')
        v15 = tag_sum[tk]["1.5b_balanced_5seed_mean"] * 100.0
        v3 = tag_sum[tk]["3b_balanced_2seed_mean"] * 100.0
        body.append(f'  <rect x="{rx + 118:.1f}" y="{yc - 10:.1f}" width="{max_bar * v15 / 100.0:.1f}" height="9" fill="{C_ORANGE}" rx="1.5" />')
        body.append(f'  <rect x="{rx + 118:.1f}" y="{yc + 1:.1f}" width="{max_bar * v3 / 100.0:.1f}" height="9" fill="{C_TEAL}" rx="1.5" />')
        body.append(f'  <text x="{rx + 122 + max_bar * max(v15, v3) / 100.0:.1f}" y="{yc + 3.5:.1f}" class="val">{v15:.0f}/{v3:.0f}</text>')

    body.append(f'  <rect x="85" y="396" width="14" height="12" fill="{C_BLUE}" rx="2" />')
    body.append('  <text x="105" y="406" class="legend">test_main (5-seed; *3B 2-seed SD=2.12pp)</text>')
    body.append(f'  <rect x="345" y="396" width="14" height="12" fill="{C_ORANGE}" rx="2" />')
    body.append('  <text x="365" y="406" class="legend">Blind NatGen-v2 (1.5B, 5-seed)</text>')
    body.append(f'  <rect x="575" y="396" width="14" height="12" fill="{C_TEAL}" rx="2" />')
    body.append('  <text x="595" y="406" class="legend">Blind NatGen-v2 (3B Balanced, 2-seed)</text>')

    return _svg_wrap(W, H, body, "ToolFit v2-P6 Multi-Seed Sensitivity and NatGen-v2")


def generate_all_figures(root: Path = REPO_ROOT) -> list[Path]:
    snap = json.loads((root / "reports" / "results_v2_public.json").read_text(encoding="utf-8"))
    out_dir = root / "reports" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    builders = [
        ("fig1_bias_strength_curve.svg", build_fig1_bias_curve),
        ("fig2_data_repair_vs_weighted_loss.svg", build_fig2_weighted_loss),
        ("fig3_fixed_step_vs_fixed_epoch_scaling.svg", build_fig3_scaling),
        ("fig4_scale_1.5b_vs_3b.svg", build_fig4_scale_3b),
        ("fig5_mechanistic_logit_lens_and_patching.svg", build_fig5_mech_interp),
        ("fig6_multiseed_and_natgen_v2.svg", build_fig6_multiseed_natgen),
    ]
    written: list[Path] = []
    for fname, fn in builders:
        svg = fn(snap)
        p = out_dir / fname
        p.write_text(svg, encoding="utf-8", newline="\n")
        written.append(p)
        print(f"[OK] Generated {p.relative_to(root).as_posix()} ({len(svg)} bytes)")
    return written


if __name__ == "__main__":
    generate_all_figures(REPO_ROOT)
