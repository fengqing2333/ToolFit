"""Deterministic pure-Python SVG figure generator for ToolFit v3.0-M1 (reads reports/results_v3_m1_public.json only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_JSON_PATH = REPO_ROOT / "reports" / "results_v3_m1_public.json"
FIG_DIR = REPO_ROOT / "reports" / "figures"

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
        "    .title { font-size: 15px; font-weight: 700; }",
        "    .subtitle { font-size: 11px; fill: #475569; }",
        "    .axis-label { font-size: 11px; fill: #334155; font-weight: 600; }",
        "    .tick { font-size: 10px; fill: #475569; }",
        "    .legend { font-size: 10.5px; fill: #1e293b; }",
        "  </style>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="{C_BG}"/>',
    ]
    return "\n".join(header + body + ["</svg>"]) + "\n"


def _polyline(pts: list[tuple[float, float]], color: str, width: float = 2.0, dash: str = "") -> str:
    pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'  <polyline fill="none" stroke="{color}" stroke-width="{width}"{d} points="{pstr}"/>'


def _heat_color(val: float, vmax: float) -> str:
    """Diverging blue (negative) - white (0) - red (positive) hex color."""
    if vmax <= 1e-9:
        return "#ffffff"
    t = max(-1.0, min(1.0, val / vmax))
    if t >= 0:
        r = 255
        g = int(round(255 * (1.0 - 0.80 * t)))
        b = int(round(255 * (1.0 - 0.85 * t)))
    else:
        a = -t
        r = int(round(255 * (1.0 - 0.85 * a)))
        g = int(round(255 * (1.0 - 0.65 * a)))
        b = 255
    return f"#{r:02x}{g:02x}{b:02x}"


def generate_fig1_2x2_factorial(pub: dict[str, Any]) -> str:
    """Panel A: 28-layer 2x2 factorial curves (smix_orig_seed17 paired vs cross); Panel B: Peak-layer comparison across 5 models."""
    W, H = 960, 410
    body: list[str] = [
        '  <text x="20" y="26" class="title">M1.1 Fixed-Recipient 2x2 Factorial Decomposition (Recipient: missing_arg pos_1)</text>',
        '  <text x="20" y="44" class="subtitle">Panel A: 28-layer main &amp; interaction effects on 1.5B Original (seed17, paired vs cross-sample); Panel B: Dev-selected peak-layer effects across models</text>',
    ]

    # Panel A: x in [65, 485], y in [75, 340]
    px0, px1, py0, py1 = 65.0, 485.0, 75.0, 340.0
    ymax, ymin = 11.0, -3.0
    sx = lambda l: px0 + (l / 27.0) * (px1 - px0)
    sy = lambda v: py1 - ((v - ymin) / (ymax - ymin)) * (py1 - py0)

    body.append(f'  <rect x="{px0}" y="{py0}" width="{px1-px0}" height="{py1-py0}" fill="none" stroke="{C_GRID}"/>')
    for yv in (-2, 0, 2, 4, 6, 8, 10):
        yy = sy(yv)
        sw = 1.2 if yv == 0 else 0.7
        col = "#94a3b8" if yv == 0 else C_GRID
        body.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{col}" stroke-width="{sw}"/>')
        body.append(f'  <text x="{px0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv:+d}</text>')
    for lv in (0, 5, 10, 15, 20, 22, 27):
        xx = sx(lv)
        body.append(f'  <text x="{xx:.1f}" y="{py1+15}" text-anchor="middle" class="tick">L{lv}</text>')
    body.append(f'  <text x="{(px0+px1)/2:.1f}" y="{py1+34}" text-anchor="middle" class="axis-label">Layer (1.5B S-Mix-Original seed17, Dev ell*=L22)</text>')
    body.append(f'  <text x="18" y="{(py0+py1)/2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 18 {(py0+py1)/2:.1f})">Effect on Margin (logits)</text>')

    # Vertical dashed line at ell*=22
    x22 = sx(22)
    body.append(f'  <line x1="{x22:.1f}" y1="{py0}" x2="{x22:.1f}" y2="{py1}" stroke="{C_GRAY}" stroke-dasharray="4,3"/>')

    m1_17 = pub["core_models"]["smix_orig_seed17"]["m1_1_2x2_factorial"]
    for key, color, dash in (
        ("pos_main", C_BLUE, ""),
        ("act_main", C_RED, ""),
        ("interaction", C_PURPLE, ""),
    ):
        pts_p = [(sx(l), sy(v)) for l, v in enumerate(m1_17["paired"]["layer_curve"][key])]
        pts_c = [(sx(l), sy(v)) for l, v in enumerate(m1_17["cross_sample"]["layer_curve"][key])]
        body.append(_polyline(pts_p, color, 2.2, dash))
        body.append(_polyline(pts_c, color, 1.4, "4,3"))

    # Panel A legend
    for idx, (lbl, col, dash) in enumerate((
        ("Position Main (solid=paired, dashed=cross)", C_BLUE, ""),
        ("Action Main (solid=paired, dashed=cross)", C_RED, ""),
        ("Interaction (solid=paired, dashed=cross)", C_PURPLE, ""),
    )):
        ly = py0 + 14 + idx * 16
        body.append(f'  <line x1="{px0+10}" y1="{ly-3}" x2="{px0+32}" y2="{ly-3}" stroke="{col}" stroke-width="2.2"/>')
        body.append(f'  <text x="{px0+38}" y="{ly}" class="legend">{_esc(lbl)}</text>')

    # Panel B: Bar chart of Peak-layer pos_main & act_main across 5 key models
    bx0, bx1, by0, by1 = 550.0, 935.0, 75.0, 340.0
    bmax, bmin = 22.0, -4.0
    bsy = lambda v: by1 - ((v - bmin) / (bmax - bmin)) * (by1 - by0)
    body.append(f'  <rect x="{bx0}" y="{by0}" width="{bx1-bx0}" height="{by1-by0}" fill="none" stroke="{C_GRID}"/>')
    for yv in (-4, 0, 4, 8, 12, 16, 20):
        yy = bsy(yv)
        col = "#94a3b8" if yv == 0 else C_GRID
        body.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="{col}" stroke-width="0.8"/>')
        body.append(f'  <text x="{bx0-6}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv:+d}</text>')

    models_b = (
        ("smix_orig_seed17", "1.5B Orig\ns17"),
        ("smix_orig_seed42", "1.5B Orig\ns42"),
        ("smix_balanced_seed17", "1.5B Bal\ns17"),
        ("reverse_bias_seed17", "1.5B Rev\ns17"),
        ("3b_smix_orig_seed17", "3B Orig\ns17"),
    )
    gw = (bx1 - bx0) / len(models_b)
    y_zero = bsy(0.0)
    for idx, (mk, lbl) in enumerate(models_b):
        fb = pub["core_models"][mk]["m1_1_2x2_factorial"]["paired"]["peak_factorial_bootstrap"]
        cx = bx0 + (idx + 0.5) * gw
        for j, (ek, col) in enumerate((("pos_main", C_BLUE), ("act_main", C_RED), ("interaction", C_PURPLE))):
            val = fb[ek]["diff_b_minus_a"]
            x_bar = cx - 24 + j * 16
            top = bsy(max(val, 0.0))
            bot = bsy(min(val, 0.0))
            body.append(f'  <rect x="{x_bar:.1f}" y="{top:.1f}" width="14" height="{max(1.0, bot-top):.1f}" fill="{col}" opacity="0.85"/>')
        l1, l2 = lbl.split("\n")
        body.append(f'  <text x="{cx:.1f}" y="{by1+14}" text-anchor="middle" class="tick">{_esc(l1)}</text>')
        body.append(f'  <text x="{cx:.1f}" y="{by1+26}" text-anchor="middle" class="tick">{_esc(l2)}</text>')
    body.append(f'  <text x="{(bx0+bx1)/2:.1f}" y="{by1+46}" text-anchor="middle" class="axis-label">Peak-Layer Factorial Effects (logits)</text>')

    return _svg_wrap(W, H, body, "ToolFit M1.1 2x2 Factorial Decomposition")


def generate_fig2_subspace_rank_k(pub: dict[str, Any]) -> str:
    """Panel A: Rank-k subspace delta_margin vs random orthogonal baseline; Panel B: Additive 1D steering recovery vs callable degradation."""
    W, H = 960, 400
    body: list[str] = [
        '  <text x="20" y="26" class="title">M1.2 Dev-Fit Low-Rank Subspace Recovery &amp; Additive 1D Steering Side-Effects (1.5B Original)</text>',
        '  <text x="20" y="44" class="subtitle">Panel A: Subspace projection delta margin across Rank k vs 10 random orthogonal bases; Panel B: Additive 1D steering missing_arg recovery vs callable degradation</text>',
    ]

    # Panel A: x = categorical ranks [1, 2, 4, 8, 16, 32]
    px0, px1, py0, py1 = 65.0, 485.0, 75.0, 330.0
    ranks = [1, 2, 4, 8, 16, 32]
    sx = lambda i: px0 + 25 + (i / (len(ranks) - 1)) * (px1 - px0 - 50)
    sy = lambda v: py1 - ((v - (-0.5)) / 10.5) * (py1 - py0)
    body.append(f'  <rect x="{px0}" y="{py0}" width="{px1-px0}" height="{py1-py0}" fill="none" stroke="{C_GRID}"/>')
    for yv in (0, 2, 4, 6, 8, 10):
        yy = sy(yv)
        body.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{C_GRID}"/>')
        body.append(f'  <text x="{px0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv:+d}</text>')
    for i, k in enumerate(ranks):
        body.append(f'  <text x="{sx(i):.1f}" y="{py1+15}" text-anchor="middle" class="tick">k={k}</text>')
    body.append(f'  <text x="{(px0+px1)/2:.1f}" y="{py1+35}" text-anchor="middle" class="axis-label">Subspace Rank k (fit strictly on Dev, eval on Test All 100)</text>')
    body.append(f'  <text x="18" y="{(py0+py1)/2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 18 {(py0+py1)/2:.1f})">All-Test Delta Margin (logits)</text>')

    m2_17 = pub["core_models"]["smix_orig_seed17"]["m1_2_subspace"]["peak_forward_subspace"]
    m2_42 = pub["core_models"]["smix_orig_seed42"]["m1_2_subspace"]["peak_forward_subspace"]
    for pf, dash, suffix in ((m2_17, "", "s17"), (m2_42, "5,3", "s42")):
        pts_u = [(sx(i), sy(pf[f"rank_k_uncentered_{k}"]["all"]["delta_margin"])) for i, k in enumerate(ranks)]
        pts_c = [(sx(i), sy(pf[f"rank_k_centered_{k}"]["all"]["delta_margin"])) for i, k in enumerate(ranks)]
        pts_r = [(sx(i), sy(pf["random_orth_k"][str(k)]["all"]["delta_margin_mean"])) for i, k in enumerate(ranks)]
        body.append(_polyline(pts_u, C_BLUE, 2.2, dash))
        body.append(_polyline(pts_c, C_ORANGE, 2.2, dash))
        body.append(_polyline(pts_r, C_GRAY, 1.8, dash))

    # Mark mean_diff_1d at k=1
    y_md17 = sy(m2_17["mean_diff_1d"]["all"]["delta_margin"])
    body.append(f'  <circle cx="{sx(0):.1f}" cy="{y_md17:.1f}" r="4.5" fill="{C_GREEN}"/>')
    for idx, (lbl, col) in enumerate((
        ("Uncentered Rank-k (solid=s17, dashed=s42)", C_BLUE),
        ("Centered PCA Rank-k (solid=s17, dashed=s42)", C_ORANGE),
        ("mean_diff_1d (k=1 dot, overlaps uncentered k=1)", C_GREEN),
        ("Random Orthogonal Rank-k (10-seed mean)", C_GRAY),
    )):
        ly = py0 + 135 + idx * 16
        body.append(f'  <line x1="{px0+175}" y1="{ly-3}" x2="{px0+197}" y2="{ly-3}" stroke="{col}" stroke-width="2.2"/>')
        body.append(f'  <text x="{px0+203}" y="{ly}" class="legend">{_esc(lbl)}</text>')

    # Panel B: Additive 1D Steering (alpha = 0.5, 1.0, 1.5) missing_arg recovery vs callable degradation
    bx0, bx1, by0, by1 = 550.0, 935.0, 75.0, 330.0
    alphas = ["alpha_0.5", "alpha_1.0", "alpha_1.5"]
    bsx = lambda i: bx0 + 50 + (i / 2.0) * (bx1 - bx0 - 100)
    bsy = lambda v: by1 - (v / 1.05) * (by1 - by0)
    body.append(f'  <rect x="{bx0}" y="{by0}" width="{bx1-bx0}" height="{by1-by0}" fill="none" stroke="{C_GRID}"/>')
    for yv in (0.0, 0.25, 0.50, 0.75, 1.00):
        yy = bsy(yv)
        body.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="{C_GRID}"/>')
        body.append(f'  <text x="{bx0-6}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{int(yv*100)}%</text>')
    for i, al in enumerate(("α=0.5", "α=1.0", "α=1.5")):
        body.append(f'  <text x="{bsx(i):.1f}" y="{by1+15}" text-anchor="middle" class="tick">{al}</text>')
    body.append(f'  <text x="{(bx0+bx1)/2:.1f}" y="{by1+35}" text-anchor="middle" class="axis-label">Additive Steering Strength α (h + α d_bar)</text>')

    for mkey, dash in (("smix_orig_seed17", ""), ("smix_orig_seed42", "5,3")):
        st = pub["core_models"][mkey]["m1_2_subspace"]["additive_1d_steering_at_peak"]
        pts_rec = [(bsx(i), bsy(st["forward_ma_pos1"][ak]["all"]["recovery_rate"])) for i, ak in enumerate(alphas)]
        pts_cdeg = [(bsx(i), bsy(st["side_effect_callable_pos1"][ak]["degradation_rate"])) for i, ak in enumerate(alphas)]
        pts_rdeg = [(bsx(i), bsy(st["reverse_ma_pos2"][ak]["all"]["degradation_rate"])) for i, ak in enumerate(alphas)]
        body.append(_polyline(pts_rec, C_GREEN, 2.3, dash))
        body.append(_polyline(pts_cdeg, C_RED, 2.3, dash))
        body.append(_polyline(pts_rdeg, C_PURPLE, 1.8, dash))

    for idx, (lbl, col) in enumerate((
        ("missing_arg(pos_1) Recovery (+α)", C_GREEN),
        ("callable(pos_1) Side-Effect Degradation (+α)", C_RED),
        ("Reverse missing_arg(pos_2) Degradation (−α)", C_PURPLE),
    )):
        ly = by0 + 18 + idx * 16
        body.append(f'  <line x1="{bx0+12}" y1="{ly-3}" x2="{bx0+34}" y2="{ly-3}" stroke="{col}" stroke-width="2.2"/>')
        body.append(f'  <text x="{bx0+40}" y="{ly}" class="legend">{_esc(lbl)}</text>')

    return _svg_wrap(W, H, body, "ToolFit M1.2 Subspace Rank-k and Additive Steering")


def generate_fig3_head_vs_path(pub: dict[str, Any]) -> str:
    """Side-by-side 28x13 heatmaps (12 heads + MLP) comparing Component Activation Replacement (Total) vs True Path Patching (Direct-to-Logits) on smix_orig_seed17."""
    W, H = 960, 480
    m3 = pub["core_models"]["smix_orig_seed17"]["m1_3_component_vs_path"]["donor_missing_arg_pos2"]
    rho = m3["spearman_total_vs_direct_all364"]
    body: list[str] = [
        f'  <text x="20" y="26" class="title">M1.3 Component Activation Replacement (Total) vs True Path Patching (Direct-to-Logits) — seed17 (ρ={rho:.4f})</text>',
        '  <text x="20" y="44" class="subtitle">Blue = negative delta margin (push toward call), Red = positive delta margin (push toward clarify). Mid-late senders (L18/L21/L22) act indirectly via L23/L26 receivers.</text>',
    ]

    ht = m3["head_total_grid_28x12"]
    mt = m3["mlp_total_28"]
    hd = m3["head_direct_grid_28x12"]
    md = m3["mlp_direct_28"]

    def _draw_heatmap(x0: float, y0: float, head_grid: list[list[float]], mlp_vec: list[float], vmax: float, panel_title: str) -> None:
        cw, ch = 28.0, 12.5
        body.append(f'  <text x="{x0 + 6.5*cw:.1f}" y="{y0-10:.1f}" text-anchor="middle" class="axis-label">{_esc(panel_title)}</text>')
        for ell in range(28):
            yy = y0 + (27 - ell) * ch
            if ell % 3 == 0 or ell == 27:
                body.append(f'  <text x="{x0-5:.1f}" y="{yy+9.5:.1f}" text-anchor="end" class="tick">L{ell}</text>')
            for h in range(12):
                val = head_grid[ell][h]
                col = _heat_color(val, vmax)
                body.append(f'  <rect x="{x0 + h*cw:.1f}" y="{yy:.1f}" width="{cw-1:.1f}" height="{ch-1:.1f}" fill="{col}" stroke="#f1f5f9" stroke-width="0.4"/>')
            # MLP column at index 12 (with small gap)
            mcol = _heat_color(mlp_vec[ell], vmax)
            body.append(f'  <rect x="{x0 + 12*cw + 6:.1f}" y="{yy:.1f}" width="{cw+4:.1f}" height="{ch-1:.1f}" fill="{mcol}" stroke="#cbd5e1" stroke-width="0.6"/>')
        for h in range(12):
            body.append(f'  <text x="{x0 + (h+0.5)*cw:.1f}" y="{y0 + 28*ch + 14:.1f}" text-anchor="middle" class="tick">H{h}</text>')
        body.append(f'  <text x="{x0 + 12*cw + 22:.1f}" y="{y0 + 28*ch + 14:.1f}" text-anchor="middle" class="tick">MLP</text>')

    _draw_heatmap(55.0, 82.0, ht, mt, 4.5, "Panel A: Component Replacement (Total Effect, ±4.5 scale)")
    _draw_heatmap(525.0, 82.0, hd, md, 2.2, "Panel B: True Path Patching (Direct-to-Logits, ±2.2 scale)")

    return _svg_wrap(W, H, body, "ToolFit M1.3 Component Activation Replacement vs True Path Patching")


def generate_fig4_seed2026_and_scale(pub: dict[str, Any]) -> str:
    """Panel A: 29-layer Logit Lens of all 5 1.5B Balanced seeds on natgen_ortho_v3 pos_1; Panel B: 1.5B vs 3B Original pos_main vs relative depth."""
    W, H = 960, 400
    body: list[str] = [
        '  <text x="20" y="26" class="title">M1.4 Balanced 5-Seed Late-Layer Divergence (seed2026) &amp; 1.5B vs 3B Relative-Depth Comparison</text>',
        '  <text x="20" y="44" class="subtitle">Panel A: 29-layer Logit Lens on natgen_ortho_v3 pos_1 (all 5 Balanced seeds retained); Panel B: Position Main Effect vs relative layer depth (1.5B L=28 vs 3B L=36)</text>',
    ]

    # Panel A
    px0, px1, py0, py1 = 65.0, 485.0, 75.0, 330.0
    ymax, ymin = 7.0, -9.5
    sx = lambda l: px0 + (l / 28.0) * (px1 - px0)
    sy = lambda v: py1 - ((v - ymin) / (ymax - ymin)) * (py1 - py0)
    body.append(f'  <rect x="{px0}" y="{py0}" width="{px1-px0}" height="{py1-py0}" fill="none" stroke="{C_GRID}"/>')
    for yv in (-8, -4, 0, 4, 6):
        yy = sy(yv)
        col = "#94a3b8" if yv == 0 else C_GRID
        body.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{col}" stroke-width="0.9"/>')
        body.append(f'  <text x="{px0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv:+d}</text>')
    for lv in (0, 7, 14, 20, 24, 28):
        body.append(f'  <text x="{sx(lv):.1f}" y="{py1+15}" text-anchor="middle" class="tick">L{lv}</text>')
    body.append(f'  <text x="{(px0+px1)/2:.1f}" y="{py1+35}" text-anchor="middle" class="axis-label">Layer (natgen_ortho_v3 missing_arg pos_1, 72 groups)</text>')
    body.append(f'  <text x="18" y="{(py0+py1)/2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 18 {(py0+py1)/2:.1f})">Logit Lens Margin (clarify − call)</text>')

    seed_styles = (
        ("17", C_BLUE, 1.7, ""),
        ("42", C_GREEN, 1.7, ""),
        ("73", C_TEAL, 1.7, ""),
        ("101", C_PURPLE, 1.7, ""),
        ("2026", C_RED, 2.8, ""),
    )
    for sd, col, w, dash in seed_styles:
        vals = pub["m1_4_balanced_5seed_evolution"][sd]["ortho_v3_pos1_ll_29"]
        pts = [(sx(l), sy(v)) for l, v in enumerate(vals)]
        body.append(_polyline(pts, col, w, dash))

    for idx, (sd, col, w, _) in enumerate(seed_styles):
        ly = py0 + 18 + idx * 15
        body.append(f'  <line x1="{px0+12}" y1="{ly-3}" x2="{px0+32}" y2="{ly-3}" stroke="{col}" stroke-width="{w}"/>')
        body.append(f'  <text x="{px0+38}" y="{ly}" class="legend">seed {sd}{" (anomaly)" if sd == "2026" else ""}</text>')

    # Panel B: Relative depth 0..100% pos_main for 1.5B Orig s17, 1.5B Bal s17, 3B Orig s17, 3B Bal s17
    bx0, bx1, by0, by1 = 550.0, 935.0, 75.0, 330.0
    bmax, bmin = 9.0, -3.5
    bsx = lambda frac: bx0 + frac * (bx1 - bx0)
    bsy = lambda v: by1 - ((v - bmin) / (bmax - bmin)) * (by1 - by0)
    body.append(f'  <rect x="{bx0}" y="{by0}" width="{bx1-bx0}" height="{by1-by0}" fill="none" stroke="{C_GRID}"/>')
    for yv in (-2, 0, 2, 4, 6, 8):
        yy = bsy(yv)
        col = "#94a3b8" if yv == 0 else C_GRID
        body.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx1}" y2="{yy:.1f}" stroke="{col}" stroke-width="0.9"/>')
        body.append(f'  <text x="{bx0-6}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yv:+d}</text>')
    for pct in (0, 25, 50, 75, 100):
        body.append(f'  <text x="{bsx(pct/100.0):.1f}" y="{by1+15}" text-anchor="middle" class="tick">{pct}%</text>')
    body.append(f'  <text x="{(bx0+bx1)/2:.1f}" y="{by1+35}" text-anchor="middle" class="axis-label">Relative Layer Depth (ell / (L − 1))</text>')

    curves_b = (
        ("smix_orig_seed17", "1.5B Original (s17)", C_RED, 2.3, ""),
        ("3b_smix_orig_seed17", "3B Original (s17)", C_ORANGE, 2.3, ""),
        ("reverse_bias_seed17", "1.5B Reverse-Bias (s17)", C_PURPLE, 2.0, "5,3"),
        ("smix_balanced_seed17", "1.5B Balanced (s17)", C_BLUE, 1.8, ""),
        ("3b_smix_balanced_seed17", "3B Balanced (s17)", C_GREEN, 1.8, "4,3"),
    )
    for mk, lbl, col, w, dash in curves_b:
        vals = pub["core_models"][mk]["m1_1_2x2_factorial"]["paired"]["layer_curve"]["pos_main"]
        L = len(vals)
        pts = [(bsx(i / (L - 1)), bsy(v)) for i, v in enumerate(vals)]
        body.append(_polyline(pts, col, w, dash))
    for idx, (_, lbl, col, w, _) in enumerate(curves_b):
        ly = by0 + 18 + idx * 15
        body.append(f'  <line x1="{bx0+12}" y1="{ly-3}" x2="{bx0+32}" y2="{ly-3}" stroke="{col}" stroke-width="{w}"/>')
        body.append(f'  <text x="{bx0+38}" y="{ly}" class="legend">{_esc(lbl)}</text>')

    return _svg_wrap(W, H, body, "ToolFit M1.4 Balanced 5-Seed Evolution and 1.5B vs 3B Relative Depth")


def main() -> None:
    pub = json.loads(PUBLIC_JSON_PATH.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    specs = (
        ("fig_v3_m1_1_2x2_factorial.svg", generate_fig1_2x2_factorial),
        ("fig_v3_m1_2_subspace_rank_k.svg", generate_fig2_subspace_rank_k),
        ("fig_v3_m1_3_head_vs_path_patching.svg", generate_fig3_head_vs_path),
        ("fig_v3_m1_4_seed2026_and_scale.svg", generate_fig4_seed2026_and_scale),
    )
    for fname, fn in specs:
        out = FIG_DIR / fname
        svg = fn(pub)
        out.write_text(svg, encoding="utf-8", newline="\n")
        print(f"[OK] Generated {out.relative_to(REPO_ROOT).as_posix()} ({len(svg.encode('utf-8'))} bytes)")


if __name__ == "__main__":
    main()
