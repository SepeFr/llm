#!/usr/bin/env python3
"""Generate 8 minimal, 3Blue1Brown-style transparent SVGs for presentation slides.

Outputs both:
  - slide_svgs/dark/   (exact 3Blue1Brown video palette, for dark slides)
  - slide_svgs/light/  (adapted ink & saturated tones, for white/light slides)

Zero opaque background rects, zero <filter> compatibility traps, pure crisp SVG 1.1.
All data plots use real 3B measurements from data/val_curves_3b.json and final_3b/REPORT.md.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "data" / "val_curves_3b.json").read_text())["curves"]
OUT_ROOT = ROOT / "slide_svgs"

PALETTES = {
    "dark": {
        "ink": "#ece9e2",
        "muted": "#8b949e",
        "grid": "#3b4252",
        "dim": "#4c566a",
        "blue": "#58C4DD",
        "gold": "#F7C948",
        "green": "#83C167",
        "coral": "#FC6255",
        "purple": "#C586C0",
        "teal": "#5CD0B3",
        "card_fill_op": "0.15",
        "glow_op": "0.22",
        "axis_op": "0.75",
        "axis": "#7d8794",
        "band_op": "0.075",
    },
    "light": {
        "ink": "#1a202c",
        "muted": "#64748b",
        "grid": "#cbd5e1",
        "dim": "#94a3b8",
        "blue": "#0284c7",
        "gold": "#d97706",
        "green": "#15803d",
        "coral": "#dc2626",
        "purple": "#9333ea",
        "teal": "#0d9488",
        "card_fill_op": "0.12",
        "glow_op": "0.16",
        "axis_op": "0.70",
        "axis": "#64748b",
        "band_op": "0.09",
    },
}

SERIF = "'Latin Modern Roman', 'STIX Two Text', Georgia, 'Times New Roman', serif"
SANS = "'Inter', 'DejaVu Sans', system-ui, -apple-system, sans-serif"


def svg_wrap(w: int, h: int, body: str, p: dict[str, str]) -> str:
    markers = []
    for name in ("ink", "muted", "blue", "gold", "green", "coral", "purple", "teal"):
        col = p[name]
        markers.append(
            f'<marker id="arr-{name}" viewBox="0 0 10 10" refX="8.5" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{col}"/></marker>'
        )
    defs = "<defs>\n  " + "\n  ".join(markers) + "\n</defs>"
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" fill="none">\n'
        f'{defs}\n'
        f'{body}\n'
        f'</svg>\n'
    )


def glow_path(d: str, color: str, width: float, p: dict[str, str], extra: str = "") -> str:
    return (
        f'<path d="{d}" stroke="{color}" stroke-width="{width * 2.6:.1f}" '
        f'stroke-opacity="{p["glow_op"]}" stroke-linecap="round" stroke-linejoin="round"/>\n'
        f'<path d="{d}" stroke="{color}" stroke-width="{width:.1f}" '
        f'stroke-linecap="round" stroke-linejoin="round" {extra}/>'
    )


def box(x: float, y: float, w: float, h: float, color: str, p: dict[str, str], rx: float = 12, sw: float = 2.4) -> str:
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
        f'fill="{color}" fill-opacity="{p["card_fill_op"]}" stroke="{color}" stroke-width="{sw}"/>'
    )


def plus_node(cx: float, cy: float, r: float, color: str, p: dict[str, str]) -> str:
    return (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}" fill-opacity="0.18" '
        f'stroke="{color}" stroke-width="2.2"/>\n'
        f'<line x1="{cx - r*0.48:.1f}" y1="{cy:.1f}" x2="{cx + r*0.48:.1f}" y2="{cy:.1f}" '
        f'stroke="{p["ink"]}" stroke-width="2.2" stroke-linecap="round"/>\n'
        f'<line x1="{cx:.1f}" y1="{cy - r*0.48:.1f}" x2="{cx:.1f}" y2="{cy + r*0.48:.1f}" '
        f'stroke="{p["ink"]}" stroke-width="2.2" stroke-linecap="round"/>'
    )


def text_el(
    x: float, y: float, s: str, fill: str, size: float = 20,
    anchor: str = "middle", family: str = SANS, weight: str = "600", style: str = "normal",
    opacity: str = "1"
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-family="{family}" '
        f'font-size="{size}" font-weight="{weight}" font-style="{style}" '
        f'text-anchor="{anchor}" opacity="{opacity}">{s}</text>'
    )


# ---------------------------------------------------------------------------
# 1. MiniPLE Block Architecture (horizontal residual flow, ultra-clean visual)
# ---------------------------------------------------------------------------
def make_01_miniple_block(p: dict[str, str]) -> str:
    w, h = 1120, 420
    y_main = 285.0
    parts = []

    # Main horizontal residual stream highway
    parts.append(glow_path(f"M 70 {y_main} L 1045 {y_main}", p["blue"], 4.2, p, 'marker-end="url(#arr-blue)"'))
    parts.append(text_el(48, y_main + 8, "x", p["blue"], 30, "middle", SERIF, "700", "italic"))
    parts.append(text_el(1082, y_main + 8, "x′", p["blue"], 30, "middle", SERIF, "700", "italic"))

    # Branch 1: Hybrid GQA + Sink
    x1_in, x1_out = 160, 400
    parts.append(f'<path d="M {x1_in} {y_main} C {x1_in} 210, {x1_in+25} 145, {x1_in+55} 145" stroke="{p["teal"]}" stroke-width="2.5" marker-end="url(#arr-teal)"/>')
    parts.append(box(220, 95, 130, 96, p["teal"], p, rx=14))
    parts.append(text_el(285, 138, "GQA", p["ink"], 24, "middle", SANS, "700"))
    parts.append(text_el(285, 168, "RoPE / NoPE", p["teal"], 14, "middle", SANS, "600"))
    # Little Sink pill attached to top of GQA
    parts.append(box(245, 42, 80, 32, p["gold"], p, rx=10, sw=1.8))
    parts.append(text_el(285, 63, "+ Sink", p["gold"], 14, "middle", SANS, "700"))
    parts.append(f'<line x1="285" y1="74" x2="285" y2="93" stroke="{p["gold"]}" stroke-width="1.8" stroke-dasharray="3 3"/>')
    parts.append(f'<path d="M 350 145 C {x1_out-25} 145, {x1_out} 210, {x1_out} {y_main-22}" stroke="{p["teal"]}" stroke-width="2.5" marker-end="url(#arr-teal)"/>')
    parts.append(plus_node(x1_out, y_main, 17, p["blue"], p))

    # Branch 2: MLP ReLU²
    x2_in, x2_out = 470, 710
    parts.append(f'<path d="M {x2_in} {y_main} C {x2_in} 210, {x2_in+25} 145, {x2_in+55} 145" stroke="{p["purple"]}" stroke-width="2.5" marker-end="url(#arr-purple)"/>')
    parts.append(box(530, 95, 130, 96, p["purple"], p, rx=14))
    parts.append(text_el(595, 138, "MLP", p["ink"], 24, "middle", SANS, "700"))
    parts.append(text_el(595, 168, "ReLU²", p["purple"], 16, "middle", SANS, "700"))
    # Small visual expansion icon (narrow -> wide -> narrow bars) inside top
    for i, bh in enumerate((12, 24, 30, 24, 12)):
        bx = 569 + i * 11
        parts.append(f'<rect x="{bx}" y="{75 - bh}" width="6" height="{bh}" rx="2" fill="{p["purple"]}" fill-opacity="0.55"/>')
    parts.append(f'<path d="M 660 145 C {x2_out-25} 145, {x2_out} 210, {x2_out} {y_main-22}" stroke="{p["purple"]}" stroke-width="2.5" marker-end="url(#arr-purple)"/>')
    parts.append(plus_node(x2_out, y_main, 17, p["blue"], p))

    # Branch 3: PLE Injection (gated from token embedding below!)
    x3_out = 900
    parts.append(box(835, 105, 130, 80, p["gold"], p, rx=14))
    parts.append(text_el(900, 142, "PLE", p["ink"], 24, "middle", SANS, "700"))
    parts.append(text_el(900, 168, "gate ⊙ e(t)", p["gold"], 14, "middle", SERIF, "600"))
    # Token ID lookup coming from top
    parts.append(box(856, 36, 88, 34, p["muted"], p, rx=8, sw=1.6))
    parts.append(text_el(900, 58, "token id", p["muted"], 14, "middle", SANS, "600"))
    parts.append(f'<line x1="900" y1="70" x2="900" y2="101" stroke="{p["gold"]}" stroke-width="2" marker-end="url(#arr-gold)"/>')
    parts.append(f'<line x1="900" y1="185" x2="900" y2="{y_main-22}" stroke="{p["gold"]}" stroke-width="2.5" marker-end="url(#arr-gold)"/>')
    parts.append(plus_node(x3_out, y_main, 17, p["blue"], p))

    # Subtle RMSNorm dots at branch entries
    for rx in (192, 502):
        parts.append(f'<circle cx="{rx}" cy="166" r="6" fill="{p["ink"]}" fill-opacity="0.85"/>')

    # Clean bottom architecture ribbon: 18L G/L pattern visual dots!
    pat = "GGLLLGLLLGLLLGLLLG"
    sx0 = 260
    for i, ch in enumerate(pat):
        cx = sx0 + i * 34
        col = p["gold"] if ch == "G" else p["blue"]
        parts.append(f'<rect x="{cx}" y="352" width="22" height="22" rx="5" fill="{col}" fill-opacity="0.28" stroke="{col}" stroke-width="1.8"/>')
        parts.append(text_el(cx + 11, 368, ch, col, 12, "middle", SANS, "700"))
    parts.append(text_el(sx0 - 16, 368, "18L", p["muted"], 15, "end", SANS, "700"))

    return svg_wrap(w, h, "\n".join(parts), p)


# ---------------------------------------------------------------------------
# 2. WSD Basin + Real Cooldown Collapse (v5_iso vs v5_combined)
# ---------------------------------------------------------------------------
def make_02_wsd_basin_and_decomp(p: dict[str, str]) -> str:
    w, h = 1140, 440
    parts = []

    # --- LEFT PANEL: Qualitative Double-Well Loss Landscape ---
    # Sharp narrow valley (left, baseline LR) + Wide flat deep basin (right, high LR WSD)
    pts_land = []
    for k in range(180):
        u = k / 179.0  # 0..1
        x = 45 + u * 440
        # Narrow valley at u=0.28, wide deeper basin at u=0.72
        y_base = 125
        v1 = 155 * math.exp(-((u - 0.28) / 0.085) ** 2)
        v2 = 220 * math.exp(-((u - 0.72) / 0.20) ** 2)
        y = y_base + v1 + v2
        pts_land.append((x, y))
    d_land = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts_land)
    parts.append(glow_path(d_land, p["muted"], 2.8, p))

    # Baseline ball stuck in narrow local valley
    bx1, by1 = 45 + 0.28 * 440, 125 + 155 - 12
    parts.append(f'<circle cx="{bx1:.1f}" cy="{by1:.1f}" r="11" fill="{p["muted"]}" stroke="{p["ink"]}" stroke-width="2"/>')
    parts.append(text_el(bx1, 315, "1× LR", p["muted"], 16, "middle", SANS, "700"))

    # High-LR bouncing trajectory during Stable phase -> settling at bottom during Decay!
    # Bouncing high arc above wide basin
    parts.append(
        f'<path d="M {45 + 0.14*440:.1f} 130 Q {45 + 0.42*440:.1f} 65, {45 + 0.62*440:.1f} 175 '
        f'Q {45 + 0.75*440:.1f} 140, {45 + 0.84*440:.1f} 190" '
        f'stroke="{p["blue"]}" stroke-width="2.4" stroke-dasharray="6 5" marker-end="url(#arr-blue)"/>'
    )
    # Cooldown drop straight to the bottom of wide basin
    bx2, by2 = 45 + 0.72 * 440, 125 + 220 - 12
    parts.append(
        f'<path d="M {45 + 0.84*440:.1f} 195 Q {45 + 0.79*440:.1f} 295, {bx2+12:.1f} {by2-4:.1f}" '
        f'stroke="{p["gold"]}" stroke-width="3.0" marker-end="url(#arr-gold)"/>'
    )
    parts.append(f'<circle cx="{bx2:.1f}" cy="{by2:.1f}" r="12" fill="{p["gold"]}" stroke="{p["ink"]}" stroke-width="2.2"/>')
    parts.append(text_el(bx2, 382, "2×–2.5× LR + Decay", p["gold"], 16, "middle", SANS, "700"))
    parts.append(text_el(45 + 0.50 * 440, 72, "Stable", p["blue"], 15, "middle", SANS, "600"))

    # Subtle divider
    parts.append(f'<line x1="530" y1="55" x2="530" y2="390" stroke="{p["grid"]}" stroke-width="1.5" stroke-dasharray="5 6"/>')

    # --- RIGHT PANEL: Real 3B Zoom (1.5B -> 3.0B) from val_curves_3b.json ---
    px0, px1 = 595.0, 1065.0
    py0, py1 = 60.0, 355.0
    tmin, tmax = 1.47, 3.02
    ymin, ymax = 2.94, 3.27

    def sx(tb: float) -> float:
        return px0 + (tb - tmin) / (tmax - tmin) * (px1 - px0)

    def sy(ce: float) -> float:
        return py1 - (ce - ymin) / (ymax - ymin) * (py1 - py0)

    # Subtle cooldown shading (2.1B -> 3.0B)
    x_cd = sx(2.10)
    parts.append(f'<rect x="{x_cd:.1f}" y="{py0:.1f}" width="{px1 - x_cd:.1f}" height="{py1 - py0:.1f}" fill="{p["gold"]}" fill-opacity="0.06"/>')
    parts.append(f'<line x1="{x_cd:.1f}" y1="{py0:.1f}" x2="{x_cd:.1f}" y2="{py1:.1f}" stroke="{p["gold"]}" stroke-width="1.6" stroke-dasharray="5 5" opacity="0.7"/>')
    parts.append(text_el(x_cd + 8, py0 + 20, "Decay", p["gold"], 14, "start", SANS, "700"))

    # Axes
    parts.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="{p["muted"]}" stroke-width="1.8" opacity="{p["axis_op"]}"/>')
    parts.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="{p["muted"]}" stroke-width="1.8" opacity="{p["axis_op"]}"/>')
    for yt in (3.00, 3.10, 3.20):
        yy = sy(yt)
        parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{p["grid"]}" stroke-width="1" stroke-dasharray="3 4"/>')
        parts.append(text_el(px0 - 10, yy + 5, f"{yt:.2f}", p["muted"], 14, "end", SANS, "500"))
    for xt in (1.5, 2.1, 2.5, 3.0):
        xx = sx(xt)
        parts.append(text_el(xx, py1 + 24, f"{xt:.1f}B", p["muted"], 14, "middle", SANS, "500"))

    # Plot real curves: baseline, v5_iso, v5_combined
    series = [
        ("baseline", p["muted"], 2.4, "Base", -8),
        ("v5_iso", p["blue"], 3.0, "v5_iso", 3),
        ("v5_combined", p["purple"], 3.0, "v5_comb", 16),
    ]
    for key, col, sw, lbl, dy in series:
        pts = [(sx(tok / 1e9), sy(ce)) for _, tok, ce in DATA[key] if tok / 1e9 >= 1.47]
        d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        parts.append(glow_path(d, col, sw, p) if key != "baseline" else f'<path d="{d}" stroke="{col}" stroke-width="{sw}" stroke-dasharray="6 4"/>')
        lx, ly = pts[-1]
        parts.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="4.5" fill="{col}"/>')
        parts.append(text_el(lx + 10, ly + dy, lbl, col, 14, "start", SANS, "700"))

    # Clean orthogonal decomposition callout in empty bottom-left space of cooldown
    y_b = sy(3.008244)
    y_iso = sy(2.978672)
    y_c = sy(2.956198)
    bx = sx(2.74)
    parts.append(f'<line x1="{bx:.1f}" y1="{y_b:.1f}" x2="{bx:.1f}" y2="{y_iso:.1f}" stroke="{p["blue"]}" stroke-width="3"/>')
    parts.append(f'<line x1="{bx:.1f}" y1="{y_iso:.1f}" x2="{bx:.1f}" y2="{y_c:.1f}" stroke="{p["purple"]}" stroke-width="3"/>')
    parts.append(text_el(bx - 10, (y_b + y_iso) / 2 + 5, "57%", p["blue"], 14, "end", SANS, "700"))
    parts.append(text_el(bx - 10, (y_iso + y_c) / 2 + 7, "43%", p["purple"], 14, "end", SANS, "700"))

    return svg_wrap(w, h, "\n".join(parts), p)


# ---------------------------------------------------------------------------
# 3. Sparse PLE64 -> Dense Backbone (PLE16 + 20L x 768)
# ---------------------------------------------------------------------------
def make_03_sparse_vs_dense_ple(p: dict[str, str]) -> str:
    w, h = 1100, 430
    parts = []

    # LEFT: Giant sparse lookup matrix PLE64 (only 1 glowing row active!)
    lx, ly, lw, lh = 85, 65, 290, 290
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="12" fill="{p["coral"]}" fill-opacity="0.06" stroke="{p["dim"]}" stroke-width="2"/>')
    # Draw subtle dormant rows
    n_rows = 24
    rh = lh / n_rows
    active_row = 10
    for r in range(n_rows):
        ry = ly + r * rh
        if r == active_row:
            parts.append(f'<rect x="{lx+3}" y="{ry+1}" width="{lw-6}" height="{rh-2}" rx="3" fill="{p["gold"]}" fill-opacity="0.85"/>')
        elif r % 2 == 0:
            parts.append(f'<line x1="{lx+8}" y1="{ry:.1f}" x2="{lx+lw-8}" y2="{ry:.1f}" stroke="{p["grid"]}" stroke-width="0.9" opacity="0.6"/>')
    # Active row pointer
    ay = ly + (active_row + 0.5) * rh
    parts.append(f'<line x1="25" y1="{ay:.1f}" x2="{lx-8}" y2="{ay:.1f}" stroke="{p["gold"]}" stroke-width="2.6" marker-end="url(#arr-gold)"/>')
    parts.append(text_el(lx + lw / 2, 46, "PLE64", p["coral"], 24, "middle", SANS, "700"))
    parts.append(text_el(lx + lw / 2, ly + lh + 32, "1 / 32,768", p["gold"], 18, "middle", SANS, "700"))

    # CENTER: Curved transfer arrow showing parameter reallocation
    parts.append(glow_path("M 410 210 C 460 175, 510 175, 560 210", p["gold"], 3.8, p, 'marker-end="url(#arr-gold)"'))
    parts.append(text_el(485, 162, "→", p["gold"], 1, "middle"))  # spacer
    parts.append(text_el(485, 165, "PLE64 → PLE16", p["gold"], 17, "middle", SANS, "700"))

    # RIGHT: Slim PLE16 + Large glowing dense Transformer compute stack (20L x 768)
    # Slim PLE16
    px, py, pw, ph = 595, 115, 72, 240
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{p["teal"]}" fill-opacity="0.10" stroke="{p["teal"]}" stroke-width="2"/>')
    parts.append(f'<rect x="{px+3}" y="{py+98}" width="{pw-6}" height="10" rx="2" fill="{p["gold"]}" fill-opacity="0.9"/>')
    parts.append(text_el(px + pw / 2, 95, "PLE16", p["teal"], 18, "middle", SANS, "700"))

    # Plus symbol
    parts.append(text_el(697, 242, "+", p["muted"], 30, "middle", SANS, "700"))

    # Glowing dense compute stack: 20 glowing horizontal layers (all active every token!)
    dx, dy, dw, dh = 730, 65, 295, 290
    parts.append(f'<rect x="{dx}" y="{dy}" width="{dw}" height="{dh}" rx="14" fill="{p["blue"]}" fill-opacity="0.12" stroke="{p["blue"]}" stroke-width="2.6"/>')
    for i in range(20):
        yy = dy + 12 + i * ((dh - 24) / 20)
        col = p["gold"] if i in (0, 1, 5, 9, 13, 17, 19) else p["blue"]
        parts.append(
            f'<rect x="{dx+14}" y="{yy:.1f}" width="{dw-28}" height="8.5" rx="3" '
            f'fill="{col}" fill-opacity="0.72"/>'
        )
    parts.append(text_el(dx + dw / 2, 46, "20L · d=768", p["blue"], 24, "middle", SANS, "700"))
    parts.append(text_el(dx + dw / 2, dy + dh + 32, "100% / token", p["blue"], 18, "middle", SANS, "700"))

    return svg_wrap(w, h, "\n".join(parts), p)


# ---------------------------------------------------------------------------
# 4. mHC4: 1 Stream -> 4 Parallel Residual Streams (iconic Scene 4 visual!)
# ---------------------------------------------------------------------------
def make_04_mhc4_streams(p: dict[str, str]) -> str:
    w, h = 1140, 440
    parts = []

    # LEFT: Classic 1-lane residual stream (x ∈ R^d)
    parts.append(glow_path("M 45 255 L 220 255", p["blue"], 4.0, p, 'marker-end="url(#arr-blue)"'))
    parts.append(box(92, 125, 86, 56, p["muted"], p, rx=10, sw=2.0))
    parts.append(text_el(135, 161, "f", p["ink"], 28, "middle", SERIF, "700", "italic"))
    parts.append(f'<path d="M 85 255 L 106 181" stroke="{p["muted"]}" stroke-width="2.2" marker-end="url(#arr-muted)"/>')
    parts.append(f'<path d="M 164 181 L 185 247" stroke="{p["muted"]}" stroke-width="2.2" marker-end="url(#arr-muted)"/>')
    parts.append(text_el(135, 315, "x ∈ ℝᵈ", p["muted"], 24, "middle", SERIF, "700", "italic"))

    # Transition chevron
    parts.append(glow_path("M 252 255 L 308 255", p["gold"], 3.4, p, 'marker-end="url(#arr-gold)"'))

    # RIGHT: 4-stream mHC4 parallel highway!
    stream_cols = [p["blue"], p["teal"], p["purple"], p["green"]]
    stream_names = ["blue", "teal", "purple", "green"]
    ys = [205.0, 255.0, 305.0, 355.0]
    x_start, x_end = 375.0, 1080.0

    # Top mathematical header (single clean equation)
    parts.append(text_el(730, 52, "Xℓ ∈ ℝ⁴ˣᵈ", p["ink"], 30, "middle", SERIF, "700", "italic"))

    # Cross-mixing H_res web (complete 4x4 bipartite web on the left portion)
    xm0, xm1 = 445.0, 615.0
    for i, y1 in enumerate(ys):
        for j, y2 in enumerate(ys):
            op = "0.65" if i == j else "0.28"
            sw = "2.2" if i == j else "1.4"
            parts.append(f'<line x1="{xm0}" y1="{y1}" x2="{xm1}" y2="{y2}" stroke="{stream_cols[i]}" stroke-width="{sw}" opacity="{op}"/>')
    parts.append(text_el((xm0 + xm1) / 2, 398, "Hʳᵉˢ (4×4)", p["blue"], 19, "middle", SERIF, "700", "italic"))

    # 4 parallel streams with glow
    for i, (y, col, cname) in enumerate(zip(ys, stream_cols, stream_names)):
        parts.append(glow_path(f"M {x_start} {y} L {x_end} {y}", col, 3.6, p, f'marker-end="url(#arr-{cname})"'))
        parts.append(text_el(x_start - 26, y + 6, f"x⁽{i+1}⁾", col, 18, "middle", SERIF, "700", "italic"))

    # Sublayer block f above streams
    fx, fy, fw, fh = 760.0, 95.0, 128.0, 62.0
    parts.append(box(fx, fy, fw, fh, p["gold"], p, rx=12, sw=2.6))
    parts.append(text_el(fx + fw / 2, fy + 40, "f", p["ink"], 30, "middle", SERIF, "700", "italic"))

    # h^pre arrows from all 4 streams into f
    for i, (y, col) in enumerate(zip(ys, stream_cols)):
        x_from = 685.0 + i * 12.0
        parts.append(f'<line x1="{x_from}" y1="{y}" x2="{fx + 22}" y2="{fy + fh}" stroke="{col}" stroke-width="2.1" opacity="0.9"/>')
    parts.append(text_el(700, 145, "hᵖʳᵉ", p["ink"], 21, "middle", SERIF, "700", "italic"))

    # h^post arrows from f back to all 4 streams
    for i, (y, col) in enumerate(zip(ys, stream_cols)):
        x_to = 935.0 + i * 16.0
        parts.append(f'<line x1="{fx + fw - 22}" y1="{fy + fh}" x2="{x_to}" y2="{y - 5}" stroke="{p["gold"]}" stroke-width="2.2" marker-end="url(#arr-gold)"/>')
    parts.append(text_el(950, 145, "hᵖᵒˢᵗ", p["gold"], 21, "middle", SERIF, "700", "italic"))

    return svg_wrap(w, h, "\n".join(parts), p)


# ---------------------------------------------------------------------------
# 5. Birkhoff Polytope & Sinkhorn-Knopp Matrix Convergence + Signal Stability
# ---------------------------------------------------------------------------
def make_05_birkhoff_sinkhorn(p: dict[str, str]) -> str:
    w, h = 1140, 440
    parts = []

    # --- LEFT: Geometric Birkhoff Polytope (3D-projected convex hull) ---
    cx, cy = 225.0, 198.0
    verts = [
        (cx - 120, cy - 28, "P₁"),
        (cx - 32,  cy - 126, "P₂"),
        (cx + 110, cy - 80, "P₃"),
        (cx + 138, cy + 42, "P₄"),
        (cx + 24,  cy + 126, "P₅"),
        (cx - 100, cy + 88, "P₆"),
    ]
    # Outer hull polygon
    poly_d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y, _ in verts) + " Z"
    parts.append(f'<path d="{poly_d}" fill="{p["blue"]}" fill-opacity="0.12" stroke="{p["blue"]}" stroke-width="2.6"/>')
    # Internal wireframe diagonals for 3D polytope depth
    inner_edges = [(0, 2), (1, 4), (2, 5), (0, 3), (1, 3), (4, 0)]
    for a, b in inner_edges:
        x1, y1, _ = verts[a]
        x2, y2, _ = verts[b]
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{p["blue"]}" stroke-width="1.2" opacity="0.32" stroke-dasharray="4 4"/>')
    # Vertices (permutation matrices)
    for x, y, lbl in verts:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6.5" fill="{p["teal"]}" stroke="{p["ink"]}" stroke-width="1.6"/>')
        dx = -24 if x < cx - 60 else (24 if x > cx + 60 else 0)
        dy = -16 if y < cy - 70 else (24 if y > cy + 70 else 5)
        parts.append(text_el(x + dx, y + dy, lbl, p["teal"], 16, "middle", SERIF, "700", "italic"))
    # Trajectory from outside unstable point -> projected inside Birkhoff polytope!
    parts.append(f'<circle cx="48" cy="72" r="7" fill="{p["coral"]}"/>')
    parts.append(f'<path d="M 55 78 Q 130 130, {cx + 12:.1f} {cy - 8:.1f}" stroke="{p["gold"]}" stroke-width="2.8" stroke-dasharray="5 4" marker-end="url(#arr-gold)"/>')
    parts.append(f'<circle cx="{cx + 18:.1f}" cy="{cy - 4:.1f}" r="9.5" fill="{p["gold"]}" stroke="{p["ink"]}" stroke-width="2.2"/>')
    parts.append(text_el(cx + 50, cy - 12, "Hʳᵉˢ", p["gold"], 21, "middle", SERIF, "700", "italic"))
    parts.append(text_el(cx, 412, "‖Hʳᵉˢ‖₂ ≤ 1", p["blue"], 21, "middle", SERIF, "700"))

    # --- MIDDLE: 4x4 Sinkhorn Doubly-Stochastic Heatmap Matrix ---
    mat = [
        [0.52, 0.18, 0.19, 0.11],
        [0.14, 0.56, 0.15, 0.15],
        [0.21, 0.12, 0.49, 0.18],
        [0.13, 0.14, 0.17, 0.56],
    ]
    mx0, my0, cell = 475.0, 100.0, 56.0
    for r in range(4):
        for c in range(4):
            val = mat[r][c]
            cx_m = mx0 + c * cell
            cy_m = my0 + r * cell
            col = p["gold"] if r == c else p["blue"]
            op = 0.15 + val * 1.15
            parts.append(
                f'<rect x="{cx_m + 3:.1f}" y="{cy_m + 3:.1f}" width="{cell - 6:.1f}" height="{cell - 6:.1f}" rx="7" '
                f'fill="{col}" fill-opacity="{min(0.82, op):.2f}" stroke="{col}" stroke-width="1.6" stroke-opacity="0.7"/>'
            )
            parts.append(text_el(cx_m + cell / 2, cy_m + cell / 2 + 6, f"{val:.2f}", p["ink"], 15, "middle", SANS, "700"))
        # Row sum = 1
        parts.append(text_el(mx0 + 4 * cell + 24, my0 + r * cell + cell / 2 + 6, "= 1", p["green"], 15, "middle", SANS, "700"))
    for c in range(4):
        parts.append(text_el(mx0 + c * cell + cell / 2, my0 + 4 * cell + 24, "= 1", p["green"], 15, "middle", SANS, "700"))
    parts.append(text_el(mx0 + 2 * cell, 76, "Sinkhorn (20×)", p["ink"], 20, "middle", SANS, "700"))

    # --- RIGHT: Signal Norm Across 40 Sublayers (Unconstrained Exploding vs mHC4 Flat 1.0) ---
    gx0, gx1 = 815.0, 1090.0
    gy0, gy1 = 95.0, 335.0
    parts.append(f'<line x1="{gx0}" y1="{gy1}" x2="{gx1}" y2="{gy1}" stroke="{p["muted"]}" stroke-width="1.8"/>')
    parts.append(f'<line x1="{gx0}" y1="{gy0}" x2="{gx0}" y2="{gy1}" stroke="{p["muted"]}" stroke-width="1.8"/>')
    # Exploding coral curve (unconstrained)
    exp_pts = []
    for k in range(41):
        u = k / 40.0
        x = gx0 + u * (gx1 - gx0)
        y = (gy1 - 55) - 185 * (u ** 2.6)
        exp_pts.append((x, max(gy0, y)))
    parts.append(glow_path("M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in exp_pts), p["coral"], 2.8, p))
    parts.append(text_el(gx1 - 12, gy0 + 18, "HC", p["coral"], 16, "end", SANS, "700"))

    # Stable green/gold flat curve (mHC4 = ~1.0)
    y_st = gy1 - 55
    parts.append(glow_path(f"M {gx0} {y_st} L {gx1} {y_st}", p["green"], 3.2, p))
    parts.append(text_el(gx1 - 4, y_st - 12, "mHC4", p["green"], 16, "end", SANS, "700"))
    parts.append(text_el((gx0 + gx1) / 2, gy1 + 28, "40 sublayers", p["muted"], 15, "middle", SANS, "600"))
    parts.append(text_el(gx0 - 12, y_st + 5, "1", p["green"], 15, "end", SANS, "700"))

    return svg_wrap(w, h, "\n".join(parts), p)


# ---------------------------------------------------------------------------
# 6. GPU Optimization (2.46x Speedup) + Log-Domain Sinkhorn Fix (Step 7,563)
# ---------------------------------------------------------------------------
def make_06_gpu_and_logdomain(p: dict[str, str]) -> str:
    w, h = 1120, 420
    parts = []

    # --- TOP HALF: Eager Fragmented vs Fused 0-Break Timeline + Speedup ---
    # Eager fragmented bar (45.1 h / 18.5k tok/s)
    parts.append(text_el(55, 82, "Before", p["coral"], 18, "start", SANS, "700"))
    x = 155.0
    for i in range(18):
        bw = 22.0 if i % 3 != 0 else 14.0
        parts.append(f'<rect x="{x:.1f}" y="58" width="{bw:.1f}" height="34" rx="4" fill="{p["coral"]}" fill-opacity="0.65"/>')
        x += bw + 12.0  # visible red idle gaps (graph breaks!)
    parts.append(text_el(790, 82, "18.5k tok/s · 45.1 h", p["coral"], 18, "start", SANS, "700"))

    # Fused Triton + custom_op bar (19.2 h / 45.4k tok/s) — 2.46x shorter!
    parts.append(text_el(55, 152, "After", p["green"], 18, "start", SANS, "700"))
    parts.append(box(155, 128, 255, 34, p["green"], p, rx=7, sw=2.4))
    parts.append(f'<rect x="157" y="130" width="251" height="30" rx="5" fill="{p["green"]}" fill-opacity="0.45"/>')
    parts.append(text_el(282, 151, "0 graph breaks", p["ink"], 14, "middle", SANS, "700"))
    parts.append(text_el(432, 152, "45.4k tok/s · 19.2 h", p["green"], 18, "start", SANS, "700"))
    # Big 2.46x badge
    parts.append(box(660, 124, 96, 42, p["gold"], p, rx=10, sw=2.4))
    parts.append(text_el(708, 152, "2.46×", p["gold"], 23, "middle", SANS, "800"))

    # Divider
    parts.append(f'<line x1="55" y1="212" x2="1065" y2="212" stroke="{p["grid"]}" stroke-width="1.5" stroke-dasharray="5 6"/>')

    # --- BOTTOM HALF: Step 7,563 FP32 Underflow -> Log-Domain Sinkhorn ---
    # Left box: exp-space collapse
    parts.append(box(85, 250, 390, 120, p["coral"], p, rx=14, sw=2.4))
    parts.append(text_el(280, 294, "exp(−170) → 0.0", p["coral"], 24, "middle", SERIF, "700"))
    parts.append(text_el(280, 338, "0 / 0 = NaN", p["ink"], 22, "middle", SANS, "700"))
    parts.append(text_el(280, 398, "step 7,563", p["coral"], 15, "middle", SANS, "600"))

    # Arrow
    parts.append(glow_path("M 505 310 L 605 310", p["gold"], 3.6, p, 'marker-end="url(#arr-gold)"'))

    # Right box: log-domain subtraction
    parts.append(box(635, 250, 405, 120, p["teal"], p, rx=14, sw=2.4))
    parts.append(text_el(837, 296, "M ← M − logsumexp(M)", p["teal"], 22, "middle", SERIF, "700"))
    parts.append(text_el(837, 338, "0 divisions · 0 NaN", p["ink"], 20, "middle", SANS, "700"))
    parts.append(text_el(837, 398, "→ step 18,310", p["green"], 15, "middle", SANS, "700"))

    return svg_wrap(w, h, "\n".join(parts), p)


# ---------------------------------------------------------------------------
# 7. Real 3B Validation Curves (all 4 runs, 74 points from val_curves_3b.json)
# ---------------------------------------------------------------------------
def make_07_curves_3b_real(p: dict[str, str]) -> str:
    w, h = 1140, 520
    parts = []
    px0, px1 = 105.0, 955.0
    py0, py1 = 48.0, 445.0
    tmin, tmax = 0.25, 3.02
    ymin, ymax = 2.80, 3.66

    def sx(tb: float) -> float:
        return px0 + (tb - tmin) / (tmax - tmin) * (px1 - px0)

    def sy(ce: float) -> float:
        return py1 - (ce - ymin) / (ymax - ymin) * (py1 - py0)

    # Subtle cooldown zone shading (2.1B -> 3.0B)
    x_cd = sx(2.10)
    parts.append(f'<rect x="{x_cd:.1f}" y="{py0:.1f}" width="{px1 - x_cd:.1f}" height="{py1 - py0:.1f}" fill="{p["gold"]}" fill-opacity="0.055"/>')
    parts.append(f'<line x1="{x_cd:.1f}" y1="{py0:.1f}" x2="{x_cd:.1f}" y2="{py1:.1f}" stroke="{p["gold"]}" stroke-width="1.5" stroke-dasharray="5 5" opacity="0.55"/>')
    parts.append(text_el(x_cd + 10, py0 + 22, "Cooldown", p["gold"], 15, "start", SANS, "700"))

    # Horizontal grid + Y ticks
    for yt in (2.80, 2.90, 3.00, 3.10, 3.20, 3.30, 3.40, 3.50, 3.60):
        yy = sy(yt)
        parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{p["grid"]}" stroke-width="1" stroke-dasharray="3 5"/>')
        parts.append(text_el(px0 - 14, yy + 6, f"{yt:.2f}", p["muted"], 15, "end", SANS, "500"))

    # X ticks
    for xt in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        xx = sx(xt)
        parts.append(f'<line x1="{xx:.1f}" y1="{py1}" x2="{xx:.1f}" y2="{py1+7}" stroke="{p["muted"]}" stroke-width="1.8"/>')
        parts.append(text_el(xx, py1 + 28, f"{xt:.1f}B", p["muted"], 15, "middle", SANS, "500"))

    # Axes
    parts.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="{p["muted"]}" stroke-width="2" opacity="{p["axis_op"]}"/>')
    parts.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="{p["muted"]}" stroke-width="2" opacity="{p["axis_op"]}"/>')
    parts.append(text_el(px0 - 14, py0 - 14, "CE", p["ink"], 17, "end", SANS, "700"))
    parts.append(text_el(px1, py1 + 52, "Tokens", p["muted"], 15, "end", SANS, "600"))

    # Target baseline dashed horizontal line (3.008244)
    y_tgt = sy(3.008244)
    parts.append(f'<line x1="{px0}" y1="{y_tgt:.1f}" x2="{px1}" y2="{y_tgt:.1f}" stroke="{p["muted"]}" stroke-width="1.8" stroke-dasharray="7 5" opacity="0.8"/>')

    # Real curves
    specs = [
        ("baseline",    p["muted"],  2.6, "Baseline  3.0082",  -12),
        ("v5_iso",      p["blue"],   2.8, "Hubble ISO  2.9787", -1),
        ("v5_combined", p["purple"], 2.8, "Hubble  2.9562", 11),
        ("v8",          p["gold"],   4.0, "Webb  2.8903", 5),
    ]
    for key, col, sw, lbl, dy in specs:
        pts = [(sx(tok / 1e9), sy(ce)) for _, tok, ce in DATA[key] if tok / 1e9 >= tmin]
        d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        if key == "v8":
            parts.append(glow_path(d, col, sw, p))
        else:
            parts.append(f'<path d="{d}" stroke="{col}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"/>')
        lx, ly = pts[-1]
        r_dot = 6.0 if key == "v8" else 4.5
        parts.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="{r_dot}" fill="{col}"/>')
        parts.append(text_el(lx + 12, ly + dy, lbl, col, 16 if key == "v8" else 14, "start", SANS, "700"))

    # Crossing highlight: v8 crosses 3.0082 at 2.499B (-501M tokens!) in clean empty band below v8
    xc = sx(2.49856)
    yc = sy(3.005315)
    x_end = sx(2.99991)
    parts.append(f'<line x1="{xc:.1f}" y1="{yc:.1f}" x2="{xc:.1f}" y2="{py1}" stroke="{p["green"]}" stroke-width="1.8" stroke-dasharray="4 4"/>')
    parts.append(f'<circle cx="{xc:.1f}" cy="{yc:.1f}" r="7" fill="{p["green"]}" stroke="{p["ink"]}" stroke-width="2"/>')
    yb = sy(2.818)
    parts.append(f'<line x1="{xc+5:.1f}" y1="{yb:.1f}" x2="{x_end-5:.1f}" y2="{yb:.1f}" stroke="{p["green"]}" stroke-width="2.4" marker-start="url(#arr-green)" marker-end="url(#arr-green)"/>')
    parts.append(text_el((xc + x_end) / 2, yb - 10, "−501M tok (−16.7%)", p["green"], 14, "middle", SANS, "700"))

    return svg_wrap(w, h, "\n".join(parts), p)


# ---------------------------------------------------------------------------
# 8. Zero-Shot Benchmarks Grouped Bars (Real verified lm_eval numbers)
# ---------------------------------------------------------------------------
def make_08_benchmarks_zeroshot(p: dict[str, str]) -> str:
    w, h = 1100, 450
    parts = []
    px0, px1 = 90.0, 1045.0
    py0, py1 = 65.0, 365.0
    ymax = 74.0

    def sy(v: float) -> float:
        return py1 - (v / ymax) * (py1 - py0)

    # Grid
    for yt in (0, 20, 40, 60):
        yy = sy(yt)
        parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{p["grid"]}" stroke-width="1" stroke-dasharray="3 5"/>')
        parts.append(text_el(px0 - 12, yy + 5, f"{yt}%", p["muted"], 15, "end", SANS, "500"))
    parts.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="{p["muted"]}" stroke-width="2"/>')

    # (name, base, v5c, v8, se_v8, delta_str, sig)
    tasks = [
        ("HellaSwag",  32.60, 34.39, 36.27, 0.48, "+3.66***"),
        ("PIQA",       64.85, 64.58, 66.49, 1.10, "+1.63"),
        ("ARC-Easy",   54.63, 54.25, 57.95, 1.01, "+3.32*"),
        ("ARC-Chall.", 26.37, 25.85, 27.73, 1.31, "+1.37"),
        ("Macro Avg",  44.61, 44.77, 47.11, 0.0,  "+2.50"),
    ]
    n = len(tasks)
    group_w = (px1 - px0) / n
    bw = 38.0
    gap = 8.0

    for i, (name, b_val, v5_val, v8_val, se, dstr) in enumerate(tasks):
        gx = px0 + (i + 0.5) * group_w
        if i == 4:
            # Subtle separator before Macro Avg
            sep_x = px0 + i * group_w
            parts.append(f'<line x1="{sep_x:.1f}" y1="{py0+10}" x2="{sep_x:.1f}" y2="{py1}" stroke="{p["grid"]}" stroke-width="1.5" stroke-dasharray="5 5"/>')
        bars = [
            (gx - bw - gap - bw / 2, b_val,  p["muted"],  "0.55"),
            (gx - bw / 2,            v5_val, p["purple"], "0.65"),
            (gx + gap + bw / 2,      v8_val, p["gold"],   "0.88"),
        ]
        for bx, val, col, op in bars:
            by = sy(val)
            bh = py1 - by
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="6" '
                f'fill="{col}" fill-opacity="{op}" stroke="{col}" stroke-width="2"/>'
            )
        # Error bar on v8
        v8_cx = gx + gap + bw
        v8_top = sy(v8_val)
        if se > 0:
            e_top = sy(v8_val + se)
            e_bot = sy(v8_val - se)
            parts.append(f'<line x1="{v8_cx:.1f}" y1="{e_top:.1f}" x2="{v8_cx:.1f}" y2="{e_bot:.1f}" stroke="{p["ink"]}" stroke-width="1.8"/>')
            parts.append(f'<line x1="{v8_cx-5:.1f}" y1="{e_top:.1f}" x2="{v8_cx+5:.1f}" y2="{e_top:.1f}" stroke="{p["ink"]}" stroke-width="1.8"/>')
            parts.append(f'<line x1="{v8_cx-5:.1f}" y1="{e_bot:.1f}" x2="{v8_cx+5:.1f}" y2="{e_bot:.1f}" stroke="{p["ink"]}" stroke-width="1.8"/>')
        # Value + delta badge above v8
        parts.append(text_el(v8_cx, v8_top - 26, dstr, p["green"], 15, "middle", SANS, "700"))
        parts.append(text_el(v8_cx, v8_top - 8, f"{v8_val:.1f}%", p["gold"], 14, "middle", SANS, "700"))
        # Task label
        parts.append(text_el(gx, py1 + 30, name, p["ink"] if i < 4 else p["gold"], 16, "middle", SANS, "700"))

    # Minimal top-right legend (3 pills)
    leg = [("Base", p["muted"]), ("v5_comb", p["purple"]), ("v8_mhc4", p["gold"])]
    lx = 695.0
    for lbl, col in leg:
        parts.append(f'<rect x="{lx:.1f}" y="22" width="16" height="16" rx="4" fill="{col}" fill-opacity="0.85"/>')
        parts.append(text_el(lx + 24, 36, lbl, col, 15, "start", SANS, "700"))
        lx += 118.0

    return svg_wrap(w, h, "\n".join(parts), p)


# ---------------------------------------------------------------------------
# 9. Cooldown Zoom (2.1B -> 3.0B) — Same CE with 501.4M Fewer Tokens (-16.7%)
# ---------------------------------------------------------------------------
def make_09_cooldown_zoom_501m(p: dict[str, str]) -> str:
    w, h = 1280, 680
    px0, px1 = 135.0, 965.0
    py0, py1 = 92.0, 565.0
    tmin, tmax = 2.10, 3.00
    ymin, ymax = 2.86, 3.20

    def sx(tb: float) -> float:
        return px0 + (tb - tmin) / (tmax - tmin) * (px1 - px0)

    def sy(ce: float) -> float:
        return py1 - (ce - ymin) / (ymax - ymin) * (py1 - py0)

    parts = [
        f'<defs>\n'
        f'  <marker id="arr-axis" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M 1 1.8 L 8.8 5 L 1 8.2 z" fill="{p["axis"]}"/></marker>\n'
        f'  <marker id="arr-gold9" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
        f'<path d="M 1 1.6 L 9 5 L 1 8.4 z" fill="{p["gold"]}"/></marker>\n'
        f'</defs>'
    ]

    xc = sx(2.49856)
    x_end = sx(2.99991)
    y_tgt = sy(3.008244)
    yc = sy(3.005315)
    parts.append(
        f'<rect x="{xc:.1f}" y="{y_tgt:.1f}" width="{x_end - xc:.1f}" height="{py1 - y_tgt:.1f}" '
        f'fill="{p["gold"]}" fill-opacity="{p["band_op"]}"/>'
    )

    for yt in (2.90, 2.95, 3.00, 3.05, 3.10, 3.15, 3.20):
        yy = sy(yt)
        parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{p["grid"]}" stroke-width="1" stroke-dasharray="3 6" opacity="0.65"/>')
        parts.append(f'<line x1="{px0 - 6}" y1="{yy:.1f}" x2="{px0 + 6}" y2="{yy:.1f}" stroke="{p["axis"]}" stroke-width="1.8"/>')
        parts.append(f'<text x="{px0 - 16:.1f}" y="{yy + 6:.1f}" fill="{p["muted"]}" font-family="{SERIF}" font-size="21" text-anchor="end">{yt:.2f}</text>')

    for k in range(10):
        xt = 2.1 + k * 0.1
        xx = sx(xt)
        parts.append(f'<line x1="{xx:.1f}" y1="{py1 - 6}" x2="{xx:.1f}" y2="{py1 + 6}" stroke="{p["axis"]}" stroke-width="1.8"/>')
        if k in (0, 2, 4, 6, 8, 9):
            col = p["gold"] if k == 4 else p["muted"]
            wt = "700" if k == 4 else "400"
            parts.append(f'<text x="{xx:.1f}" y="{py1 + 34:.1f}" fill="{col}" font-family="{SERIF}" font-size="21" font-weight="{wt}" text-anchor="middle">{xt:.1f}</text>')

    parts.append(f'<line x1="{px0}" y1="{py1}" x2="{px1 + 18}" y2="{py1}" stroke="{p["axis"]}" stroke-width="2.2" marker-end="url(#arr-axis)"/>')
    parts.append(f'<line x1="{px0}" y1="{py1}" x2="{px0}" y2="{py0 - 18}" stroke="{p["axis"]}" stroke-width="2.2" marker-end="url(#arr-axis)"/>')
    parts.append(f'<text x="{px0 - 48:.1f}" y="{py0 - 36:.1f}" fill="{p["muted"]}" font-family="{SERIF}" font-size="26" text-anchor="start">CE di validazione congelata (nats)</text>')
    parts.append(f'<text x="{(px0 + px1) / 2:.1f}" y="{py1 + 78:.1f}" fill="{p["muted"]}" font-family="{SERIF}" font-size="26" text-anchor="middle">miliardi di token (cooldown)</text>')

    parts.append(f'<line x1="{px0}" y1="{y_tgt:.1f}" x2="{x_end:.1f}" y2="{y_tgt:.1f}" stroke="{p["muted"]}" stroke-width="2.0" stroke-dasharray="6 6" opacity="0.85"/>')
    parts.append(f'<text x="{px0 + 14:.1f}" y="{y_tgt + 28:.1f}" fill="{p["muted"]}" font-family="{SERIF}" font-size="23" text-anchor="start">qualità finale del baseline</text>')

    parts.append(f'<line x1="{xc:.1f}" y1="{yc:.1f}" x2="{xc:.1f}" y2="{py1}" stroke="{p["gold"]}" stroke-width="2.2" stroke-dasharray="5 5"/>')
    parts.append(f'<line x1="{x_end:.1f}" y1="{y_tgt:.1f}" x2="{x_end:.1f}" y2="{py1}" stroke="{p["axis"]}" stroke-width="1.8" stroke-dasharray="5 5" opacity="0.7"/>')

    specs = [
        ("baseline",    p["muted"],  3.2, False, "Baseline",    "3.0082", 0),
        ("v5_iso",      p["blue"],   3.4, False, "v5_iso",      "2.9787", 2),
        ("v5_combined", p["purple"], 3.4, False, "v5_combined", "2.9562", 4),
        ("v8",          p["gold"],   4.6, True,  "v8_mhc4",     "2.8903", 0),
    ]
    for key, col, sw, glow, name, val, dy in specs:
        pts = [(sx(tok / 1e9), sy(ce)) for _, tok, ce in DATA[key] if tok / 1e9 >= 2.10]
        d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        if glow:
            parts.append(f'<path d="{d}" stroke="{col}" stroke-width="{sw * 2.5:.1f}" stroke-opacity="{p["glow_op"]}" stroke-linecap="round" stroke-linejoin="round"/>')
        parts.append(f'<path d="{d}" stroke="{col}" stroke-width="{sw:.1f}" stroke-linecap="round" stroke-linejoin="round"/>')
        lx, ly = pts[-1]
        parts.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="{7.5 if glow else 6.0}" fill="{col}"/>')
        parts.append(
            f'<text x="{lx + 20:.1f}" y="{ly + 8 + dy:.1f}" font-family="{SERIF}" font-size="25" text-anchor="start">'
            f'<tspan fill="{col}" font-weight="{"700" if glow else "600"}">{name}</tspan>'
            f'<tspan fill="{p["ink"]}" dx="12" font-weight="{"700" if glow else "400"}">{val}</tspan>'
            f'</text>'
        )

    parts.append(f'<circle cx="{xc:.1f}" cy="{yc:.1f}" r="14" fill="{p["gold"]}" fill-opacity="0.25"/>')
    parts.append(f'<circle cx="{xc:.1f}" cy="{yc:.1f}" r="8.5" fill="{p["gold"]}" stroke="{p["ink"]}" stroke-width="2"/>')

    y_arr = py1 - 24.0
    parts.append(f'<line x1="{xc + 8:.1f}" y1="{y_arr:.1f}" x2="{x_end - 8:.1f}" y2="{y_arr:.1f}" stroke="{p["gold"]}" stroke-width="6.5" stroke-opacity="{p["glow_op"]}" stroke-linecap="round"/>')
    parts.append(f'<line x1="{xc + 8:.1f}" y1="{y_arr:.1f}" x2="{x_end - 8:.1f}" y2="{y_arr:.1f}" stroke="{p["gold"]}" stroke-width="3.2" marker-start="url(#arr-gold9)" marker-end="url(#arr-gold9)"/>')

    tx = sx(2.74)
    parts.append(f'<text x="{tx:.1f}" y="148" fill="{p["ink"]}" font-family="{SERIF}" font-size="31" font-weight="600" text-anchor="middle">stessa CE del baseline</text>')
    parts.append(f'<text x="{tx:.1f}" y="190" fill="{p["gold"]}" font-family="{SERIF}" font-size="31" font-weight="700" text-anchor="middle">con 501.4M token in meno (−16.7%)</text>')

    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" fill="none">\n'
        + "\n".join(parts)
        + "\n</svg>\n"
    )


GENERATORS = [
    ("01_miniple_block.svg", make_01_miniple_block),
    ("02_wsd_basin_and_decomposition.svg", make_02_wsd_basin_and_decomp),
    ("03_sparse_vs_dense_ple.svg", make_03_sparse_vs_dense_ple),
    ("04_mhc4_streams.svg", make_04_mhc4_streams),
    ("05_birkhoff_sinkhorn.svg", make_05_birkhoff_sinkhorn),
    ("06_gpu_and_logdomain.svg", make_06_gpu_and_logdomain),
    ("07_curves_3b_real.svg", make_07_curves_3b_real),
    ("08_benchmarks_zeroshot.svg", make_08_benchmarks_zeroshot),
    ("09_cooldown_zoom_501m.svg", make_09_cooldown_zoom_501m),
]


def main() -> None:
    for theme, pal in PALETTES.items():
        d = OUT_ROOT / theme
        d.mkdir(parents=True, exist_ok=True)
        for fname, fn in GENERATORS:
            (d / fname).write_text(fn(pal), encoding="utf-8")
        print(f"Wrote {len(GENERATORS)} transparent SVGs to {d}")


if __name__ == "__main__":
    main()
