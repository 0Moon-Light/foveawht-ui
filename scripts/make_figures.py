#!/usr/bin/env python3
"""Render the training-curve figure for the README from the real train logs.

  python scripts/make_figures.py
  -> assets/fig_training.svg  (stage 1 + stage 2, val split)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

BG = "#0A0E17"
CARD = "#0D121C"
GRID = "#1B2435"
TEXT = "#E7EEF8"
MUTED = "#8694AA"
CYAN = "#38BDF8"
AMBER = "#FBBF24"
GREEN = "#34D399"
VIOLET = "#A78BFA"
PINK = "#F472B6"
ORANGE = "#FB923C"


def load(fn):
    rows = [json.loads(l) for l in open(ROOT / fn)]
    return [r for r in rows if "val" in r]


def _svg_architecture():
    W, H = 1640, 728
    CYAN, AMBER, GREEN, VIOLET, MUTED, TEXT = "#38BDF8", "#FBBF24", "#34D399", "#A78BFA", "#8694AA", "#E7EEF8"
    CARD, BORDER, BG, SOFT = "#0D121C", "#1B2435", "#0A0E17", "#94A3B8"
    SANS = "DejaVu Sans, Segoe UI, Helvetica, Arial, sans-serif"
    MONO = "DejaVu Sans Mono, ui-monospace, Menlo, monospace"
    o = []
    add = o.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'font-family="{SANS}">')
    add('<defs>'
        '<linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0" stop-color="#0C1220"/><stop offset="1" stop-color="#080B12"/></linearGradient>'
        '<marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0,0.6 L9,5 L0,9.4 z" fill="#5B6D88"/></marker>'
        '<filter id="sh" x="-10%" y="-10%" width="120%" height="130%">'
        '<feDropShadow dx="0" dy="3" stdDeviation="5" flood-color="#000" flood-opacity="0.45"/></filter>'
        '</defs>')
    add(f'<rect width="{W}" height="{H}" fill="url(#bg)"/>')

    def txt(x, y, s, size=15, fill=TEXT, weight="normal", family=SANS, anchor="start", spacing=None, opacity=None):
        extra = f' letter-spacing="{spacing}"' if spacing else ""
        extra += f' opacity="{opacity}"' if opacity else ""
        s = (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
        add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
            f'font-family="{family}" text-anchor="{anchor}"{extra}>{s}</text>')

    def card(x, y, w, h, title, lines, accent, title_color=TEXT, rx=14, fill=CARD, dash=None, tsize=19,
             lsize=13.5, lh=21, mono_first=False):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        add(f'<g filter="url(#sh)"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
            f'stroke="{BORDER}" stroke-width="1.5"{d}/></g>')
        add(f'<path d="M{x + rx}, {y + 1} h30" stroke="{accent}" stroke-width="3.5" stroke-linecap="round"/>')
        if title:
            txt(x + 22, y + 33, title, tsize, title_color, "bold")
        yy = y + 33 + (lh + 7 if title else 0) - (6 if title else 0)
        for i, ln in enumerate(lines):
            if isinstance(ln, tuple):
                s, col, fam = ln
            else:
                s, col, fam = ln, MUTED, MONO
            txt(x + 22, yy, s, lsize, col, "normal", fam)
            yy += lh

    def arrow(x1, y1, x2, y2):
        add(f'<line x1="{x1}" y1="{y1}" x2="{x2 - 2}" y2="{y2}" stroke="#5B6D88" stroke-width="2.2" '
            f'marker-end="url(#arr)"/>')

    def section(y, label):
        txt(28, y, label, 13, MUTED, "bold", MONO, spacing="1.6")

    # ================= row 1 ================================================
    section(34, "1 · SPECTRAL FRONT-END  +  SPATIAL ROUTER  +  COARSE CARD HEAD")
    y1, h1 = 46, 152
    card(28, y1, 232, h1, "Screen input", [
        ("RGB · 1920×1080 (replicate-pad)", TEXT, SANS),
        "8 pt → 16 px tiles", "120 × 68 = 8160 tiles", "batch 1 · raw [0, 1] floats",
    ], SOFT)
    arrow(260, y1 + 76, 296, y1 + 76)
    card(296, y1, 316, h1, "Fused Spectral Stem", [
        ("RGB → YCoCg → 16×16 block WHT", TEXT, SANS),
        "H₁₆ · X · H₁₆  → 768 coeffs / tile", "one Triton kernel · BF16 tl.dot", "FP32 accumulate · 0 parameters",
    ], CYAN, title_color=CYAN)
    arrow(612, y1 + 76, 648, y1 + 76)
    card(648, y1, 214, h1, "Token projection", [
        ("Linear 768 → 192", TEXT, SANS), "LayerNorm", "grid 120 × 68 × 192",
    ], SOFT)
    arrow(862, y1 + 76, 898, y1 + 76)
    card(898, y1, 240, h1, "Periphery ∥ branch", [
        ("8×8 adaptive avg-pool", TEXT, SANS), "→ 64 layout tokens", "always kept (global context)",
    ], SOFT)
    arrow(1138, y1 + 76, 1178, y1 + 76)
    card(1178, y1, 434, h1, "Spatial router + coarse card head", [
        ("tile grid → DWConv 3×3 (d=1,2) + 1×1 → 64 ch", TEXT, SANS),
        "focal γ=2 + pairwise InfoNCE ranking",
        "top-M = 512 hard top-k  →  92.9 % pruned",
        "8×8 coarse card head → 64 extra tokens",
    ], GREEN, title_color=GREEN)

    # ================= delta band =========================================
    bx, by, bw, bh = 28, 220, 1584, 96
    add(f'<g filter="url(#sh)"><rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="14" fill="#100E0A" '
        f'stroke="#3B2E12" stroke-width="1.5"/></g>')
    add(f'<path d="M{bx + 14}, {by + 1} h30" stroke="{AMBER}" stroke-width="3.5" stroke-linecap="round"/>')
    txt(bx + 24, by + 31, "Temporal Delta-WHT cache", 18, AMBER, "bold")
    txt(bx + 24 + 330, by + 31, "live video: cache 768-d WHT + tokens per tile, transform only what moved", 13.5, MUTED, "normal", SANS)
    steps = [
        (24, "frame t", "pixel tensor on GPU"),
        (214, "tile diff", "mean & max |xₜ − xₜ₋₁| / tile"),
        (448, "thresholds", "mean > τ  OR  max > τ_max"),
        (686, "K changed tiles", "WHT + Linear + LN on K patches only"),
        (1006, "refresh grid", "reuse cached tokens for 8160 − K tiles"),
        (1288, "backbone + decode", "every frame · optional frame gate"),
    ]
    for sx, a, b in steps:
        add(f'<rect x="{bx + sx}" y="{by + 44}" width="200" height="40" rx="9" fill="#15130D" stroke="#3B2E12" stroke-width="1"/>')
        txt(bx + sx + 12, by + 61, a, 12.5, AMBER, "bold", MONO)
        txt(bx + sx + 12, by + 77, b, 11.5, "#C9B98F", "normal", SANS)
        if sx > 24:
            arrow(bx + sx - 14, by + 64, bx + sx - 2, by + 64)

    # ================= row 2 ================================================
    section(352, "2 · FOVEAL BACKBONE  —  4 TRANSFORMER BLOCKS ON 512 + 64 = 576 TOKENS")
    y2, h2 = 364, 150
    card(28, y2, 430, h2, "Shifted Sequency Gate", [
        ("16-ch block WHT → roll(s, shift) → ×(γ + σ(Wg·x)) → WHT⁻¹", TEXT, SANS),
        "shift = (1 + 3·layer) mod 16", "residual add  ·  ~0 extra FLOPs (fixed 16×16 H)",
    ], AMBER, title_color=AMBER)
    arrow(458, y2 + 75, 500, y2 + 75)
    card(500, y2, 456, h2, "2D normalized RoPE attention", [
        ("coords (x/W, y/H) ∈ [0,1]², 6 heads", TEXT, SANS),
        "frequencies 1 → 64 cycles per screen", "same weights at 1080p / 2K / 4K", "foveal + periphery attend jointly",
    ], CYAN, title_color=CYAN)
    arrow(956, y2 + 75, 998, y2 + 75)
    card(998, y2, 356, h2, "FFN + pre-LayerNorm", [
        ("Linear 192 → 384 → 192, GELU", TEXT, SANS), "residual adds around every sub-block", "× 4 blocks  ·  1.58 M params total",
    ], SOFT)
    arrow(1354, y2 + 75, 1396, y2 + 75)
    add(f'<g filter="url(#sh)"><rect x="1396" y="{y2 + 20}" width="216" height="110" rx="14" fill="#0B1019" stroke="{BORDER}" stroke-width="1.5"/></g>')
    txt(1504, y2 + 48, "token state → head", 13.5, TEXT, "bold", SANS, "middle")
    txt(1504, y2 + 70, "512 foveal (gated)", 12.5, GREEN, "normal", MONO, "middle")
    txt(1504, y2 + 88, "+ 64 periphery", 12.5, SOFT, "normal", MONO, "middle")
    txt(1504, y2 + 106, "dim 192", 12.5, MUTED, "normal", MONO, "middle")

    # ================= row 3 ================================================
    section(556, "3 · ANCHOR-FREE HEADS  →  FIXED TOP-K PACKING  →  CLASS-AWARE CPU DEDUP")
    y3, h3 = 568, 132
    card(28, y3, 452, h3, "Foveal + coarse card head", [
        ("centerness · (l, t, r, b) · 5 classes · safe click (x, y)", TEXT, SANS),
        "512 foveal tokens + 64 coarse card tokens", "boxes normalized to padded canvas",
    ], VIOLET, title_color="#C4B5FD")
    arrow(480, y3 + 66, 522, y3 + 66)
    card(522, y3, 452, h3, "In-graph 3×3 max-pool + fixed Top-K", [
        ("local-max → top-64 foveal + top-8 coarse", TEXT, SANS),
        "CUDA Graph packs [1, 72, 10] candidates", "tiny D2H · CPU threshold + class-aware IoU dedup",
    ], VIOLET, title_color="#C4B5FD")
    arrow(974, y3 + 66, 1016, y3 + 66)
    card(1016, y3, 300, h3, "Set-of-Mark payload", [
        ("JSON: id, type, score, box, click", TEXT, SANS), "IDs in reading order", "matches the 15 s demo HUD",
    ], CYAN, title_color=CYAN)
    arrow(1316, y3 + 66, 1358, y3 + 66)
    card(1358, y3, 254, h3, "demo_out / v3_demo.mp4", [
        ("15 s · 1920×1080 · 30 fps", TEXT, SANS), "live frame + Top-M overlay", "latency · Δ tiles · SoM JSON",
    ], GREEN, title_color=GREEN)
    add("</svg>")
    out = ROOT / "assets" / "fig_architecture.svg"
    out.write_text("\n".join(o))
    print("saved", out)


def main():
    s1 = load("results/train_log_v3.jsonl")
    s2 = load("results/train_log_v3_final.jsonl")
    xs1 = [r["epoch"] for r in s1]
    xs2 = [r["epoch"] + len(s1) for r in s2]
    xs = xs1 + xs2
    allrows = s1 + s2
    boundary = len(s1) + 0.5

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.facecolor": BG,
        "axes.facecolor": CARD,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "font.size": 10.5,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), gridspec_kw={"wspace": 0.22})
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(boundary, color="#3A4A63", lw=1.0, ls=(0, (3, 3)), zorder=0)
        ax.set_xlim(0.5, xs[-1] + 0.6)
        ax.set_xlabel("epoch  (v3 upgrade | v3r fine-tune)", color=MUTED)

    # ---------------- (a) detection quality ---------------------------------
    ax = axes[0]
    m50 = [r["val"]["mAP50"] for r in allrows]
    m5095 = [r["val"]["mAP50_95"] for r in allrows]
    ax.plot(xs, m50, color=CYAN, lw=2.4, marker="o", ms=4.5, zorder=3, label="mAP@50")
    ax.fill_between(xs, 0, m50, color=CYAN, alpha=0.10, zorder=1)
    ax.plot(xs, m5095, color=VIOLET, lw=2.2, marker="o", ms=4, zorder=3, label="mAP@50–95")
    ax.fill_between(xs, 0, m5095, color=VIOLET, alpha=0.10, zorder=1)
    ax.scatter([xs[-1]], [m50[-1]], s=46, color=CYAN, edgecolor="#0A0E17", lw=1.5, zorder=5)
    ax.scatter([xs[-1]], [m5095[-1]], s=46, color=VIOLET, edgecolor="#0A0E17", lw=1.5, zorder=5)
    ax.annotate(f"{m50[-1]:.3f}", (xs[-1], m50[-1]), xytext=(0, 9), textcoords="offset points",
                color=CYAN, fontweight="bold", ha="center", fontsize=10)
    ax.annotate(f"{m5095[-1]:.3f}", (xs[-1], m5095[-1]), xytext=(0, -16), textcoords="offset points",
                color=VIOLET, fontweight="bold", ha="center", fontsize=10)
    ax.set_ylim(0.30, 0.86)
    ax.set_ylabel("val mAP (COCO, 200 synthetic screens)", color=MUTED)
    ax.set_title("Detection quality · v3 from v2 checkpoint (spatial router + coarse head)", loc="left",
                 color=TEXT, fontweight="bold", fontsize=10.6)
    ax.legend(loc="lower right", frameon=False, labelcolor=TEXT)
    ax.text(boundary - 0.25, 0.965, "v3 (8 ep, reset router)", color=MUTED, ha="right", fontsize=9.5,
            va="top", transform=ax.get_xaxis_transform())
    ax.text(boundary + 0.25, 0.965, "v3r (6 ep, lr 1.5e-4)", color=MUTED, ha="left", fontsize=9.5,
            va="top", transform=ax.get_xaxis_transform())

    # ---------------- (b) per-class AP50 ------------------------------------
    ax = axes[1]
    colors = {"button": "#F472B6", "input": CYAN, "icon": AMBER, "text": "#A3E635", "card": VIOLET}
    for c, col in colors.items():
        vals = [r["val"]["per_class"][c]["AP50"] for r in allrows]
        ax.plot(xs, vals, color=col, lw=1.9, marker="o", ms=3.2, alpha=0.95)
        ax.annotate(f"{c} {vals[-1]:.2f}", (xs[-1] + 0.35, vals[-1]), color=col, fontsize=9.5,
                    va="center", fontweight="bold")
    ax.set_xlim(0.5, xs[-1] + 2.9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("val AP@50", color=MUTED)
    ax.set_title("Per-class AP@50", loc="left", color=TEXT, fontweight="bold", fontsize=12)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))

    # ---------------- (c) router diagnostics --------------------------------
    ax = axes[2]
    rec = [r["val"]["router"]["topM_ui_recall"] for r in allrows]
    ctr = [r["val"]["router"]["object_center_selected"] for r in allrows]
    prn = [r["val"]["router"]["background_prune"] for r in allrows]
    ax.plot(xs, rec, color=GREEN, lw=2.3, marker="o", ms=4, label="top-M non-card UI tile recall")
    ax.plot(xs, ctr, color=CYAN, lw=2.0, marker="o", ms=3.6, label="object centres selected")
    ax.plot(xs, prn, color=MUTED, lw=1.8, ls=(0, (4, 2)), label="background tiles pruned")
    ax.axhline(0.928, color=AMBER, lw=1.3, ls=(0, (2, 2)), alpha=0.9)
    ax.text(0.7, 0.928 - 0.075, "oracle ranking of the same target: 0.928 (upper bound 0.933)", color=AMBER, fontsize=8.8)
    for vals, col in ((rec, GREEN), (ctr, CYAN), (prn, MUTED)):
        ax.annotate(f"{vals[-1]:.2f}", (xs[-1], vals[-1]), xytext=(5, 0), textcoords="offset points",
                    color=col, fontsize=9.5, va="center", fontweight="bold")
    ax.set_ylim(0.2, 1.04)
    ax.set_xlim(0.5, xs[-1] + 1.0)
    ax.set_ylabel("fraction (val)", color=MUTED)
    ax.set_title("Foveal router · 512 of 8160 tiles selected", loc="left", color=TEXT, fontweight="bold",
                 fontsize=12)
    ax.legend(loc="lower right", frameon=False, labelcolor=TEXT, fontsize=8.8)

    fig.text(0.008, 0.012,
             "Every point is a measured val-split evaluation of the saved checkpoint (results/train_log_v3.jsonl, "
             "results/train_log_v3_final.jsonl). v3 restarts the router from v2; v3r fine-tunes all weights for 6 epochs.",
             color=MUTED, fontsize=8.8)
    fig.subplots_adjust(left=0.045, right=0.985, top=0.90, bottom=0.17)
    out = ROOT / "assets" / "fig_training.svg"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, format="svg", facecolor=BG)
    fig.savefig(out.with_suffix(".png"), dpi=170, facecolor=BG)
    print("saved", out)
    _svg_architecture()


if __name__ == "__main__":
    main()
