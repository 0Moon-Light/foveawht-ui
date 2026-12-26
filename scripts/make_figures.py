#!/usr/bin/env python3
"""Generate the measured figures for the README (minimal monochrome + one accent).

  python scripts/make_figures.py
  -> assets/fig_architecture.svg   (v3 pipeline)
  -> assets/fig_training.svg/.png  (measured val curves, v3 + v3r logs)
  -> assets/fig_v3_summary.svg     (v3 at a glance, measured JSON numbers)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets"

# ---- minimal palette (one accent) -----------------------------------------
BG = "#090A0C"
PANEL = "#101113"
LINE = "#24272D"
GRID = "#1A1C20"
TEXT = "#ECECE8"
MUTED = "#8B9097"
FAINT = "#565C64"
ACCENT = "#D9B36C"
# muted per-class hues (charts only)
CLASS_COLORS = {
    "button": "#D9A28E",
    "input": "#9DB4C0",
    "icon": "#D9B36C",
    "text": "#A8B99B",
    "card": "#B3A6C9",
}

SANS = "DejaVu Sans, Helvetica, Arial, sans-serif"
MONO = "DejaVu Sans Mono, ui-monospace, Menlo, monospace"


def load(fn):
    rows = [json.loads(l) for l in open(ROOT / fn)]
    return [r for r in rows if "val" in r]


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.out = []

    def add(self, s):
        self.out.append(s)

    def rect(self, x, y, w, h, fill=PANEL, stroke=LINE, rx=5, sw=1, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def line(self, x1, y1, x2, y2, stroke=LINE, sw=1, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" '
                 f'stroke-width="{sw}"{d}/>')

    def txt(self, x, y, s, size=12, fill=TEXT, weight="normal", family=SANS,
            anchor="start", spacing=None):
        extra = f' letter-spacing="{spacing}"' if spacing else ""
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
                 f'font-weight="{weight}" font-family="{family}" text-anchor="{anchor}"{extra}>'
                 f'{_esc(s)}</text>')

    def save(self, path):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
                f'width="{self.w}" height="{self.h}" font-family="{SANS}">')
        Path(path).write_text(head + "\n" + "\n".join(self.out) + "\n</svg>")
        print("saved", path)


# ============================================================================
# 1. architecture
# ============================================================================
def _svg_architecture():
    W, H = 1600, 800
    s = Svg(W, H)
    s.rect(0, 0, W, H, fill=BG, stroke="none", rx=0)
    m = 48
    x0, x1 = m, W - m

    # header
    s.rect(x0, 34, 6, 6, fill=ACCENT, stroke="none", rx=1)
    s.txt(x0 + 16, 42, "FoveaWHT-UI v3", size=21, weight="bold", spacing="0.2")
    s.txt(x1, 41, "1,661,524 params · 16 px spectral tiles · 512 + 64 tokens", size=11.5,
          fill=MUTED, family=MONO, anchor="end")
    s.line(x0, 60, x1, 60, stroke=LINE)

    def section(y, idx, label):
        s.txt(x0, y, idx, size=10.5, fill=ACCENT, family=MONO, spacing="1.2")
        s.txt(x0 + 34, y, label, size=10.5, fill=MUTED, family=MONO, spacing="1.2")

    def box(x, y, w, h, title, lines, accent=False, mono_lines=False, tsize=12.5, lsize=10.5,
            lh=17):
        s.rect(x, y, w, h, fill=PANEL, stroke=LINE, rx=5)
        if accent:
            s.line(x + 1, y + 12, x + 1, y + h - 12, stroke=ACCENT, sw=2)
        s.txt(x + 16, y + 24, title, size=tsize, fill=TEXT, weight="bold")
        yy = y + 45
        for ln in lines:
            s.txt(x + 16, yy, ln, size=lsize, fill=MUTED if not mono_lines else MUTED,
                  family=MONO if mono_lines else SANS)
            yy += lh

    def arrow(x, y, length=18):
        s.line(x, y, x + length, y, stroke=FAINT, sw=1.2)
        s.line(x + length - 5, y - 3.5, x + length, y, stroke=FAINT, sw=1.2)
        s.line(x + length - 5, y + 3.5, x + length, y, stroke=FAINT, sw=1.2)

    # ---------------- 01 front-end -----------------------------------------
    y = 92
    section(y - 14, "01", "FRONT-END · ROUTING")
    bw, gap = 286, 22
    boxes = [
        ("Input", ["RGB 1920×1080", "120 × 68 = 8160 tiles", "16 × 16 px, replicate-pad"]),
        ("Fused WHT stem", ["YCoCg → 16×16 block WHT", "768-d / tile, 0 params", "Triton BF16 + FP32 accum."]),
        ("Projection", ["Linear 768 → 192", "LayerNorm", "one token per tile"]),
        ("Spatial router", ["tile grid → DWConv 3×3 d=1,2", "focal γ=2 + pairwise rank", "hard Top-M = 512 (92.9 % pruned)"]),
        ("Coarse card head", ["8×8 adaptive avg-pool", "64 coarse tokens always kept", "8×8 head → large cards/modals"]),
    ]
    x = x0
    for i, (t, ls) in enumerate(boxes):
        box(x, y, bw, 116, t, ls, accent=(i in (1, 3, 4)), mono_lines=False)
        if i < 4:
            arrow(x + bw + 2, y + 58, gap - 4)
        x += bw + gap

    # ---------------- 02 delta strip ---------------------------------------
    y2 = 256
    section(y2 - 14, "02", "TEMPORAL DELTA-WHT CACHE · OPT-IN")
    s.rect(x0, y2, x1 - x0, 98, fill=PANEL, stroke=LINE, rx=5)
    steps = [
        ("frame t", "pixel tensor on GPU"),
        ("tile diff", "mean |Δ| > τ  OR  max |Δ| > τ_max"),
        ("changed tiles only", "re-WHT + projection on K patches"),
        ("reuse cached tokens", "backbone + heads + decode every frame"),
    ]
    sw = (x1 - x0 - 56) / 4
    for i, (t, sub) in enumerate(steps):
        sx = x0 + 20 + i * sw
        s.txt(sx, y2 + 34, t, size=12, fill=TEXT, weight="bold")
        s.txt(sx, y2 + 54, sub, size=10, fill=MUTED, family=MONO)
        if i < 3:
            s.txt(sx + sw - 16, y2 + 40, "→", size=14, fill=FAINT, anchor="end")
    s.line(x0 + 20, y2 + 68, x1 - 20, y2 + 68, stroke=GRID)
    s.txt(x0 + 20, y2 + 86,
          "Live stream: warm median 8 / 8160 tiles changed (0.098 %).  GTX 1650 FP32: 1.22× speedup, 0 / 90 detection mismatches.  "
          "RTX 5060 Ti BF16: 0.98× (no win) → off by default on sm_80+.",
          size=10, fill=MUTED, family=MONO)

    # ---------------- 03 backbone + decode --------------------------------
    y3 = 400
    section(y3 - 14, "03", "BACKBONE · HEADS · DECODE")
    bh = 130
    # backbone boxes
    b1 = x0
    bw2, gap2 = 338, 22
    box(b1, y3, bw2, bh, "Shifted sequency gate", [
        "block WHT 16 ch → per-channel gate",
        "sequency roll (1 + 3·layer) mod 16",
        "residual add · 0 extra FLOPs",
    ], mono_lines=False)
    arrow(b1 + bw2 + 2, y3 + bh // 2, gap2 - 4)
    b2 = b1 + bw2 + gap2
    box(b2, y3, bw2, bh, "2D normalized RoPE attention", [
        "coords (x/W, y/H) ∈ [0, 1] · 6 heads",
        "axial RoPE · same weights at 1080p / 2K / 4K",
        "foveal + periphery attend jointly (SDPA)",
    ])
    arrow(b2 + bw2 + 2, y3 + bh // 2, gap2 - 4)
    b3 = b2 + bw2 + gap2
    box(b3, y3, bw2, bh, "FFN + pre-LayerNorm", [
        "Linear 192 → 384 → 192 · GELU",
        "residual around every sub-block",
        "× 4 blocks · 1.66 M params total",
    ])
    arrow(b3 + bw2 + 2, y3 + bh // 2, gap2 - 4)
    b4 = b3 + bw2 + gap2
    bw4 = x1 - b4
    box(b4, y3, bw4, bh, "Token state → heads", [
        "512 foveal (gated) + 64 periphery",
        "centerness · box · 5 classes · click",
        "coarse 8×8 card head in parallel",
    ], accent=True)

    # decode strip
    y4 = 588
    dh = 112
    steps2 = [
        ("3×3 local max-pool", "on foveal centerness · no full-grid NMS"),
        ("fixed Top-K", "top-64 foveal + top-8 coarse → [1, 72, 10]"),
        ("CUDA Graph replay", "stem + router + blocks + heads + pool + pack"),
        ("CPU micro-dedup", "threshold · class-aware IoU 0.55 · pixel scale"),
    ]
    s.rect(x0, y4, x1 - x0, dh, fill=PANEL, stroke=LINE, rx=5)
    sw = (x1 - x0 - 56) / 4
    for i, (t, sub) in enumerate(steps2):
        sx = x0 + 20 + i * sw
        s.txt(sx, y4 + 34, t, size=12, fill=TEXT, weight="bold")
        s.txt(sx, y4 + 56, sub, size=9.8, fill=MUTED, family=MONO)
        if i < 3:
            s.txt(sx + sw - 16, y4 + 38, "→", size=14, fill=FAINT, anchor="end")
    s.line(x0 + 20, y4 + 70, x1 - 20, y4 + 70, stroke=GRID)
    s.txt(x0 + 20, y4 + 90,
          "CUDA Graph packs every candidate inside the graph; only the [1, 72, 10] tensor leaves → 2.24 ms e2e at 1920×1080 (BF16, RTX 5060 Ti).",
          size=10, fill=MUTED, family=MONO)

    # footer
    s.line(x0, 736, x1, 736, stroke=LINE)
    s.txt(x0, 762, "Measured: val mAP@50 0.799 FP32 / 0.794 BF16  ·  card 0.662  ·  router recall 0.537  ·  real-test mAP@50 0.0022 (YOLO11n 0.090)",
          size=10.5, fill=MUTED, family=MONO)
    s.txt(x1, 762, "foveawht-ui · v3", size=10.5, fill=FAINT, family=MONO, anchor="end")
    s.save(OUT / "fig_architecture.svg")


# ============================================================================
# 2. training curves
# ============================================================================
def _fig_training():
    s1 = load("results/train_log_v3.jsonl")
    s2 = load("results/train_log_v3_final.jsonl")
    xs1 = [r["epoch"] for r in s1]
    xs2 = [r["epoch"] + len(s1) for r in s2]
    xs = xs1 + xs2
    rows = s1 + s2
    boundary = len(s1) + 0.5

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.edgecolor": LINE,
        "axes.labelcolor": MUTED,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.55), gridspec_kw={"wspace": 0.34})
    fig.subplots_adjust(left=0.040, right=0.987, top=0.84, bottom=0.19)

    for ax in axes:
        ax.axvline(boundary, color=LINE, lw=0.9, ls=(0, (3, 3)), zorder=0)
        ax.set_xlim(0.6, xs[-1] + 0.6)
        ax.set_xticks([1, 4, 8, 10, 12, 14])
        ax.set_xlabel("epoch", color=FAINT, fontsize=9)
        ax.tick_params(length=0)
        for g in ax.get_xgridlines():
            g.set_visible(False)

    # ---------------- (a) detection quality --------------------------------
    ax = axes[0]
    m50 = [r["val"]["mAP50"] for r in rows]
    m5095 = [r["val"]["mAP50_95"] for r in rows]
    ax.plot(xs, m50, color=ACCENT, lw=2.0, marker="o", ms=3.2, zorder=3)
    ax.plot(xs, m5095, color=MUTED, lw=1.6, marker="o", ms=2.6, zorder=3)
    ax.set_xlim(0.6, xs[-1] + 2.4)
    ax.set_ylim(0.30, 0.87)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_ylabel("val mAP (COCO)", color=FAINT, fontsize=9)
    ax.set_title("Detection quality", loc="left", color=TEXT, fontweight="bold", fontsize=12.5, pad=14)
    ax.text(boundary - 0.35, 0.84, "v3 · reset router", color=FAINT, fontsize=8.5, ha="right", va="top")
    ax.text(boundary + 0.35, 0.84, "v3r · fine-tune", color=FAINT, fontsize=8.5, ha="left", va="top")
    # direct labels to the right of the lines
    ax.text(xs[-1] + 0.35, m50[-1] + 0.016, f"mAP@50  {m50[-1]:.3f}", color=ACCENT, fontsize=9,
            fontweight="bold", va="center")
    ax.text(xs[-1] + 0.35, m5095[-1] - 0.020, f"mAP@50–95  {m5095[-1]:.3f}", color=MUTED, fontsize=8.5,
            va="center")

    # ---------------- (b) per-class AP50 -----------------------------------
    ax = axes[1]
    y_off = {"icon": 0.0, "input": 0.017, "button": -0.021, "text": 0.011, "card": -0.014}
    for c in ("button", "input", "icon", "text", "card"):
        vals = [r["val"]["per_class"][c]["AP50"] for r in rows]
        col = CLASS_COLORS[c]
        ax.plot(xs, vals, color=col, lw=1.5, marker="o", ms=2.4, alpha=0.95)
        ax.text(xs[-1] + 0.35, vals[-1] + y_off[c], f"{c}  {vals[-1]:.2f}", color=col, fontsize=8.5,
                va="center")
    ax.set_xlim(0.6, xs[-1] + 3.7)
    ax.set_ylim(0.20, 1.02)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("val AP@50", color=FAINT, fontsize=9)
    ax.set_title("Per-class AP@50", loc="left", color=TEXT, fontweight="bold", fontsize=12.5, pad=14)

    # ---------------- (c) router diagnostics -------------------------------
    ax = axes[2]
    rec = [r["val"]["router"]["topM_ui_recall"] for r in rows]
    ctr = [r["val"]["router"]["object_center_selected"] for r in rows]
    prn = [r["val"]["router"]["background_prune"] for r in rows]
    ax.plot(xs, rec, color=ACCENT, lw=1.9, marker="o", ms=2.8, zorder=3)
    ax.plot(xs, ctr, color=TEXT, lw=1.4, marker="o", ms=2.2, alpha=0.85, zorder=3)
    ax.plot(xs, prn, color=FAINT, lw=1.3, ls=(0, (4, 2)), zorder=3)
    ax.axhline(0.928, color=MUTED, lw=0.9, ls=(0, (2, 2)), alpha=0.9)
    ax.set_xlim(0.6, xs[-1] + 6.0)
    ax.set_ylim(0.20, 1.10)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("fraction of tiles", color=FAINT, fontsize=9)
    ax.set_title("Router · Top-M = 512 of 8160", loc="left", color=TEXT, fontweight="bold",
                 fontsize=12.5, pad=14)
    ax.text(1.1, 0.942, "oracle ranking 0.928", color=MUTED, fontsize=8.0, va="bottom")
    ax.text(xs[-1] + 0.35, prn[-1] + 0.030, f"bg pruned  {prn[-1]:.3f}", color=MUTED, fontsize=8.5,
            va="center")
    ax.text(xs[-1] + 0.35, ctr[-1] + 0.010, f"centres  {ctr[-1]:.3f}", color=TEXT, fontsize=8.5,
            va="center")
    ax.text(xs[-1] + 0.35, rec[-1] - 0.018, f"UI recall  {rec[-1]:.3f}", color=ACCENT, fontsize=8.5,
            va="center", fontweight="bold")

    fig.text(0.042, 0.045,
             "Measured val-split evaluation of saved checkpoints (results/train_log_v3.jsonl, results/train_log_v3_final.jsonl).  "
             "v3: 8 epochs from v2 (mAP@50 0.734).  v3r: 6 epochs from v3 (mAP@50 0.799).",
             color=FAINT, fontsize=8.2)

    fig.savefig(OUT / "fig_training.svg", format="svg", facecolor=BG)
    fig.savefig(OUT / "fig_training.png", dpi=170, facecolor=BG)
    plt.close(fig)
    print("saved", OUT / "fig_training.svg")


# ============================================================================
# 3. v3 at a glance (typographic summary)
# ============================================================================
def _svg_v3_summary():
    W, H = 1600, 600
    s = Svg(W, H)
    s.rect(0, 0, W, H, fill=BG, stroke="none", rx=0)
    m = 56
    x0, x1 = m, W - m

    s.rect(x0, 54, 6, 6, fill=ACCENT, stroke="none", rx=1)
    s.txt(x0 + 16, 62, "FoveaWHT-UI v3", size=20, weight="bold", spacing="0.2")
    s.txt(x1, 61, "measured JSONs · RTX 5060 Ti BF16 Triton + GTX 1650 FP32 · 1920×1080", size=10.5,
          fill=MUTED, family=MONO, anchor="end")
    s.line(x0, 82, x1, 82, stroke=LINE)

    cols = [
        ("01", "SPEED", "2.24", "ms", "GPU-path e2e · 1920×1080 · BF16",
         ["v2: 10.45 ms → 4.67× faster", "446 FPS · model 1.68 ms", "CUDA Graph + in-graph Top-K"]),
        ("02", "QUALITY", "0.799", "val mAP@50", "synthetic val · FP32 (BF16: 0.794)",
         ["v2: 0.663  →  +0.136 FP32", "card AP@50 0.662 (v2 0.207)", "router recall 0.537 · target 0.75 missed"]),
        ("03", "TEMPORAL", "1.22", "× Delta-WHT", "GTX 1650 FP32 · mean speedup",
         ["GTX 1650: 0 / 90 detection mismatch", "RTX 5060 Ti BF16 0.98× · no win", "frame gate lossy → off by default"]),
        ("04", "REAL-WORLD", "0.0022", "mAP@50", "350 live pages · DOM-heuristic labels",
         ["held out · never used for training/selection", "YOLOv8n 0.101 · YOLO11n 0.090", "near-total transfer failure"]),
    ]
    col_w = (x1 - x0) / 4
    for i, (idx, label, num, unit, sub, notes) in enumerate(cols):
        cx = x0 + i * col_w
        if i:
            s.line(cx - 22, 124, cx - 22, 486, stroke=LINE)
        s.txt(cx, 124, idx, size=10.5, fill=ACCENT, family=MONO, spacing="1.4")
        s.txt(cx + 30, 124, label, size=10.5, fill=MUTED, family=MONO, spacing="1.4")
        # big number + unit
        s.txt(cx, 240, num, size=76 if len(num) <= 4 else 66, weight="bold", fill=TEXT, spacing="-1.5")
        s.txt(cx, 278, unit, size=12, fill=ACCENT, family=MONO, spacing="0.4")
        s.txt(cx, 304, sub, size=11.5, fill=MUTED)
        s.line(cx, 330, cx + col_w - 44, 330, stroke=GRID)
        yy = 358
        for ln in notes:
            s.txt(cx, yy, ln, size=10.5, fill=MUTED if "missed" not in ln and "failure" not in ln and "no win" not in ln and "off by default" not in ln else FAINT,
                  family=MONO)
            yy += 23

    s.line(x0, 514, x1, 514, stroke=LINE)
    s.txt(x0, 542, "Speed = normalized GPU tensor → decoded boxes on RTX 5060 Ti (CUDA Graph); excludes screen capture / host preprocessing.",
          size=10, fill=FAINT, family=MONO)
    s.txt(x0, 566, "All values from results/*.json in the repository.  Full tables, protocols and limitations in README.",
          size=10, fill=FAINT, family=MONO)
    s.txt(x1, 566, "github.com/0Moon-Light/foveawht-ui", size=10, fill=FAINT, family=MONO, anchor="end")
    s.save(OUT / "fig_v3_summary.svg")
    import shutil
    import subprocess
    exe = shutil.which("rsvg-convert")
    if exe:
        subprocess.run([exe, str(OUT / "fig_v3_summary.svg"), "-o", str(OUT / "fig_v3_summary.png")],
                       check=True)


def main():
    OUT.mkdir(exist_ok=True)
    _svg_v3_summary()
    _fig_training()
    _svg_architecture()


if __name__ == "__main__":
    main()
