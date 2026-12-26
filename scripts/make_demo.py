#!/usr/bin/env python3
"""Render the 15-second 1920x1080 demo clip for FoveaWHT-UI v3.

Minimal visual language: near-black canvas, hairline cards, one amber accent.
Left: a live screen (synthetic val frame + composited cursor, toast, click
ripple) with the foveal Top-M overlay, delta-cache active tiles, muted
class-coloured boxes and safe-click rings. Right: measured latency, active
tiles, router, per-class counts. Bottom: the live Set-of-Mark JSON payload.

All numbers in the video are measured on the machine rendering it.

  python scripts/make_demo.py --weights weights/ui_v3_best.pt \
      --image assets/demo_screen.jpg --out demo_out/v3_demo.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from foveawht_ui.decode import decode_candidates, pool_topk, scale_detections  # noqa: E402
from foveawht_ui.delta import TemporalDeltaCache  # noqa: E402
from foveawht_ui.infer import load_model  # noqa: E402
from foveawht_ui.scenes import draw_cursor  # noqa: E402
from foveawht_ui.targets import padded_hw  # noqa: E402

CW, CH, FPS = 1920, 1080, 30
DURATION = 15.0

# ---- palette: minimal monochrome + single amber accent ---------------------
BG = (9, 10, 12)
PANEL = (16, 17, 19)
INSET = (12, 13, 15)
BORDER = (36, 39, 45)
GRID = (26, 28, 32)
TEXT = (236, 236, 232)
MUTED = (139, 144, 151)
FAINT = (86, 92, 100)
ACCENT = (217, 179, 108)
DARK = (9, 10, 12)
WHITE = (245, 245, 240)

# restrained, low-saturation class hues (match assets/fig_*)
CLASS_COLORS = {
    "button": (217, 162, 142),
    "input": (157, 180, 192),
    "icon": (217, 179, 108),
    "text": (168, 185, 155),
    "card": (179, 166, 201),
}
CLS_ORDER = ["button", "input", "icon", "text", "card"]

# ---- geometry --------------------------------------------------------------
M = 56
PANEL_X, PANEL_Y, PANEL_W, PANEL_H = 56, 112, 1152, 648
RX0, RX1 = 1240, 1864
CARD_LAT = (RX0, 112, RX1, 240)
CARD_DEL = (RX0, 254, RX1, 382)
CARD_ROU = (RX0, 396, RX1, 524)
CARD_CLS = (RX0, 538, RX1, 760)
JSON_BOX = (56, 786, 1864, 1046)
MAP_W, MAP_H = 150, 85
MX, MY = RX1 - 28 - MAP_W, CARD_ROU[1] + 62

FONT_DIRS = ["/usr/share/fonts/TTF", "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype"]


@lru_cache(maxsize=None)
def font(kind: str, size: int):
    names = {
        "sans": ["DejaVuSans.ttf"],
        "sansb": ["DejaVuSans-Bold.ttf"],
        "mono": ["JetBrainsMonoNerdFont-Regular.ttf", "DejaVuSansMono.ttf"],
        "monom": ["JetBrainsMonoNerdFont-Medium.ttf", "DejaVuSansMono.ttf"],
        "monob": ["JetBrainsMonoNerdFont-Bold.ttf", "DejaVuSansMono-Bold.ttf"],
    }[kind]
    for d in FONT_DIRS:
        for n in names:
            p = Path(d) / n
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def smooth(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


# ============================================================================
# live scene (base val frame + toast + cursor)
# ============================================================================
TOAST_T0, TOAST_T1, TOAST_DUR = 4.25, 10.85, 0.36
CLICK_T = 8.45


def toast_visible(t: float) -> float:
    if t < TOAST_T0 or t > TOAST_T1 + TOAST_DUR:
        return 0.0
    if t < TOAST_T0 + TOAST_DUR:
        return smooth((t - TOAST_T0) / TOAST_DUR)
    if t > TOAST_T1:
        return 1.0 - smooth((t - TOAST_T1) / TOAST_DUR)
    return 1.0


def draw_toast(img: Image.Image, s: float, W: int, H: int):
    if s <= 0.002:
        return img
    TW, TH = 430, 92
    x = W - 44 - TW + (1.0 - s) * (TW + 64)
    y = 40
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rounded_rectangle([x, y, x + TW, y + TH], radius=14, fill=(18, 19, 23, 250),
                        outline=(74, 66, 46, 255), width=1)
    d.rounded_rectangle([x + 2, y + 26, x + 5, y + TH - 26], radius=2, fill=ACCENT + (255,))
    d.text((x + 26, y + 20), "Update ready", font=font("sansb", 21), fill=WHITE + (255,))
    d.text((x + 26, y + 51), "Version 3.2 · restart to apply", font=font("sans", 14),
           fill=(156, 160, 168, 255))
    d.text((x + TW - 64, y + 22), "now", font=font("mono", 11), fill=(108, 112, 120, 255))
    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")


def build_cursor_keys(click_xy, W: int, H: int):
    cx, cy = click_xy
    return [
        (0.00, (0.17 * W, 0.32 * H)),
        (1.30, (0.30 * W, 0.52 * H)),
        (2.60, (0.47 * W, 0.28 * H)),
        (3.85, (0.58 * W, 0.46 * H)),
        (5.10, (0.62 * W, 0.55 * H)),
        (6.40, (0.50 * W, 0.68 * H)),
        (7.85, (cx, cy)),
        (8.95, (cx - 26, cy + 26)),
        (10.30, (0.40 * W, 0.43 * H)),
        (11.70, (0.55 * W, 0.58 * H)),
        (13.10, (0.66 * W, 0.72 * H)),
        (14.10, (0.625 * W, 0.655 * H)),
        (15.00, (0.62 * W, 0.648 * H)),
    ]


def cursor_at(t: float, keys):
    ts = [k[0] for k in keys]
    pts = [np.array(k[1], dtype=np.float64) for k in keys]
    if t <= ts[0]:
        return tuple(pts[0])
    if t >= ts[-1]:
        return tuple(pts[-1])
    i = max(j for j in range(len(ts) - 1) if ts[j] <= t)
    u = (t - ts[i]) / (ts[i + 1] - ts[i])
    p0 = pts[max(0, i - 1)]
    p1, p2 = pts[i], pts[i + 1]
    p3 = pts[min(len(pts) - 1, i + 2)]
    dt = ts[i + 1] - ts[i]
    m1 = (p2 - p0) * 0.5 * (dt / max(1e-6, ts[i + 1] - ts[max(0, i - 1)])) if i > 0 else (p2 - p1)
    m2 = (p3 - p1) * 0.5 * (dt / max(1e-6, ts[min(len(ts) - 1, i + 2)] - ts[i])) if i + 2 < len(ts) else (p2 - p1)
    u2, u3 = u * u, u * u * u
    p = ((2 * u3 - 3 * u2 + 1) * p1 + (u3 - 2 * u2 + u) * m1
         + (-2 * u3 + 3 * u2) * p2 + (u3 - u2) * m2)
    return float(p[0]), float(p[1])


def compose_live(base: Image.Image, t: float, keys, W: int, H: int, cursor_scale: float = 1.25):
    img = base.copy()
    s = toast_visible(t)
    if s > 0:
        img = draw_toast(img, s, W, H)
    cx, cy = cursor_at(t, keys)
    ripple = 0.0
    if CLICK_T <= t <= CLICK_T + 0.38:
        ripple = (t - CLICK_T) / 0.38
    img = draw_cursor(img, (cx, cy), scale=cursor_scale, click_ripple=ripple)
    return img, (cx, cy), ripple


# ============================================================================
# static chrome (rendered at 2x and downsampled once)
# ============================================================================
def build_static(meta: dict) -> Image.Image:
    S = 2
    W, H = CW * S, CH * S
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    def sc(v):
        return int(round(v * S))

    def rect(box, **kw):
        d.rounded_rectangle([sc(box[0]), sc(box[1]), sc(box[2]), sc(box[3])], **kw)

    def text(x, y, s, kind, size, fill, anchor="la", spacing=None):
        if spacing:
            # manual letter spacing for small caps labels
            cx = x * S
            f = font(kind, size * S)
            for ch in s:
                d.text((cx, y * S), ch, font=f, fill=fill, anchor=anchor)
                cx += d.textlength(ch, font=f) + spacing * S
            return
        d.text((sc(x), sc(y)), s, font=font(kind, size * S), fill=fill, anchor=anchor)

    # ---- header -----------------------------------------------------------
    rect((M, 34, M + 30, 64), radius=5, fill=(22, 23, 26), outline=ACCENT, width=2)
    text(M + 15, 39, "W", "monob", 17, ACCENT, anchor="ma")
    text(M + 44, 28, "FoveaWHT-UI", "sansb", 25, TEXT)
    wbrand = d.textlength("FoveaWHT-UI", font=font("sansb", 25 * S)) / S
    text(M + 44 + wbrand + 10, 37, "v3", "mono", 14, ACCENT)
    text(M + 44, 62, "spectral foveal UI perception  ·  15 s live clip", "sans", 12.5, MUTED)

    # right status (text only)
    right = 1864
    pill = meta.get("mode_pill", "Δ-WHT LIVE")
    text(right, 37, pill, "monob", 12, ACCENT, anchor="ra")
    tw_p = d.textlength(pill, font=font("monob", 12 * S)) / S
    dot_x = right - tw_p - 16
    d.ellipse([sc(dot_x), sc(40), sc(dot_x + 7), sc(47)], fill=ACCENT)
    sub = f"{meta['device_short']} · {meta['kernel_label']} · {meta['capability']}"
    text(right, 60, sub, "mono", 11, MUTED, anchor="ra")
    d.line([sc(M), sc(84), sc(1864), sc(84)], fill=BORDER, width=sc(1))

    # ---- screen caption ---------------------------------------------------
    text(PANEL_X, 90, "LIVE SCREEN", "monob", 10, FAINT, spacing=1.4)
    text(PANEL_X + 112, 90, "1920×1080 · synthetic val frame + composited cursor / toast / click",
         "sans", 11.5, FAINT)
    text(1864, 90, "Set-of-Mark IDs in reading order", "sans", 11.5, FAINT, anchor="ra")
    rect((PANEL_X - 1, PANEL_Y - 1, PANEL_X + PANEL_W + 1, PANEL_Y + PANEL_H + 1),
         radius=9, fill=PANEL, outline=BORDER, width=2)

    # ---- cards ------------------------------------------------------------
    def card(box, title):
        rect(box, radius=8, fill=PANEL, outline=BORDER, width=2)
        text(box[0] + 22, box[1] + 18, title, "monob", 10, FAINT, spacing=1.4)

    card(CARD_LAT, "FRAME LATENCY")
    card(CARD_DEL, meta.get("cache_card_title", "TEMPORAL DELTA-WHT CACHE"))
    card(CARD_ROU, "FOVEAL ROUTER")
    card(CARD_CLS, "DETECTIONS")

    # sparkline baselines
    for box in (CARD_LAT, CARD_DEL):
        x0, y0 = box[2] - 246, box[1] + 48
        x1, y1 = box[2] - 26, box[1] + 108
        d.line([sc(x0), sc(y1), sc(x1), sc(y1)], fill=GRID, width=sc(1))
        d.line([sc(x0), sc((y0 + y1) // 2), sc(x1), sc((y0 + y1) // 2)], fill=GRID, width=sc(1))

    # router map frame
    rect((MX - 5, MY - 5, MX + MAP_W + 5, MY + MAP_H + 5), radius=4,
         fill=INSET, outline=GRID, width=sc(1))

    # class rows: static label + track
    y = CARD_CLS[1] + 50
    for c in CLS_ORDER:
        col = CLASS_COLORS[c]
        text(RX0 + 24, y, c, "mono", 13, col)
        rect((RX0 + 112, y + 9, RX0 + 560, y + 11), radius=1, fill=GRID)
        y += 30
    text(RX0 + 24, CARD_CLS[3] - 26, "centerness × class prob ≥ threshold · 3×3 max-pool",
         "sans", 10.5, FAINT)

    # ---- JSON card --------------------------------------------------------
    rect(JSON_BOX, radius=8, fill=PANEL, outline=BORDER, width=2)
    text(JSON_BOX[0] + 24, JSON_BOX[1] + 18, "LIVE PAYLOAD", "monob", 10, FAINT, spacing=1.4)
    text(JSON_BOX[0] + 150, JSON_BOX[1] + 18, "Set-of-Mark JSON · tokens + delta cache + detections",
         "sans", 11.5, FAINT)
    xm = (JSON_BOX[0] + JSON_BOX[2]) // 2
    d.line([sc(xm), sc(JSON_BOX[1] + 46), sc(xm), sc(JSON_BOX[3] - 18)], fill=GRID, width=sc(1))
    d.line([sc(JSON_BOX[0] + 24), sc(JSON_BOX[1] + 44), sc(JSON_BOX[2] - 24), sc(JSON_BOX[1] + 44)],
           fill=GRID, width=sc(1))

    return img.resize((CW, CH), Image.LANCZOS)


# ============================================================================
# frame renderer
# ============================================================================
def erode(m: np.ndarray) -> np.ndarray:
    e = m.copy()
    e[1:, :] &= m[:-1, :]
    e[:-1, :] &= m[1:, :]
    e[:, 1:] &= m[:, :-1]
    e[:, :-1] &= m[:, 1:]
    return e


def order_detections(dets):
    """Reading-order Set-of-Mark IDs (row bands of 44 px, then x)."""
    out = sorted(dets, key=lambda z: (int(z["box"][1] // 44), z["box"][0]))
    res = []
    for i, z in enumerate(out):
        z = dict(z)
        z["id"] = i + 1
        res.append(z)
    return res


_TEXT_CACHE: dict = {}


def text_tile(text: str, kind: str, size: int, color):
    key = (text, kind, size, color)
    got = _TEXT_CACHE.get(key)
    if got is not None:
        return got
    f = font(kind, size)
    asc, desc = f.getmetrics()
    w = max(1, int(math.ceil(f.getlength(text))) + 2)
    h = asc + desc + 2
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).text((1, 1), text, font=f, fill=255)
    tile = Image.new("RGB", (w, h), color)
    if len(_TEXT_CACHE) > 40000:
        _TEXT_CACHE.clear()
    _TEXT_CACHE[key] = (tile, mask, w)
    return tile, mask, w


def draw_text(img: Image.Image, x: float, y: float, text: str, kind: str, size: int, color,
              anchor: str = "la", spacing: float = 0.0):
    if spacing:
        cx = x
        for ch in text:
            tile, mask, w = text_tile(ch, kind, size, color)
            img.paste(tile, (int(round(cx)), int(round(y))), mask)
            cx += text_w(ch, kind, size) + spacing
        return
    tile, mask, w = text_tile(text, kind, size, color)
    if anchor == "ra":
        x -= w - 2
    elif anchor == "ma":
        x -= (w - 2) * 0.5
    img.paste(tile, (int(round(x)), int(round(y))), mask)


def text_w(text: str, kind: str, size: int) -> float:
    return font(kind, size).getlength(text)


class Renderer:
    def __init__(self, meta: dict, score_thr: float, full_ms: float | None, delta_ms: float | None):
        self.meta = meta
        self.thr = score_thr
        self.full_ms = full_ms
        self.delta_ms = delta_ms
        self.use_delta = meta.get("delta_mode", "on") == "on"
        self.static = build_static(meta)
        self.panel_mask = Image.new("L", (PANEL_W, PANEL_H), 0)
        ImageDraw.Draw(self.panel_mask).rounded_rectangle(
            [0, 0, PANEL_W - 1, PANEL_H - 1], radius=8, fill=255)

    # ------------------------------------------------------------------ panel
    def render_panel(self, live: Image.Image, dets, sel_idx, grid, chg_mask, k_active, t: float):
        PW, PH = PANEL_W, PANEL_H
        S = PW / 1920.0
        base_f = np.asarray(live.resize((PW, PH), Image.BILINEAR), dtype=np.float32)
        ht, wt = grid
        sm = np.zeros(ht * wt, bool)
        sm[np.asarray(sel_idx, dtype=np.int64)] = True
        sm = sm.reshape(ht, wt)
        chg = np.asarray(chg_mask, dtype=bool).reshape(ht, wt)

        # tile-resolution light map: warm amber = selected foveal tiles,
        # pale white = tiles re-WHT'd by the delta cache this frame.
        light = np.zeros((ht, wt, 3), np.float32)
        light[sm] += np.array([30, 24, 14], np.float32)
        light[sm & ~erode(sm)] += np.array([150, 120, 68], np.float32)
        light[chg] += np.array([26, 26, 24], np.float32)
        light[chg & ~erode(chg)] += np.array([235, 230, 215], np.float32)
        light = np.clip(light, 0, 255).astype(np.uint8)
        light_up = np.asarray(Image.fromarray(light, "RGB").resize((PW, PH), Image.BILINEAR),
                              dtype=np.float32)
        mul = np.where(sm, 1.0, 0.42).astype(np.float32)
        mul_up = np.asarray(Image.fromarray(mul).resize((PW, PH), Image.BILINEAR), dtype=np.float32)
        out = base_f * mul_up[..., None] + light_up
        np.clip(out, 0, 255, out=out)
        panel = Image.fromarray(out.astype(np.uint8), "RGB")

        ov = Image.new("RGBA", (PW, PH), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        f_lbl = font("monob", 10)

        # boxes first (low score under high score)
        boxes = []
        for det in sorted(dets, key=lambda z: z["score"]):
            x1, y1, x2, y2 = [v * S for v in det["box"]]
            x1 = max(1.0, min(PW - 2.0, x1)); y1 = max(1.0, min(PH - 2.0, y1))
            x2 = max(x1 + 2.0, min(PW - 2.0, x2)); y2 = max(y1 + 2.0, min(PH - 2.0, y2))
            col = CLASS_COLORS.get(det["type"], WHITE)
            d.rounded_rectangle([x1, y1, x2, y2], radius=2, outline=col + (235,), width=2)
            boxes.append((det, (x1, y1, x2, y2), col))

        # safe-click rings (confident detections only)
        for det, bb, col in boxes:
            if det["score"] < 0.42:
                continue
            cx, cy = det["click"][0] * S, det["click"][1] * S
            r = 3.6
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=WHITE + (230,), width=1)
            d.ellipse([cx - 1, cy - 1, cx + 1, cy + 1], fill=WHITE + (245,))
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                d.line([cx + dx * r, cy + dy * r, cx + dx * (r + 3), cy + dy * (r + 3)],
                       fill=WHITE + (200,), width=1)

        # numbered labels: dark hairline pill + class-coloured text
        placed = []
        labels = []
        rect_h = 14
        for det, (x1, y1, x2, y2), col in sorted(boxes, key=lambda z: z[0]["id"]):
            bw, bh = x2 - x1, y2 - y1
            if bw < 24 or bh < 14:
                candidates = [f"[{det['id']}]"]
            elif bw < 64:
                candidates = [f"[{det['id']}] {det['type']}", f"[{det['id']}]"]
            else:
                candidates = [
                    f"[{det['id']}] {det['type']} {det['score']:.2f}",
                    f"[{det['id']}] {det['type']}",
                    f"[{det['id']}]",
                ]
            for text in candidates:
                tw = d.textlength(text, font=f_lbl)
                ly = y1 - rect_h - 2 if y1 - rect_h - 2 >= 2 else min(PH - rect_h - 2, y2 + 2)
                rx = max(2.0, min(PW - tw - 12, x1))
                cand = (rx, ly, rx + tw + 8, ly + rect_h)
                ovl = any(not (cand[2] <= p[0] or cand[0] >= p[2] or cand[3] <= p[1] or cand[1] >= p[3])
                          for p in placed)
                if not ovl:
                    placed.append(cand)
                    labels.append((text, cand, col))
                    break
        for text, (rx, ly, rx2, ly2), col in labels:
            d.rounded_rectangle([rx, ly, rx2, ly2], radius=2, fill=DARK + (242,),
                                outline=col + (170,), width=1)

        # in-panel labels: LIVE pill + active tile count
        f_p = font("monob", 11)
        txt = "LIVE  ·  Δ-WHT cache" if self.use_delta else "LIVE  ·  fast v3 path"
        tw = d.textlength(txt, font=f_p)
        d.rounded_rectangle([14, 14, 14 + tw + 34, 36], radius=4, fill=DARK + (240,),
                            outline=BORDER + (255,), width=1)
        d.ellipse([22, 22, 28, 28], fill=ACCENT + (255,))
        n_tiles = ht * wt
        txt2 = (f"Δ active {k_active} / {n_tiles} tiles" if self.use_delta
                else "full-frame recompute · no delta cache")
        tw2 = d.textlength(txt2, font=f_p)
        d.rounded_rectangle([PW - tw2 - 30, PH - 34, PW - 14, PH - 12], radius=4,
                            fill=DARK + (240,), outline=BORDER + (255,), width=1)

        panel = Image.alpha_composite(panel.convert("RGBA"), ov).convert("RGB")
        for text, (rx, ly, rx2, ly2), col in labels:
            draw_text(panel, rx + 4, ly - 3, text, "monob", 10, col)
        draw_text(panel, 34, 18, txt, "monob", 10.5, TEXT)
        draw_text(panel, PW - tw2 - 22, PH - 31, txt2, "monob", 10.5, ACCENT)
        return panel

    # ------------------------------------------------------------- sparklines
    @staticmethod
    def spark(d: ImageDraw.ImageDraw, box, values, color, fill_rgb):
        x0, y0, x1, y1 = box
        if len(values) < 2:
            return
        v = np.asarray(values[-150:], dtype=np.float64)
        lo, hi = float(v.min()), float(v.max())
        pad = (hi - lo) * 0.14 + 1e-6
        lo -= pad; hi += pad
        n = len(v)
        spanx = (x1 - x0 - 6)
        pts = [(x0 + i * spanx / (n - 1), y1 - (val - lo) / (hi - lo) * (y1 - y0 - 4) - 1)
               for i, val in enumerate(v)]
        if len(pts) >= 2:
            area = pts + [(pts[-1][0], y1), (pts[0][0], y1)]
            d.polygon(area, fill=fill_rgb)
        d.line(pts, fill=color, width=2, joint="curve")
        ex, ey = pts[-1]
        d.ellipse([ex - 2.5, ey - 2.5, ex + 2.5, ey + 2.5], fill=color)

    # ------------------------------------------------------------- full frame
    def frame(self, idx, t, live, dets, sel_idx, grid, chg_mask, k_active, lat_ms, active_frac,
              spark_lat, spark_act, counts, dets_all, total_dets):
        img = self.static.copy()
        panel = self.render_panel(live, dets, sel_idx, grid, chg_mask, k_active, t)
        img.paste(panel, (PANEL_X, PANEL_Y), self.panel_mask)
        d = ImageDraw.Draw(img)

        # ---------------- latency card -------------------------------------
        bx = CARD_LAT
        txt = f"{lat_ms:.1f}"
        draw_text(img, bx[0] + 22, bx[1] + 38, txt, "monom", 52, ACCENT)
        tw = text_w(txt, "monom", 52)
        draw_text(img, bx[0] + 30 + tw, bx[1] + 66, "ms", "mono", 17, MUTED)
        lat_sub = ("Δ-WHT step + decode + SoM · EMA · GPU-synced" if self.use_delta
                   else "fast forward + Top-K + CPU dedup · EMA · GPU-synced")
        draw_text(img, bx[0] + 24, bx[1] + 94, lat_sub, "sans", 11.5, MUTED)
        self.spark(d, (bx[2] - 246, bx[1] + 48, bx[2] - 26, bx[1] + 108), spark_lat, ACCENT,
                   (27, 23, 16))

        # ---------------- delta cache / fast-path card ----------------------
        bx = CARD_DEL
        n_tiles = grid[0] * grid[1]
        if self.use_delta:
            pct = active_frac * 100.0
            ptxt = f"{pct:.2f}%" if pct < 1.0 else f"{pct:.1f}%"
            draw_text(img, bx[0] + 22, bx[1] + 40, ptxt, "monom", 44, TEXT)
            tw = text_w(ptxt, "monom", 44)
            draw_text(img, bx[0] + 30 + tw, bx[1] + 62, "tiles", "mono", 15, MUTED)
            if self.full_ms and self.delta_ms:
                sub = f"K = {k_active} / {n_tiles} re-WHT'd  ·  full {self.full_ms:.0f} → Δ {self.delta_ms:.1f} ms"
            else:
                sub = f"K = {k_active} / {n_tiles} re-WHT'd  ·  {n_tiles - k_active} reused"
            draw_text(img, bx[0] + 24, bx[1] + 96, sub, "sans", 11.5, MUTED)
            self.spark(d, (bx[2] - 246, bx[1] + 48, bx[2] - 26, bx[1] + 108), spark_act, ACCENT,
                       (27, 23, 16))
        else:
            draw_text(img, bx[0] + 22, bx[1] + 40, "FULL", "monom", 42, TEXT)
            tw = text_w("FULL", "monom", 42)
            draw_text(img, bx[0] + 28 + tw, bx[1] + 62, "frame", "mono", 15, MUTED)
            draw_text(img, bx[0] + 24, bx[1] + 96, "no delta cache · every frame recomputed (default sm_80+)",
                      "sans", 11.5, MUTED)
            self.spark(d, (bx[2] - 246, bx[1] + 48, bx[2] - 26, bx[1] + 108), spark_lat, ACCENT,
                       (27, 23, 16))

        # ---------------- router card ---------------------------------------
        bx = CARD_ROU
        draw_text(img, bx[0] + 22, bx[1] + 40, "512", "monom", 44, TEXT)
        tw = text_w("512", "monom", 44)
        draw_text(img, bx[0] + 28 + tw, bx[1] + 60, "+ 64", "mono", 19, MUTED)
        draw_text(img, bx[0] + 24, bx[1] + 106, "foveal + periphery · 92.9% of tiles pruned",
                  "sans", 11.5, MUTED)
        ht, wt = grid
        mm = np.empty((ht, wt, 3), np.uint8)
        mm[:, :] = (26, 28, 32)
        s = np.zeros(ht * wt, bool)
        s[np.asarray(sel_idx, dtype=np.int64)] = True
        mm.reshape(-1, 3)[s] = ACCENT
        img.paste(Image.fromarray(mm, "RGB").resize((MAP_W, MAP_H), Image.NEAREST), (MX, MY))

        # ---------------- detections card -----------------------------------
        bx = CARD_CLS
        y = bx[1] + 48
        for c in CLS_ORDER:
            col = CLASS_COLORS[c]
            n = int(counts.get(c, 0))
            bar = int(min(1.0, n / 12.0) * 448)
            if bar > 0:
                d.rounded_rectangle([RX0 + 112, y + 8, RX0 + 112 + bar, y + 12], radius=2, fill=col)
            draw_text(img, RX0 + 584 - text_w(str(n), "monom", 14), y - 2, str(n), "monom", 14, TEXT)
            y += 30

        # ---------------- JSON card -----------------------------------------
        bx = JSON_BOX
        head_r = f"frame {idx:03d} · t = {t:.2f} s · score ≥ {self.thr:.2f} · {total_dets} elements"
        draw_text(img, bx[2] - 24 - text_w(head_r, "mono", 11), bx[1] + 18, head_r, "mono", 11, FAINT)
        n_det_all = len(dets_all)
        lines = [
            "{",
            f' "mode": "{"delta-wht-live" if self.use_delta else "fast-v3-full"}", "frame": {idx}, "t": {t:.2f}, "latency_ms": {lat_ms:.2f},',
            f' "screen": [1920, 1080], "grid": [{grid[1]}, {grid[0]}], "tiles": {n_tiles},',
            f' "tokens": {{"foveal": 512, "periphery": 64, '
            f'"pruned_frac": {round(1 - 576 / n_tiles, 4)}}},',
            f' "delta": {{"active_tiles": {int(k_active)}, "active_frac": {float(active_frac):.5f}, '
            f'"reused_tiles": {int(n_tiles - k_active)}}},',
            f' "counts": {json.dumps({c: int(counts.get(c, 0)) for c in CLS_ORDER})},',
            f' "detections_total": {n_det_all}, "detections": [',
        ]
        shown = dets_all[:15]
        for j, z in enumerate(shown):
            comma = "," if j < len(shown) - 1 else ""
            bx_, cl_ = [int(v) for v in z["box"]], [int(v) for v in z["click"]]
            lines.append(f'  {{"id": {z["id"]}, "type": "{z["type"]}", "score": {float(z["score"]):.2f}, '
                         f'"box": {bx_}, "click": {cl_}}}{comma}')
        lines += [" ]", "}"]
        n_per = 13
        cols = [lines[:n_per], lines[n_per:2 * n_per]]
        xs = [bx[0] + 26, (bx[0] + bx[2]) // 2 + 18]
        for ccol, x0 in zip(cols, xs):
            for li, ln in enumerate(ccol):
                fill = (128, 133, 140)
                if '"type"' in ln:
                    fill = (206, 207, 202)
                elif li == 0 or ln.lstrip().startswith(('}', ']', '"')):
                    fill = (112, 118, 126)
                draw_text(img, x0, bx[1] + 54 + li * 16, ln, "mono", 11, fill)
        return img


# ============================================================================
# main clip generation
# ============================================================================
def to_tensor(img: Image.Image, device) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0).to(device)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/ui_v3_best.pt")
    ap.add_argument("--image", default="assets/demo_screen.jpg")
    ap.add_argument("--kernel", default="auto", choices=["auto", "torch", "triton"])
    ap.add_argument("--precision", default="auto", choices=["auto", "fp32", "bf16"])
    ap.add_argument("--delta-mode", default="auto", choices=["auto", "on", "off"],
                    help="auto = on for sm<80 (Delta-WHT demo), off for sm_80+ fast path")
    ap.add_argument("--dedup-iou", type=float, default=0.55)
    ap.add_argument("--score-thr", type=float, default=0.10)
    ap.add_argument("--tau", type=float, default=0.00025)
    ap.add_argument("--seconds", type=float, default=DURATION)
    ap.add_argument("--fps", type=int, default=FPS)
    ap.add_argument("--click-xy", default="auto", help="'x,y' in 1920x1080 space or 'auto'")
    ap.add_argument("--full-ms", type=float, default=None, help="measured full-recompute ms (from bench_delta)")
    ap.add_argument("--delta-ms", type=float, default=None, help="measured delta ms (from bench_delta)")
    ap.add_argument("--label", default="full")
    ap.add_argument("--out", default="demo_out/v3_demo.mp4")
    ap.add_argument("--poster-t", type=float, default=7.3)
    ap.add_argument("--stills", default="2.2,5.2,7.3,8.55,12.5")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--keep-frames", action="store_true")
    ap.add_argument("--no-encode", action="store_true", help="write frames to demo_out/tmp/frames")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, ck = load_model(ROOT / args.weights if not Path(args.weights).is_absolute() else args.weights,
                                stem_kernel=args.kernel, device=device, precision=args.precision)
    model.eval()
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    cap = torch.cuda.get_device_capability(0) if device == "cuda" else (0, 0)
    short = device_name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
    kernel_used = model.cfg.stem_kernel
    precision = getattr(model, "_precision", "fp32")
    if args.delta_mode == "on":
        use_delta = True
    elif args.delta_mode == "off":
        use_delta = False
    else:
        use_delta = device == "cuda" and cap[0] < 8
    coarse_k = 8 if bool(getattr(cfg, "coarse_head", False)) else 0
    meta = {
        "device_short": short,
        "kernel_label": ("Triton BF16 stem" if kernel_used == "triton" else "torch FP32 stem")
                        + f" · {precision.upper()}",
        "capability": f"sm_{cap[0]}{cap[1]}",
        "device": device_name,
        "precision": precision,
        "delta_mode": "on" if use_delta else "off",
        "mode_pill": "Δ-WHT LIVE" if use_delta else "FAST V3 · FULL",
        "cache_card_title": "TEMPORAL DELTA-WHT CACHE" if use_delta else "FAST PATH · NO DELTA CACHE",
    }
    print("demo on", device_name, "kernel", kernel_used, "weights epoch", ck.get("epoch"), flush=True)

    ip = ROOT / args.image if not Path(args.image).is_absolute() else Path(args.image)
    base = Image.open(ip).convert("RGB")
    W, H = base.size
    assert (W, H) == (1920, 1080), f"demo layout expects 1920x1080, got {W}x{H}"
    ph, pw = padded_hw(H, W)
    ht, wt = ph // 16, pw // 16

    # ---- base detections (for the auto click target and stats)
    x0 = to_tensor(base, device)
    with torch.no_grad():
        out0 = model(x0)

    def fast_decode_out(o):
        cand = pool_topk(o, k=64, coarse_k=coarse_k)
        raw_i = decode_candidates(cand[0].detach().cpu().numpy(), score_thr=args.score_thr,
                                  dedup_iou=args.dedup_iou)
        return raw_i

    dets0 = order_detections(scale_detections(fast_decode_out(out0), H, W, ph, pw, score_thr=0.0))
    if dets0:
        print("base full-frame detections:", len(dets0), "m=", out0["m"], flush=True)
    if args.click_xy != "auto":
        click_xy = tuple(float(v) for v in args.click_xy.split(","))
    else:
        click_xy = None
        cands = [z for z in dets0 if z["type"] == "button" and 0.30 * W < z["box"][0] < 0.72 * W
                 and 0.25 * H < z["box"][1] < 0.85 * H]
        if cands:
            z = max(cands, key=lambda z: z["score"])
            click_xy = (float(z["click"][0]), float(z["click"][1]))
        else:
            click_xy = (0.46 * W, 0.62 * H)
        print("click target:", click_xy, flush=True)
    keys = build_cursor_keys(click_xy, W, H)

    renderer = Renderer(meta, args.score_thr, args.full_ms, args.delta_ms)
    cache = TemporalDeltaCache(model, tau=args.tau) if use_delta else None
    chg_zero = np.zeros((ph // 16, pw // 16), dtype=bool)

    outc = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    if not args.out.endswith(".mp4"):
        outc = (ROOT / args.out) / f"demo_{args.label}.mp4"
    outc.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = ROOT / "demo_out" / "tmp" / "frames"
    if args.keep_frames:
        frames_dir.mkdir(parents=True, exist_ok=True)

    n_frames = int(round(args.seconds * args.fps))
    proc = None
    if not args.no_encode:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{CW}x{CH}", "-r", str(args.fps), "-i", "-", "-an",
               "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(outc)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    still_ts = [float(s) for s in args.stills.split(",") if s.strip()]
    still_idx = {int(round(t * args.fps)): t for t in still_ts}
    poster_idx = int(round(args.poster_t * args.fps))
    spark_lat, spark_act = [], []
    ema_lat = None
    log = []
    t_start = time.time()
    for i in range(n_frames):
        t = i / args.fps
        live, cur_xy, ripple = compose_live(base, t, keys, W, H)
        x = to_tensor(live, device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if use_delta:
            out, info = cache.step(x, full=False)
        else:
            out = model(x)
            info = {"active_tiles": 0, "active_frac": 0.0}
        raw = fast_decode_out(out)
        dets = order_detections(scale_detections(raw, H, W, ph, pw, score_thr=0.0))
        if device == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        lat_ms = dt if ema_lat is None else 0.82 * ema_lat + 0.18 * dt
        ema_lat = lat_ms
        k_active = int(info["active_tiles"])
        active_frac = float(info["active_frac"])
        spark_lat.append(dt)
        spark_act.append(active_frac * 100.0)
        counts = {}
        for z in dets:
            counts[z["type"]] = counts.get(z["type"], 0) + 1
        fr = renderer.frame(
            i, t, live, dets, out["sel_idx"][0].cpu().numpy(), out["grid"],
            info["changed_mask"].cpu().numpy() if torch.is_tensor(info.get("changed_mask"))
            else (np.asarray(info["changed_mask"]) if "changed_mask" in info else chg_zero),
            k_active, lat_ms, active_frac,
            spark_lat, spark_act, counts, dets, len(dets))
        # intro / outro fade
        fade = 1.0
        if i < 10:
            fade = (i + 1) / 10.0
        elif i >= n_frames - 12:
            fade = max(0.0, (n_frames - 1 - i) / 12.0)
        if fade < 1.0:
            fr = Image.blend(Image.new("RGB", (CW, CH), (0, 0, 0)), fr, fade)
        if poster_idx == i:
            fr.save(outc.with_name(outc.stem + "_poster.png"))
        if i in still_idx:
            fr.save(outc.with_name(f"{outc.stem}_still_{still_idx[i]:.1f}s.png"))
        if args.keep_frames:
            fr.save(frames_dir / f"{i:05d}.jpg", quality=92)
        if proc is not None:
            proc.stdin.write(fr.tobytes())
        log.append({"frame": i, "t": round(t, 3), "latency_ms": round(dt, 2), "ema_ms": round(lat_ms, 2),
                    "active_tiles": k_active, "active_frac": round(active_frac, 5),
                    "active_pct": round(active_frac * 100, 3), "n_dets": len(dets),
                    "counts": counts, "click": [round(cur_xy[0], 1), round(cur_xy[1], 1)]})
        if i % 30 == 0:
            print(f"  frame {i:3d}/{n_frames} t={t:5.2f}s  lat {dt:5.1f} ms  active {k_active:4d} "
                  f"({active_frac*100:5.2f}%)  dets {len(dets):2d}", flush=True)

    if proc is not None:
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise SystemExit(f"ffmpeg failed rc={rc}")
    print(f"rendered {n_frames} frames in {time.time()-t_start:.1f}s -> {outc}", flush=True)

    # clip summary (honest measured stats)
    lats = np.array([r["latency_ms"] for r in log])
    acts = np.array([r["active_pct"] for r in log])
    summary = {
        "out": str(outc),
        "device": device_name, "capability": meta["capability"], "kernel": kernel_used,
        "weights": str(args.weights), "checkpoint_epoch": ck.get("epoch"),
        "fps": args.fps, "seconds": args.seconds, "frames": n_frames,
        "score_thr": args.score_thr, "tau": args.tau,
        "precision": precision, "delta_mode": "on" if use_delta else "off",
        "latency_ms": {"median": round(float(np.median(lats)), 2), "p90": round(float(np.percentile(lats, 90)), 2),
                       "min": round(float(lats.min()), 2), "max": round(float(lats.max()), 2)},
        "active_tiles_pct": {"median": round(float(np.median(acts)), 3), "p90": round(float(np.percentile(acts, 90)), 3),
                             "min": round(float(acts.min()), 3), "max": round(float(acts.max()), 3)},
        "dets_per_frame": {"min": int(min(r["n_dets"] for r in log)), "median": int(np.median([r["n_dets"] for r in log])),
                           "max": int(max(r["n_dets"] for r in log))},
        "frame0_cold": True,
        "protocol": "wall-clock per frame from GPU-resident float tensor through "
                    + ("TemporalDeltaCache.step" if use_delta else "model.forward") +
                    " + fixed Top-K candidate pack + CPU class-aware dedup + scale_detections, GPU-synchronised before/after; EMA=0.82 over frames for the on-card number; "
                    "sparkline = raw measurements. Frames = val screen + composited moving cursor, a slide-in/out "
                    "toast and a click ripple.",
    }
    with open(outc.with_name(outc.stem + "_metrics.json"), "w") as f:
        json.dump({"summary": summary, "frames": log}, f, indent=1)
    print(json.dumps(summary["latency_ms"]), json.dumps(summary["active_tiles_pct"]),
          "dets", summary["dets_per_frame"], flush=True)

    if args.gif and not args.no_encode:
        gif = outc.with_suffix(".gif")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(outc), "-vf",
               "fps=12,scale=720:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];"
               "[s1][p]paletteuse=dither=bayer:bayer_scale=4", str(gif)]
        subprocess.run(cmd, check=True)
        print("gif ->", gif, flush=True)


if __name__ == "__main__":
    main()
