"""Synthetic live-screen frame generator for the demo and delta benchmark."""
from __future__ import annotations

import math

from PIL import Image, ImageDraw


def _cursor_polygon(x: float, y: float, s: float = 1.0):
    pts = [
        (0, 0), (0, 24), (6.5, 18.5), (11, 29), (15.5, 27), (11, 17), (19, 17),
    ]
    return [(x + px * s, y + py * s) for px, py in pts]


def draw_cursor(img: Image.Image, xy, scale: float = 1.0, click_ripple: float = 0.0):
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    x, y = xy
    if click_ripple > 0:
        r = 10 + 34 * click_ripple
        alpha = int(230 * (1.0 - click_ripple))
        d.ellipse([x - r, y - r, x + r, y + r], outline=(125, 211, 252), width=3)
        r2 = r * 0.55
        d.ellipse([x - r2, y - r2, x + r2, y + r2], outline=(255, 255, 255), width=2)
    poly = _cursor_polygon(x, y, scale)
    d.polygon(poly, fill=(255, 255, 255), outline=(8, 10, 18))
    d.line(poly + [poly[0]], fill=(8, 10, 18), width=2)
    _ = alpha if click_ripple > 0 else 0
    return out


def cursor_xy_at(t: float, width: int, height: int, path: str = "sweep"):
    """t in [0,1] -> cursor position."""
    if path == "sweep":
        # smooth diagonal sweep with a small arc; moves few tiles per frame
        x = width * (0.16 + 0.68 * t)
        y = height * (0.30 + 0.34 * t + 0.06 * math.sin(2 * math.pi * t))
    else:  # "hover": small loop near a button-like region
        a = 2 * math.pi * t
        x = width * 0.52 + 120 * math.cos(a)
        y = height * 0.48 + 60 * math.sin(2 * a)
    return float(x), float(y)


def make_live_frames(base_img: Image.Image, n_frames: int = 450, path: str = "sweep",
                     click_at: float | None = 0.72, click_len: float = 0.06, scale: float = 1.0):
    """Yield n_frames PIL images with a moving cursor (+ one click ripple)."""
    W, H = base_img.size
    for i in range(n_frames):
        t = i / max(1, n_frames - 1)
        xy = cursor_xy_at(t, W, H, path)
        ripple = 0.0
        if click_at is not None and click_at <= t < click_at + click_len:
            ripple = (t - click_at) / click_len
        yield draw_cursor(base_img, xy, scale=scale, click_ripple=ripple), xy, ripple
