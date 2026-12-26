"""Overlay rendering for FoveaWHT-UI v2 (foveal tiles, boxes, clicks, JSON)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CLASS_COLORS = {
    "button": (255, 59, 92),
    "input": (34, 211, 238),
    "icon": (250, 204, 21),
    "text": (163, 230, 53),
    "card": (192, 132, 252),
}
_FONT_PATHS = {
    "bold": ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
             "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"],
    "regular": ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/TTF/DejaVuSans.ttf"],
    "mono": ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
             "/usr/share/fonts/TTF/DejaVuSansMono.ttf"],
    "monobold": ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                 "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf"],
}


@lru_cache(maxsize=64)
def font(size: int, kind: str = "bold"):
    for p in _FONT_PATHS.get(kind, _FONT_PATHS["bold"]):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def selected_mask_from_idx(sel_idx, grid, height: int, width: int, tile: int = 16):
    """sel_idx: 1D array-like of flat tile indices. Returns bool HxW mask (pixel)."""
    ht, wt = grid
    idx = np.asarray(sel_idx).reshape(-1).astype(np.int64)
    m = np.zeros((ht, wt), dtype=bool)
    m[idx // wt, idx % wt] = True
    up = np.kron(m, np.ones((tile, tile), dtype=bool))
    out = np.zeros((height, width), dtype=bool)
    hh, ww = min(height, up.shape[0]), min(width, up.shape[1])
    out[:hh, :ww] = up[:hh, :ww]
    return out


def draw_foveal_overlay(
    base_img: Image.Image,
    dets: list[dict],
    sel_idx=None,
    grid=None,
    dim_unselected: float = 0.42,
    draw_tiles: bool = True,
    draw_boxes: bool = True,
    tile_color=(125, 211, 252),
    tile_alpha: int = 46,
    title: str | None = None,
    score_min: float = 0.0,
):
    """Dim pruned tiles to `dim_unselected`, glow selected tiles, draw boxes/clicks."""
    import torch

    base = base_img.convert("RGB")
    W, H = base.size
    if sel_idx is not None and grid is not None:
        sel = sel_idx.detach().cpu().numpy() if torch.is_tensor(sel_idx) else np.asarray(sel_idx)
        sel = sel.reshape(-1)
        arr = np.asarray(base, dtype=np.float32)
        mask = selected_mask_from_idx(sel, grid, H, W, 16)
        arr[~mask] *= dim_unselected
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        if draw_tiles:
            ht, wt = grid
            m = np.zeros((ht, wt), dtype=bool)
            m[sel // wt, sel % wt] = True
            ys, xs = np.nonzero(m)
            for ty, tx in zip(ys.tolist(), xs.tolist()):
                x0, y0, x1, y1 = tx * 16, ty * 16, min(W, (tx + 1) * 16), min(H, (ty + 1) * 16)
                d.rectangle([x0, y0, x1, y1], outline=tile_color + (tile_alpha,), width=1)
        if draw_boxes:
            f_lbl = font(max(11, int(H * 0.014)), "bold")
            lw = max(2, int(round(H / 360)))
            lh = max(17, int(H * 0.024))
            placed = []
            pending = []

            def overlaps(a, b):
                return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])

            for d_ in dets:
                if d_.get("score", 1.0) < score_min:
                    continue
                x1, y1, x2, y2 = [int(v) for v in d_["box"]]
                col = CLASS_COLORS.get(d_["type"], (255, 255, 255))
                d.rectangle([x1, y1, x2, y2], outline=col + (240,), width=lw)
                # safe-click marker
                cx, cy = d_["click"]
                r = max(4, int(H * 0.007))
                d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 255, 255, 255), width=2)
                d.line([cx - r - 3, cy, cx + r + 3, cy], fill=(255, 255, 255, 255), width=1)
                d.line([cx, cy - r - 3, cx, cy + r + 3], fill=(255, 255, 255, 255), width=1)
                # numbered label: largest variant that fits without collisions
                bw, bh = x2 - x1, y2 - y1
                if bw < 54:
                    cands = [f"[{d_.get('id', 0)}]"]
                elif bw < 120:
                    cands = [f"[{d_.get('id', 0)}] {d_['type']}", f"[{d_.get('id', 0)}]"]
                else:
                    cands = [f"[{d_.get('id', 0)}] {d_['type']} {d_.get('score', 0):.2f}",
                             f"[{d_.get('id', 0)}] {d_['type']}", f"[{d_.get('id', 0)}]"]
                chosen = None
                for lab in cands:
                    tw = int(d.textlength(lab, font=f_lbl))
                    rows = [y1 - lh - 2, y2 + 2, y1 + 2]
                    if y1 + (y2 - y1) // 2 - lh // 2 not in rows:
                        rows.append(y1 + (y2 - y1) // 2 - lh // 2)
                    for ly in rows:
                        if ly < 2 or ly + lh > H - 2:
                            continue
                        lx = max(2, min(W - tw - 16, x1))
                        cand = (lx, ly, lx + tw + 12, ly + lh)
                        if not any(overlaps(cand, p) for p in placed):
                            chosen = (lab, cand, col)
                            break
                    if chosen:
                        break
                if chosen:
                    placed.append(chosen[1])
                    pending.append(chosen)
            for lab, (lx, ly, lx2, ly2), col in pending:
                d.rounded_rectangle([lx, ly, lx2, ly2], radius=4, fill=col + (238,))
                d.text((lx + 6, ly + 1), lab, font=f_lbl, fill=(8, 10, 18, 255))
        out = Image.alpha_composite(out, ov).convert("RGB")
    else:
        out = base

    if title:
        d = ImageDraw.Draw(out)
        f = font(22, "bold")
        d.rounded_rectangle([14, 12, 14 + int(d.textlength(title, font=f)) + 24, 48],
                            radius=8, fill=(8, 10, 18))
        d.text((26, 17), title, font=f, fill=(240, 244, 255))
    return out


def draw_active_mask_overlay(base_img: Image.Image, changed_mask, info: dict | None = None,
                             color=(56, 189, 248)):
    """Visualise delta-cache active tiles: unchanged = dim, changed = bright + outline."""
    import torch

    base = base_img.convert("RGB")
    W, H = base.size
    cm = changed_mask.detach().cpu().numpy() if torch.is_tensor(changed_mask) else np.asarray(changed_mask)
    cm = cm.astype(bool)
    up = np.kron(cm, np.ones((16, 16), dtype=bool))
    arr = np.asarray(base, dtype=np.float32)
    m = np.zeros((H, W), dtype=bool)
    hh, ww = min(H, up.shape[0]), min(W, up.shape[1])
    m[:hh, :ww] = up[:hh, :ww]
    arr[~m] *= 0.22
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    ys, xs = np.nonzero(cm)
    for ty, tx in zip(ys.tolist(), xs.tolist()):
        d.rectangle([tx * 16 + 1, ty * 16 + 1, (tx + 1) * 16 - 1, (ty + 1) * 16 - 1],
                    outline=color + (230,), width=2)
        d.rectangle([tx * 16 + 2, ty * 16 + 2, (tx + 1) * 16 - 2, (ty + 1) * 16 - 2],
                    fill=color + (38,))
    return Image.alpha_composite(out, ov).convert("RGB")
