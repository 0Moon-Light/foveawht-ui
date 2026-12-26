"""Dense per-tile targets from DOM boxes (training targets for v2)."""
from __future__ import annotations

import math

import numpy as np

from .model import CLASSES, UIv2Config

CLS_INDEX = {c: i for i, c in enumerate(CLASSES)}


def padded_hw(h: int, w: int, tile: int = 16):
    return ((h + tile - 1) // tile) * tile, ((w + tile - 1) // tile) * tile


def build_targets(boxes, height: int, width: int, cfg: UIv2Config | None = None):
    """boxes: list of {'type','box':[x1,y1,x2,y2], 'click':[cx,cy]} (pixels).

    Returns dict of numpy arrays on the padded tile grid:
      router [N] float (soft UI mask: 0.85 non-card, 0.0 card-only/background, 1.0 centre)
      valid [N] bool, cls [N] int64 (-1 if none), box [N,4] normalised ltrb,
      center [N] float (Gaussian centredness target), click [N,2] normalised.
      Coarse card targets on the 8x8 periphery grid:
      ccenter [64], cvalid [64], cbox [64,4], cclick [64,2].
    """
    cfg = cfg or UIv2Config()
    tile = 16
    ph, pw = padded_hw(height, width, tile)
    ht, wt = ph // tile, pw // tile
    n = ht * wt
    xs = (np.arange(wt, dtype=np.float32) + 0.5) * tile  # [Wt]
    ys = (np.arange(ht, dtype=np.float32) + 0.5) * tile  # [Ht]
    cx = np.broadcast_to(xs[None, :], (ht, wt))
    cy = np.broadcast_to(ys[:, None], (ht, wt))

    router = np.zeros((ht, wt), dtype=np.float32)
    ui_mask = np.zeros((ht, wt), dtype=bool)
    any_mask = np.zeros((ht, wt), dtype=bool)
    valid = np.zeros((ht, wt), dtype=bool)
    cls = np.full((ht, wt), -1, dtype=np.int64)
    box_t = np.zeros((ht, wt, 4), dtype=np.float32)
    center_t = np.zeros((ht, wt), dtype=np.float32)
    click_t = np.zeros((ht, wt, 2), dtype=np.float32)

    items = []
    for b in boxes:
        x1, y1, x2, y2 = [float(v) for v in b["box"]]
        x1 = min(max(x1, 0.0), width)
        x2 = min(max(x2, 0.0), width)
        y1 = min(max(y1, 0.0), height)
        y2 = min(max(y2, 0.0), height)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        items.append((x1, y1, x2, y2, b["type"]))
    # larger boxes first; smaller nested boxes overwrite -> smallest enclosing wins
    items.sort(key=lambda t: (t[2] - t[0]) * (t[3] - t[1]), reverse=True)

    sigma = cfg.center_sigma
    for x1, y1, x2, y2, typ in items:
        ci = CLS_INDEX[typ]
        bcx, bcy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        inside = (cx >= x1) & (cx < x2) & (cy >= y1) & (cy < y2)
        if inside.any():
            any_mask[inside] = True
            if typ != "card":
                ui_mask[inside] = True
            valid[inside] = True
            cls[inside] = ci
            l = np.maximum(cx - x1, 0.0) / pw
            r = np.maximum(x2 - cx, 0.0) / pw
            t = np.maximum(cy - y1, 0.0) / ph
            btm = np.maximum(y2 - cy, 0.0) / ph
            box_t[inside] = np.stack([l, t, r, btm], axis=-1)[inside]
            d2 = ((cx - bcx) ** 2 + (cy - bcy) ** 2) / (tile * tile)
            center_t[inside] = np.exp(-d2 / (2.0 * sigma * sigma))[inside]
            click_t[inside] = np.stack([(bcx - cx) / pw, (bcy - cy) / ph], axis=-1)[inside]
            # Cards are handled by the 64-token coarse card head: leaving card
            # interiors at 0 stops the foveal router from spending its Top-M
            # budget on large empty card areas (v2 wasted ~47% of selected tiles
            # on card-only tiles). Card centre tiles still get the 1.0 prior below.
            if typ != "card":
                router[inside] = np.maximum(router[inside], 0.85)
    # object-centre prior: centre tiles of every box are top-priority router targets
    for x1, y1, x2, y2, typ in items:
        bcx, bcy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        d = np.sqrt((cx - bcx) ** 2 + (cy - bcy) ** 2)
        router[d <= 0.8 * tile] = 1.0

    # ---- coarse card targets on the p x p periphery grid (one anchor per card)
    p = cfg.periph
    pcx = (np.arange(p, dtype=np.float32) + 0.5) / p * pw  # pixel x of cell centre
    pcy = (np.arange(p, dtype=np.float32) + 0.5) / p * ph
    ccenter = np.zeros(p * p, dtype=np.float32)
    cvalid = np.zeros(p * p, dtype=bool)
    cbox = np.zeros((p * p, 4), dtype=np.float32)
    cclick = np.zeros((p * p, 2), dtype=np.float32)
    gx_c, gy_c = np.meshgrid(pcx, pcy)  # [p,p] x, y pixel centres
    for x1, y1, x2, y2, typ in items:
        if typ != "card":
            continue
        bcx, bcy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        inside = (gx_c >= x1) & (gx_c < x2) & (gy_c >= y1) & (gy_c < y2)
        if inside.any():
            iy, ix = np.nonzero(inside)
            d2 = (gx_c[iy, ix] - bcx) ** 2 + (gy_c[iy, ix] - bcy) ** 2
            k = int(np.argmin(d2))
        else:
            d2 = (gx_c - bcx) ** 2 + (gy_c - bcy) ** 2
            k = int(np.argmin(d2))
            iy, ix = np.unravel_index(k, (p, p))
            iy, ix = np.array([iy]), np.array([ix])
        k = int(iy[0] * p + ix[0])
        ccx, ccy = float(gx_c[int(iy[0]), int(ix[0])]), float(gy_c[int(iy[0]), int(ix[0])])
        cvalid[k] = True
        ccenter[k] = 1.0
        cbox[k] = [
            max(0.0, (ccx - x1) / pw),
            max(0.0, (ccy - y1) / ph),
            max(0.0, (x2 - ccx) / pw),
            max(0.0, (y2 - ccy) / ph),
        ]
        cclick[k] = [(bcx - ccx) / pw, (bcy - ccy) / ph]

    return {
        "router": router.reshape(n),
        "ui_mask": ui_mask.reshape(n),
        "any_mask": any_mask.reshape(n),
        "valid": valid.reshape(n),
        "cls": cls.reshape(n),
        "box": box_t.reshape(n, 4),
        "center": center_t.reshape(n),
        "click": click_t.reshape(n, 2),
        "ccenter": ccenter,
        "cvalid": cvalid,
        "cbox": cbox,
        "cclick": cclick,
        "grid": (ht, wt),
    }
