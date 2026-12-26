"""NMS-free decode: 3x3 local max-pool on the centerness map -> Set-of-Mark."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import CLASSES


@torch.no_grad()
def decode(out: dict, score_thr: float = 0.30, grid=None):
    """out from FoveaWHTUI.forward -> list (per batch) of detection dicts.

    Detections are in normalised padded-canvas coordinates plus pixel boxes
    when `grid` / out['grid'] and `pixel_hw=(H, W)` are supplied to
    `scale_detections`. Local 3x3 max-pool is the only duplicate suppression
    (no NMS, no CPU sorting of boxes before the small final list).
    """
    idx = out["sel_idx"]
    b, m = idx.shape
    ht, wt = grid if grid is not None else out["grid"]
    scores = torch.sigmoid(out["center"])  # [B,M]
    dense = torch.zeros((b, ht * wt), device=scores.device, dtype=scores.dtype)
    dense.scatter_(1, idx, scores)
    dense = dense.view(b, 1, ht, wt)
    pooled = F.max_pool2d(dense, kernel_size=3, stride=1, padding=1).view(b, -1)
    dense_flat = dense.view(b, -1)
    pooled_sel = pooled.gather(1, idx)  # [B,M] local 3x3 max around each kept tile
    keep = (scores >= pooled_sel - 1e-9) & (scores >= score_thr)  # [B,M]

    coords = out["sel_coords"]  # [B,M,2] normalized (x,y) on padded canvas
    ltrb = out["box"]
    tx, ty = coords[..., 0], coords[..., 1]
    x1 = (tx - ltrb[..., 0]).clamp(0.0, 1.0)
    y1 = (ty - ltrb[..., 1]).clamp(0.0, 1.0)
    x2 = (tx + ltrb[..., 2]).clamp(0.0, 1.0)
    y2 = (ty + ltrb[..., 3]).clamp(0.0, 1.0)
    boxes = torch.stack([x1, y1, x2, y2], dim=-1)
    probs = F.softmax(out["cls"], dim=-1)
    cls_prob, cls_id = probs.max(dim=-1)
    click = torch.stack([tx + out["click"][..., 0], ty + out["click"][..., 1]], dim=-1)
    conf = scores * cls_prob

    results = []
    for i in range(b):
        k = keep[i].nonzero(as_tuple=False).squeeze(-1)
        if k.numel() == 0:
            results.append([])
            continue
        # gather the kept tiles to CPU in one host transfer, then sort/shape on CPU
        cf = conf[i].index_select(0, k).cpu()
        order = torch.argsort(cf, descending=True)
        ks = k.cpu()[order].tolist()
        sc = scores[i].index_select(0, k).cpu()[order].tolist()
        cfv = cf[order].tolist()
        cl = cls_id[i].index_select(0, k).cpu()[order].tolist()
        bxs = boxes[i].index_select(0, k).cpu()[order].tolist()
        cks = click[i].index_select(0, k).cpu()[order].tolist()
        out_i = []
        for n, j in enumerate(ks):
            out_i.append(
                {
                    "type": CLASSES[int(cl[n])],
                    "center": float(sc[n]),
                    "confidence": float(cfv[n]),
                    "box_norm": [float(v) for v in bxs[n]],
                    "click_norm": [float(v) for v in cks[n]],
                }
            )
        results.append(out_i)
    return results


def scale_detections(dets: list[dict], height: int, width: int, ph: int, pw: int,
                     score_thr: float = 0.0) -> list[dict]:
    """Convert normalized padded-canvas detections to pixel Set-of-Mark JSON."""
    out = []
    for i, d in enumerate(dets):
        if d["confidence"] < score_thr:
            continue
        bx = d["box_norm"]
        x1 = min(max(bx[0] * pw, 0.0), width)
        y1 = min(max(bx[1] * ph, 0.0), height)
        x2 = min(max(bx[2] * pw, 0.0), width)
        y2 = min(max(bx[3] * ph, 0.0), height)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        cx = min(max(d["click_norm"][0] * pw, 0.0), width)
        cy = min(max(d["click_norm"][1] * ph, 0.0), height)
        out.append(
            {
                "id": len(out) + 1,
                "type": d["type"],
                "box": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                "click": [int(round(cx)), int(round(cy))],
                "score": round(float(d["center"]), 3),
                "conf": round(float(d["confidence"]), 3),
            }
        )
    return out
