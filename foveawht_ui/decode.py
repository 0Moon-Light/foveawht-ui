"""NMS-free-style decode: 3x3 local max-pool centerness -> fixed Top-K -> CPU micro-dedup.

Two paths share exactly the same candidate layout (10 floats per candidate:
score, confidence, x1, y1, x2, y2, click_x, click_y, cls_prob, cls_id):

* `pool_topk(out, k=64, coarse_k=8)` is pure tensor code with static shapes, so
  it can be captured INSIDE the CUDA Graph together with the model forward.
  The graph hands the CPU a single tiny [1, 72, 10] tensor (~2.9 KB instead of
  synchronising a variable-length list of boxes); `decode_candidates` then
  filters the centerness threshold and runs a class-aware IoU merge in NumPy.
* `decode(out, score_thr, ...)` is the eager reference used by training eval /
  scripts; it produces the same candidates and runs the same CPU micro-dedup.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .model import CLASSES

CARD_ID = CLASSES.index("card")
CAND_FIELDS = ("score", "conf", "x1", "y1", "x2", "y2", "click_x", "click_y", "cls_prob", "cls_id")


def _foveal_dense(out: dict):
    """Local-max peak scores + dense box/conf/class tensors on the full tile grid."""
    idx = out["sel_idx"]
    b, m = idx.shape
    ht, wt = out["grid"]
    n = ht * wt
    dev = idx.device
    scores = torch.sigmoid(out["center"].float())  # [B,M]
    dense_scores = torch.zeros((b, n), device=dev, dtype=torch.float32)
    # amax handles duplicated slot indices defensively (unique after top-M in practice)
    dense_scores.scatter_reduce_(1, idx, scores, reduce="amax", include_self=True)
    pooled = F.max_pool2d(dense_scores.view(b, 1, ht, wt), kernel_size=3, stride=1, padding=1).view(b, n)
    peak = scores >= pooled.gather(1, idx) - 1e-9
    peak_scores = torch.zeros((b, n), device=dev, dtype=torch.float32)
    peak_scores.scatter_reduce_(1, idx, torch.where(peak, scores, torch.zeros_like(scores)),
                                reduce="amax", include_self=True)

    coords = out["sel_coords"].float()
    tx, ty = coords[..., 0], coords[..., 1]
    ltrb = out["box"].float()
    x1 = (tx - ltrb[..., 0]).clamp(0.0, 1.0)
    y1 = (ty - ltrb[..., 1]).clamp(0.0, 1.0)
    x2 = (tx + ltrb[..., 2]).clamp(0.0, 1.0)
    y2 = (ty + ltrb[..., 3]).clamp(0.0, 1.0)
    boxes = torch.stack([x1, y1, x2, y2], dim=-1)
    probs = F.softmax(out["cls"].float(), dim=-1)
    cls_prob, cls_id = probs.max(dim=-1)
    click = torch.stack([tx + out["click"][..., 0].float(), ty + out["click"][..., 1].float()], dim=-1)
    conf = scores * cls_prob

    def scatter(v):
        if v.dim() == 2:
            d = torch.zeros((b, n), device=dev, dtype=torch.float32)
            return d.scatter_(1, idx, v.float())
        d = torch.zeros((b, n, v.shape[-1]), device=dev, dtype=torch.float32)
        return d.scatter_(1, idx.unsqueeze(-1).expand(-1, -1, v.shape[-1]), v.float())

    return peak_scores, scatter(conf), scatter(boxes), scatter(click), scatter(cls_prob), scatter(cls_id.float())


def _coarse_fields(out: dict):
    """Peak scores (3x3 local max), boxes, clicks on the 8x8 coarse card grid."""
    c = out["coarse"]
    cs = torch.sigmoid(c["center"].float())  # [B,P]
    b, p = cs.shape
    p2 = int(round(p ** 0.5))
    assert p2 * p2 == p
    dev = cs.device
    pooled = F.max_pool2d(cs.view(b, 1, p2, p2), kernel_size=3, stride=1, padding=1).view(b, p)
    peak = cs >= pooled - 1e-9
    peak_scores = torch.where(peak, cs, torch.zeros_like(cs))
    coords = out["coarse_coords"].float()  # [P,2]
    tx = coords[:, 0].unsqueeze(0).expand(b, -1)
    ty = coords[:, 1].unsqueeze(0).expand(b, -1)
    box = c["box"].float()
    x1 = (tx - box[..., 0]).clamp(0.0, 1.0)
    y1 = (ty - box[..., 1]).clamp(0.0, 1.0)
    x2 = (tx + box[..., 2]).clamp(0.0, 1.0)
    y2 = (ty + box[..., 3]).clamp(0.0, 1.0)
    boxes = torch.stack([x1, y1, x2, y2], dim=-1)
    clk = c["click"].float()
    click = torch.stack([tx + clk[..., 0], ty + clk[..., 1]], dim=-1)
    return peak_scores, boxes, click, p2


def pool_topk(out: dict, k: int = 64, coarse_k: int = 8) -> torch.Tensor:
    """Graph-safe decode: 3x3 max-pool + fixed Top-K, packed to [B, k + coarse_k, 10].

    Pure tensor ops with constant shapes (no nonzero, no threshold-dependent
    branches, no CPU sync). Candidates below threshold are filtered on the CPU
    after a single tiny D2H copy.
    """
    b = out["sel_idx"].shape[0]
    dev = out["sel_idx"].device
    ps, conf, boxes, click, cp, cid = _foveal_dense(out)
    k = min(int(k), ps.shape[1])
    vals, tid = torch.topk(ps, k, dim=1)

    def g(t):
        if t.dim() == 2:
            return t.gather(1, tid)
        return t.gather(1, tid.unsqueeze(-1).expand(-1, -1, t.shape[-1]))

    parts = [vals, g(conf), g(boxes)[..., 0], g(boxes)[..., 1], g(boxes)[..., 2], g(boxes)[..., 3],
             g(click)[..., 0], g(click)[..., 1], g(cp), g(cid)]
    fov = torch.stack(parts, dim=-1)  # [B,k,10]
    if out.get("coarse") is None or coarse_k <= 0:
        return fov
    cps, cboxes, cclick, _ = _coarse_fields(out)
    kc = min(coarse_k, cps.shape[1])
    cvals, ctid = torch.topk(cps, kc, dim=1)
    grab = lambda t: t.gather(1, ctid.unsqueeze(-1).expand(-1, -1, t.shape[-1]))
    cboxes_g = grab(cboxes)
    cclick_g = grab(cclick)
    ones = torch.ones_like(cvals)
    cards = torch.full_like(cvals, float(CARD_ID))
    cparts = [cvals, cvals, cboxes_g[..., 0], cboxes_g[..., 1], cboxes_g[..., 2], cboxes_g[..., 3],
              cclick_g[..., 0], cclick_g[..., 1], ones, cards]
    coarse = torch.stack(cparts, dim=-1)  # [B,kc,10]
    return torch.cat([fov, coarse], dim=1)


def decode_candidates(cand, score_thr: float = 0.10, dedup_iou: float = 0.55) -> list[dict]:
    """CPU micro-decode of <= ~72 fixed candidates: threshold + class-aware IoU merge.

    Operates on ~3 KB in NumPy; typical cost < 0.1 ms. `dedup_iou >= 1` disables
    merging. Returns detections in normalised padded-canvas coordinates, sorted
    by confidence descending.
    """
    if torch.is_tensor(cand):
        arr = cand.detach().float().cpu().numpy()
    else:
        arr = np.asarray(cand, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.size == 0:
        return []
    ncls = len(CLASSES)
    score = arr[:, 0]
    x1 = arr[:, 2]
    y1 = arr[:, 3]
    x2 = arr[:, 4]
    y2 = arr[:, 5]
    cid = np.rint(arr[:, 9])
    ok = (np.isfinite(score) & (score >= float(score_thr))
          & (x2 > x1 + 1e-6) & (y2 > y1 + 1e-6)
          & (cid >= 0) & (cid < ncls))
    if not ok.any():
        return []
    order = np.flatnonzero(ok)
    order = order[np.argsort(-score[order], kind="stable")]  # ok candidates, score descending
    s = arr[order]
    n = s.shape[0]
    if dedup_iou < 1.0 and n > 1:
        kx1, ky1, kx2, ky2 = s[:, 2], s[:, 3], s[:, 4], s[:, 5]
        ix1 = np.maximum(kx1[:, None], kx1[None, :])
        iy1 = np.maximum(ky1[:, None], ky1[None, :])
        ix2 = np.minimum(kx2[:, None], kx2[None, :])
        iy2 = np.minimum(ky2[:, None], ky2[None, :])
        inter = np.clip(ix2 - ix1, 0.0, None) * np.clip(iy2 - iy1, 0.0, None)
        area = (kx2 - kx1) * (ky2 - ky1)
        iou = inter / (area[:, None] + area[None, :] - inter + 1e-7)
        conflict = (iou > dedup_iou) & (np.rint(s[:, 9])[:, None] == np.rint(s[:, 9])[None, :])
        bits = np.packbits(conflict, axis=1, bitorder="little")
        masks = [int.from_bytes(bits[i].tobytes(), "little") for i in range(n)]
        keep = []
        kept_mask = 0
        for i in range(n):
            if not (masks[i] & kept_mask):
                keep.append(i)
                kept_mask |= 1 << i
    else:
        keep = list(range(n))
    kept = []
    for i in keep:
        r = s[i]
        kept.append({
            "type": CLASSES[int(round(float(r[9])))],
            "center": float(score[order[i]]),
            "confidence": float(r[1]),
            "box_norm": [float(r[2]), float(r[3]), float(r[4]), float(r[5])],
            "click_norm": [float(r[6]), float(r[7])],
        })
    kept.sort(key=lambda d: -d["confidence"])
    return kept


@torch.no_grad()
def decode(out: dict, score_thr: float = 0.30, grid=None, dedup_iou: float = 0.55):
    """Reference eager decode (same candidates + same CPU micro-dedup as pool_topk)."""
    if grid is not None and tuple(grid) != tuple(out["grid"]):
        out = dict(out, grid=tuple(grid))
    ps, conf, boxes, click, cp, cid = _foveal_dense(out)
    b = ps.shape[0]
    dev = ps.device
    coarse = _coarse_fields(out) if out.get("coarse") is not None else None
    results = []
    for i in range(b):
        nz = torch.nonzero(ps[i] > 0, as_tuple=False).squeeze(-1)
        parts = [ps[i, nz], conf[i, nz], boxes[i, nz, 0], boxes[i, nz, 1], boxes[i, nz, 2],
                 boxes[i, nz, 3], click[i, nz, 0], click[i, nz, 1], cp[i, nz], cid[i, nz]]
        arr = torch.stack(parts, dim=-1).cpu().numpy() if nz.numel() else np.zeros((0, 10), np.float32)
        if coarse is not None:
            cps, cboxes, cclick, _ = coarse
            nzc = torch.nonzero(cps[i] > 0, as_tuple=False).squeeze(-1)
            if nzc.numel():
                ones = torch.ones((nzc.numel(),), device=dev, dtype=torch.float32)
                cards = torch.full((nzc.numel(),), float(CARD_ID), device=dev, dtype=torch.float32)
                cparts = [cps[i, nzc], cps[i, nzc], cboxes[i, nzc, 0], cboxes[i, nzc, 1],
                          cboxes[i, nzc, 2], cboxes[i, nzc, 3], cclick[i, nzc, 0],
                          cclick[i, nzc, 1], ones, cards]
                carr = torch.stack(cparts, dim=-1).cpu().numpy()
                arr = np.concatenate([arr, carr], axis=0) if arr.size else carr
        results.append(decode_candidates(arr, score_thr=score_thr, dedup_iou=dedup_iou))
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
