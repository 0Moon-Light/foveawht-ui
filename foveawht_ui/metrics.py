"""Detection metrics (AP / mAP) and router diagnostics for FoveaWHT-UI."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .model import CLASSES


def box_iou(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    ab = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-7)


def compute_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detections(detections, gts, classes=CLASSES, iou_thresholds=(0.5,),
                        score_thr: float = 0.0):
    """detections: list[list[{type,box,score,conf}]]; gts: list[list[{type,box}]]."""
    iou_thresholds = tuple(iou_thresholds)
    out = {}
    per_class_ap = {}
    ap_by_thr = {}
    for thr in iou_thresholds:
        aps = {}
        for c in classes:
            scores, tps = [], []
            n_gt = 0
            for dets, gts_i in zip(detections, gts):
                g_cls = [g["box"] for g in gts_i if g["type"] == c]
                n_gt += len(g_cls)
                d_cls = [d for d in dets if d["type"] == c and d.get("score", 1.0) >= score_thr]
                if not d_cls:
                    continue
                d_boxes = [d["box"] for d in d_cls]
                d_scores = [d["score"] for d in d_cls]
                ious = box_iou(d_boxes, g_cls)
                matched = np.zeros(len(g_cls), dtype=bool)
                order = np.argsort(d_scores)[::-1]
                for j in order:
                    row = ious[j]
                    if row.size == 0:
                        scores.append(d_scores[j]); tps.append(0); continue
                    row = np.where(matched, -1.0, row)
                    best = int(np.argmax(row))
                    if row[best] >= thr:
                        matched[best] = True
                        scores.append(d_scores[j]); tps.append(1)
                    else:
                        scores.append(d_scores[j]); tps.append(0)
            if n_gt == 0:
                aps[c] = None
                continue
            if not scores:
                aps[c] = 0.0
                continue
            order = np.argsort(scores)[::-1]
            tps = np.asarray(tps, dtype=np.float32)[order]
            fp = 1.0 - tps
            tp_cum = np.cumsum(tps)
            fp_cum = np.cumsum(fp)
            recall = tp_cum / max(1, n_gt)
            precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
            aps[c] = compute_ap(recall, precision)
        ap_by_thr[thr] = aps
    for c in classes:
        vals = [ap_by_thr[t][c] for t in iou_thresholds if ap_by_thr[t][c] is not None]
        per_class_ap[c] = {"AP50": ap_by_thr[0.5][c] if 0.5 in ap_by_thr else None,
                           "AP50_95": float(np.mean(vals)) if vals else None}
    valid_maps50 = [v["AP50"] for v in per_class_ap.values() if v["AP50"] is not None]
    valid_maps = [v["AP50_95"] for v in per_class_ap.values() if v["AP50_95"] is not None]
    out["per_class"] = per_class_ap
    out["mAP50"] = float(np.mean(valid_maps50)) if valid_maps50 else 0.0
    out["mAP50_95"] = float(np.mean(valid_maps)) if valid_maps else 0.0
    out["ap_by_threshold"] = {
        f"{t:.2f}": {c: (None if v is None else round(v, 4)) for c, v in ap_by_thr[t].items()}
        for t in iou_thresholds
    }
    # detection counts
    pred_counts = Counter(d["type"] for dets in detections for d in dets if d.get("score", 1.0) >= score_thr)
    gt_counts = Counter(g["type"] for g in gts for g in g)
    out["pred_counts"] = dict(pred_counts)
    out["gt_counts"] = dict(gt_counts)
    out["mean_pred_per_image"] = float(np.mean([len(d) for d in detections]))
    out["mean_gt_per_image"] = float(np.mean([len(g) for g in gts]))
    return out


def router_diagnostics(sel_idx, targets, metas, grids, budgets=None):
    """Recall of non-card UI tiles, background pruning, object-centre selection.

    sel_idx: [B,M] long tensor of selected flat tile indices (per image).
    targets: dict with ui_mask / any_mask [B,N] tensors.
    """
    sel = sel_idx.detach().cpu().numpy()
    ui = targets["ui_mask"].detach().cpu().numpy()
    anym = targets["any_mask"].detach().cpu().numpy()
    b, m = sel.shape
    rec_ui, prec_ui, prune_bg, ui_frac, center_sel = [], [], [], [], []
    n_boxes = 0
    for i in range(b):
        s = sel[i]
        sel_ui = ui[i, s].sum()
        tot_ui = max(1, ui[i].sum())
        bg = ~anym[i]
        sel_bg = bg[s].sum()
        tot_bg = max(1, bg.sum())
        rec_ui.append(sel_ui / tot_ui)
        prec_ui.append(sel_ui / max(1, len(s)))
        prune_bg.append(1.0 - sel_bg / tot_bg)
        ui_frac.append(ui[i].mean())
        # object centres: fraction of GT boxes with a selected tile at their centre
        ht, wt = grids[i]
        meta = metas[i]
        if meta is not None:
            selected_tiles = set(int(v) for v in s)
            for box in meta["boxes"]:
                x1, y1, x2, y2 = box["box"]
                cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                tx = min(wt - 1, max(0, int(cx // 16)))
                ty = min(ht - 1, max(0, int(cy // 16)))
                n_boxes += 1
                if ty * wt + tx in selected_tiles:
                    center_sel.append(1.0)
                else:
                    center_sel.append(0.0)
    return {
        "ui_tile_fraction": float(np.mean(ui_frac)),
        "topM_ui_recall": float(np.mean(rec_ui)),
        "topM_ui_precision": float(np.mean(prec_ui)),
        "background_prune": float(np.mean(prune_bg)),
        "object_center_selected": float(np.mean(center_sel)) if center_sel else None,
        "n_center_checks": n_boxes,
    }
