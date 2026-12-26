#!/usr/bin/env python3
"""Validation/test evaluation for FoveaWHT-UI (mAP, per-class AP, router stats).

Default: reference decode (all local-max peaks among selected tokens).
--fast-decode: fixed Top-K fast decode (pool_topk + CPU micro-dedup).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from foveawht_ui.data import SynthUIDataset, collate_fn  # noqa: E402
from foveawht_ui.decode import decode, decode_candidates, pool_topk, scale_detections  # noqa: E402
from foveawht_ui.infer import load_model  # noqa: E402
from foveawht_ui.metrics import evaluate_detections, router_diagnostics  # noqa: E402
from foveawht_ui.model import CLASSES  # noqa: E402
from foveawht_ui.targets import padded_hw  # noqa: E402

IOUS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/ui_v2_best.pt")
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--split", default="val")
    ap.add_argument("--kernel", default="auto")
    ap.add_argument("--precision", default="auto", choices=["auto", "fp32", "bf16"])
    ap.add_argument("--dedup-iou", type=float, default=0.55)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--det-thr", type=float, default=0.10)
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--fast-decode", action="store_true",
                    help="evaluate the fixed Top-K fast decode (pool_topk) instead of the reference decode")
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--coarse-k", type=int, default=8)
    ap.add_argument("--out", default="results/eval_val.json")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, ck = load_model(ROOT / args.weights if not Path(args.weights).is_absolute() else args.weights,
                                stem_kernel=args.kernel, device=device, precision=args.precision)
    precision = getattr(model, "_precision", "fp32")
    ds = SynthUIDataset(ROOT / args.data if not Path(args.data).is_absolute() else args.data,
                        args.split, cfg, max_items=args.max_items or None)
    ld = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                    collate_fn=collate_fn)
    dets, gts = [], []
    router_acc = {}
    oracle_acc = {"topM_ui_recall": 0.0, "topM_any_recall": 0.0, "upper_bound_ui_recall": 0.0}
    n_imgs = 0
    t0 = time.time()
    with torch.no_grad():
        for batch in ld:
            images = batch["images"].to(device)
            out = model(images)
            if args.fast_decode:
                cand = pool_topk(out, k=args.topk, coarse_k=args.coarse_k)
                raw = [decode_candidates(cand[i].detach().cpu().numpy(), score_thr=0.05,
                                         dedup_iou=args.dedup_iou)
                       for i in range(cand.shape[0])]
            else:
                raw = decode(out, score_thr=0.05, dedup_iou=args.dedup_iou)
            for i, meta in enumerate(batch["metas"]):
                h, w = meta["height"], meta["width"]
                ph, pw = padded_hw(h, w)
                px = scale_detections(raw[i], h, w, ph, pw, score_thr=0.0)
                dets.append([{"type": d["type"], "box": d["box"], "score": d["score"],
                              "conf": d["conf"]} for d in px])
                gts.append([{"type": b["type"], "box": b["box"]} for b in meta["boxes"]])
            r = router_diagnostics(out["sel_idx"], batch["targets"], batch["metas"],
                                   [out["grid"]] * len(batch["metas"]))
            w = len(batch["metas"])
            n_imgs += w
            for k, v in r.items():
                router_acc[k] = router_acc.get(k, 0.0) + (v * w if k != "n_center_checks" else v)
            # oracle: rank tiles by the ground-truth router target and keep the same Top-M budget
            tg = batch["targets"]["router"]
            ui_m = batch["targets"]["ui_mask"].float()
            any_m = batch["targets"]["any_mask"].float()
            km = out["sel_idx"].shape[1]
            o_idx = torch.argsort(tg, dim=1, descending=True, stable=True)[:, :km]
            ui_hit = torch.gather(ui_m, 1, o_idx).sum(1)
            any_hit = torch.gather(any_m, 1, o_idx).sum(1)
            oracle_acc["topM_ui_recall"] += float((ui_hit / ui_m.sum(1).clamp(min=1)).sum().item())
            oracle_acc["topM_any_recall"] += float((any_hit / any_m.sum(1).clamp(min=1)).sum().item())
            oracle_acc["upper_bound_ui_recall"] += float(torch.clamp(km / ui_m.sum(1).clamp(min=1), max=1.0).sum().item())
    eval_time = time.time() - t0
    router = {k: (int(v) if k == "n_center_checks" else round(v / max(1, n_imgs), 4))
              for k, v in router_acc.items()}

    router_oracle = {
        "topM_ui_recall": round(oracle_acc["topM_ui_recall"] / max(1, n_imgs), 4),
        "topM_any_recall": round(oracle_acc["topM_any_recall"] / max(1, n_imgs), 4),
        "upper_bound_ui_recall": round(oracle_acc["upper_bound_ui_recall"] / max(1, n_imgs), 4),
        "definition": "tiles ranked by the ground-truth soft router target, same Top-M budget; recall of ui_mask tiles",
    }

    # headline at fixed pre-registered threshold
    dets_thr = [[{**d, "score": d["score"]} for d in dl if d["score"] >= args.det_thr] for dl in dets]
    headline = evaluate_detections(dets_thr, gts, CLASSES, iou_thresholds=IOUS, score_thr=0.0)
    # threshold sweep at IoU 0.50
    sweep = []
    for thr in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
        dl_t = [[d for d in dl if d["score"] >= thr] for dl in dets]
        m = evaluate_detections(dl_t, gts, CLASSES, iou_thresholds=(0.5,), score_thr=0.0)
        sweep.append({
            "thr": thr, "mAP50": round(m["mAP50"], 4),
            "preds_per_img": round(m["mean_pred_per_image"], 2),
            "per_class_AP50": {c: (None if v["AP50"] is None else round(v["AP50"], 4))
                               for c, v in m["per_class"].items()},
        })

    cap = torch.cuda.get_device_capability(0) if device == "cuda" else (0, 0)
    result = {
        "label": args.label,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "capability": f"sm_{cap[0]}{cap[1]}",
        "kernel": cfg.stem_kernel,
        "precision": precision,
        "dedup_iou": args.dedup_iou,
        "weights": str(args.weights),
        "checkpoint_epoch": ck.get("epoch"),
        "checkpoint_metrics": ck.get("metrics"),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "split": args.split,
        "n_images": len(ds),
        "det_thr": args.det_thr,
        "headline": headline,
        "router": router,
        "router_oracle": router_oracle,
        "threshold_sweep_ap50": sweep,
        "eval_time_s": round(eval_time, 2),
        "decode_path": "fast_topk" if args.fast_decode else "reference",
        "topk": args.topk if args.fast_decode else None,
        "coarse_k": args.coarse_k if args.fast_decode else None,
        "protocol": "RGB [0,1], native 1920x1080, batch inference, decode with centredness "
                    "threshold det_thr after 3x3 max-pool; boxes matched by IoU with pixel boxes. "
                    + ("Fixed Top-K fast path (pool_topk)." if args.fast_decode
                       else "Reference decode (all local-max peaks)."),
    }
    print(json.dumps({k: result[k] for k in ("mAP50",)}, default=str) if False else "")
    print(f"mAP50 {headline['mAP50']:.4f}  mAP50-95 {headline['mAP50_95']:.4f}")
    for c, v in headline["per_class"].items():
        print(f"  {c:7s} AP50 {v['AP50']:.4f}  AP50-95 {v['AP50_95']:.4f}")
    print("router:", router)
    print("router oracle:", router_oracle)
    print("preds/img:", headline["mean_pred_per_image"], "gt/img:", headline["mean_gt_per_image"])
    outp = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w") as f:
        json.dump(result, f, indent=2)
    print("saved", outp)


if __name__ == "__main__":
    main()
