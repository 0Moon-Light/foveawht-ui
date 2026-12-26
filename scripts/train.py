#!/usr/bin/env python3
"""Train FoveaWHT-UI v2 on DOM-grounded synthetic screens.

Example (GTX 1650, 1920x1080):
  python scripts/train.py --data data/synth --epochs 12 --batch-size 4 \
      --workers 4 --out weights/ui_v2_best.pt
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from foveawht_ui.data import SynthUIDataset, collate_fn  # noqa: E402
from foveawht_ui.decode import decode, scale_detections  # noqa: E402
from foveawht_ui.losses import compute_losses  # noqa: E402
from foveawht_ui.metrics import evaluate_detections, router_diagnostics  # noqa: E402
from foveawht_ui.model import CLASSES, UIv2Config, build_model  # noqa: E402


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/synth")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--router-lr-scale", type=float, default=6.0)
    p.add_argument("--router-loss-weight", type=float, default=1.5)
    p.add_argument("--router-rank-weight", type=float, default=0.10)
    p.add_argument("--router-dice-weight", type=float, default=0.20)
    p.add_argument("--router-rank-k", type=int, default=256)
    p.add_argument("--router-margin", type=float, default=1.0)
    p.add_argument("--init-from", default="")
    p.add_argument("--reset-router", action="store_true")
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--route-budget", type=int, default=512)
    p.add_argument("--route-frac", type=float, default=0.20)
    p.add_argument("--router-kind", default="mlp", choices=["mlp", "spatial"])
    p.add_argument("--router-channels", type=int, default=64)
    p.add_argument("--router-dil2", type=int, default=2)
    p.add_argument("--coarse-head", action="store_true")
    p.add_argument("--attn-impl", default="sdpa", choices=["sdpa", "manual"])
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--eval-thr", type=float, default=0.10)
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--out", default="weights/ui_v2_best.pt")
    p.add_argument("--log", default="results/train_log.jsonl")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", default="")
    return p


def run_eval(model, loader, cfg, device, det_thr=0.10):
    model.eval()
    dets, gts, sel_all, metas_all, grids_all = [], [], [], [], []
    router_acc = []
    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            out = model(images)
            raw = decode(out, score_thr=det_thr)
            for i, meta in enumerate(batch["metas"]):
                h, w = meta["height"], meta["width"]
                ph, pw = ((h + 15) // 16) * 16, ((w + 15) // 16) * 16
                px = scale_detections(raw[i], h, w, ph, pw, score_thr=0.0)
                dets.append([{"type": d["type"], "box": d["box"], "score": d["score"],
                              "conf": d["conf"]} for d in px])
                gts.append([{"type": b["type"], "box": b["box"]} for b in meta["boxes"]])
            sel_all.append(out["sel_idx"].cpu())
            metas_all.extend(batch["metas"])
            grids_all.extend([out["grid"]] * len(batch["metas"]))
            router_acc.append(router_diagnostics(
                out["sel_idx"], batch["targets"], batch["metas"],
                [out["grid"]] * len(batch["metas"]),
            ))
            # note: targets are CPU (batch not moved), sel_idx CPU above
    metrics = evaluate_detections(
        dets, gts, CLASSES, iou_thresholds=(0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95),
        score_thr=0.0,
    )
    metrics["router"] = {
        k: float(sum(r[k] * 1.0 for r in router_acc) / len(router_acc))
        if k != "n_center_checks" else int(sum(r[k] for r in router_acc))
        for k in router_acc[0]
    }
    return metrics


def main():
    args = build_parser().parse_args()
    torch.manual_seed(args.seed)
    import numpy as np
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = UIv2Config(dim=args.dim, depth=args.depth, heads=args.heads,
                     route_budget=args.route_budget, route_frac=args.route_frac,
                     stem_kernel="torch", router_kind=args.router_kind,
                     router_channels=args.router_channels, router_dil2=args.router_dil2,
                     coarse_head=args.coarse_head, attn_impl=args.attn_impl)
    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"FoveaWHT-UI v2: {n_params/1e6:.2f}M params, device={device}", flush=True)

    train_ds = SynthUIDataset(args.data, "train", cfg, max_items=args.limit_train or None)
    val_ds = SynthUIDataset(args.data, "val", cfg)
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                          collate_fn=collate_fn, drop_last=True, persistent_workers=args.workers > 0)
    val_ld = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=2, collate_fn=collate_fn)

    # router gets its own (higher) learning rate: a per-tile BCE over 8160 tiles
    # is heavily diluted in the shared step, and the foveal recall is the bottleneck.
    router_ids = {id(p) for n, p in model.named_parameters() if n.startswith("router.")}
    base_params = [p for p in model.parameters() if id(p) not in router_ids]
    router_params = [p for p in model.parameters() if id(p) in router_ids]
    opt = torch.optim.AdamW(
        [{"params": base_params, "lr": args.lr},
         {"params": router_params, "lr": args.lr * args.router_lr_scale}],
        lr=args.lr, weight_decay=args.weight_decay,
    )
    steps_per_epoch = len(train_ld)
    total_steps = args.epochs * steps_per_epoch

    def lr_at(step, scale=1.0):
        if step < args.warmup:
            return args.lr * scale * (step + 1) / max(1, args.warmup)
        t = (step - args.warmup) / max(1, total_steps - args.warmup)
        return args.lr * scale * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t))))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    logf = open(args.log, "a")
    best = -1.0
    step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        step = int(ck.get("step", 0))
        best = float(ck.get("metrics", {}).get("mAP50", -1.0))
        print(f"resumed {args.resume} at step {step} best={best:.4f}", flush=True)
    if args.init_from:
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        sd = ck["model"]
        if args.reset_router:
            sd = {k: v for k, v in sd.items() if not k.startswith("router.")}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"init-from {args.init_from} (epoch {ck.get('epoch')}): "
              f"missing={[m for m in missing if not m.startswith('router.')]} "
              f"reset_router={args.reset_router} unexpected={list(unexpected)}", flush=True)
        best = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        agg = {}
        for bi, batch in enumerate(train_ld):
            lr = lr_at(step)
            opt.param_groups[0]["lr"] = lr
            opt.param_groups[1]["lr"] = lr * args.router_lr_scale
            images = batch["images"].to(device, non_blocking=True)
            targets = {k: v.to(device, non_blocking=True) for k, v in batch["targets"].items()}
            out = model(images)
            loss, stats = compute_losses(
                out, targets, cfg, router_weight=args.router_loss_weight,
                router_rank_weight=args.router_rank_weight,
                router_dice_weight=args.router_dice_weight,
                router_rank_k=args.router_rank_k, router_margin=args.router_margin)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            step += 1
            for k, v in stats.items():
                agg[k] = agg.get(k, 0.0) + float(v)
            if (bi + 1) % 50 == 0:
                n = bi + 1
                print(f"  ep{epoch} step {n}/{steps_per_epoch} lr {lr:.2e} "
                      f"loss {agg['loss']/n:.3f} router {agg['loss_router']/n:.3f} "
                      f"(foc {agg.get('loss_router_focal',0.0)/n:.3f} dice {agg.get('loss_router_dice',0.0)/n:.3f} rank {agg.get('loss_router_rank',0.0)/n:.3f}) "
                      f"center {agg['loss_center']/n:.3f} box {agg['loss_box']/n:.3f} "
                      f"cls {agg['loss_cls']/n:.3f} click {agg['loss_click']/n:.3f} "
                      f"coarse c/b/k {agg.get('loss_ccenter',0.0)/n:.3f}/{agg.get('loss_cbox',0.0)/n:.3f}/{agg.get('loss_cclick',0.0)/n:.3f} "
                      f"pos {agg['pos_rate']/n:.2f}", flush=True)
        train_time = time.time() - t0
        lr = lr_at(step)
        _ = lr
        rec = {"epoch": epoch, "step": step, "lr": lr, "train_time_s": round(train_time, 1)}
        rec["train"] = {k: round(v / max(1, steps_per_epoch), 4) for k, v in agg.items()}
        if epoch % args.eval_every == 0:
            t1 = time.time()
            vmetrics = run_eval(model, val_ld, cfg, device, det_thr=args.eval_thr)
            vmetrics["eval_time_s"] = round(time.time() - t1, 1)
            rec["val"] = vmetrics
            pc = " ".join(
                f"{c}:{v['AP50']:.2f}" if v["AP50"] is not None else f"{c}:n/a"
                for c, v in vmetrics["per_class"].items()
            )
            print(f"[ep {epoch:02d}] train {train_time:.0f}s eval {vmetrics['eval_time_s']:.0f}s | "
                  f"mAP50 {vmetrics['mAP50']:.3f} mAP50-95 {vmetrics['mAP50_95']:.3f} | {pc} | "
                  f"router ui_recall {vmetrics['router']['topM_ui_recall']:.2f} "
                  f"bg_pruned {vmetrics['router']['background_prune']:.2f} "
                  f"preds/img {vmetrics['mean_pred_per_image']:.1f}", flush=True)
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        score = rec.get("val", {}).get("mAP50", -1.0)
        if epoch % args.eval_every == 0 and score > best:
            best = score
            ck = {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "step": step,
                "epoch": epoch,
                "cfg": cfg.__dict__,
                "metrics": rec.get("val", {}),
                "val": rec.get("val", {}),
                "n_params": n_params,
            }
            torch.save(ck, args.out)
            print(f"  -> saved best {args.out} (mAP50 {best:.4f})", flush=True)
        # always save last separately
        if epoch == args.epochs:
            ck = {"model": model.state_dict(), "cfg": cfg.__dict__, "epoch": epoch,
                  "step": step, "metrics": rec.get("val", {}), "n_params": n_params}
            torch.save(ck, str(Path(args.out).with_name(Path(args.out).stem + "_last.pt")))
    logf.close()
    print(f"done: best mAP50 {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
