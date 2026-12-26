#!/usr/bin/env python3
"""Latency / VRAM benchmark for FoveaWHT-UI v2.1 (eager vs CUDA Graph with in-graph Top-K decode).

Graph = forward (stem + spatial router + backbone + heads) + 3x3 max-pool + fixed
Top-K packing; only a [1, 72, 10] candidate tensor leaves the graph. CPU then
does threshold + class-aware IoU merge in NumPy (`decode_candidates`).

Example (on RTX 5060 Ti):
  python bench/bench_ui.py --weights weights/ui_v2_best.pt --kernel triton --precision auto \
      --res 1920x1080,2048x1080,2048x2048 --iters 40 --out results/bench_5060ti.json
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from foveawht_ui.decode import decode_candidates, pool_topk, scale_detections  # noqa: E402
from foveawht_ui.fast import FastRunner  # noqa: E402
from foveawht_ui.infer import load_model  # noqa: E402
from foveawht_ui.model import route_count  # noqa: E402
from foveawht_ui.targets import padded_hw  # noqa: E402


def stats(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return None

    def q(p):
        return s[min(n - 1, int(round(p * (n - 1))))]

    return {
        "median_ms": round(q(0.5) * 1000, 2),
        "mean_ms": round(sum(s) / n * 1000, 2),
        "p90_ms": round(q(0.9) * 1000, 2),
        "min_ms": round(s[0] * 1000, 2),
    }


@torch.no_grad()
def bench_one(model, cfg, width, height, iters, det_thr, do_graph=True, device="cuda",
              topk=64, coarse_k=8, dedup_iou=0.55, precision="fp32"):
    H, W = height, width
    x = torch.rand(1, 3, H, W, device=device)
    ph, pw = padded_hw(H, W)
    ht, wt = ph // 16, pw // 16
    n_tiles = ht * wt
    m = route_count(cfg, n_tiles)
    coarse = bool(getattr(cfg, "coarse_head", False))
    rec = {
        "width": W, "height": H, "tiles": [wt, ht], "n_tiles": n_tiles,
        "foveal_tokens": m, "periphery_tokens": cfg.periph * cfg.periph,
        "pruned_tiles_frac": round(1.0 - (m + cfg.periph * cfg.periph) / n_tiles, 4),
        "backbone_tokens_frac": round((m + cfg.periph * cfg.periph) / n_tiles, 4),
        "precision": precision,
    }

    # ---------------- eager
    x.requires_grad_(False)
    for _ in range(3):
        _out = model(x)
        cand = pool_topk(_out, k=topk, coarse_k=coarse_k if coarse else 0)
        raw = decode_candidates(cand[0], score_thr=det_thr, dedup_iou=dedup_iou)
        scale_detections(raw, H, W, ph, pw, score_thr=0.0)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    ev_model = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        out = model(x)
        e.record()
        torch.cuda.synchronize()
        ev_model.append(s.elapsed_time(e) / 1000.0)
    rec["eager_model_ms"] = stats(ev_model)
    _ = pool_topk(out, k=topk, coarse_k=coarse_k if coarse else 0)
    torch.cuda.synchronize()
    rec["eager_vram_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)

    # CPU-only micro-decode time (threshold + class-aware IoU merge + pixel scaling)
    cand = pool_topk(model(x), k=topk, coarse_k=coarse_k if coarse else 0)
    cand_np = cand[0].detach().cpu().numpy().copy()
    torch.cuda.synchronize()
    t_cpu = []
    for _ in range(100):
        t0 = time.perf_counter()
        raw = decode_candidates(cand_np, score_thr=det_thr, dedup_iou=dedup_iou)
        _ = scale_detections(raw, H, W, ph, pw, score_thr=0.0)
        t_cpu.append(time.perf_counter() - t0)
    rec["decode_cpu_ms"] = {
        "median_ms": round(float(np.median(t_cpu)) * 1000, 3),
        "p90_ms": round(float(np.percentile(t_cpu, 90)) * 1000, 3),
    }
    # eager GPU-side decode cost (max-pool + topk packing), measured as event delta
    ev_pack = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        _ = pool_topk(out, k=topk, coarse_k=coarse_k if coarse else 0)
        e.record()
        torch.cuda.synchronize()
        ev_pack.append(s.elapsed_time(e) / 1000.0)
    rec["eager_decode_gpu_ms"] = stats(ev_pack)

    # end-to-end eager wall (model + pool/topk + D2H + CPU dedup + pixel scaling)
    runner_e = FastRunner(model, k=topk, coarse_k=coarse_k if coarse else 0, use_graph=False, device=device)
    t_e2e = []
    dets_e = None
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dets_e, _raw, _c = runner_e.infer(x, score_thr=det_thr, dedup_iou=dedup_iou, H=H, W=W)
        torch.cuda.synchronize()
        t_e2e.append(time.perf_counter() - t0)
    rec["eager_e2e_ms"] = stats(t_e2e)
    rec["eager_e2e_fps"] = round(1000.0 / rec["eager_e2e_ms"]["median_ms"], 1)
    rec["eager_dets_per_frame"] = len(dets_e)

    # ---------------- CUDA Graph (fused forward + local-max + fixed Top-K)
    if do_graph:
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            runner_g = FastRunner(model, k=topk, coarse_k=coarse_k if coarse else 0, use_graph=True, device=device)
            runner_g.capture(x)
            rec["graph_vram_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
            # replay parity vs eager candidates
            cand_g = runner_g.candidates(x).detach().clone()
            cand_e = pool_topk(model(x), k=topk, coarse_k=coarse_k if coarse else 0).detach()
            torch.cuda.synchronize()
            rec["graph_max_abs_diff"] = float((cand_g - cand_e).abs().max().item())
            rec["graph_candidate_shape"] = list(cand_g.shape)
            # warm replay
            for _ in range(5):
                runner_g.candidates(x)
            torch.cuda.synchronize()
            ev_g = []
            for _ in range(iters):
                runner_g.static_x.copy_(x)
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                runner_g.graph.replay()
                e.record()
                torch.cuda.synchronize()
                ev_g.append(s.elapsed_time(e) / 1000.0)
            rec["graph_model_ms"] = stats(ev_g)
            t_ge = []
            dets_g = None
            for _ in range(iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                dets_g, _raw, _c = runner_g.infer(x, score_thr=det_thr, dedup_iou=dedup_iou, H=H, W=W)
                torch.cuda.synchronize()
                t_ge.append(time.perf_counter() - t0)
            rec["graph_e2e_ms"] = stats(t_ge)
            rec["graph_e2e_fps"] = round(1000.0 / rec["graph_e2e_ms"]["median_ms"], 1)
            rec["graph_dets_per_frame"] = len(dets_g)
            rec["graph_e2e_speedup"] = round(rec["eager_e2e_ms"]["median_ms"] / rec["graph_e2e_ms"]["median_ms"], 2)
            rec["graph_model_speedup"] = round(rec["eager_model_ms"]["median_ms"] / rec["graph_model_ms"]["median_ms"], 2)
            del runner_g
            torch.cuda.empty_cache()
        except Exception as e:  # pragma: no cover
            rec["graph_error"] = f"{type(e).__name__}: {e}"
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/ui_v2_best.pt")
    ap.add_argument("--kernel", default="auto", choices=["auto", "triton", "torch"])
    ap.add_argument("--precision", default="auto", choices=["auto", "fp32", "bf16"])
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--det-thr", type=float, default=0.10)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--coarse-k", type=int, default=8)
    ap.add_argument("--dedup-iou", type=float, default=0.55)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--out", default="results/bench.json")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, ck = load_model(ROOT / args.weights if not Path(args.weights).is_absolute() else args.weights,
                                stem_kernel=args.kernel, device=device, precision=args.precision)
    model.eval()
    precision = getattr(model, "_precision", "fp32")
    cap = torch.cuda.get_device_capability(0) if device == "cuda" else (0, 0)
    props = torch.cuda.get_device_properties(0) if device == "cuda" else None
    meta = {
        "label": args.label,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "capability": f"sm_{cap[0]}{cap[1]}",
        "vram_total_mb": round(props.total_memory / 2 ** 20, 0) if props else 0,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "kernel": cfg.stem_kernel,
        "precision": precision,
        "weights": str(args.weights),
        "epoch": ck.get("epoch"),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
        "topk": args.topk,
        "coarse_k": args.coarse_k,
        "dedup_iou": args.dedup_iou,
        "protocol": "batch=1; stem kernel per --kernel; backbone+attention precision per --precision "
                    "(bf16 uses SDPA/FlashAttention; final norm+heads stay FP32). "
                    "CUDA Graph captures forward + 3x3 local-max + fixed Top-K candidate packing; "
                    "CPU does threshold + class-aware IoU merge (decode_candidates). "
                    "e2e wall includes static-input copy, graph replay, tiny D2H copy, CPU dedup and pixel scaling.",
    }
    results = []
    for r in args.res.split(","):
        w, h = [int(v) for v in r.lower().split("x")]
        rec = bench_one(model, cfg, w, h, args.iters, args.det_thr,
                        do_graph=not args.no_graph, device=device, topk=args.topk,
                        coarse_k=args.coarse_k, dedup_iou=args.dedup_iou, precision=precision)
        results.append(rec)
        print(json.dumps(rec, indent=2), flush=True)
    out = {"meta": meta, "results": results}
    outp = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w") as f:
        json.dump(out, f, indent=2)
    print("saved", outp)


if __name__ == "__main__":
    main()
