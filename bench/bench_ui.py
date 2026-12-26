#!/usr/bin/env python3
"""Latency / VRAM benchmark for FoveaWHT-UI v2 (eager vs CUDA Graph).

Example (on RTX 5060 Ti):
  python bench/bench_ui.py --weights weights/ui_v2_best.pt --kernel triton \
      --res 1920x1080,2048x1080,2048x2048 --iters 30 --out results/bench_5060ti.json
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from foveawht_ui.decode import decode, scale_detections  # noqa: E402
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
def bench_one(model, cfg, width, height, iters, det_thr, do_graph=True, device="cuda"):
    H, W = height, width
    x = torch.rand(1, 3, H, W, device=device)
    ph, pw = padded_hw(H, W)
    ht, wt = ph // 16, pw // 16
    n_tiles = ht * wt
    m = route_count(cfg, n_tiles)
    rec = {
        "width": W, "height": H, "tiles": [wt, ht], "n_tiles": n_tiles,
        "foveal_tokens": m, "periphery_tokens": cfg.periph * cfg.periph,
        "pruned_tiles_frac": round(1.0 - (m + cfg.periph * cfg.periph) / n_tiles, 4),
        "backbone_tokens_frac": round((m + cfg.periph * cfg.periph) / n_tiles, 4),
    }

    # ---------------- eager
    def run_eager_model(xx):
        return model(xx)

    for _ in range(3):
        out = run_eager_model(x)
        _ = scale_detections(decode(out, score_thr=det_thr)[0], H, W, ph, pw, score_thr=0.0)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    ev_model = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        out = run_eager_model(x)
        e.record()
        torch.cuda.synchronize()
        ev_model.append(s.elapsed_time(e) / 1000.0)
    rec["eager_model_ms"] = stats(ev_model)
    rec["eager_model_vram_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)

    # decode-only timing (GPU ops + CPU JSON shaping)
    out_fixed = run_eager_model(x)
    torch.cuda.synchronize()
    t_dec = []
    for _ in range(max(10, iters)):
        t0 = time.perf_counter()
        raw = decode(out_fixed, score_thr=det_thr)
        dets = scale_detections(raw[0], H, W, ph, pw, score_thr=0.0)
        torch.cuda.synchronize()
        t_dec.append(time.perf_counter() - t0)
    rec["decode_ms"] = stats(t_dec)
    rec["eager_dets_per_frame"] = len(dets)

    # end-to-end eager wall (model + decode + pixel scaling)
    t_e2e = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = run_eager_model(x)
        raw = decode(out, score_thr=det_thr)
        dets = scale_detections(raw[0], H, W, ph, pw, score_thr=0.0)
        torch.cuda.synchronize()
        t_e2e.append(time.perf_counter() - t0)
    rec["eager_e2e_ms"] = stats(t_e2e)
    rec["eager_e2e_fps"] = round(1000.0 / rec["eager_e2e_ms"]["median_ms"], 1)

    # ---------------- CUDA Graph
    if do_graph:
        try:
            x_static = x.clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    _ = model(x_static)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            torch.cuda.reset_peak_memory_stats()
            with torch.cuda.graph(g):
                out_g = model(x_static)
            torch.cuda.synchronize()
            out_g_vram = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
            # verify replay parity vs eager
            x_static.copy_(x)
            g.replay()
            torch.cuda.synchronize()
            out_e = model(x)
            maxdiff = 0.0
            for k in ("center", "box", "cls", "click"):
                maxdiff = max(maxdiff, float((out_g[k] - out_e[k]).abs().max()))
            rec["graph_max_abs_diff"] = maxdiff
            # warm replay
            for _ in range(5):
                g.replay()
            torch.cuda.synchronize()
            ev_g = []
            for _ in range(iters):
                x_static.copy_(x)
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                g.replay()
                e.record()
                torch.cuda.synchronize()
                ev_g.append(s.elapsed_time(e) / 1000.0)
            rec["graph_model_ms"] = stats(ev_g)
            rec["graph_vram_peak_mb"] = out_g_vram
            # graph + decode end-to-end
            t_ge = []
            for _ in range(iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                x_static.copy_(x)
                g.replay()
                raw = decode(out_g, score_thr=det_thr)
                dets = scale_detections(raw[0], H, W, ph, pw, score_thr=0.0)
                torch.cuda.synchronize()
                t_ge.append(time.perf_counter() - t0)
            rec["graph_e2e_ms"] = stats(t_ge)
            rec["graph_e2e_fps"] = round(1000.0 / rec["graph_e2e_ms"]["median_ms"], 1)
            rec["graph_dets_per_frame"] = len(dets)
            del g, x_static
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
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--det-thr", type=float, default=0.10)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--out", default="results/bench.json")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, ck = load_model(ROOT / args.weights if not Path(args.weights).is_absolute() else args.weights,
                                stem_kernel=args.kernel, device=device)
    model.eval()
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
        "kernel": args.kernel,
        "weights": str(args.weights),
        "epoch": ck.get("epoch"),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
        "protocol": "FP32 backbone; stem kernel per --kernel (Triton path is BF16 tensor-core WHT); "
                    "batch=1; CUDA Graph captures forward (stem+router+backbone+head), "
                    "decode measured separately and added for e2e.",
    }
    results = []
    for r in args.res.split(","):
        w, h = [int(v) for v in r.lower().split("x")]
        rec = bench_one(model, cfg, w, h, args.iters, args.det_thr,
                        do_graph=not args.no_graph, device=device)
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
