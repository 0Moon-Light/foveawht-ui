#!/usr/bin/env python3
"""Fused Spectral Stem microbenchmark: Torch reference vs Triton BF16 tensor-core WHT."""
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
from foveawht_ui.stem import (  # noqa: E402
    spectral_stem,
    spectral_stem_torch,
    spectral_stem_triton,
    triton_bf16_supported,
    wht_patches,
    wht_patches_torch,
)


def bench(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return {"median_ms": round(ts[len(ts) // 2], 3), "mean_ms": round(sum(ts) / len(ts), 3),
            "min_ms": round(ts[0], 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="1920x1080,2048x1080,2048x2048")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default="results/stem_bench.json")
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    assert torch.cuda.is_available()
    cap = torch.cuda.get_device_capability(0)
    has_triton = triton_bf16_supported("cuda")
    meta = {
        "label": args.label,
        "device": torch.cuda.get_device_name(0),
        "capability": f"sm_{cap[0]}{cap[1]}",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "triton_bf16_supported": bool(has_triton),
        "protocol": "batch=1 RGB float [0,1]; torch reference FP32 matmul; Triton BF16 "
                    "tl.dot with FP32 accumulation; parity vs FP32 reference; "
                    "median CUDA-event time over --iters (warmup 10).",
    }
    results = []
    for r in args.res.split(","):
        w, h = [int(v) for v in r.lower().split("x")]
        x = torch.rand(1, 3, h, w, device="cuda")
        ref = spectral_stem_torch(x)
        rec = {"width": w, "height": h, "tiles": [(w + 15) // 16, (h + 15) // 16]}
        rec["torch_fp32"] = bench(lambda: spectral_stem_torch(x), iters=args.iters)
        if has_triton:
            out = spectral_stem_triton(x)
            d = (out - ref).abs()
            rec["parity_fp32_out"] = {
                "max_abs": round(float(d.max()), 6),
                "mean_abs": round(float(d.mean()), 6),
                "rel_l2": round(float(d.norm() / (ref.norm() + 1e-9)), 6),
            }
            rec["triton_bf16_fp32out"] = bench(lambda: spectral_stem_triton(x), iters=args.iters)
            rec["triton_bf16_bf16out"] = bench(
                lambda: spectral_stem(x, kernel="triton", out_dtype=torch.bfloat16), iters=args.iters
            )
            rec["speedup_triton_vs_torch"] = round(
                rec["torch_fp32"]["median_ms"] / rec["triton_bf16_fp32out"]["median_ms"], 2
            )
        results.append(rec)
        print(json.dumps(rec, indent=2), flush=True)
    # batched patch kernel (used by Temporal Delta-WHT cache)
    if has_triton:
        xp = torch.rand(37, 3, 16, 16, device="cuda")
        a = wht_patches_torch(xp)
        b = wht_patches(xp, kernel="triton")
        patch = {
            "n_patches": 37,
            "max_abs": round(float((a - b).abs().max()), 6),
            "torch_ms": bench(lambda: wht_patches_torch(xp), iters=args.iters)["median_ms"],
            "triton_ms": bench(lambda: wht_patches(xp, kernel="triton"), iters=args.iters)["median_ms"],
        }
        print(json.dumps(patch, indent=2), flush=True)
    else:
        patch = {"note": "Triton BF16 stem needs sm80+; this device uses the torch reference."}

    out = {"meta": meta, "results": results, "patch_wht": patch}
    outp = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w") as f:
        json.dump(out, f, indent=2)
    print("saved", outp)


if __name__ == "__main__":
    main()
