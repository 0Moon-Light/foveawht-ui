#!/usr/bin/env python3
"""Reproduce every measured benchmark for FoveaWHT-UI v2 on the current GPU.

Runs, in order:
  1. bench/bench_stem.py   Triton-BF16 vs Torch-FP32 16x16 WHT stem parity + latency
  2. bench/bench_ui.py     full-frame latency + VRAM (eager vs CUDA Graph) at 3 resolutions
  3. bench/bench_delta.py  Temporal Delta-WHT live-stream latency / active tiles / parity
  4. bench/eval.py         val-split mAP50 / mAP50-95 / per-class AP + router diagnostics

Outputs go to results/<tag>_*.json. Example:
  python reproduce_bench.py --tag rtx5060ti --kernel triton
  python reproduce_bench.py --tag gtx1650 --kernel torch
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


def run(cmd, log):
    print("\n$", " ".join(str(c) for c in cmd), flush=True)
    t0 = time.time()
    p = subprocess.run([str(c) for c in cmd], cwd=ROOT)
    ok = p.returncode == 0
    log.append({"cmd": [str(c) for c in cmd], "rc": p.returncode, "seconds": round(time.time() - t0, 1)})
    if not ok:
        print(f"  !! step failed rc={p.returncode}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="device tag for result filenames (auto from GPU name)")
    ap.add_argument("--weights", default="weights/ui_v2_best.pt")
    ap.add_argument("--kernel", default="auto", choices=["auto", "triton", "torch"])
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--image", default="assets/demo_screen.jpg")
    ap.add_argument("--res", default="1920x1080,2048x1080,2048x2048")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--stem-iters", type=int, default=60)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--delta-tau", type=float, default=0.00025)
    ap.add_argument("--det-thr", type=float, default=0.10)
    ap.add_argument("--eval-items", type=int, default=0)
    ap.add_argument("--only", default="", help="comma list of: stem,ui,delta,eval")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if not args.tag:
        args.tag = (device.lower().replace("nvidia geforce ", "").replace("nvidia ", "")
                    .replace(" ", "").replace("-", "").replace("ti", "ti"))
    tag = args.tag
    py = sys.executable
    only = set(x.strip() for x in args.only.split(",") if x.strip())
    log = []
    t_all = time.time()

    print(f"reproduce_bench: device={device} tag={tag} kernel={args.kernel} python={py}", flush=True)

    if not only or "stem" in only:
        run([py, "bench/bench_stem.py", "--res", args.res, "--iters", args.stem_iters,
             "--out", f"results/{tag}_stem_bench.json", "--label", tag], log)

    if not only or "ui" in only:
        run([py, "bench/bench_ui.py", "--weights", args.weights, "--kernel", args.kernel,
             "--res", args.res, "--iters", args.iters, "--det-thr", args.det_thr,
             "--out", f"results/{tag}_bench_ui.json", "--label", tag], log)

    if not only or "delta" in only:
        run([py, "bench/bench_delta.py", "--weights", args.weights, "--kernel", args.kernel,
             "--image", args.image, "--frames", args.frames, "--tau", args.delta_tau,
             "--det-thr", args.det_thr, "--out", f"results/{tag}_delta.json", "--label", tag], log)

    if not only or "eval" in only:
        run([py, "bench/eval.py", "--weights", args.weights, "--data", args.data, "--split", "val",
             "--kernel", args.kernel, "--det-thr", args.det_thr, "--max-items", args.eval_items,
             "--out", f"results/{tag}_eval_val.json", "--label", tag], log)

    summary = {"tag": tag, "device": device, "kernel": args.kernel, "seconds": round(time.time() - t_all, 1),
               "steps": log}
    with open(ROOT / "results" / f"{tag}_reproduce_log.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\ndone in {summary['seconds']} s; failed steps: {sum(1 for s in log if s['rc'] != 0)}/{len(log)}", flush=True)


if __name__ == "__main__":
    main()
