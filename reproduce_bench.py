#!/usr/bin/env python3
"""Reproduce every measured benchmark for FoveaWHT-UI v3 on the current GPU.

Runs, in order:
  1. bench/bench_stem.py   Triton-BF16 vs Torch-FP32 16x16 WHT stem parity + latency
  2. bench/bench_ui.py     full-frame latency + VRAM (eager vs CUDA Graph, FP32/BF16) at 3 resolutions
  3. bench/bench_delta.py  Temporal Delta-WHT live-stream latency / active tiles / frame gate / parity
  4. bench/eval.py         synthetic val mAP50 / mAP50-95 / per-class AP + router diagnostics
  5. bench/eval.py         real-world DOM-heuristic test split (held out, never selected on)
  6. bench/bench_yolo.py   YOLOv8n / YOLO11n baselines on the same splits, imgsz 1088 (optional, needs ultralytics)

Outputs go to results/<tag>_*.json. Example:
  python reproduce_bench.py --tag rtx5060ti --weights weights/ui_v3_best.pt --kernel triton --precision bf16
  python reproduce_bench.py --tag gtx1650 --weights weights/ui_v3_best.pt --kernel torch --precision fp32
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
    ap.add_argument("--weights", default="weights/ui_v3_best.pt")
    ap.add_argument("--kernel", default="auto", choices=["auto", "triton", "torch"])
    ap.add_argument("--precision", default="auto", choices=["auto", "fp32", "bf16"])
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--real-data", default="data/real")
    ap.add_argument("--image", default="assets/demo_screen.jpg")
    ap.add_argument("--res", default="1920x1080,2048x1080,2048x2048")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--stem-iters", type=int, default=60)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--delta-tau", type=float, default=0.00025)
    ap.add_argument("--det-thr", type=float, default=0.10)
    ap.add_argument("--eval-items", type=int, default=0)
    ap.add_argument("--yolo-weights", default="weights/yolov8n_best.pt,weights/yolo11n_best.pt",
                    help="comma separated YOLO weight paths; existing files are benchmarked")
    ap.add_argument("--yolo-data", default="data/yolo/data.yaml")
    ap.add_argument("--yolo-real-yaml", default="data/yolo/real.yaml")
    ap.add_argument("--yolo-imgsz", type=int, default=1088)
    ap.add_argument("--only", default="", help="comma list of: stem,ui,delta,eval,real,yolo")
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

    print(f"reproduce_bench: device={device} tag={tag} kernel={args.kernel} precision={args.precision} "
          f"python={py}", flush=True)

    if not only or "stem" in only:
        run([py, "bench/bench_stem.py", "--res", args.res, "--iters", args.stem_iters,
             "--out", f"results/{tag}_stem_bench.json", "--label", tag], log)

    if not only or "ui" in only:
        run([py, "bench/bench_ui.py", "--weights", args.weights, "--kernel", args.kernel,
             "--precision", args.precision, "--res", args.res, "--iters", args.iters,
             "--det-thr", args.det_thr, "--out", f"results/{tag}_bench_ui.json", "--label", tag], log)

    if not only or "delta" in only:
        run([py, "bench/bench_delta.py", "--weights", args.weights, "--kernel", args.kernel,
             "--precision", args.precision, "--image", args.image, "--frames", args.frames,
             "--tau", args.delta_tau, "--det-thr", args.det_thr,
             "--out", f"results/{tag}_delta.json", "--label", tag], log)

    if not only or "eval" in only:
        run([py, "bench/eval.py", "--weights", args.weights, "--data", args.data, "--split", "val",
             "--kernel", args.kernel, "--precision", args.precision, "--det-thr", args.det_thr,
             "--max-items", args.eval_items, "--out", f"results/{tag}_eval_val.json", "--label", tag], log)

    if (not only or "real" in only) and (ROOT / args.real_data / "test" / "labels.jsonl").exists():
        run([py, "bench/eval.py", "--weights", args.weights, "--data", args.real_data, "--split", "test",
             "--kernel", args.kernel, "--precision", args.precision, "--det-thr", args.det_thr,
             "--max-items", args.eval_items, "--out", f"results/{tag}_eval_real.json", "--label", tag], log)

    if (not only or "yolo" in only) and args.yolo_weights:
        for wpath in [w.strip() for w in args.yolo_weights.split(",") if w.strip()]:
            wp = ROOT / wpath if not Path(wpath).is_absolute() else Path(wpath)
            if not wp.exists():
                print(f"skip YOLO baseline: missing {wpath}", flush=True)
                continue
            stem = wp.stem
            cmd = [py, "bench/bench_yolo.py", "--weights", str(wp), "--imgsz", args.yolo_imgsz,
                   "--iters", args.iters, "--out", f"results/{tag}_bench_{stem}.json", "--label", stem]
            if (ROOT / args.yolo_data).exists():
                cmd += ["--data", args.yolo_data]
            if (ROOT / args.yolo_real_yaml).exists():
                cmd += ["--real-yaml", args.yolo_real_yaml]
            run(cmd, log)

    summary = {"tag": tag, "device": device, "kernel": args.kernel, "precision": args.precision,
               "weights": args.weights, "seconds": round(time.time() - t_all, 1), "steps": log}
    with open(ROOT / "results" / f"{tag}_reproduce_log.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\ndone in {summary['seconds']} s; failed steps: {sum(1 for s in log if s['rc'] != 0)}/{len(log)}", flush=True)


if __name__ == "__main__":
    main()
