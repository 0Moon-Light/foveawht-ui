#!/usr/bin/env python3
"""YOLOv8n / YOLO11n baseline benchmark (mAP + e2e latency + VRAM).

Requires `ultralytics` (installed on the RTX 5060 Ti box only).

  /opt/conda/bin/python bench/bench_yolo.py \
      --weights runs/yolo11n/weights/best.pt --imgsz 1088 \
      --data data/yolo/data.yaml --real-yaml data/yolo/real.yaml \
      --iters 40 --out results/bench_yolo11n_5060ti.json --label "RTX 5060 Ti YOLO11n"

Metrics:
  * params: model parameters
  * synth val: ultralytics val() mAP50 / mAP50-95 on the same synthetic val split
  * real test: ultralytics val() mAP50 / mAP50-95 on the DOM-heuristic real split
  * e2e median ms at 1920x1080: wall-clock of model.predict (letterbox, normalize,
    H2D, forward, NMS, postprocess), CUDA synchronised, warm loop
  * peak VRAM during inference loop (torch.cuda.max_memory_allocated)
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO


def bench_latency(model, imgsz: int, iters: int, device: str = "0", conf: float = 0.10, iou: float = 0.55):
    rng = np.random.default_rng(0)
    # synthetic screen-sized random image; same shape as benchmarked 1920x1080 UI frames
    img = (rng.random((1080, 1920, 3)) * 255).astype(np.uint8)
    for _ in range(5):
        model.predict(img, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    n_dets = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = model.predict(img, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)[0]
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        n_dets.append(int(len(r.boxes)) if r.boxes is not None else 0)
    peak = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    s = sorted(times)
    return {
        "median_ms": round(float(np.median(s)) * 1000, 2),
        "mean_ms": round(float(np.mean(s)) * 1000, 2),
        "p90_ms": round(float(np.percentile(s, 90)) * 1000, 2),
        "min_ms": round(float(s[0]) * 1000, 2),
        "fps": round(1000.0 / (float(np.median(s)) * 1000), 1),
        "dets_per_frame": int(np.median(n_dets)),
        "peak_vram_mb": peak,
    }


def eval_split(model, yaml_path: str, imgsz: int, split: str = "val", device: str = "0"):
    try:
        m = model.val(data=yaml_path, split=split, imgsz=imgsz, device=device,
                      conf=0.001, iou=0.7, plots=False, verbose=False)
        per_class = {}
        names = m.names if hasattr(m, "names") else model.names
        for i, cid in enumerate(m.box.ap_class_index.tolist()):
            nm = names.get(cid, str(cid)) if isinstance(names, dict) else str(cid)
            per_class[nm] = {
                "AP50": round(float(m.box.ap50[i]), 4),
                "AP50_95": round(float(m.box.ap[i]), 4),
            }
        return {
            "mAP50": round(float(m.box.map50), 4),
            "mAP50_95": round(float(m.box.map), 4),
            "per_class": per_class,
        }
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=1088)
    ap.add_argument("--data", default="")
    ap.add_argument("--real-yaml", default="")
    ap.add_argument("--split", default="val")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--iou", type=float, default=0.55)
    ap.add_argument("--device", default="0")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--out", default="results/bench_yolo.json")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    yolo = YOLO(args.weights)
    n_params = int(sum(p.numel() for p in yolo.model.parameters()))
    names = {str(k): v for k, v in (yolo.names or {}).items()}
    meta = {
        "label": args.label,
        "weights": str(args.weights),
        "imgsz": args.imgsz,
        "requested_imgsz": 1080,
        "imgsz_note": "YOLO requires a multiple of max stride 32; 1088 is the nearest >=1080 value",
        "n_params": n_params,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "python": platform.python_version(),
        "conf": args.conf,
        "iou": args.iou,
        "protocol": "ultralytics val() at imgsz; e2e = model.predict(...) wall time on a 1920x1080 RGB "
                    "uint8 frame (letterbox+normalize+H2D+forward+NMS+postprocess), CUDA synced; "
                    "peak = torch.cuda.max_memory_allocated after warmup",
    }
    try:
        import ultralytics
        meta["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    res = {}
    if not args.skip_eval:
        if args.data:
            res["synth_val"] = eval_split(yolo, args.data, args.imgsz, split=args.split, device=args.device)
        if args.real_yaml:
            res["real_test"] = eval_split(yolo, args.real_yaml, args.imgsz, split="val", device=args.device)
    res["inference"] = bench_latency(yolo, args.imgsz, args.iters, device=args.device,
                                     conf=args.conf, iou=args.iou)
    out = {"meta": meta, "results": res}
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print("saved", outp)


if __name__ == "__main__":
    main()
