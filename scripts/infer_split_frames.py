#!/usr/bin/env python3
"""Precompute per-frame detections + measured latency for the split-screen demo.

Runs BOTH models on the same live frame stream on the current CUDA GPU:
  * YOLO (ultralytics model.predict, imgsz=1088, conf=0.25, iou=0.55)
  * FoveaWHT-UI v3 (FastRunner CUDA Graph + in-graph Top-K + CPU dedup)

Writes one compact JSON so the 1920x1080 clip can be rendered elsewhere
(`scripts/make_split_demo.py`) without needing ffmpeg or ultralytics there.
All latency numbers shown in the video come from this file's per-frame wall
clock measurements on this machine.

Example (RTX 5060 Ti):
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /opt/conda/bin/python \
    scripts/infer_split_frames.py --yolo-weights runs/detect/runs/yolo11n_v3/weights/best.pt \
    --fovea-weights weights/ui_v3_best.pt --frames 450 \
    --out results/split_demo_infer.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from foveawht_ui.fast import FastRunner  # noqa: E402
from foveawht_ui.infer import image_to_tensor, load_model  # noqa: E402
from foveawht_ui.model import CLASSES  # noqa: E402
from foveawht_ui.scenes import make_live_frames  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="assets/demo_screen.jpg")
    ap.add_argument("--frames", type=int, default=450)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--click-at", type=float, default=0.70)
    ap.add_argument("--yolo-weights", required=True)
    ap.add_argument("--yolo-imgsz", type=int, default=1088)
    ap.add_argument("--yolo-conf", type=float, default=0.25)
    ap.add_argument("--yolo-iou", type=float, default=0.55)
    ap.add_argument("--fovea-weights", default="weights/ui_v3_best.pt")
    ap.add_argument("--kernel", default="auto")
    ap.add_argument("--precision", default="auto")
    ap.add_argument("--fovea-score-thr", type=float, default=0.30)
    ap.add_argument("--dedup-iou", type=float, default=0.55)
    ap.add_argument("--out", default="results/split_demo_infer.json")
    args = ap.parse_args()

    from ultralytics import YOLO
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.cuda.synchronize()
    yolo = YOLO(args.yolo_weights)
    model, cfg, ck = load_model(ROOT / args.fovea_weights if not Path(args.fovea_weights).is_absolute()
                                else args.fovea_weights, stem_kernel=args.kernel, device=device,
                                precision=args.precision)
    model.eval()
    precision = getattr(model, "_precision", "fp32")
    coarse_k = 8 if bool(getattr(cfg, "coarse_head", False)) else 0

    base_path = ROOT / args.image if not Path(args.image).is_absolute() else Path(args.image)
    base = Image.open(base_path).convert("RGB")
    W, H = base.size
    frames = [f for f, _, _ in make_live_frames(base, n_frames=args.frames, path="sweep",
                                                click_at=args.click_at)]

    runner = FastRunner(model, k=64, coarse_k=coarse_k,
                        use_graph=(device == "cuda"), device=device)
    # warmup both models
    xw = image_to_tensor(frames[0], device)
    if device == "cuda":
        runner.capture(xw)
        for _ in range(5):
            runner.infer(xw, score_thr=args.fovea_score_thr, dedup_iou=args.dedup_iou, H=H, W=W)
    for _ in range(5):
        yolo.predict(np.asarray(frames[0]), imgsz=args.yolo_imgsz, conf=args.yolo_conf,
                     iou=args.yolo_iou, device="0", verbose=False)
    torch.cuda.synchronize()

    rows = []
    ckpt = ck.get("epoch")
    cap = torch.cuda.get_device_capability(0) if device == "cuda" else (0, 0)
    for i, frame in enumerate(frames):
        # ---- YOLO wall-clock: preprocess + letterbox + H2D + forward + NMS + postprocess
        arr = np.asarray(frame)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = yolo.predict(arr, imgsz=args.yolo_imgsz, conf=args.yolo_conf, iou=args.yolo_iou,
                         device="0", verbose=False)[0]
        torch.cuda.synchronize()
        y_ms = (time.perf_counter() - t0) * 1000.0
        yboxes = []
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.detach().cpu().numpy()
            conf = r.boxes.conf.detach().cpu().numpy()
            cls = r.boxes.cls.detach().cpu().numpy().astype(int)
            for b, c, k in zip(xyxy, conf, cls):
                nm = CLASSES[int(k)] if 0 <= int(k) < len(CLASSES) else str(int(k))
                yboxes.append({"type": nm, "box": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
                               "score": round(float(c), 3)})

        # ---- FoveaWHT-UI v3 wall-clock: input copy + CUDA Graph (forward+pool+topk) + D2H + CPU dedup + scale
        x = image_to_tensor(frame, device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dets, raw, _cand = runner.infer(x, score_thr=args.fovea_score_thr,
                                        dedup_iou=args.dedup_iou, H=H, W=W)
        torch.cuda.synchronize()
        f_ms = (time.perf_counter() - t0) * 1000.0
        fboxes = [{"type": d["type"], "box": d["box"], "score": d.get("score", 0.0),
                   "id": d.get("id", 0)} for d in dets]

        rows.append({"frame": i, "t": round(i / args.fps, 3),
                     "yolo_ms": round(y_ms, 2), "yolo": yboxes,
                     "fovea_ms": round(f_ms, 2), "fovea": fboxes})
        if i % 60 == 0:
            print(f"  frame {i:3d}/{len(frames)}  yolo {y_ms:5.2f} ms ({len(yboxes)} dets)  "
                  f"fovea {f_ms:5.2f} ms ({len(fboxes)} dets)", flush=True)

    def stats(key):
        v = np.array([r[key] for r in rows])
        return {"median_ms": round(float(np.median(v)), 2), "mean_ms": round(float(v.mean()), 2),
                "p90_ms": round(float(np.percentile(v, 90)), 2), "min_ms": round(float(v.min()), 2),
                "max_ms": round(float(v.max()), 2)}

    out = {
        "meta": {
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "capability": f"sm_{cap[0]}{cap[1]}",
            "torch": torch.__version__,
            "yolo_weights": args.yolo_weights,
            "yolo_imgsz": args.yolo_imgsz,
            "yolo_requested_imgsz": 1080,
            "yolo_conf": args.yolo_conf,
            "yolo_iou": args.yolo_iou,
            "fovea_weights": args.fovea_weights,
            "fovea_epoch": ckpt,
            "fovea_kernel": cfg.stem_kernel,
            "fovea_precision": precision,
            "fovea_score_thr": args.fovea_score_thr,
            "fovea_dedup_iou": args.dedup_iou,
            "fovea_graph": device == "cuda",
            "frames": len(rows),
            "fps": args.fps,
            "width": W,
            "height": H,
            "source": str(args.image),
        },
        "summary": {"yolo": stats("yolo_ms"), "fovea": stats("fovea_ms")},
        "frames": rows,
    }
    outp = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w") as f:
        json.dump(out, f)
    print(json.dumps({"summary": out["summary"], "meta": out["meta"]}, indent=2))
    print("saved", outp)


if __name__ == "__main__":
    main()
