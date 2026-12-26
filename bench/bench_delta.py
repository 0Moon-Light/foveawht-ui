#!/usr/bin/env python3
"""Temporal Delta-WHT live-screen benchmark.

Builds a real moving-cursor frame stream from a 1920x1080 screen, runs:
  * full recompute (stem + router + backbone + head + decode) each frame
  * TemporalDeltaCache (only changed 16x16 tiles re-WHT'd; backbone + decode)
and reports active-tile fraction, per-frame latency and detection parity.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from foveawht_ui.decode import decode, scale_detections  # noqa: E402
from foveawht_ui.delta import TemporalDeltaCache  # noqa: E402
from foveawht_ui.infer import image_to_tensor, load_model  # noqa: E402
from foveawht_ui.scenes import make_live_frames  # noqa: E402
from foveawht_ui.targets import padded_hw  # noqa: E402


def stats(vals):
    s = sorted(vals)
    n = len(s)
    return {"median_ms": round(s[n // 2] * 1000, 2), "mean_ms": round(sum(s) / n * 1000, 2),
            "p90_ms": round(s[min(n - 1, int(0.9 * (n - 1)))] * 1000, 2),
            "min_ms": round(s[0] * 1000, 2), "max_ms": round(s[-1] * 1000, 2)}


def det_sig(dets):
    return [(d["type"], tuple(d["box"])) for d in dets]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/ui_v2_best.pt")
    ap.add_argument("--kernel", default="auto")
    ap.add_argument("--image", default="data/synth/val/images/000000.jpg")
    ap.add_argument("--frames", type=int, default=45)
    ap.add_argument("--tau", type=float, default=0.00025)
    ap.add_argument("--path", default="sweep", choices=["sweep", "hover"])
    ap.add_argument("--det-thr", type=float, default=0.10)
    ap.add_argument("--out", default="results/delta.json")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, ck = load_model(ROOT / args.weights if not Path(args.weights).is_absolute() else args.weights,
                                stem_kernel=args.kernel, device=device)
    model.eval()
    img_path = ROOT / args.image if not Path(args.image).is_absolute() else Path(args.image)
    base = Image.open(img_path).convert("RGB")
    W, H = base.size
    ph, pw = padded_hw(H, W)
    frames = [f for f, _, _ in make_live_frames(base, n_frames=args.frames, path=args.path, click_at=0.7)]
    xs = [image_to_tensor(f, device) for f in frames]

    # ---- warmup + full recompute sequence
    def full_run(x):
        out = model(x)
        raw = decode(out, score_thr=args.det_thr)
        dets = scale_detections(raw[0], H, W, ph, pw, score_thr=0.0)
        return dets, out

    for _ in range(2):
        full_run(xs[0])
    torch.cuda.synchronize()

    full_t, full_dets = [], []
    for x in xs:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dets, _ = full_run(x)
        torch.cuda.synchronize()
        full_t.append(time.perf_counter() - t0)
        full_dets.append(det_sig(dets))

    # ---- delta cache sequence (start cold, then delta)
    cache = TemporalDeltaCache(model, tau=args.tau)
    # warm the cold stem AND the incremental patch-WHT kernel (Triton JIT /
    # allocator) on the first frames, then reset so the timed stream starts cold
    for x in xs[:4]:
        cache.step(x, full=False)
        decode(cache.last_out, score_thr=args.det_thr)
    torch.cuda.synchronize()
    cache.reset()

    delta_t, delta_dets, active_fracs, active_tiles = [], [], [], []
    for x in xs:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out, info = cache.step(x, full=False)
        raw = decode(out, score_thr=args.det_thr)
        dets = scale_detections(raw[0], H, W, ph, pw, score_thr=0.0)
        torch.cuda.synchronize()
        delta_t.append(time.perf_counter() - t0)
        delta_dets.append(det_sig(dets))
        active_fracs.append(float(info["active_frac"]))
        active_tiles.append(int(info["active_tiles"]))

    # detection parity delta vs full recompute
    parity_mismatch = sum(1 for a, b in zip(full_dets, delta_dets) if a != b)
    # logits parity on last frame
    out_full = model(xs[-1])
    out_delta = cache.last_out
    logit_diff = float((out_full["center"] - out_delta["center"]).abs().max())

    cap = torch.cuda.get_device_capability(0) if device == "cuda" else (0, 0)
    res = {
        "label": args.label,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "capability": f"sm_{cap[0]}{cap[1]}",
        "kernel": args.kernel,
        "weights": str(args.weights),
        "epoch": ck.get("epoch"),
        "image": str(args.image),
        "frames": args.frames,
        "tau": args.tau,
        "path": args.path,
        "det_thr": args.det_thr,
        "active_tiles": active_tiles,
        "active_frac": [round(v, 6) for v in active_fracs],
        "active_frac_median": round(sorted(active_fracs)[len(active_fracs) // 2], 6),
        "active_frac_mean": round(sum(active_fracs) / len(active_fracs), 6),
        "full_recompute_ms": stats(full_t),
        "delta_ms": stats(delta_t),
        "delta_warm_ms": stats(delta_t[1:]),
        "speedup_mean": round((sum(full_t) / len(full_t)) / (sum(delta_t) / len(delta_t)), 3),
        "speedup_warm": round((sum(full_t[1:]) / len(full_t[1:])) / (sum(delta_t[1:]) / len(delta_t[1:])), 3),
        "detection_mismatch_frames": parity_mismatch,
        "detection_mismatch_warm_frames": sum(1 for a, b in zip(full_dets[1:], delta_dets[1:]) if a != b),
        "center_max_abs_diff_last": logit_diff,
        "protocol": "1920x1080 live frames with moving cursor + one click ripple; batch=1; "
                    "eager path (CUDA Graph full-frame numbers are in bench_ui.py). "
                    "Delta re-transforms only tiles whose mean |pixel diff| > tau; backbone+head+decode run per frame. "
                    "Cold frame = full stem (K = all tiles). Warmup pass before timing: 4 delta frames + 2 full frames.",
    }
    print(json.dumps(res, indent=2))
    outp = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w") as f:
        json.dump(res, f, indent=2)
    print("saved", outp)


if __name__ == "__main__":
    main()
