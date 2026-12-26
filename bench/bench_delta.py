#!/usr/bin/env python3
"""Temporal Delta-WHT live-screen benchmark (stem delta + optional frame gate).

Builds a real moving-cursor/toast frame stream from a 1920x1080 screen and runs:
  * full recompute (stem + router + backbone + heads + fast decode),
  * TemporalDeltaCache (only changed 16x16 tiles re-WHT'd; backbone every frame),
  * TemporalDeltaCache + frame gate (reuse previous output when changed tiles
    are below gate_frac, e.g. cursor movement only).
All paths use the fast fixed-Top-K decoder (`pool_topk` + CPU micro-dedup).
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

from foveawht_ui.decode import decode_candidates, pool_topk, scale_detections  # noqa: E402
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
    # dedup/order independent detection signature
    return sorted((d["type"], tuple(d["box"])) for d in dets)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/ui_v2_best.pt")
    ap.add_argument("--kernel", default="auto")
    ap.add_argument("--precision", default="auto", choices=["auto", "fp32", "bf16"])
    ap.add_argument("--image", default="assets/demo_screen.jpg")
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--tau", type=float, default=0.00025)
    ap.add_argument("--tau-max", type=float, default=0.02)
    ap.add_argument("--gate-frac", type=float, default=0.002)
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--path", default="sweep", choices=["sweep", "hover"])
    ap.add_argument("--det-thr", type=float, default=0.10)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--coarse-k", type=int, default=8)
    ap.add_argument("--dedup-iou", type=float, default=0.55)
    ap.add_argument("--out", default="results/delta.json")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, ck = load_model(ROOT / args.weights if not Path(args.weights).is_absolute() else args.weights,
                                stem_kernel=args.kernel, device=device, precision=args.precision)
    model.eval()
    precision = getattr(model, "_precision", "fp32")
    coarse = bool(getattr(cfg, "coarse_head", False))
    ck_k = args.coarse_k if coarse else 0
    img_path = ROOT / args.image if not Path(args.image).is_absolute() else Path(args.image)
    base = Image.open(img_path).convert("RGB")
    W, H = base.size
    ph, pw = padded_hw(H, W)
    frames = [f for f, _, _ in make_live_frames(base, n_frames=args.frames, path=args.path, click_at=0.7)]
    xs = [image_to_tensor(f, device) for f in frames]

    def fast_dets(out):
        cand = pool_topk(out, k=args.topk, coarse_k=ck_k)
        raw = decode_candidates(cand[0].detach().cpu().numpy(), score_thr=args.det_thr, dedup_iou=args.dedup_iou)
        return scale_detections(raw, H, W, ph, pw, score_thr=0.0)

    def full_run(x):
        out = model(x)
        return fast_dets(out), out

    # ---- warmup + full recompute sequence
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

    def run_delta(frame_gate: bool):
        cache = TemporalDeltaCache(model, tau=args.tau, tau_max=args.tau_max,
                                   frame_gate=frame_gate, gate_frac=args.gate_frac)
        # warm the cold stem AND the incremental patch-WHT kernel, then reset so the
        # timed stream starts cold (frame 0 = full stem)
        for x in xs[:4]:
            cache.step(x, full=False)
            fast_dets(cache.last_out)
        torch.cuda.synchronize()
        cache.reset()
        times, sigs, active_fracs, active_tiles, gated = [], [], [], [], []
        for x in xs:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out, info = cache.step(x, full=False)
            fast_dets(out)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            sigs.append(det_sig(fast_dets(out)))
            active_fracs.append(float(info["active_frac"]))
            active_tiles.append(int(info["active_tiles"]))
            gated.append(bool(info.get("gated", False)))
        return times, sigs, active_fracs, active_tiles, gated, cache

    delta_t, delta_dets, active_fracs, active_tiles, _gated, delta_cache = run_delta(False)
    out_full_last = model(xs[-1])
    out_delta_last = delta_cache.last_out
    logit_diff = float((out_full_last["center"] - out_delta_last["center"]).abs().max())

    parity_mismatch = sum(1 for a, b in zip(full_dets, delta_dets) if a != b)
    res = {
        "label": args.label,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "capability": f"sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}" if device == "cuda" else "cpu",
        "kernel": cfg.stem_kernel,
        "precision": precision,
        "weights": str(args.weights),
        "epoch": ck.get("epoch"),
        "image": str(args.image),
        "frames": args.frames,
        "tau": args.tau,
        "tau_max": args.tau_max,
        "path": args.path,
        "det_thr": args.det_thr,
        "topk": args.topk,
        "coarse_k": ck_k,
        "dedup_iou": args.dedup_iou,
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
    }
    if not args.no_gate:
        gate_t, gate_dets, gate_fracs, gate_tiles, gate_flags, gate_cache = run_delta(True)
        g_logit_diff = float((out_full_last["center"] - gate_cache.last_out["center"]).abs().max())
        res.update({
            "gate_frac": args.gate_frac,
            "gate_ms": stats(gate_t),
            "gate_warm_ms": stats(gate_t[1:]),
            "gate_speedup_mean": round((sum(full_t) / len(full_t)) / (sum(gate_t) / len(gate_t)), 3),
            "gate_speedup_warm": round((sum(full_t[1:]) / len(full_t[1:])) / (sum(gate_t[1:]) / len(gate_t[1:])), 3),
            "gated_frames": int(sum(gate_flags)),
            "gate_active_tiles": gate_tiles,
            "gate_detection_mismatch_frames": sum(1 for a, b in zip(full_dets, gate_dets) if a != b),
            "gate_detection_mismatch_warm_frames": sum(1 for a, b in zip(full_dets[1:], gate_dets[1:]) if a != b),
            "gate_center_max_abs_diff_last": g_logit_diff,
        })
    res["protocol"] = (
        "1920x1080 live frames (moving cursor + one click ripple, foveawht_ui/scenes.py); batch=1; eager path. "
        "Full = stem + spatial router + backbone + heads + fast decode (fixed Top-K " + str(args.topk) +
        " + coarse " + str(ck_k) + " + CPU micro-dedup). "
        "Delta = only tiles with mean |pixel diff| > tau OR max |pixel diff| > tau_max are re-WHT'd and re-projected; backbone+heads+decode run every frame. "
        "Gate = if changed tiles <= gate_frac of screen, refresh stem caches but reuse the previous frame's output (backbone skipped). "
        "Cold frame = full stem (K = all tiles). Warmup pass before timing: 4 delta frames + 2 full frames; cache reset before timing."
    )
    print(json.dumps(res, indent=2))
    outp = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w") as f:
        json.dump(res, f, indent=2)
    print("saved", outp)


if __name__ == "__main__":
    main()
