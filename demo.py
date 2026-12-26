#!/usr/bin/env python3
"""FoveaWHT-UI v2 demo.

Single screenshot (default): runs full-frame inference and writes an annotated
overlay + Set-of-Mark JSON payload.

  python demo.py --image assets/demo_screen.jpg --weights weights/ui_v2_best.pt

15-second Delta-WHT live clip: delegates to scripts/make_demo.py.

  python demo.py --video --gif --weights weights/ui_v2_best.pt

Interactive Gradio app: python demo_app.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from foveawht_ui.decode import decode, scale_detections  # noqa: E402
from foveawht_ui.infer import image_to_tensor, load_model  # noqa: E402
from foveawht_ui.targets import padded_hw  # noqa: E402
from foveawht_ui.viz import CLASS_COLORS, draw_foveal_overlay  # noqa: E402

import torch  # noqa: E402
from PIL import Image  # noqa: E402


def reading_order(dets):
    out = sorted(dets, key=lambda z: (int(z["box"][1] // 44), z["box"][0]))
    for i, z in enumerate(out):
        z["id"] = i + 1
    return out


def run_image(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, ck = load_model(ROOT / args.weights if not Path(args.weights).is_absolute() else args.weights,
                                stem_kernel=args.kernel, device=device)
    model.eval()
    img = Image.open(ROOT / args.image if not Path(args.image).is_absolute() else args.image).convert("RGB")
    x = image_to_tensor(img, device)
    H, W = x.shape[-2], x.shape[-1]
    ph, pw = padded_hw(H, W)
    with torch.no_grad():
        for _ in range(2):  # warm the full model + decode + scale path
            out = model(x)
            raw = decode(out, score_thr=args.score_thr)
            scale_detections(raw[0], H, W, ph, pw, score_thr=0.0)
        if device == "cuda":
            torch.cuda.synchronize()
        import time
        t0 = time.perf_counter()
        out = model(x)
        raw = decode(out, score_thr=args.score_thr)
        dets = reading_order(scale_detections(raw[0], H, W, ph, pw, score_thr=0.0))
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

    outdir = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    overlay = draw_foveal_overlay(
        img, dets, sel_idx=out["sel_idx"][0], grid=out["grid"],
        title=f"FoveaWHT-UI v2 · {W}×{H} · {len(dets)} elements · {dt*1000:.1f} ms",
    )
    name = Path(args.image).stem if args.image else "demo"
    overlay.save(outdir / f"{name}_overlay.png")
    counts = Counter(d["type"] for d in dets)
    payload = {
        "width": W, "height": H, "mode": "full-recompute",
        "latency_ms": round(dt * 1000, 2),
        "tokens": {"foveal": int(out["m"]), "periphery": int(cfg.periph ** 2),
                   "total_tiles": int(out["n_tiles"]),
                   "pruned_frac": round(1.0 - (out["m"] + cfg.periph ** 2) / out["n_tiles"], 4)},
        "counts": {c: int(counts.get(c, 0)) for c in ("button", "input", "icon", "text", "card")},
        "detections": dets,
    }
    with open(outdir / f"{name}_result.json", "w") as f:
        json.dump(payload, f, indent=1)
    print(f"FoveaWHT-UI v2 · {W}x{H} · {device} · kernel={cfg.stem_kernel} · weights epoch {ck.get('epoch')}")
    print(f"  foveal tokens {out['m']} + {cfg.periph ** 2} periphery / {out['n_tiles']} tiles "
          f"({100 * (1 - (out['m'] + cfg.periph ** 2) / out['n_tiles']):.1f}% tiles pruned)")
    print(f"  latency (model + decode + scale, warmed) {dt * 1000:.1f} ms")
    print(f"  detections {len(dets)} · " + " · ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    print(f"  overlay -> {outdir / f'{name}_overlay.png'}")
    print(f"  payload -> {outdir / f'{name}_result.json'}")
    if args.print_json:
        print(json.dumps(payload, indent=1)[:4000])
    return payload


def run_video(argv):
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_demo", ROOT / "scripts" / "make_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    old = sys.argv
    sys.argv = ["make_demo.py"] + argv
    try:
        mod.main()
    finally:
        sys.argv = old


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default="assets/demo_screen.jpg")
    ap.add_argument("--weights", default="weights/ui_v2_best.pt")
    ap.add_argument("--kernel", default="auto", choices=["auto", "torch", "triton"])
    ap.add_argument("--score-thr", type=float, default=0.30)
    ap.add_argument("--out", default="demo_out")
    ap.add_argument("--print-json", action="store_true")
    ap.add_argument("--video", action="store_true", help="render the 15 s Delta-WHT live clip")
    args, rest = ap.parse_known_args()
    if args.video:
        argv = ["--weights", args.weights, "--image", args.image, "--kernel", args.kernel,
                "--score-thr", str(args.score_thr)] + [r for r in rest if r != "--video"]
        run_video(argv)
    else:
        run_image(args)


if __name__ == "__main__":
    main()
