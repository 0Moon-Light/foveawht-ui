#!/usr/bin/env python3
"""Gradio demo for FoveaWHT-UI v2 (upload a screenshot -> Set-of-Mark JSON).

Run on a CUDA box:
  python demo_app.py --weights weights/ui_v2_best.pt --host 0.0.0.0 --port 7861 \
      --kernel triton
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from foveawht_ui.infer import infer_image, load_model  # noqa: E402
from foveawht_ui.viz import draw_foveal_overlay  # noqa: E402

ARGS = None
MODEL = None


def run_demo(img: Image.Image, thr: float):
    if img is None:
        return None, "{}", "Upload a UI screenshot."
    dets, out, dt = infer_image(MODEL, img.convert("RGB"), score_thr=float(thr),
                                device=ARGS.device)
    overlay = draw_foveal_overlay(
        img, dets, sel_idx=out["sel_idx"][0], grid=out["grid"],
        title=f"FoveaWHT-UI v2 · {img.size[0]}×{img.size[1]} · {len(dets)} elements",
    )
    payload = {
        "width": img.size[0],
        "height": img.size[1],
        "latency_ms": round(dt * 1000, 1),
        "ui_tokens": {"foveal": int(out["m"]), "periphery": int(MODEL.cfg.periph ** 2),
                      "total_tiles": int(out["n_tiles"])},
        "elements": dets,
    }
    counts = Counter(d["type"] for d in dets)
    stats = (
        f"**{len(dets)} elements** · " + " · ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
        + f"\n\nLatency **{dt*1000:.1f} ms** (incl. decode) · foveal tokens **{out['m']}** + "
        f"**{MODEL.cfg.periph**2}** periphery out of **{out['n_tiles']}** tiles · "
        f"pruned **{100*(1-(out['m']+MODEL.cfg.periph ** 2)/out['n_tiles']):.1f}%** of tiles"
    )
    return overlay, json.dumps(payload, indent=2), stats


def main():
    global ARGS, MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/ui_v2_best.pt")
    ap.add_argument("--kernel", default="auto")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7861)
    ARGS = ap.parse_args()
    MODEL, cfg, ck = load_model(ROOT / ARGS.weights if not Path(ARGS.weights).is_absolute()
                                else ARGS.weights, stem_kernel=ARGS.kernel, device=ARGS.device)
    examples = []
    for p in sorted((ROOT / "assets").glob("ui_*.jpg")) + sorted((ROOT / "assets").glob("ui_*.png")):
        examples.append([str(p)])
    with gr.Blocks(title="FoveaWHT-UI v2") as demo:
        gr.Markdown(
            "# FoveaWHT-UI v2 — spectral UI perception\n"
            "16×16 Walsh-Hadamard stem → supervised foveal router (top-M + 8×8 periphery) → "
            "2D-RoPE / sequency-gated backbone → NMS-free Set-of-Mark head."
        )
        with gr.Row():
            inp = gr.Image(type="pil", label="UI screenshot", height=480)
            outp = gr.Image(type="pil", label="Foveal overlay", height=480)
        thr = gr.Slider(0.05, 0.80, value=0.30, step=0.01, label="Centerness threshold")
        btn = gr.Button("Analyze screen", variant="primary")
        stats = gr.Markdown("Upload a screenshot or pick an example.")
        js = gr.Textbox(label="Set-of-Mark JSON", lines=20, max_lines=28)
        btn.click(run_demo, inputs=[inp, thr], outputs=[outp, js, stats])
        if examples:
            gr.Examples(examples=examples, inputs=[inp])
    demo.launch(server_name=ARGS.host, server_port=ARGS.port, share=False, show_error=True)


if __name__ == "__main__":
    main()
