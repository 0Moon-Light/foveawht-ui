#!/usr/bin/env python3
"""Render the 15 s split-screen clip: YOLO (left) vs FoveaWHT-UI v3 (right).

Inference is NOT run here: detections + per-frame latencies come from
`results/split_demo_infer.json` (written by `scripts/infer_split_frames.py` on
the benchmark GPU). This script only composites the already-recorded frames,
boxes and HUD numbers into a 1920x1080 30 fps H.264 clip.

  python scripts/make_split_demo.py \
      --infer-json results/split_demo_infer.json \
      --out demo_out/v3_split_yolo_vs_foveawht.mp4 --gif
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from foveawht_ui.scenes import make_live_frames  # noqa: E402
from foveawht_ui.viz import CLASS_COLORS  # noqa: E402

CW, CH = 1920, 1080
BG = (6, 9, 15)
CARD = (13, 18, 28)
BORDER = (27, 36, 53)
TEXT = (231, 238, 248)
MUTED = (134, 148, 170)
FAINT = (76, 90, 112)
CYAN = (56, 189, 248)
AMBER = (251, 191, 36)
GREEN = (52, 211, 153)

PW, PH = 912, 513
LP = (36, 92)
RP = (972, 92)
CARD_Y, CARD_H = 620, 412
FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/TTF", "/usr/share/fonts/truetype"]


@lru_cache(maxsize=None)
def font(kind: str, size: int):
    names = {
        "sans": ["DejaVuSans.ttf"],
        "sansb": ["DejaVuSans-Bold.ttf"],
        "mono": ["DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf"],
        "monob": ["DejaVuSansMono-Bold.ttf"],
    }[kind]
    for d in FONT_DIRS:
        p = Path(d) / names[0]
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def tw(text, kind, size):
    return font(kind, size).getlength(text)


def dtext(dr, x, y, s, kind="sans", size=14, fill=TEXT, anchor="la"):
    dr.text((x, y), s, font=font(kind, size), fill=fill, anchor=anchor)


def rrect(dr, box, r, fill=CARD, outline=BORDER, width=1):
    dr.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def load_bench():
    """Collect measured benchmark numbers from saved JSON files if present."""
    out = {"yolo11n": {}, "yolov8n": {}, "fovea": {}, "device": ""}
    def rd(p):
        p = ROOT / p
        if p.exists():
            try:
                return json.loads(p.read_text())
            except Exception:
                return None
        return None

    ui = rd("results/rtx5060ti_bench_ui_v3.json")
    if ui:
        r = ui["results"][0]
        out["fovea"].update({
            "params": ui["meta"].get("n_params", 0),
            "e2e_ms": r["graph_e2e_ms"]["median_ms"],
            "vram_mb": r["graph_vram_peak_mb"],
            "device": ui["meta"].get("device", ""),
        })
        out["device"] = ui["meta"].get("device", "")
    ev = rd("results/rtx5060ti_eval_val_v3.json")
    if ev:
        out["fovea"]["synth_map50"] = ev["headline"]["mAP50"]
    er = rd("results/rtx5060ti_eval_real_v3.json")
    if er:
        out["fovea"]["real_map50"] = er["headline"]["mAP50"]
    for key, fn in (("yolo11n", "results/rtx5060ti_bench_yolo11n.json"),
                    ("yolov8n", "results/rtx5060ti_bench_yolov8n.json")):
        j = rd(fn)
        if not j:
            continue
        res = j["results"]
        inf = res.get("inference", {})
        out[key] = {
            "params": j["meta"].get("n_params", 0),
            "synth_map50": res.get("synth_val", {}).get("mAP50"),
            "real_map50": res.get("real_test", {}).get("mAP50"),
            "e2e_ms": inf.get("median_ms"),
            "vram_mb": inf.get("peak_vram_mb"),
        }
        if j["meta"].get("device"):
            out["device"] = j["meta"]["device"]
    return out


def draw_frame_box(img, dets, ox, oy, pw, ph, src_w, src_h, numbered=False, max_labels=99):
    dr = ImageDraw.Draw(img)
    sx, sy = pw / src_w, ph / src_h
    for i, d in enumerate(dets[:max_labels]):
        col = CLASS_COLORS.get(d.get("type", ""), (255, 255, 255))
        x1, y1, x2, y2 = d["box"]
        x1, y1, x2, y2 = ox + x1 * sx, oy + y1 * sy, ox + x2 * sx, oy + y2 * sy
        dr.rectangle([x1, y1, x2, y2], outline=col, width=2)
        if numbered:
            tag = f"{d.get('id', i + 1)} {d.get('type', '')}"
        else:
            tag = f"{d.get('type', '')} {d.get('score', 0):.2f}"
        tw_ = tw(tag, "monob", 10) + 8
        ty = max(oy, y1 - 13)
        dr.rectangle([x1, ty, min(ox + pw, x1 + tw_), ty + 13], fill=(8, 12, 20))
        dtext(dr, x1 + 4, ty + 1, tag, "monob", 10, col)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infer-json", default="results/split_demo_infer.json")
    ap.add_argument("--out", default="demo_out/v3_split_yolo_vs_foveawht.mp4")
    ap.add_argument("--poster-t", type=float, default=7.3)
    ap.add_argument("--stills", default="2.2,7.3,12.5")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--no-encode", action="store_true")
    args = ap.parse_args()

    data = json.loads((ROOT / args.infer_json).read_text())
    meta = data["meta"]
    rows = data["frames"]
    n_frames = len(rows)
    fps = int(meta["fps"])
    W, H = int(meta["width"]), int(meta["height"])
    yolo_name = "YOLO11n" if "11n" in str(meta["yolo_weights"]) else "YOLOv8n"
    bench = load_bench()
    device_short = str(meta.get("device", "")).replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
    cap = meta.get("capability", "")

    base_path = ROOT / meta["source"] if not Path(meta["source"]).is_absolute() else Path(meta["source"])
    base = Image.open(base_path).convert("RGB")
    frames = [f for f, _, _ in make_live_frames(base, n_frames=n_frames, path="sweep", click_at=0.70)]

    y_ms = np.array([r["yolo_ms"] for r in rows])
    f_ms = np.array([r["fovea_ms"] for r in rows])
    y_med, f_med = float(np.median(y_ms)), float(np.median(f_ms))
    ymean, fmean = float(np.mean(y_ms)), float(np.mean(f_ms))
    ymax_scale = max(10.0, float(np.percentile(y_ms, 99)) * 1.1)
    fmax_scale = max(6.0, float(np.percentile(f_ms, 99)) * 1.25)

    outc = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    outc.parent.mkdir(parents=True, exist_ok=True)
    proc = None
    if not args.no_encode:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{CW}x{CH}", "-r", str(fps), "-i", "-", "-an",
               "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(outc)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    ema = {"y": None, "f": None}
    still_idx = {int(round(float(s) * fps)): float(s) for s in args.stills.split(",") if s.strip()}
    poster_idx = int(round(args.poster_t * fps))
    log = []
    t_start = time.time()

    for i in range(n_frames):
        row = rows[i]
        t = i / fps
        live = frames[i].resize((PW, PH), Image.BILINEAR)

        img = Image.new("RGB", (CW, CH), BG)
        dr = ImageDraw.Draw(img)
        # ---------------- header
        dtext(dr, 36, 20, "FoveaWHT-UI v3", "sansb", 30, TEXT)
        dtext(dr, 36 + tw("FoveaWHT-UI v3", "sansb", 30) + 14, 31,
              f"vs {yolo_name}  ·  live split-screen on the same 1920×1080 frame stream", "sans", 16, MUTED)
        px = CW - 36
        tag = f"{device_short} · {cap} · 30 fps"
        wtag = tw(tag, "mono", 13) + 24
        rrect(dr, [px - wtag, 24, px, 52], 10, fill=(12, 18, 29), outline=BORDER)
        dtext(dr, px - wtag / 2, 31, tag, "mono", 13, MUTED, "ma")

        # ---------------- panels
        for (origin, is_yolo) in ((LP, True), (RP, False)):
            ox, oy = origin
            img.paste(live, (ox, oy))
            dr.rectangle([ox, oy, ox + PW - 1, oy + PH - 1], outline=(38, 50, 72), width=2)
            dets = row["yolo"] if is_yolo else row["fovea"]
            draw_frame_box(img, dets, ox, oy, PW, PH, W, H, numbered=not is_yolo)

            # label pill top-left
            ms = row["yolo_ms"] if is_yolo else row["fovea_ms"]
            key = "y" if is_yolo else "f"
            ema[key] = ms if ema[key] is None else 0.82 * ema[key] + 0.18 * ms
            col = AMBER if is_yolo else CYAN
            title = (f"{yolo_name} · imgsz {meta['yolo_imgsz']} (req. 1080)" if is_yolo
                     else f"FoveaWHT-UI v3 · 512 + 64 tokens · {str(meta.get('fovea_precision', '')).upper()}")
            sub = (f"conf ≥ {meta['yolo_conf']:.2f} · IoU {meta['yolo_iou']:.2f} · {len(dets)} dets" if is_yolo
                   else f"score ≥ {meta['fovea_score_thr']:.2f} · {len(dets)} dets · CUDA Graph + Top-K")
            wtitle = tw(title, "sansb", 14) + 24
            rrect(dr, [ox + 12, oy + 12, ox + 12 + wtitle, oy + 68], 9, fill=(8, 12, 20), outline=(40, 52, 74))
            dr.rectangle([ox + 12, oy + 12, ox + 16, oy + 68], fill=col)
            dtext(dr, ox + 24, oy + 19, title, "sansb", 14, TEXT)
            dtext(dr, ox + 24, oy + 42, sub, "sans", 11.5, MUTED)

            # latency pill top-right (EMA of measured wall-clock)
            lt = f"{ema[key]:.2f} ms"
            wl = tw(lt, "monob", 20) + 22
            rrect(dr, [ox + PW - 12 - wl, oy + 12, ox + PW - 12, oy + 46], 9,
                  fill=(8, 12, 20), outline=(40, 52, 74))
            dtext(dr, ox + PW - 12 - wl / 2, oy + 18, lt, "monob", 20, col, "ma")

        # ---------------- card 1: latency
        c1 = (36, CARD_Y, 36 + 520, CARD_Y + CARD_H)
        rrect(dr, c1, 12, fill=CARD, outline=BORDER)
        dtext(dr, c1[0] + 20, c1[1] + 16, "LATENCY · PER-FRAME WALL CLOCK", "sansb", 13, MUTED)
        dtext(dr, c1[0] + 20, c1[1] + 42, f"{ema['y']:.2f}", "monob", 36, AMBER)
        dtext(dr, c1[0] + 38 + tw(f"{ema['y']:.2f}", "monob", 36), c1[1] + 60, "ms", "sans", 15, MUTED)
        dtext(dr, c1[0] + 20, c1[1] + 86, f"{yolo_name} · median {y_med:.2f} ms", "sans", 11.5, AMBER)
        dtext(dr, c1[0] + 20, c1[1] + 101, f"mean {ymean:.2f} ms", "sans", 11, MUTED)
        x2 = c1[0] + 266
        dtext(dr, x2, c1[1] + 42, f"{ema['f']:.2f}", "monob", 36, CYAN)
        dtext(dr, x2 + 20 + tw(f"{ema['f']:.2f}", "monob", 36), c1[1] + 60, "ms", "sans", 15, MUTED)
        dtext(dr, x2, c1[1] + 86, f"Fovea v3 · median {f_med:.2f} ms", "sans", 11.5, CYAN)
        dtext(dr, x2, c1[1] + 101, f"mean {fmean:.2f} ms", "sans", 11, MUTED)
        # sparklines
        def spark(box, vals, upto, scale, col):
            x0, y0, x1, y1 = box
            rrect(dr, box, 8, fill=(9, 13, 21), outline=(24, 33, 49))
            for gy in range(1, 3):
                yy = y0 + (y1 - y0) * gy / 3
                dr.line([x0 + 8, yy, x1 - 8, yy], fill=(20, 28, 42), width=1)
            n = len(vals)
            pts = []
            for j in range(min(upto + 1, n)):
                xx = x0 + 8 + (x1 - x0 - 16) * j / max(1, n - 1)
                v = min(float(vals[j]), scale)
                yy = y1 - 8 - (y1 - y0 - 16) * v / scale
                pts.append((xx, yy))
            if len(pts) >= 2:
                dr.line(pts, fill=col, width=2)
            dtext(dr, x0 + 10, y0 + 6, f"0-{scale:.0f} ms · raw samples", "mono", 10, FAINT)
        spark((c1[0] + 18, c1[1] + 122, c1[2] - 18, c1[1] + 200), y_ms, i, ymax_scale, AMBER)
        spark((c1[0] + 18, c1[1] + 208, c1[2] - 18, c1[1] + 286), f_ms, i, fmax_scale, CYAN)
        dtext(dr, c1[0] + 20, c1[1] + 304,
              "YOLO: predict() = letterbox+norm+H2D+forward+NMS+post", "sans", 10.5, MUTED)
        dtext(dr, c1[0] + 20, c1[1] + 322,
              "Fovea: copy+Graph(forward+maxpool+TopK)+D2H+CPU dedup+scale", "sans", 10.5, MUTED)
        dtext(dr, c1[0] + 20, c1[1] + 346,
              f"GPU: {meta.get('device')} ({cap}) · shared with a VLLM server", "sans", 10.5, MUTED)
        dtext(dr, c1[0] + 20, c1[1] + 364,
              f"medians over all {n_frames} frames · on-card = EMA · sparklines = raw", "sans", 10.5, MUTED)

        # ---------------- card 2: benchmark table
        c2 = (572, CARD_Y, 1212, CARD_Y + CARD_H)
        rrect(dr, c2, 12, fill=CARD, outline=BORDER)
        dtext(dr, c2[0] + 20, c2[1] + 16, "BENCHMARK · SAME SPLITS, SAME GPU (saved JSON)", "sansb", 13, MUTED)
        cols = [("model", 0), ("params", 178), ("synth mAP50", 252), ("real mAP50", 368),
                ("e2e ms", 478), ("VRAM MB", 562)]
        for name, off in cols:
            dtext(dr, c2[0] + 20 + off, c2[1] + 50, name, "mono", 11, FAINT)
        trs = [
            (yolo_name, bench.get("yolo11n" if "11n" in yolo_name else "yolov8n", {}), AMBER),
            ("FoveaWHT-UI v3", bench.get("fovea", {}), CYAN),
        ]
        # also show the other YOLO row if its JSON is present
        other_key = "yolov8n" if "11n" in yolo_name else "yolo11n"
        if bench.get(other_key):
            trs.insert(1, ("YOLOv8n" if other_key == "yolov8n" else "YOLO11n", bench[other_key], (251, 146, 60)))
        for ri, (nm, b, col) in enumerate(trs):
            yy = c2[1] + 78 + ri * 46
            dr.rounded_rectangle([c2[0] + 14, yy, c2[2] - 14, yy + 38], radius=8, fill=(10, 15, 24))
            dr.rectangle([c2[0] + 14, yy, c2[0] + 18, yy + 38], fill=col)
            def fmt(k, pct=False):
                v = b.get(k)
                if v is None:
                    return "—"
                if pct:
                    return f"{v:.3f}"
                if k == "params":
                    return f"{v / 1e6:.2f}M"
                if k == "e2e_ms":
                    return f"{v:.2f}"
                if k == "vram_mb":
                    return f"{v:.0f}"
                return str(round(v, 1))
            vals = [nm, fmt("params"), fmt("synth_map50", True), fmt("real_map50", True),
                    fmt("e2e_ms"), fmt("vram_mb")]
            for (cname, off), v in zip(cols, vals):
                dtext(dr, c2[0] + 28 + off, yy + 11, v, "monob" if off else "sansb", 14,
                      TEXT if off else col)
        yy = c2[1] + 78 + len(trs) * 46 + 14
        dtext(dr, c2[0] + 20, yy,
              "Fovea e2e = CUDA Graph + Top-K + CPU dedup; YOLO e2e = model.predict (NMS inside).", "sans", 11, MUTED)
        dtext(dr, c2[0] + 20, yy + 20,
              "YOLO trained on the same synthetic train split at imgsz 1088 (nearest ≥1080 multiple of 32).", "sans", 11, MUTED)
        dtext(dr, c2[0] + 20, yy + 40,
              "Real test = 350 live web pages, DOM-heuristic labels, never used for training/selection.", "sans", 11, MUTED)
        dtext(dr, c2[0] + 20, yy + 60,
              "Fovea real mAP is near zero: large synthetic→real domain gap. See README Limitations.", "sans", 11,
              (251, 146, 60))

        # ---------------- card 3: detections this frame
        c3 = (1228, CARD_Y, 1884, CARD_Y + CARD_H)
        rrect(dr, c3, 12, fill=CARD, outline=BORDER)
        dtext(dr, c3[0] + 20, c3[1] + 16, "DETECTIONS THIS FRAME", "sansb", 13, MUTED)
        classes = ["button", "input", "icon", "text", "card"]
        cy_counts = {c: 0 for c in classes}
        cf_counts = {c: 0 for c in classes}
        for d in row["yolo"]:
            cy_counts[d["type"]] = cy_counts.get(d["type"], 0) + 1
        for d in row["fovea"]:
            cf_counts[d["type"]] = cf_counts.get(d["type"], 0) + 1
        dtext(dr, c3[0] + 22, c3[1] + 54, f"{yolo_name}: {len(row['yolo'])}  ·  FoveaWHT v3: {len(row['fovea'])}",
              "sansb", 14, TEXT)
        for k, c in enumerate(classes):
            yy = c3[1] + 92 + k * 43
            col = CLASS_COLORS[c]
            dtext(dr, c3[0] + 22, yy, c, "sans", 13, col)
            # two bars: YOLO (amber-ish track) and Fovea (cyan-ish track)
            maxn = max(6, max(cy_counts[c], cf_counts[c], 1))
            bx0, bx1 = c3[0] + 86, c3[0] + 390
            dr.rounded_rectangle([bx0, yy + 1, bx0 + 250, yy + 12], radius=5, fill=(20, 28, 42))
            wy = int(250 * min(1.0, cy_counts[c] / 10.0))
            dr.rounded_rectangle([bx0, yy + 1, bx0 + max(2, wy), yy + 12], radius=5, fill=(251, 191, 36))
            dr.rounded_rectangle([bx0, yy + 15, bx0 + 250, yy + 26], radius=5, fill=(20, 28, 42))
            wf = int(250 * min(1.0, cf_counts[c] / 10.0))
            dr.rounded_rectangle([bx0, yy + 15, bx0 + max(2, wf), yy + 26], radius=5, fill=(56, 189, 248))
            dtext(dr, bx1 + 12, yy - 1, f"{cy_counts[c]} / {cf_counts[c]}", "mono", 12, MUTED)
        dtext(dr, c3[0] + 22, c3[1] + 322, "bars: YOLO (top, amber) vs Fovea (bottom, cyan)", "sans", 10.5, MUTED)
        dtext(dr, c3[0] + 22, c3[1] + 342,
              f"frame {i:03d} · t = {t:5.2f} s · {meta['frames']} frames @ {fps} fps", "mono", 11, MUTED)

        # fade in/out
        fade = 1.0
        if i < 10:
            fade = (i + 1) / 10.0
        elif i >= n_frames - 12:
            fade = max(0.0, (n_frames - 1 - i) / 12.0)
        if fade < 1.0:
            img = Image.blend(Image.new("RGB", (CW, CH), (0, 0, 0)), img, fade)
        if i == poster_idx:
            img.save(outc.with_name(outc.stem + "_poster.png"))
        if i in still_idx:
            img.save(outc.with_name(f"{outc.stem}_still_{still_idx[i]:.1f}s.png"))
        if proc is not None:
            proc.stdin.write(img.tobytes())
        log.append({"frame": i, "t": round(t, 3), "yolo_ms": row["yolo_ms"], "fovea_ms": row["fovea_ms"],
                    "yolo_dets": len(row["yolo"]), "fovea_dets": len(row["fovea"])})
        if i % 60 == 0:
            print(f"  render frame {i:3d}/{n_frames}", flush=True)

    if proc is not None:
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise SystemExit(f"ffmpeg failed rc={rc}")
    print(f"rendered {n_frames} frames in {time.time() - t_start:.1f}s -> {outc}")

    summary = {
        "out": str(outc), "infer_json": args.infer_json, "frames": n_frames, "fps": fps,
        "seconds": round(n_frames / fps, 2),
        "device": meta.get("device"), "capability": cap,
        "yolo": {"name": yolo_name, "weights": meta["yolo_weights"],
                 "imgsz": meta["yolo_imgsz"], "requested_imgsz": 1080,
                 "conf": meta["yolo_conf"], "iou": meta["yolo_iou"],
                 "median_ms": round(y_med, 2), "mean_ms": round(ymean, 2),
                 "p90_ms": round(float(np.percentile(y_ms, 90)), 2),
                 "dets_per_frame_median": int(np.median([len(r["yolo"]) for r in rows]))},
        "fovea": {"weights": meta["fovea_weights"], "epoch": meta.get("fovea_epoch"),
                  "kernel": meta.get("fovea_kernel"), "precision": meta.get("fovea_precision"),
                  "score_thr": meta["fovea_score_thr"], "graph": meta.get("fovea_graph"),
                  "median_ms": round(f_med, 2), "mean_ms": round(fmean, 2),
                  "p90_ms": round(float(np.percentile(f_ms, 90)), 2),
                  "dets_per_frame_median": int(np.median([len(r["fovea"]) for r in rows]))},
        "protocol": "Both models measured frame-by-frame on the same 1920x1080 stream "
                    "(assets/demo_screen.jpg + composited moving cursor + click ripple, "
                    "foveawht_ui/scenes.py) on the benchmark GPU; wall-clock with "
                    "torch.cuda.synchronize() before and after. Renderer displays inference "
                    "measurements from split_demo_infer.json verbatim (on-card value = EMA 0.82; "
                    "sparklines = raw per-frame samples). Benchmark table parsed from results/*.json.",
        "log": log,
    }
    with open(outc.with_name(outc.stem + "_metrics.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("yolo", "fovea")}, indent=1))

    if args.gif and not args.no_encode:
        gif = outc.with_suffix(".gif")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(outc), "-vf",
               "fps=12,scale=1000:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=160[p];"
               "[s1][p]paletteuse=dither=bayer", str(gif)]
        subprocess.run(cmd, check=True)
        print("gif ->", gif)


if __name__ == "__main__":
    main()
