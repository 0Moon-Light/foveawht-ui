#!/usr/bin/env python3
"""Render the 15 s split-screen clip: YOLO (left) vs FoveaWHT-UI v3 (right).

Minimal visual language: near-black canvas, hairlines, neutral left panel and
one amber accent for FoveaWHT-UI v3. Inference is NOT run here: detections and
per-frame latencies come from `results/split_demo_infer.json` (written by
`scripts/infer_split_frames.py` on the benchmark GPU). This script composites
the recorded frames, boxes, measured latencies and saved benchmark JSONs into
a 1920x1080 30 fps H.264 clip.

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

CW, CH = 1920, 1080

# ---- palette: minimal monochrome + single amber accent ---------------------
BG = (9, 10, 12)
PANEL = (16, 17, 19)
DARK = (9, 10, 12)
BORDER = (36, 39, 45)
GRID = (26, 28, 32)
TEXT = (236, 236, 232)
MUTED = (139, 144, 151)
FAINT = (86, 92, 100)
ACCENT = (217, 179, 108)
YOLO_COL = (176, 181, 188)

CLASS_COLORS = {
    "button": (217, 162, 142),
    "input": (157, 180, 192),
    "icon": (217, 179, 108),
    "text": (168, 185, 155),
    "card": (179, 166, 201),
}
CLASSES = ["button", "input", "icon", "text", "card"]

PW, PH = 896, 504
LP = (56, 132)
RP = (968, 132)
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


def dtext(dr, x, y, s, kind="sans", size=14, fill=TEXT, anchor="la", spacing=0):
    if not spacing:
        dr.text((x, y), s, font=font(kind, size), fill=fill, anchor=anchor)
        return
    f = font(kind, size)
    cx = x
    if anchor == "ra":
        cx -= sum(f.getlength(ch) + spacing for ch in s)
    for ch in s:
        dr.text((cx, y), ch, font=f, fill=fill)
        cx += f.getlength(ch) + spacing


def rrect(dr, box, r, fill=PANEL, outline=BORDER, width=1):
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


def draw_dets(img: Image.Image, dets, ox, oy, pw, ph, src_w, src_h, *, colored: bool, numbered: bool):
    """Hairline boxes + compact tags; neutral for YOLO, class-tinted for FoveaWHT."""
    dr = ImageDraw.Draw(img)
    sx, sy = pw / src_w, ph / src_h
    placed = []
    order = sorted(dets, key=lambda z: (z.get("id", 1) if numbered else 0))
    for i, d in enumerate(order):
        col = CLASS_COLORS.get(d.get("type", ""), TEXT) if colored else YOLO_COL
        x1, y1, x2, y2 = d["box"]
        x1, y1, x2, y2 = ox + x1 * sx, oy + y1 * sy, ox + x2 * sx, oy + y2 * sy
        dr.rectangle([x1, y1, x2, y2], outline=col, width=1)
        if not numbered and (x2 - x1) < 16:
            continue
        if numbered:
            tag = f"{d.get('id', i + 1)}"
            if (x2 - x1) > 46:
                tag = f"{d.get('id', i + 1)} {d.get('type', '')}"
        else:
            tag = f"{d.get('type', '')} {d.get('score', 0):.2f}"
        wt = tw(tag, "mono", 9) + 6
        ty = y1 - 12
        if ty < oy + 2:
            ty = y2 + 2
        if ty + 11 > oy + ph - 2:
            continue
        tx = min(max(ox + 2, x1), ox + pw - wt - 2)
        rect = (tx, ty, tx + wt, ty + 11)
        if any(not (rect[2] <= p[0] or rect[0] >= p[2] or rect[3] <= p[1] or rect[1] >= p[3])
               for p in placed):
            continue
        placed.append(rect)
        dr.rectangle(rect, fill=DARK)
        dtext(dr, tx + 3, ty + 0, tag, "mono", 9, col)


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
    speedup = y_med / f_med

    outc = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    outc.parent.mkdir(parents=True, exist_ok=True)
    proc = None
    if not args.no_encode:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{CW}x{CH}", "-r", str(fps), "-i", "-", "-an",
               "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(outc)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    # ------------------------------------------------------------------ static chrome
    static = Image.new("RGB", (CW, CH), BG)
    sd = ImageDraw.Draw(static)
    # header
    sd.rounded_rectangle([56, 30, 86, 60], radius=5, fill=(22, 23, 26), outline=ACCENT, width=2)
    dtext(sd, 71, 36, "W", "monob", 17, ACCENT, anchor="ma")
    dtext(sd, 100, 24, "FoveaWHT-UI v3", "sansb", 25, TEXT)
    dtext(sd, 100 + tw("FoveaWHT-UI v3", "sansb", 25) + 14, 31, f"vs {yolo_name}", "sans", 17, MUTED)
    dtext(sd, 100, 58, "live split-screen · same 1920×1080 frame stream · one GPU", "sans", 12, MUTED)
    dtext(sd, 1864, 28, f"{device_short} · {cap}", "mono", 11, MUTED, anchor="ra")
    dtext(sd, 1864, 50, f"30 fps · 15.0 s · {n_frames} frames", "mono", 11, MUTED, anchor="ra")
    sd.line([56, 84, 1864, 84], fill=BORDER, width=1)

    # panel captions
    dtext(sd, LP[0], 96, yolo_name, "monob", 12, YOLO_COL)
    dtext(sd, LP[0] + tw(yolo_name, "monob", 12) + 12, 96,
          f"imgsz {meta['yolo_imgsz']} (requested 1080) · conf {meta['yolo_conf']:.2f} · IoU {meta['yolo_iou']:.2f}",
          "sans", 11, FAINT)
    dtext(sd, RP[0], 96, "FoveaWHT-UI v3", "monob", 12, ACCENT)
    dtext(sd, RP[0] + tw("FoveaWHT-UI v3", "monob", 12) + 12, 96,
          f"BF16 · CUDA Graph + in-graph Top-K (64 + 8) · score ≥ {meta['fovea_score_thr']:.2f}",
          "sans", 11, FAINT)
    for ox, oy in (LP, RP):
        sd.rounded_rectangle([ox - 1, oy - 1, ox + PW + 1, oy + PH + 1], radius=7, fill=PANEL,
                             outline=BORDER, width=1)

    # ------------------------------------------------------------------ header of bottom band
    sd.line([56, 662, 1864, 662], fill=BORDER, width=1)

    # col A: latency numbers
    dtext(sd, 56, 682, "FRAME LATENCY", "monob", 10, FAINT, spacing=1.4)
    dtext(sd, 56, 712, f"{y_med:.2f}", "monob", 38, TEXT)
    dtext(sd, 56 + tw(f"{y_med:.2f}", "monob", 38) + 10, 731, "ms", "mono", 16, MUTED)
    dtext(sd, 56 + tw(f"{y_med:.2f}", "monob", 38) + 48, 731, yolo_name, "mono", 12, YOLO_COL)

    dtext(sd, 56, 762, f"{f_med:.2f}", "monob", 38, ACCENT)
    dtext(sd, 56 + tw(f"{f_med:.2f}", "monob", 38) + 10, 781, "ms", "mono", 16, MUTED)
    dtext(sd, 56 + tw(f"{f_med:.2f}", "monob", 38) + 48, 781, "FoveaWHT-UI v3", "mono", 12, ACCENT)

    dtext(sd, 664, 724, f"{speedup:.2f}×", "monob", 30, ACCENT, anchor="ra")
    dtext(sd, 664, 760, "faster (median)", "sans", 11, MUTED, anchor="ra")
    dtext(sd, 664, 788, f"mean {ymean:.2f} → {fmean:.2f} ms", "mono", 10, FAINT, anchor="ra")

    # col B: benchmark table
    tx0 = 724
    dtext(sd, tx0, 682, "BENCHMARK · SAME SPLITS, SAME GPU", "monob", 10, FAINT, spacing=1.4)
    cols = [("model", 0, "la"), ("params", 154, "ra"), ("synth", 228, "ra"),
            ("real", 292, "ra"), ("e2e ms", 366, "ra"), ("VRAM", 446, "ra")]
    for nm, off, anch in cols:
        dtext(sd, tx0 + off, 716, nm, "mono", 10, FAINT, anchor=anch)
    sd.line([tx0, 736, tx0 + 472, 736], fill=GRID, width=1)

    trs = [
        ("FoveaWHT v3", bench.get("fovea", {}), ACCENT),
        (yolo_name, bench.get("yolo11n" if "11n" in yolo_name else "yolov8n", {}), TEXT),
        ("YOLOv8n" if "11n" in yolo_name else "YOLO11n",
         bench.get("yolov8n" if "11n" in yolo_name else "yolo11n", {}), TEXT),
    ]

    def fmt(b, k, pct=False):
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
        return str(v)

    for ri, (nm, b, col) in enumerate(trs):
        yy = 754 + ri * 42
        if ri == 0:
            sd.rounded_rectangle([tx0 - 12, yy - 7, tx0 + 484, yy + 25], radius=5, fill=(19, 18, 16),
                                 outline=(54, 46, 30), width=1)
        dtext(sd, tx0, yy, nm, "sansb", 12.5, col)
        for (cn, off, anch), val in zip(cols[1:], [
            fmt(b, "params"), fmt(b, "synth_map50", True), fmt(b, "real_map50", True),
            fmt(b, "e2e_ms"), fmt(b, "vram_mb"),
        ]):
            dtext(sd, tx0 + off, yy, val, "mono", 12, TEXT if ri == 0 else MUTED, anchor=anch)
    sd.line([tx0, 884, tx0 + 472, 884], fill=GRID, width=1)
    notes = [
        "Fovea e2e = CUDA Graph + in-graph Top-K + CPU dedup; YOLO = predict() (NMS inside).",
        "synth = 200 held-out synthetic screens; real = 350 live pages, DOM-heuristic labels.",
        "YOLO trained on the same synthetic split, imgsz 1088 (1080 requested; multiple of 32).",
    ]
    for i, ln in enumerate(notes):
        dtext(sd, tx0, 898 + i * 20, ln, "sans", 10, FAINT)

    # col C: detections this frame (static frame labels; counts overlay each frame)
    cx0 = 1312
    dtext(sd, cx0, 682, "DETECTIONS THIS FRAME", "monob", 10, FAINT, spacing=1.4)
    dtext(sd, 1740, 714, yolo_name, "mono", 10, YOLO_COL, anchor="ra")
    dtext(sd, 1864, 714, "v3", "mono", 10, ACCENT, anchor="ra")
    sd.line([cx0, 734, 1864, 734], fill=GRID, width=1)
    for k, c in enumerate(CLASSES):
        yy = 750 + k * 38
        dtext(sd, cx0, yy, c, "mono", 12, CLASS_COLORS[c])
    sd.line([cx0, 948, 1864, 948], fill=GRID, width=1)
    dtext(sd, cx0, 962, "live frame latency and box overlays are measured per frame", "sans", 10, FAINT)
    dtext(sd, 1864, 1024, f"{n_frames} frames @ {fps} fps", "mono", 10, FAINT, anchor="ra")

    # sparkline plot area backdrop
    PX0, PY0, PX1, PY1 = 56, 830, 664, 1024
    sd.line([PX0, PY1, PX1, PY1], fill=GRID, width=1)
    sd.line([PX0, (PY0 + PY1) // 2, PX1, (PY0 + PY1) // 2], fill=GRID, width=1)
    ymax = max(12.0, float(np.percentile(y_ms, 99)) * 1.12)

    def map_y(v):
        return PY1 - max(0.0, min(float(v), ymax)) / ymax * (PY1 - PY0)

    # full traces for the sparkline (static, faint) plus progressive bright overlay
    def pts(vals):
        n = len(vals)
        return [(PX0 + i * (PX1 - PX0) / (n - 1), map_y(v)) for i, v in enumerate(vals)]

    def draw_trace(dr, vals, col, upto=None, width=1, fill_rgb=None):
        v = vals if upto is None else vals[:upto + 1]
        p = pts(vals)[:len(v)]
        if len(p) < 2:
            return
        if fill_rgb is not None:
            dr.polygon(p + [(p[-1][0], PY1), (p[0][0], PY1)], fill=fill_rgb)
        dr.line(p, fill=col, width=width, joint="curve")

    # static faint guide of full trace + labels
    draw_trace(sd, y_ms, (44, 48, 55), width=1)
    draw_trace(sd, f_ms, (66, 56, 36), width=1)
    dtext(sd, PX0, PY0 - 18, f"raw wall clock · 0–{ymax:.0f} ms", "mono", 9.5, FAINT)
    # legend (top-right of plot)
    lx = PX1
    for lab, col in ((f"FoveaWHT v3 median {f_med:.2f} ms", ACCENT), (f"{yolo_name} median {y_med:.2f} ms", YOLO_COL)):
        lx -= tw(lab, "mono", 9.5)
        dtext(sd, lx, PY0 - 18, lab, "mono", 9.5, col)
        lx -= 20
        sd.line([lx, PY0 - 12, lx + 14, PY0 - 12], fill=col, width=2)
        lx -= 18
    # median hairlines
    sy = map_y(y_med)
    sf = map_y(f_med)
    sd.line([PX0, sy, PX1, sy], fill=(74, 78, 84), width=1)
    sd.line([PX0, sf, PX1, sf], fill=(116, 96, 58), width=1)

    ema = {"y": None, "f": None}
    still_idx = {int(round(float(s) * fps)): float(s) for s in args.stills.split(",") if s.strip()}
    poster_idx = int(round(args.poster_t * fps))
    log = []
    t_start = time.time()

    for i in range(n_frames):
        row = rows[i]
        t = i / fps
        live = frames[i].resize((PW, PH), Image.BILINEAR)

        img = static.copy()
        dr = ImageDraw.Draw(img)

        # panels
        for (ox, oy), is_yolo in ((LP, True), (RP, False)):
            img.paste(live, (ox, oy))
            dets = row["yolo"] if is_yolo else row["fovea"]
            draw_dets(img, dets, ox, oy, PW, PH, W, H, colored=not is_yolo, numbered=not is_yolo)
            ms = row["yolo_ms"] if is_yolo else row["fovea_ms"]
            key = "y" if is_yolo else "f"
            ema[key] = ms if ema[key] is None else 0.82 * ema[key] + 0.18 * ms
            col = YOLO_COL if is_yolo else ACCENT
            # top bar chips
            label = f"{yolo_name if is_yolo else 'FoveaWHT-UI v3'} · {len(dets)} dets"
            lw = tw(label, "mono", 10.5) + 16
            rrect(dr, [ox + 10, oy + 10, ox + 10 + lw, oy + 32], 4, fill=DARK, outline=BORDER)
            dtext(dr, ox + 18, oy + 14, label, "mono", 10.5, TEXT)
            val = f"{ema[key]:.2f} ms"
            vw = tw(val, "monob", 13) + 16
            rrect(dr, [ox + PW - 10 - vw, oy + 10, ox + PW - 10, oy + 32], 4, fill=DARK,
                  outline=(58, 48, 30) if not is_yolo else BORDER)
            dtext(dr, ox + PW - 18, oy + 13, val, "monob", 13, col, anchor="ra")
            dr.rectangle([ox, oy, ox + PW - 1, oy + PH - 1], outline=BORDER, width=1)
            # left accent tick on the panel caption
            dr.rectangle([ox, oy - 1, ox + 14, oy + 1], fill=col)

        # per-frame counts (col C)
        yc = {c: 0 for c in CLASSES}
        fc = {c: 0 for c in CLASSES}
        for d in row["yolo"]:
            yc[d["type"]] = yc.get(d["type"], 0) + 1
        for d in row["fovea"]:
            fc[d["type"]] = fc.get(d["type"], 0) + 1
        for k, c in enumerate(CLASSES):
            yy = 750 + k * 38
            dtext(dr, 1740, yy, str(yc[c]), "mono", 12, MUTED, anchor="ra")
            dtext(dr, 1864, yy, str(fc[c]), "mono", 12, TEXT, anchor="ra")
        dtext(dr, cx0, 984, f"frame {i:03d} · t = {t:5.2f} s", "mono", 10, MUTED)

        # progressive traces
        draw_trace(dr, y_ms, (96, 100, 108), upto=i, width=2)
        draw_trace(dr, f_ms, ACCENT, upto=i, width=2, fill_rgb=(31, 26, 17))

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
        if i % 90 == 0:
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
                    "trace = raw per-frame samples; faint static trace = full 450 frames). "
                    "Benchmark table parsed from results/*.json.",
        "log": log,
    }
    with open(outc.with_name(outc.stem + "_metrics.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("yolo", "fovea")}, indent=1))

    if args.gif and not args.no_encode:
        gif = outc.with_suffix(".gif")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(outc), "-vf",
               "fps=12,scale=1000:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];"
               "[s1][p]paletteuse=dither=bayer", str(gif)]
        subprocess.run(cmd, check=True)
        print("gif ->", gif)


if __name__ == "__main__":
    main()
