#!/usr/bin/env python3
"""Export FoveaWHT-UI data (synthetic + optional real test) to YOLO format.

Classes are the same 5 UI classes in the same order as CLASSES:
  button, input, icon, text, card

Output layout:
  <out>/images/{train,val,real}/...jpg   (copied/hardlinked images)
  <out>/labels/{train,val,real}/...txt   (YOLO: cls cx cy w h, normalised)
  <out>/data.yaml                        train=images/train val=images/val [test=images/real]
  <out>/real.yaml                        val=images/real (for external test evaluation)

Usage:
  python synth/export_yolo.py --data data/synth --real-data data/real --out data/yolo
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

CLASSES = ("button", "input", "icon", "text", "card")
CLS_INDEX = {c: i for i, c in enumerate(CLASSES)}


def export_split(split_dir: Path, out: Path, dst_split: str, copy_mode: str = "copy"):
    src_labels = split_dir / "labels.jsonl"
    dst_img = out / "images" / dst_split
    dst_lbl = out / "labels" / dst_split
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)
    n_img = n_box = 0
    for line in src_labels.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        src_img = split_dir / rec["file"]
        name = Path(rec["file"]).name
        out_img = dst_img / name
        out_lbl = dst_lbl / (Path(name).stem + ".txt")
        if not out_img.exists():
            if copy_mode == "symlink":
                os.symlink(src_img.resolve(), out_img)
            elif copy_mode == "hardlink":
                try:
                    os.link(src_img, out_img)
                except OSError:
                    shutil.copy2(src_img, out_img)
            else:
                shutil.copy2(src_img, out_img)
        W, H = float(rec["width"]), float(rec["height"])
        lines = []
        for b in rec["boxes"]:
            typ = b["type"]
            if typ not in CLS_INDEX:
                continue
            x1, y1, x2, y2 = [float(v) for v in b["box"]]
            x1 = min(max(x1, 0.0), W)
            x2 = min(max(x2, 0.0), W)
            y1 = min(max(y1, 0.0), H)
            y2 = min(max(y2, 0.0), H)
            w = x2 - x1
            h = y2 - y1
            if w < 2 or h < 2:
                continue
            cx = (x1 + x2) * 0.5 / W
            cy = (y1 + y2) * 0.5 / H
            lines.append(f"{CLS_INDEX[typ]} {cx:.6f} {cy:.6f} {w/W:.6f} {h/H:.6f}")
        out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""))
        n_img += 1
        n_box += len(lines)
    print(f"  {dst_split}: {n_img} images, {n_box} boxes")
    return n_img, n_box


def write_yaml(path: Path, root: Path, train: str, val: str, test: str | None = None):
    lines = [f"path: {root.resolve()}", f"train: {train}", f"val: {val}"]
    if test:
        lines.append(f"test: {test}")
    lines.append(f"nc: {len(CLASSES)}")
    lines.append("names:")
    for i, c in enumerate(CLASSES):
        lines.append(f"  {i}: {c}")
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--real-data", default="data/real")
    ap.add_argument("--out", default="data/yolo")
    ap.add_argument("--copy-mode", default="copy", choices=["copy", "symlink", "hardlink"])
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()
    data = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.skip_train:
        export_split(data / "train", out, "train", args.copy_mode)
    export_split(data / "val", out, "val", args.copy_mode)
    real_ok = False
    if args.real_data:
        real_test = Path(args.real_data) / "test"
        if (real_test / "labels.jsonl").exists():
            export_split(real_test, out, "real", args.copy_mode)
            real_ok = True
    if not args.skip_train:
        write_yaml(out / "data.yaml", out, "images/train", "images/val",
                   "images/real" if real_ok else None)
    if real_ok:
        write_yaml(out / "real.yaml", out, "images/real", "images/real")
    print("saved", out)


if __name__ == "__main__":
    main()
