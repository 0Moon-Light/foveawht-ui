"""DOM-grounded synthetic UI dataset: JPEG screen -> RGB tensor + tile targets."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

try:
    import torchvision.io as _tvio
except Exception:  # pragma: no cover
    _tvio = None

from .model import UIv2Config
from .targets import build_targets

TARGET_KEYS = ("router", "valid", "cls", "box", "center", "click", "ui_mask", "any_mask",
               "ccenter", "cvalid", "cbox", "cclick")


def load_rgb(path) -> torch.Tensor:
    """Decode JPEG/PNG to float32 RGB [3,H,W] in [0,1] (libjpeg-turbo if available)."""
    if _tvio is not None:
        try:
            u8 = _tvio.decode_jpeg(_tvio.read_file(str(path)), mode="RGB")
            return u8.float().div_(255.0)
        except Exception:
            pass
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()


class SynthUIDataset(Dataset):
    def __init__(self, root: str | Path, split: str = "train", cfg: UIv2Config | None = None,
                 max_items: int | None = None):
        self.root = Path(root) / split
        self.cfg = cfg or UIv2Config()
        with open(self.root / "labels.jsonl") as f:
            self.records = [json.loads(line) for line in f if line.strip()]
        if max_items:
            self.records = self.records[:max_items]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i: int):
        rec = self.records[i]
        x = load_rgb(self.root / rec["file"])
        tg = build_targets(rec["boxes"], rec["height"], rec["width"], self.cfg)
        fields = {}
        for k in TARGET_KEYS:
            v = tg[k]
            dtype = torch.bool if v.dtype == np.bool_ else (
                torch.long if v.dtype == np.int64 else torch.float32
            )
            fields[k] = torch.from_numpy(v.copy()).to(dtype)
        meta = {
            "boxes": [
                {"type": b["type"], "box": [float(v) for v in b["box"]]}
                for b in rec["boxes"]
            ],
            "height": rec["height"],
            "width": rec["width"],
            "file": rec["file"],
            "layout": rec.get("layout", ""),
        }
        return {"image": x, "targets": fields, "meta": meta}


def collate_fn(items):
    images = torch.stack([it["image"] for it in items])
    targets = {
        k: torch.stack([it["targets"][k] for it in items]) for k in TARGET_KEYS
    }
    return {"images": images, "targets": targets, "metas": [it["meta"] for it in items]}
