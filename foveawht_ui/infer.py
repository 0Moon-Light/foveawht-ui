"""Model loading + single-image inference helpers."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .decode import decode, scale_detections
from .model import UIv2Config, build_model
from .targets import padded_hw


def load_model(weights: str | Path, stem_kernel: str = "auto", device: str = "cuda"):
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    cfg_d = dict(ck["cfg"])
    cfg_d["stem_kernel"] = stem_kernel
    cfg = UIv2Config(**cfg_d)
    model = build_model(cfg)
    model.load_state_dict(ck["model"])
    model.eval().to(device)
    return model, cfg, ck


def image_to_tensor(img: Image.Image, device: str | torch.device = "cuda") -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0).to(device)


@torch.no_grad()
def infer_image(model, img: Image.Image | torch.Tensor, score_thr: float = 0.30,
                device: str = "cuda"):
    """Return (pixel Set-of-Mark detections, raw model output, latency_s)."""
    if isinstance(img, Image.Image):
        x = image_to_tensor(img, device)
    else:
        x = img.to(device)
    if x.dim() == 3:
        x = x.unsqueeze(0)
    H, W = x.shape[-2], x.shape[-1]
    t0 = time.perf_counter()
    out = model(x)
    raw = decode(out, score_thr=score_thr)
    ph, pw = padded_hw(H, W)
    dets = scale_detections(raw[0], H, W, ph, pw, score_thr=0.0)
    if device != "cpu":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return dets, out, dt
