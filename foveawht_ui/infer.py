"""Model loading + single-image inference helpers."""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .decode import decode_candidates, pool_topk, scale_detections
from .model import UIv2Config, build_model
from .targets import padded_hw


def _resolve_precision(precision: str, device: str | torch.device) -> str:
    if precision != "auto":
        if precision not in ("fp32", "bf16"):
            raise ValueError(f"unknown precision {precision!r}")
        return precision
    try:
        dev = torch.device(device)
        if dev.type == "cuda" and torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(dev)
            return "bf16" if major >= 8 else "fp32"
    except Exception:
        pass
    return "fp32"


def load_model(weights: str | Path, stem_kernel: str = "auto", device: str = "cuda",
               precision: str = "fp32"):
    """Load checkpoint. precision: 'fp32' | 'bf16' | 'auto' (bf16 on sm_80+).

    In bf16 fast-inference mode the stem, router, blocks and attention run in
    bf16 (SDPA/FlashAttention), while the final norm + heads stay FP32 so box
    and click coordinates keep pixel precision.
    """
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    cfg_d = dict(ck["cfg"])
    cfg_d["stem_kernel"] = stem_kernel
    cfg = UIv2Config(**cfg_d)
    model = build_model(cfg)
    model.load_state_dict(ck["model"])
    model.eval().to(device)
    resolved = _resolve_precision(precision, device)
    if resolved == "bf16":
        model = copy.deepcopy(model).to(dtype=torch.bfloat16)
        # keep coordinate-sensitive final norm + heads in FP32
        model.norm.float()
        model.head.float()
        if getattr(model, "coarse_head", None) is not None:
            model.coarse_head.float()
    model._precision = resolved
    return model, cfg, ck


def image_to_tensor(img: Image.Image, device: str | torch.device = "cuda") -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0).to(device)


@torch.no_grad()
def infer_image(model, img: Image.Image | torch.Tensor, score_thr: float = 0.30,
                device: str = "cuda", dedup_iou: float = 0.55):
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
    cand = pool_topk(out)
    raw = decode_candidates(cand[0], score_thr=score_thr, dedup_iou=dedup_iou)
    ph, pw = padded_hw(H, W)
    dets = scale_detections(raw, H, W, ph, pw, score_thr=0.0)
    if device != "cpu":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return dets, out, dt
