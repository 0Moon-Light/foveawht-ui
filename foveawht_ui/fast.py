"""Fast inference path: CUDA Graph around forward + 3x3 max-pool + fixed Top-K.

The graph emits one tiny tensor [1, 64+8, 10] (~2.9 KB); thresholds and the
class-aware IoU merge happen on the CPU in NumPy (`decode_candidates`).
"""
from __future__ import annotations

import torch

from .decode import decode_candidates, pool_topk, scale_detections
from .targets import padded_hw


class FastRunner:
    def __init__(self, model, k: int = 64, coarse_k: int = 8, use_graph: bool = True,
                 device: str = "cuda"):
        self.model = model
        self.k = k
        self.coarse_k = coarse_k
        self.use_graph = use_graph
        self.device = device
        self.graph = None
        self.static_x = None
        self.static_cand = None

    @torch.no_grad()
    def _pack(self, x):
        out = self.model(x)
        return pool_topk(out, k=self.k, coarse_k=self.coarse_k)

    @torch.no_grad()
    def capture(self, x: torch.Tensor):
        self.static_x = x.detach().clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = self._pack(self.static_x)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            self.static_cand = self._pack(self.static_x)
        torch.cuda.synchronize()
        self.graph = g
        return g

    @torch.no_grad()
    def candidates(self, x: torch.Tensor) -> torch.Tensor:
        if self.graph is not None:
            self.static_x.copy_(x)
            self.graph.replay()
            return self.static_cand
        return self._pack(x)

    @torch.no_grad()
    def infer(self, x: torch.Tensor, score_thr: float = 0.10, dedup_iou: float = 0.55,
              H: int | None = None, W: int | None = None):
        """Full path: candidates -> CPU threshold/NMS -> pixel Set-of-Mark."""
        H = int(x.shape[-2]) if H is None else int(H)
        W = int(x.shape[-1]) if W is None else int(W)
        cand = self.candidates(x)
        c0 = cand[0].detach().cpu().numpy()
        raw = decode_candidates(c0, score_thr=score_thr, dedup_iou=dedup_iou)
        ph, pw = padded_hw(H, W)
        dets = scale_detections(raw, H, W, ph, pw, score_thr=0.0)
        return dets, raw, cand
