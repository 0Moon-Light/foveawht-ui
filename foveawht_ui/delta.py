"""Temporal Delta-WHT cache + frame gate for live screen streams.

Stem-level delta: only 16x16 tiles whose mean abs pixel change exceeds `tau`
OR whose max pixel change exceeds `tau_max` (default 0.02, catches a cursor
edge covering a few pixels of a tile) are re-transformed and re-projected;
unchanged tiles reuse cached 768-d WHT features. The backbone always runs on the refreshed token grid so outputs are
identical to a full recompute up to the stem's BF16 rounding.

Frame gate (optional, for edge / weak GPUs): when the changed-tile fraction is
below `gate_frac` (default 0.2% of the screen, e.g. cursor movement or a small
hover) the backbone/head are skipped and the previous frame's output is
reused; caches are still refreshed so the next non-gated frame catches up.
On sm_80+ with the 0.27 ms Triton stem the gate is off by default; the CLI
surfaces `--delta` / `--frame-gate` as explicit flags.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .stem import pad_to_tile, wht_patches


class TemporalDeltaCache:
    def __init__(self, model, tau: float = 0.00025, tile: int = 16,
                 frame_gate: bool = False, gate_frac: float = 0.002,
                 tau_max: float = 0.02):
        self.model = model
        self.tau = tau
        self.tau_max = tau_max
        self.tile = tile
        self.frame_gate = frame_gate
        self.gate_frac = gate_frac
        self.prev_x = None
        self.feat_grid = None      # [1,Ht,Wt,D] token-grid input to backbone
        self.raw_feats = None      # [1,Ht,Wt,768] stem features for the spatial router
        self.last_out = None
        self.last_info = None

    def reset(self):
        self.prev_x = None
        self.feat_grid = None
        self.raw_feats = None
        self.last_out = None
        self.last_info = None

    @torch.no_grad()
    def step(self, x: torch.Tensor, full: bool = False, reuse_if_unchanged: bool = False,
             frame_gate: bool | None = None):
        """x: [1,3,H,W] float in [0,1]. Returns (out, info)."""
        m = self.model
        gate = self.frame_gate if frame_gate is None else bool(frame_gate)
        if x.shape[0] != 1:
            raise ValueError("TemporalDeltaCache supports batch size 1")
        tile = self.tile
        xp, _, (ph, pw) = pad_to_tile(x.float(), tile)
        ht, wt = ph // tile, pw // tile
        n_tiles = ht * wt
        tile_score = torch.ones((ht, wt), device=xp.device)
        tile_max = torch.ones((ht, wt), device=xp.device)
        cold = (
            full
            or self.prev_x is None
            or self.feat_grid is None
            or self.raw_feats is None
            or self.prev_x.shape != xp.shape
        )
        dtype = m.tok_proj.weight.dtype
        gate_hit = False
        if cold:
            raw = m.stem_features(xp)
            grid = m.token_grid(raw)
            changed = torch.ones((ht, wt), dtype=torch.bool, device=xp.device)
            k = n_tiles
        else:
            adiff = (xp - self.prev_x).abs()
            diff = adiff.mean(dim=1, keepdim=True)  # [1,1,ph,pw]
            score = F.avg_pool2d(diff, tile, stride=tile)  # [1,1,ht,wt]
            # max pixel change per tile: a 16x16 mean alone misses a small
            # high-contrast change (e.g. a cursor edge touches <5% of the tile)
            tmax = F.max_pool2d(adiff.amax(dim=1, keepdim=True), tile, stride=tile)
            tile_score = score[0, 0]
            tile_max = tmax[0, 0]
            changed = (tile_score > self.tau) | (tile_max > self.tau_max)
            idx = changed.flatten().nonzero(as_tuple=False).squeeze(-1)
            k = int(idx.numel())
            if k == 0 and reuse_if_unchanged and self.last_out is not None:
                self.prev_x = xp
                info = {
                    "active_tiles": 0,
                    "n_tiles": n_tiles,
                    "active_frac": 0.0,
                    "changed_mask": changed,
                    "tile_score": tile_score,
                    "tile_max": tile_max,
                    "reused_output": True,
                    "gated": False,
                    "cold": False,
                }
                self.last_info = info
                return self.last_out, info
            if k > 0:
                # [ht*wt, 3, 16, 16] patches; transform only the changed ones
                patches_all = (
                    xp.view(1, 3, ht, tile, wt, tile)
                    .permute(0, 2, 4, 1, 3, 5)
                    .reshape(n_tiles, 3, tile, tile)
                )
                patches = patches_all.index_select(0, idx)
                w = wht_patches(patches, kernel=self.model.cfg.stem_kernel).to(dtype)  # [K,768]
                new_vals = m.stem_norm(m.tok_proj(w))  # [K,D]
                flat = self.feat_grid.reshape(n_tiles, -1).clone()
                flat.index_copy_(0, idx, new_vals)
                grid = flat.view(1, ht, wt, -1)
                raw_flat = self.raw_feats.reshape(n_tiles, -1).clone()
                raw_flat.index_copy_(0, idx, w)
                raw = raw_flat.view(1, ht, wt, -1)
            else:
                grid = self.feat_grid
                raw = self.raw_feats

        # ---- frame gate: tiny local change -> refresh caches, reuse last output
        if gate and self.last_out is not None and (k / float(n_tiles)) <= self.gate_frac:
            gate_hit = True
            self.prev_x = xp
            self.feat_grid = grid
            self.raw_feats = raw
            out = self.last_out
            info = {
                "active_tiles": k,
                "n_tiles": n_tiles,
                "active_frac": k / float(n_tiles),
                "changed_mask": changed,
                "tile_score": tile_score,
                "tile_max": tile_max,
                "reused_output": True,
                "gated": True,
                "cold": False,
            }
            self.last_info = info
            return out, info

        out = m.forward_tokens(grid, raw_feats=raw)
        self.prev_x = xp
        self.feat_grid = grid
        self.raw_feats = raw
        self.last_out = out
        info = {
            "active_tiles": k,
            "n_tiles": n_tiles,
            "active_frac": k / float(n_tiles),
            "changed_mask": changed,
            "tile_score": tile_score,
            "tile_max": tile_max,
            "reused_output": False,
            "gated": False,
            "cold": cold,
        }
        self.last_info = info
        return out, info
