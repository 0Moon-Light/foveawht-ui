"""Temporal Delta-WHT cache for live screen streams.

Only 16x16 tiles whose content changed beyond `tau` are re-transformed and
re-projected; unchanged tiles reuse their cached WHT token features. The
backbone then runs on the refreshed (full) token grid so predictions stay
identical to a full recompute up to the stem's BF16 rounding.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .stem import pad_to_tile, wht_patches


class TemporalDeltaCache:
    def __init__(self, model, tau: float = 0.00025, tile: int = 16):
        self.model = model
        self.tau = tau
        self.tile = tile
        self.prev_x = None
        self.feat_grid = None
        self.last_out = None

    def reset(self):
        self.prev_x = None
        self.feat_grid = None
        self.last_out = None

    @torch.no_grad()
    def step(self, x: torch.Tensor, full: bool = False, reuse_if_unchanged: bool = False):
        """x: [1,3,H,W] float in [0,1]. Returns (out, info)."""
        m = self.model
        if x.shape[0] != 1:
            raise ValueError("TemporalDeltaCache supports batch size 1")
        tile = self.tile
        xp, _, (ph, pw) = pad_to_tile(x.float(), tile)
        ht, wt = ph // tile, pw // tile
        n_tiles = ht * wt
        tile_score = torch.ones((ht, wt), device=xp.device)
        cold = (
            full
            or self.prev_x is None
            or self.feat_grid is None
            or self.prev_x.shape != xp.shape
        )
        if cold:
            feats = m.stem_features(xp)
            grid = m.token_grid(feats)
            changed = torch.ones((ht, wt), dtype=torch.bool, device=xp.device)
            k = n_tiles
            out = None
        else:
            diff = (xp - self.prev_x).abs().mean(dim=1, keepdim=True)  # [1,1,ph,pw]
            score = F.avg_pool2d(diff, tile, stride=tile)  # [1,1,ht,wt]
            tile_score = score[0, 0]
            changed = tile_score > self.tau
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
                    "reused_output": True,
                }
                return self.last_out, info
            if k > 0:
                # [ht*wt, 3, 16, 16] patches; transform only the changed ones
                patches_all = (
                    xp.view(1, 3, ht, tile, wt, tile)
                    .permute(0, 2, 4, 1, 3, 5)
                    .reshape(n_tiles, 3, tile, tile)
                )
                patches = patches_all.index_select(0, idx)
                w = wht_patches(patches, kernel=self.model.cfg.stem_kernel)  # [K,768]
                new_vals = m.stem_norm(m.tok_proj(w))  # [K,D]
                flat = self.feat_grid.reshape(n_tiles, -1).clone()
                flat.index_copy_(0, idx, new_vals)
                grid = flat.view(1, ht, wt, -1)
            else:
                grid = self.feat_grid
            out = None

        out = m.forward_tokens(grid)
        self.prev_x = xp
        self.feat_grid = grid
        self.last_out = out
        info = {
            "active_tiles": k,
            "n_tiles": n_tiles,
            "active_frac": k / float(n_tiles),
            "changed_mask": changed,
            "tile_score": tile_score,
            "reused_output": False,
        }
        return out, info
