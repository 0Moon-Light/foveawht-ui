"""FoveaWHT-UI v2: spectral UI backbone with supervised foveal routing.

Pipeline (one image -> Set-of-Mark tokens):
  RGB [B,3,H,W]
    -> Fused Spectral Stem (RGB->YCoCg->16x16 block WHT, 768-d per tile)
    -> linear token projection + LayerNorm
    -> supervised saliency router (per-tile MLP) -> hard top-M tokens * gate
       + 8x8 pooled periphery tokens (64) for global layout
    -> L transformer blocks: 2D normalized RoPE attention + Shifted Sequency
       Gating (16-channel block WHT, learnable diagonal gate + sequency roll)
       + MLP
    -> anchor-free / NMS-free head on the M foveal tokens:
       centerness logit, (l,t,r,b), UI class, safe-click (dx,dy)

All box / click coordinates are normalised to the padded canvas [0,1].
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .stem import hadamard_cpu, spectral_stem

CLASSES = ("button", "input", "icon", "text", "card")


@dataclass
class UIv2Config:
    dim: int = 256
    depth: int = 4
    heads: int = 8
    mlp_ratio: int = 2
    route_budget: int = 512
    route_frac: float = 0.20
    periph: int = 8  # 8x8 = 64 periphery tokens
    gate_chunk: int = 16
    center_sigma: float = 0.75  # Gaussian centredness width in 16px tiles
    num_classes: int = len(CLASSES)
    stem_kernel: str = "auto"  # auto | triton | torch
    rope_cycles: float = 64.0  # highest RoPE frequency in cycles per screen


def route_count(cfg: UIv2Config, n_tiles: int) -> int:
    return min(cfg.route_budget, max(1, int(math.ceil(cfg.route_frac * n_tiles))))


def _rope_cache(coords: torch.Tensor, head_dim: int, max_cycles: float):
    """Axial 2D RoPE angles for normalised coords [B,N,2] in [0,1]^2.

    head_dim split into x-half and y-half; each half is split into even/odd
    rotation pairs. Frequencies are fixed in cycles-per-screen so the same
    weights work at 1080p, 2K, ultrawide or portrait without resizing.
    """
    half = head_dim // 2
    inv = head_dim // 4  # number of rotation pairs per axis
    cycles = torch.exp(torch.linspace(0.0, math.log(max_cycles), inv, device=coords.device))
    ang = 2.0 * math.pi * cycles  # [inv]
    ax = coords[..., 0:1] * ang  # [B,N,inv]
    ay = coords[..., 1:2] * ang
    return ax.cos(), ax.sin(), ay.cos(), ay.sin()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B,H,N,d2] with d2 even, cos/sin: [B,N,d2/2] -> broadcast [B,1,N,d2/2]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[:, None], sin[:, None]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


def apply_rope_2d(q: torch.Tensor, k: torch.Tensor, coords: torch.Tensor, max_cycles: float):
    # q,k [B,H,N,hd]; rotate first hd/2 dims with x, second hd/2 with y
    hd = q.shape[-1]
    half = hd // 2
    cx, sx, cy, sy = _rope_cache(coords, hd, max_cycles)
    qx = _rotate(q[..., :half], cx, sx)
    qy = _rotate(q[..., half:], cy, sy)
    kx = _rotate(k[..., :half], cx, sx)
    ky = _rotate(k[..., half:], cy, sy)
    return torch.cat([qx, qy], dim=-1), torch.cat([kx, ky], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: UIv2Config):
        super().__init__()
        self.dim, self.heads = cfg.dim, cfg.heads
        self.hd = cfg.dim // cfg.heads
        assert self.hd % 4 == 0, "head_dim must be divisible by 4 for 2D RoPE"
        self.max_cycles = cfg.rope_cycles
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim)
        self.proj = nn.Linear(cfg.dim, cfg.dim)

    def forward(self, x, coords):
        b, n, d = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = apply_rope_2d(q, k, coords, self.max_cycles)
        att = (q @ k.transpose(-2, -1)) * (self.hd ** -0.5)
        att = att.softmax(dim=-1)
        out = (att @ v).transpose(1, 2).reshape(b, n, d)
        return self.proj(out)


class ShiftedSequencyGate(nn.Module):
    """Per-token gate in the 16-channel Walsh-Hadamard sequency domain.

        s = WHT16(x)                      (16-channel chunks)
        z = WHT16(roll(s, shift) * (gamma + sigmoid(Wg x)))   + residual

    `roll` cycles the 16 sequency bins by a per-layer offset so successive
    layers gate different sequency alignments ("shifted"). WHT is a fixed
    orthonormal buffer: no extra parameters besides the gate and gamma.
    """

    def __init__(self, dim: int, chunk: int = 16, shift: int = 1):
        super().__init__()
        assert dim % chunk == 0
        self.chunk = chunk
        self.shift = shift % chunk
        self.register_buffer("H", hadamard_cpu(chunk).float(), persistent=False)
        self.gamma = nn.Parameter(torch.zeros(dim) + 0.5)
        self.wg = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, d = x.shape
        c = d // self.chunk
        h = self.H.to(x.dtype)
        xb = x.view(b, n, c, self.chunk)
        s = xb @ h  # WHT along chunk (H symmetric)
        if self.shift:
            s = torch.roll(s, shifts=self.shift, dims=-1)
        g = self.gamma.view(1, 1, c, self.chunk) + torch.sigmoid(self.wg(x)).view(b, n, c, self.chunk)
        z = (s * g) @ h  # inverse WHT (H symmetric, orthonormal)
        return z.reshape(b, n, d)


class Block(nn.Module):
    def __init__(self, cfg: UIv2Config, layer_idx: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.dim)
        self.attn = Attention(cfg)
        self.norm2 = nn.LayerNorm(cfg.dim)
        self.gate = ShiftedSequencyGate(cfg.dim, cfg.gate_chunk, shift=(1 + 3 * layer_idx) % cfg.gate_chunk)
        self.norm3 = nn.LayerNorm(cfg.dim)
        hidden = cfg.dim * cfg.mlp_ratio
        self.ffn = nn.Sequential(
            nn.Linear(cfg.dim, hidden), nn.GELU(), nn.Linear(hidden, cfg.dim)
        )

    def forward(self, x, coords):
        x = x + self.attn(self.norm1(x), coords)
        x = x + self.gate(self.norm2(x))
        x = x + self.ffn(self.norm3(x))
        return x


class UIHead(nn.Module):
    def __init__(self, cfg: UIv2Config):
        super().__init__()
        self.norm = nn.LayerNorm(cfg.dim)
        self.mlp = nn.Sequential(nn.Linear(cfg.dim, cfg.dim), nn.GELU())
        self.center = nn.Linear(cfg.dim, 1)
        self.box = nn.Linear(cfg.dim, 4)
        self.cls = nn.Linear(cfg.dim, cfg.num_classes)
        self.click = nn.Linear(cfg.dim, 2)
        # softplus^-1(0.02) so initial boxes are small but valid
        nn.init.constant_(self.box.bias, math.log(math.expm1(0.02)))
        nn.init.zeros_(self.click.weight)
        nn.init.zeros_(self.click.bias)

    def forward(self, x):
        h = self.mlp(self.norm(x))
        return {
            "center": self.center(h).squeeze(-1),
            "box": F.softplus(self.box(h)),
            "cls": self.cls(h),
            "click": self.click(h),
        }


class FoveaWHTUI(nn.Module):
    def __init__(self, cfg: UIv2Config | None = None):
        super().__init__()
        self.cfg = cfg or UIv2Config()
        c = self.cfg
        self.tok_proj = nn.Linear(768, c.dim)
        self.stem_norm = nn.LayerNorm(c.dim)
        self.router = nn.Sequential(
            nn.Linear(c.dim, c.dim // 2), nn.GELU(), nn.Linear(c.dim // 2, 1)
        )
        self.periph_proj = nn.Linear(c.dim, c.dim)
        self.blocks = nn.ModuleList([Block(c, i) for i in range(c.depth)])
        self.norm = nn.LayerNorm(c.dim)
        self.head = UIHead(c)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None and m.bias.abs().sum() == 0:
                    pass  # keep explicit zero inits (click, box bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.constant_(self.head.box.bias, math.log(math.expm1(0.02)))
        nn.init.zeros_(self.head.click.weight)
        nn.init.zeros_(self.head.click.bias)
        # router is a single sigmoid output: bias init near logit(0.05)
        nn.init.constant_(self.router[-1].bias, -2.5)

    # ------------------------------------------------------------------ stem
    def stem_features(self, x: torch.Tensor) -> torch.Tensor:
        return spectral_stem(x, kernel=self.cfg.stem_kernel)  # [B,Ht,Wt,768]

    def token_grid(self, feats: torch.Tensor) -> torch.Tensor:
        return self.stem_norm(self.tok_proj(feats))  # [B,Ht,Wt,D]

    # ------------------------------------------------------------ backbone
    def forward_tokens(self, feat_grid: torch.Tensor):
        """feat_grid [B,Ht,Wt,D] -> outputs for the foveal (routed) tokens."""
        c = self.cfg
        b, ht, wt, d = feat_grid.shape
        n = ht * wt
        flat = feat_grid.reshape(b, n, d)
        logits = self.router(flat).squeeze(-1)  # [B,N]
        m = route_count(c, n)
        scores = torch.sigmoid(logits)
        idx = torch.topk(logits, m, dim=1).indices  # [B,M] hard top-M
        sel = flat.gather(1, idx.unsqueeze(-1).expand(-1, -1, d))
        gate = scores.gather(1, idx).unsqueeze(-1)
        sel = sel * gate

        # normalised 2D coordinates (x/W, y/H) in [0,1]
        rows = idx // wt
        cols = idx % wt
        gx = (cols.to(feat_grid.dtype) + 0.5) / wt
        gy = (rows.to(feat_grid.dtype) + 0.5) / ht
        sel_coords = torch.stack([gx, gy], dim=-1)  # [B,M,2]

        # periphery: fixed 8x8 average-pooled layout tokens from the full grid
        p = c.periph
        pg = F.adaptive_avg_pool2d(feat_grid.permute(0, 3, 1, 2), (p, p))  # [B,D,p,p]
        per = self.periph_proj(pg.flatten(2).transpose(1, 2))  # [B,64,D]
        py = (torch.arange(p, device=feat_grid.device, dtype=feat_grid.dtype) + 0.5) / p
        pxx, pyy = torch.meshgrid(py, py, indexing="xy")  # x,y
        pcoords = torch.stack([pxx.flatten(), pyy.flatten()], dim=-1)
        pcoords = pcoords.unsqueeze(0).expand(b, -1, -1)
        coords = torch.cat([sel_coords, pcoords], dim=1)
        tokens = torch.cat([sel, per], dim=1)

        for blk in self.blocks:
            tokens = blk(tokens, coords)
        tokens = self.norm(tokens)
        out = self.head(tokens[:, :m])  # head only on foveal tokens
        out.update(
            router_logits=logits,
            sel_idx=idx,
            sel_coords=sel_coords,
            sel_gate=gate.squeeze(-1),
            n_tiles=n,
            m=m,
            grid=(ht, wt),
        )
        return out

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        feats = self.stem_features(x)
        grid = self.token_grid(feats)
        out = self.forward_tokens(grid)
        if return_aux:
            out["feat_grid"] = grid
        return out

    def forward_from_stem(self, feats: torch.Tensor, return_aux: bool = False):
        grid = self.token_grid(feats)
        out = self.forward_tokens(grid)
        if return_aux:
            out["feat_grid"] = grid
        return out


def build_model(cfg: UIv2Config | None = None) -> FoveaWHTUI:
    return FoveaWHTUI(cfg)
