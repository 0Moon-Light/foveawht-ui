"""Fused Spectral Stem: RGB -> YCoCg -> 16x16 block Walsh-Hadamard (WHT).

UI screens are made of axis-aligned rectangles, sharp edges and flat fills. A
16x16 tile of a flat background is constant -> only the WHT DC coefficient is
non-zero; text / icons / borders put energy into the AC coefficients. The
orthonormal 16x16 Sylvester Hadamard matrix has entries +-1/4 and is
symmetric, so the 2D block transform is `Y = H16 @ X @ H16` -- two 16x16
tensor-core dots per color channel. The Triton path runs BF16 inputs with FP32
accumulation; the whole 3-channel RGB->YCoCg->WHT stem is one kernel launch
and has no learnable parameters.

Output layout (contiguous):
    [B, Ht, Wt, 768]   with channel c in [0(Y), 1(Co), 2(Cg)]
    and frequency index c*256 + u*16 + v, u/v the 16 sequency row/col bins.
"""
import math
from functools import lru_cache

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False


def _hadamard(n: int) -> torch.Tensor:
    h = torch.tensor([[1.0]])
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(n)


@lru_cache(maxsize=8)
def hadamard_cpu(n: int) -> torch.Tensor:
    return _hadamard(n).contiguous()


@lru_cache(maxsize=8)
def hadamard16(device) -> torch.Tensor:
    """Cached 16x16 orthonormal Hadamard on `device` (safe inside CUDA graphs)."""
    return hadamard_cpu(16).to(device=torch.device(device), dtype=torch.float32)


def pad_to_tile(x: torch.Tensor, tile: int = 16):
    """Replicate-pad H,W to multiples of `tile`. Returns padded, orig_hw, padded_hw."""
    h, w = x.shape[-2:]
    ph = (tile - h % tile) % tile
    pw = (tile - w % tile) % tile
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    return x, (h, w), (x.shape[-2], x.shape[-1])


def rgb_to_ycocg(x: torch.Tensor) -> torch.Tensor:
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = 0.25 * r + 0.5 * g + 0.25 * b
    co = 0.5 * r - 0.5 * b
    cg = -0.25 * r + 0.5 * g - 0.25 * b
    return torch.cat([y, co, cg], dim=1)


def wht_patches_torch(x_patches: torch.Tensor) -> torch.Tensor:
    """[K, 3, 16, 16] RGB [0,1] patches -> [K, 768] WHT features."""
    h = hadamard16(x_patches.device)
    yc = rgb_to_ycocg(x_patches.float())
    # H symmetric: H @ X @ H^T == H @ X @ H
    w = torch.matmul(torch.matmul(h, yc), h)
    return w.reshape(x_patches.shape[0], 3, 256).reshape(x_patches.shape[0], 768)


def spectral_stem_torch(x: torch.Tensor, out_dtype=torch.float32) -> torch.Tensor:
    """FP32 reference (same math as the Triton kernel). Returns [B, Ht, Wt, 768]."""
    xp, _, (hp, wp) = pad_to_tile(x.float(), 16)
    b = xp.shape[0]
    ht, wt = hp // 16, wp // 16
    h = hadamard16(xp.device)
    yc = rgb_to_ycocg(xp)
    # [B,3,Ht,16,Wt,16] -> [B,Ht,Wt,3,16,16]
    t = yc.view(b, 3, ht, 16, wt, 16).permute(0, 2, 4, 1, 3, 5).contiguous()
    t = t.view(b * ht * wt * 3, 16, 16)
    w = torch.matmul(torch.matmul(h, t), h)  # H @ X @ H (H symmetric)
    w = w.view(b, ht, wt, 3 * 256)
    return w.to(out_dtype)


if HAS_TRITON:

    @triton.jit
    def _spectral_stem_kernel(
        x_ptr,
        h_ptr,
        o_ptr,
        IH: tl.constexpr,
        IW: tl.constexpr,
        HT: tl.constexpr,
        WT: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        # one program = one (batch, tile, channel) -> coalesced 256-coeff row
        pid = tl.program_id(0)
        c = pid % 3
        t = pid // 3
        ntiles = HT * WT
        b = t // ntiles
        tt = t % ntiles
        ti = tt // WT
        tj = tt % WT
        offs = tl.arange(0, 16)
        rows = ti * 16 + offs[:, None]
        cols = tj * 16 + offs[None, :]
        base = b * 3 * IH * IW
        p = x_ptr + base + rows * IW + cols
        r = tl.load(p).to(tl.float32)
        g = tl.load(p + IH * IW).to(tl.float32)
        bl = tl.load(p + 2 * IH * IW).to(tl.float32)
        if c == 0:
            val = 0.25 * r + 0.5 * g + 0.25 * bl
        elif c == 1:
            val = 0.5 * r - 0.5 * bl
        else:
            val = -0.25 * r + 0.5 * g - 0.25 * bl
        h = tl.load(h_ptr + offs[:, None] * 16 + offs[None, :])
        vb = val.to(tl.bfloat16)
        hb = h.to(tl.bfloat16)
        # 2D orthonormal WHT: H @ X @ H (H symmetric), BF16 inputs / FP32 acc
        tmp = tl.dot(hb, vb, out_dtype=tl.float32).to(tl.bfloat16)
        out = tl.dot(tmp, hb, out_dtype=tl.float32)
        op = o_ptr + (t * 768 + c * 256) + offs[:, None] * 16 + offs[None, :]
        if OUT_BF16:
            tl.store(op, out.to(tl.bfloat16))
        else:
            tl.store(op, out)

    @triton.jit
    def _wht_patches_kernel(
        x_ptr,
        h_ptr,
        o_ptr,
        NT: tl.constexpr,
    ):
        # x: [K, 3, 16, 16] contiguous rgb patches, o: [K, 768]
        pid = tl.program_id(0)
        c = pid % 3
        k = pid // 3
        offs = tl.arange(0, 16)
        # patches are raw RGB; convert per channel selection in-kernel
        r = tl.load(x_ptr + k * 768 + 0 * 256 + offs[:, None] * 16 + offs[None, :]).to(tl.float32)
        g = tl.load(x_ptr + k * 768 + 1 * 256 + offs[:, None] * 16 + offs[None, :]).to(tl.float32)
        bl = tl.load(x_ptr + k * 768 + 2 * 256 + offs[:, None] * 16 + offs[None, :]).to(tl.float32)
        if c == 0:
            val = 0.25 * r + 0.5 * g + 0.25 * bl
        elif c == 1:
            val = 0.5 * r - 0.5 * bl
        else:
            val = -0.25 * r + 0.5 * g - 0.25 * bl
        h = tl.load(h_ptr + offs[:, None] * 16 + offs[None, :])
        vb = val.to(tl.bfloat16)
        hb = h.to(tl.bfloat16)
        tmp = tl.dot(hb, vb, out_dtype=tl.float32).to(tl.bfloat16)
        out = tl.dot(tmp, hb, out_dtype=tl.float32)
        tl.store(o_ptr + k * 768 + c * 256 + offs[:, None] * 16 + offs[None, :], out)


def triton_bf16_supported(device=None) -> bool:
    if not (HAS_TRITON and torch.cuda.is_available()):
        return False
    dev = torch.device(device or "cuda")
    if dev.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(dev)
    return major >= 8  # BF16 tl.dot tensor cores (Ampere/Hopper/Blackwell)


def spectral_stem_triton(x: torch.Tensor, out_dtype=torch.float32) -> torch.Tensor:
    xp, _, (hp, wp) = pad_to_tile(x.float().contiguous(), 16)
    b = xp.shape[0]
    ht, wt = hp // 16, wp // 16
    out_dt = torch.bfloat16 if out_dtype == torch.bfloat16 else torch.float32
    out = torch.empty((b, ht, wt, 768), device=xp.device, dtype=out_dt)
    h = hadamard16(xp.device)
    grid = (b * ht * wt * 3,)
    _spectral_stem_kernel[grid](
        xp, h, out, IH=hp, IW=wp, HT=ht, WT=wt,
        OUT_BF16=(out_dt == torch.bfloat16), num_warps=1, num_stages=1,
    )
    return out


def wht_patches(x_patches: torch.Tensor, kernel: str = "auto") -> torch.Tensor:
    """Batched WHT for only the changed tiles: [K, 768]. Falls back to torch."""
    if kernel == "auto":
        kernel = "triton" if triton_bf16_supported(x_patches.device) else "torch"
    if kernel == "triton":
        if not triton_bf16_supported(x_patches.device):
            raise RuntimeError("Triton BF16 WHT needs CUDA sm80+")
        k = x_patches.shape[0]
        p = x_patches.float().contiguous()
        out = torch.empty((k, 768), device=p.device, dtype=torch.float32)
        h = hadamard16(p.device)
        if k > 0:
            _wht_patches_kernel[(k * 3,)](p, h, out, NT=k, num_warps=1, num_stages=1)
        return out
    return wht_patches_torch(x_patches)


def spectral_stem(x: torch.Tensor, kernel: str = "auto", out_dtype=torch.float32) -> torch.Tensor:
    """Fused RGB -> YCoCg -> 16x16 WHT. kernel: 'auto' | 'triton' | 'torch'."""
    if kernel == "auto":
        kernel = "triton" if triton_bf16_supported(x.device) else "torch"
    if kernel == "triton":
        if not triton_bf16_supported(x.device):
            raise RuntimeError("Triton BF16 stem needs CUDA sm80+ (use kernel='torch' here)")
        return spectral_stem_triton(x, out_dtype=out_dtype)
    return spectral_stem_torch(x, out_dtype=out_dtype)
