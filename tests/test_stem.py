import torch

from foveawht_ui.stem import (
    pad_to_tile,
    spectral_stem,
    spectral_stem_torch,
    triton_bf16_supported,
    wht_patches_torch,
)
from foveawht_ui.stem import hadamard_cpu


def test_hadamard_orthonormal():
    h = hadamard_cpu(16)
    assert h.shape == (16, 16)
    assert torch.allclose(h @ h.T, torch.eye(16), atol=1e-5)


def test_stem_torch_shape_and_padding():
    x = torch.rand(2, 3, 70, 100)
    y = spectral_stem_torch(x)
    # pad 70 -> 80 (5 tiles), 100 -> 112 (7 tiles)
    assert y.shape == (2, 5,7, 768)
    y2 = spectral_stem(x, kernel="torch")
    assert torch.equal(y, y2)


def test_stem_constant_tile_is_dc_only():
    # A flat tile is constant -> YCoCg constant -> WHT energy only at (0,0)
    x = torch.tensor([0.6, 0.3, 0.2]).view(1, 3, 1, 1).expand(1, 3, 16, 16).clone()
    y = spectral_stem_torch(x)[0, 0, 0].view(3, 16, 16)
    ac = y.clone()
    ac[:, 0, 0] = 0
    assert ac.abs().max() < 1e-5
    assert y[:, 0, 0].abs().min() > 0.05  # DC non-zero for Y, Co, Cg


def test_patch_wht_matches_full_stem():
    x = torch.rand(1, 3, 64, 48)
    full = spectral_stem_torch(x)  # [1,4,3,768]
    # extract 16x16 tiles in the same (row-major tile, channel) order as the stem
    p = x.view(1, 3, 4, 16, 3, 16).permute(0, 2, 4, 1, 3, 5).reshape(12, 3, 16, 16)
    pw = wht_patches_torch(p).view(1, 4, 3, 768)
    assert torch.allclose(full, pw, atol=1e-4)


def test_triton_stem_parity_when_available():
    if not (torch.cuda.is_available() and triton_bf16_supported("cuda")):
        return
    torch.manual_seed(0)
    x = torch.rand(1, 3, 540, 960, device="cuda")
    a = spectral_stem_torch(x)
    b = spectral_stem(x, kernel="triton")
    diff = (a - b).abs()
    # BF16 inputs + FP32 accumulation: relative L2 error ~2e-3 on random noise
    rel = float(diff.norm() / a.norm())
    assert rel < 5e-3, rel
    assert diff.mean() < 2e-3
