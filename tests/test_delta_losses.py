import torch

from foveawht_ui.delta import TemporalDeltaCache
from foveawht_ui.losses import compute_losses, giou_loss, ltrb_to_xyxy
from foveawht_ui.model import UIv2Config, build_model
from foveawht_ui.targets import build_targets


def tiny_cfg():
    return UIv2Config(dim=64, depth=2, heads=4, route_budget=16, route_frac=0.2, periph=8,
                      stem_kernel="torch")


def test_giou_identical_and_disjoint():
    a = torch.tensor([[0.1, 0.1, 0.3, 0.4], [0.2, 0.2, 0.4, 0.4]])
    loss = giou_loss(a, a)
    assert torch.allclose(loss, torch.zeros(2), atol=1e-5)
    b = torch.tensor([[0.7, 0.7, 0.9, 0.9]])
    l = giou_loss(a[:1], b)
    assert l.item() > 0.9  # disjoint boxes -> ~2
    xy = ltrb_to_xyxy(torch.tensor([[0.1, 0.2, 0.1, 0.2]]), torch.tensor([0.5]), torch.tensor([0.5]))
    assert torch.allclose(xy, torch.tensor([[0.4, 0.3, 0.6, 0.7]]), atol=1e-6)


def test_losses_finite_and_backward():
    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = build_model(cfg).train()
    x = torch.rand(2, 3, 112, 128)
    out = model(x)
    tg_np = [build_targets(
        [{"type": "button", "box": [20, 20, 70, 50], "click": [45, 35]},
         {"type": "input", "box": [60, 60, 120, 86], "click": [90, 73]}], 112, 128, cfg
    ) for _ in range(2)]
    targets = {}
    for k in ("router", "valid", "cls", "box", "center", "click"):
        v = torch.stack([torch.from_numpy(t[k].copy()) for t in tg_np])
        if v.dtype == torch.bool:
            pass
        elif k in ("cls",):
            v = v.long()
        else:
            v = v.float()
        targets[k] = v
    loss, stats = compute_losses(out, targets, cfg)
    assert torch.isfinite(loss)
    loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    assert 0.0 <= float(stats["pos_rate"]) <= 1.0


def test_temporal_delta_cache_matches_full_recompute():
    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = build_model(cfg).eval()
    H, W = 112, 128
    x = torch.rand(1, 3, H, W)
    cache = TemporalDeltaCache(model, tau=0.002)
    out0, info0 = cache.step(x, full=False)
    assert info0["active_tiles"] == info0["n_tiles"]  # first frame cold
    # change only a small patch (2x2 tiles) in frame 2
    x2 = x.clone()
    x2[:, :, 20:50, 20:60] = torch.rand(1, 3, 30, 40) * 0.8
    out1, info1 = cache.step(x2, full=False)
    assert 0 < info1["active_tiles"] < info1["n_tiles"]
    with torch.no_grad():
        ref = model(x2)
    for k in ("center", "box", "cls", "click"):
        assert torch.allclose(out1[k], ref[k], atol=1e-4, rtol=1e-4), k
    assert torch.allclose(cache.feat_grid, model.token_grid(model.stem_features(x2)), atol=1e-4)
    # identical next frame with reuse -> zero active tiles, cached output reused
    out2, info2 = cache.step(x2, full=False, reuse_if_unchanged=True)
    assert info2["active_tiles"] == 0 and info2["reused_output"] is True
    assert out2 is out1
    # full=True forces recompute
    out3, info3 = cache.step(x2, full=True)
    assert info3["active_tiles"] == info3["n_tiles"]
