import math

import numpy as np
import torch

from foveawht_ui.decode import decode, decode_candidates, pool_topk
from foveawht_ui.delta import TemporalDeltaCache
from foveawht_ui.losses import compute_losses, router_losses, sigmoid_focal_bce
from foveawht_ui.model import CLASSES, UIv2Config, build_model, route_count
from foveawht_ui.targets import build_targets


def tiny_cfg(**kw):
    d = dict(dim=64, depth=2, heads=4, route_budget=16, route_frac=0.2, periph=8,
             stem_kernel="torch")
    d.update(kw)
    return UIv2Config(**d)


def test_pool_topk_matches_eager_decode():
    torch.manual_seed(0)
    cfg = tiny_cfg(coarse_head=True)
    model = build_model(cfg).eval()
    x = torch.rand(2, 3, 112, 128)
    with torch.no_grad():
        out = model(x)
    k = route_count(cfg, 56)
    assert k <= 64
    cand = pool_topk(out, k=64, coarse_k=8)
    assert cand.shape == (2, min(64, 56) + 8, 10)
    assert torch.isfinite(cand).all()
    assert (cand[..., 0] >= 0).all() and (cand[..., 0] <= 1).all()

    # same candidates -> same CPU detections as eager decode
    eager = decode(out, score_thr=0.1, dedup_iou=0.55)
    fast = [decode_candidates(cand[i].detach().cpu().numpy(), score_thr=0.1, dedup_iou=0.55)
            for i in range(2)]
    for a, b in zip(eager, fast):
        assert len(a) == len(b)
        sig_a = sorted((d["type"], round(d["center"], 5), tuple(round(v, 4) for v in d["box_norm"])) for d in a)
        sig_b = sorted((d["type"], round(d["center"], 5), tuple(round(v, 4) for v in d["box_norm"])) for d in b)
        if sig_a != sig_b:
            raise AssertionError(f"mismatch {len(sig_a)} vs {len(sig_b)}")


def test_decode_candidates_threshold_and_class_aware_dedup():
    # two same-class overlapping boxes + one other-class overlapping box
    rows = []
    for cls_id, score, box in [
        (0, 0.9, (0.1, 0.1, 0.4, 0.3)),
        (0, 0.8, (0.11, 0.11, 0.41, 0.31)),   # same class, IoU ~0.93 -> merged
        (1, 0.7, (0.1, 0.1, 0.4, 0.3)),       # different class -> kept
        (2, 0.05, (0.3, 0.3, 0.6, 0.5)),      # below threshold
    ]:
        x1, y1, x2, y2 = box
        rows.append([score, score, x1, y1, x2, y2, 0.5, 0.5, 1.0, float(cls_id)])
    arr = np.asarray(rows, dtype=np.float32)
    ded = decode_candidates(arr, score_thr=0.10, dedup_iou=0.55)
    assert len(ded) == 2
    assert {d["type"] for d in ded} == {"button", "input"}
    assert ded[0]["confidence"] >= ded[1]["confidence"]
    raw = decode_candidates(arr, score_thr=0.10, dedup_iou=1.0)
    assert len(raw) == 3
    assert len(decode_candidates(arr, score_thr=0.01, dedup_iou=0.55)) == 3


def test_spatial_router_coarse_head_forward_backward():
    torch.manual_seed(1)
    cfg = tiny_cfg(router_kind="spatial", router_channels=16, router_dil2=2, coarse_head=True)
    model = build_model(cfg)
    x = torch.rand(2, 3, 112, 128)
    out = model(x)
    assert out["router_logits"].shape == (2, 56)
    assert out["coarse"]["center"].shape == (2, 64)
    assert out["coarse"]["box"].shape == (2, 64, 4)
    assert out["coarse"]["click"].shape == (2, 64, 2)
    targets = build_targets(
        [{"type": "card", "box": [10, 10, 90, 80], "click": [50, 45]},
         {"type": "button", "box": [20, 20, 60, 40], "click": [40, 30]}],
        112, 128, cfg)
    tensors = {}
    for k in ("router", "valid", "cls", "box", "center", "click", "ui_mask", "any_mask",
              "ccenter", "cvalid", "cbox", "cclick"):
        v = targets[k]
        dtype = torch.bool if v.dtype == np.bool_ else (torch.long if v.dtype == np.int64 else torch.float32)
        tensors[k] = torch.from_numpy(v.copy()).to(dtype).unsqueeze(0).expand(2, *v.shape).contiguous()
    # router has spatial conv gradients + coarse head gradients
    loss, stats = compute_losses(out, tensors, cfg)
    assert torch.isfinite(loss)
    loss.backward()
    for name in ("router.proj.weight", "router.dw1.weight", "router.dw2.weight",
                 "coarse_head.center.weight", "coarse_head.box.weight", "coarse_head.click.weight"):
        p = dict(model.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().sum()) > 0


def test_router_focal_and_ranking_loss():
    b, n = 2, 256
    target = torch.zeros(b, n)
    target[:, :16] = 1.0
    good = torch.full((b, n), -4.0)
    good[:, :16] = 3.0
    bad = torch.full((b, n), -4.0)
    bad[:, 16:32] = 3.0  # wrong tiles high
    for logits in (good, bad):
        loss, focal, dice, rank = router_losses(logits, target)
        assert all(torch.isfinite(v) for v in (loss, focal, dice, rank))
    lg, *_ = router_losses(good, target)
    lb, *_ = router_losses(bad, target)
    assert float(lg) < float(lb)
    # Focal BCE should vanish for correct confident predictions
    t = torch.tensor([1.0, 0.0])
    z = torch.tensor([10.0, -10.0])
    assert float(sigmoid_focal_bce(z, t, gamma=2.0)) < 1e-6


def test_delta_frame_gate_and_spatial_router_cache():
    torch.manual_seed(2)
    cfg = tiny_cfg(router_kind="spatial", router_channels=16, coarse_head=True)
    model = build_model(cfg).eval()
    H, W = 64, 64  # 4x4 tiles
    x = torch.rand(1, 3, H, W)
    cache = TemporalDeltaCache(model, tau=0.00025, frame_gate=True, gate_frac=0.5)
    out0, info0 = cache.step(x, full=False)
    assert info0["cold"] and info0["active_tiles"] == 16 and not info0["gated"]
    # small local change in one tile -> 1/16 <= 0.5 gate fraction
    x2 = x.clone()
    x2[0, :, 8:16, 8:16] = torch.rand(3, 8, 8)
    out_g, info_g = cache.step(x2, full=False)
    assert info_g["gated"] and info_g["reused_output"]
    assert info_g["active_tiles"] == 1 and not info_g["cold"]
    assert out_g is out0 or torch.equal(out_g["center"], out0["center"])
    # no gate -> cache refreshes one tile and runs the backbone with spatial router
    cache2 = TemporalDeltaCache(model, tau=0.00025, frame_gate=False)
    cache2.step(x, full=False)
    out_d, info_d = cache2.step(x2, full=False)
    assert not info_d["gated"] and info_d["active_tiles"] == 1
    assert out_d["router_logits"].shape == (1, 16)
    with torch.no_grad():
        out_full = model(x2)
    assert float((out_d["router_logits"] - out_full["router_logits"]).abs().max()) < 2e-3
    assert float((out_d["center"] - out_full["center"]).abs().max()) < 2e-3
    # unchanged frame with reuse_if_unchanged returns cached output with zero re-WHT
    out_same, info_same = cache2.step(x2, full=False, reuse_if_unchanged=True)
    assert info_same["active_tiles"] == 0 and info_same["reused_output"]
    assert torch.equal(out_same["center"], out_d["center"])


def test_delta_catches_small_high_contrast_tile_change():
    """A tiny bright change with mean < tau must still refresh via max pixel diff."""
    torch.manual_seed(3)
    cfg = tiny_cfg(router_kind="spatial", router_channels=16, coarse_head=True)
    model = build_model(cfg).eval()
    x = torch.zeros(1, 3, 64, 64)
    cache = TemporalDeltaCache(model, tau=0.00025, tau_max=0.02)
    cache.step(x, full=False)
    x2 = x.clone()
    # single pixel, +0.05: tile mean 0.05/256 = 1.95e-4 < tau 2.5e-4,
    # but max pixel diff 0.05 > tau_max 0.02 must trigger a refresh
    x2[0, :, 8, 8] = 0.05
    tiny_mean = 0.05 / 256.0
    assert tiny_mean < 0.00025
    out, info = cache.step(x2, full=False)
    assert info["active_tiles"] == 1 and info["changed_mask"][0, 0]
