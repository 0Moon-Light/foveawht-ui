import torch

from foveawht_ui.decode import decode, scale_detections
from foveawht_ui.model import CLASSES, UIv2Config, build_model, route_count
from foveawht_ui.targets import build_targets


def tiny_cfg(**kw):
    d = dict(dim=64, depth=2, heads=4, route_budget=16, route_frac=0.2, periph=8,
             stem_kernel="torch")
    d.update(kw)
    return UIv2Config(**d)


def test_route_count_budget():
    cfg = tiny_cfg(route_budget=512, route_frac=0.2)
    assert route_count(cfg, 8160) == 512
    assert route_count(cfg, 100) == 20
    cfg2 = tiny_cfg(route_budget=16)
    assert route_count(cfg2, 100) == 16


def test_model_shapes_and_coords():
    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = build_model(cfg).eval()
    x = torch.rand(2, 3, 112, 128)  # 7 x 8 tiles = 56
    with torch.no_grad():
        out = model(x)
    m = route_count(cfg, 56)
    assert out["m"] == m and out["n_tiles"] == 56
    assert out["router_logits"].shape == (2, 56)
    assert out["sel_idx"].shape == (2, m)
    assert out["center"].shape == (2, m)
    assert out["box"].shape == (2, m, 4)
    assert out["cls"].shape == (2, m, len(CLASSES))
    assert out["click"].shape == (2, m, 2)
    assert out["grid"] == (7, 8)
    assert (out["box"] >= 0).all()
    c = out["sel_coords"]
    assert (c[..., 0] >= 0).all() and (c[..., 0] <= 1).all()
    assert (c[..., 1] >= 0).all() and (c[..., 1] <= 1).all()
    # top-M indices are unique per image
    for b in range(2):
        assert len(torch.unique(out["sel_idx"][b])) == m


def test_backward_reaches_router_and_backbone():
    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = build_model(cfg).train()
    x = torch.rand(2, 3, 112, 128)
    out = model(x)
    loss = (out["center"].sum() + out["box"].sum() + out["cls"].sum()
            + out["click"].sum() + out["router_logits"].sum())
    loss.backward()
    names = {n: p for n, p in model.named_parameters()}
    for key in ("router.0.weight", "tok_proj.weight", "blocks.0.gate.gamma",
                "blocks.0.attn.qkv.weight", "head.box.weight", "head.center.weight"):
        assert names[key].grad is not None, key
        assert torch.isfinite(names[key].grad).all(), key
        assert names[key].grad.abs().sum() > 0, key


def test_decode_local_maxpool_and_json():
    cfg = tiny_cfg(route_budget=16)
    model = build_model(cfg).eval()
    x = torch.rand(1, 3, 112, 128)  # grid 7x8
    with torch.no_grad():
        out = model(x)
    # craft predictions: two adjacent tiles with high scores, one far tile lower
    m = out["center"].numel()
    out["center"] = torch.full_like(out["center"], -5.0)
    out["sel_idx"][0, 0] = 0 * 8 + 0
    out["sel_idx"][0, 1] = 0 * 8 + 1  # adjacent
    out["sel_idx"][0, 2] = 5 * 8 + 5  # far
    out["center"][0, 0] = 2.0  # score ~0.88
    out["center"][0, 1] = 1.0  # score ~0.73 -> suppressed by local max-pool
    out["center"][0, 2] = 0.5  # score ~0.62 -> kept
    out["box"][:] = torch.tensor([0.01, 0.01, 0.01, 0.01])
    out["sel_coords"][0, 0] = torch.tensor([0.1, 0.1])
    out["sel_coords"][0, 1] = torch.tensor([0.2, 0.1])
    out["sel_coords"][0, 2] = torch.tensor([0.6, 0.7])
    dets = decode(out, score_thr=0.3)
    assert len(dets[0]) == 2  # adjacent suppressed, two peaks remain
    px = scale_detections(dets[0], 112, 128, 112, 128)
    assert len(px) >= 1
    for d in px:
        assert set(d) >= {"id", "type", "box", "click", "score", "conf"}
        x1, y1, x2, y2 = d["box"]
        assert 0 <= x1 <= x2 <= 128 and 0 <= y1 <= y2 <= 112


def test_targets_center_and_ltrb():
    cfg = tiny_cfg()
    # 160x160 image -> 10x10 tiles; box spans [32,48]x[48,80] (1 tile wide, 2 tall)
    boxes = [{"type": "button", "box": [32, 48, 48, 80], "click": [40, 64]}]
    tg = build_targets(boxes, 160, 160, cfg)
    assert tg["grid"] == (10, 10)
    assert tg["ui_mask"].sum() == 2  # two tile centres inside [32,48)x[48,80)
    assert tg["valid"].sum() == 2
    # token centres at x=40, y=56 and y=72
    idx = 3 * 10 + 2  # row 3 (y=56), col 2 (x=40)
    assert tg["valid"][idx]
    assert tg["cls"][idx] == CLASSES.index("button")
    l, t, r, b = tg["box"][idx]
    assert abs(l - 8 / 160) < 1e-5 and abs(r - 8 / 160) < 1e-5
    assert abs(t - 8 / 160) < 1e-5 and abs(b - 24 / 160) < 1e-5
    assert 0.7 < float(tg["center"][idx]) <= 1.0  # token centre is 0.5 tile from box centre
    # router target: non-card inside = 0.85, centre tiles boosted to 1.0
    assert float(tg["router"].max()) == 1.0
    assert tg["router"][idx] >= 0.85
