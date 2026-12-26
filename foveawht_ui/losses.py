"""Losses for FoveaWHT-UI v2 (router BCE + focal centre + GIoU/L1 + CE + click)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

# class weights for the 5 UI classes (button, input, icon, text, card):
# icons have the fewest positive tiles, cards dominate background boxes.
CLASS_WEIGHTS = (1.0, 1.0, 1.8, 1.0, 0.6)


def sigmoid_focal_bce(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * target + (1.0 - p) * (1.0 - target)
    return (bce * (1.0 - pt).pow(gamma)).mean()


def giou_loss(pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor) -> torch.Tensor:
    """1 - GIoU elementwise for [...,4] xyxy in normalised coords."""
    px1, py1, px2, py2 = pred_xyxy.unbind(-1)
    tx1, ty1, tx2, ty2 = target_xyxy.unbind(-1)
    ix1, iy1 = torch.maximum(px1, tx1), torch.maximum(py1, ty1)
    ix2, iy2 = torch.minimum(px2, tx2), torch.minimum(py2, ty2)
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    ap = (px2 - px1).clamp(min=0) * (py2 - py1).clamp(min=0)
    at = (tx2 - tx1).clamp(min=0) * (ty2 - ty1).clamp(min=0)
    union = ap + at - inter + 1e-7
    iou = inter / union
    cx1, cy1 = torch.minimum(px1, tx1), torch.minimum(py1, ty1)
    cx2, cy2 = torch.maximum(px2, tx2), torch.maximum(py2, ty2)
    ca = (cx2 - cx1).clamp(min=0) * (cy2 - cy1).clamp(min=0) + 1e-7
    return 1.0 - (iou - (ca - union) / ca)


def ltrb_to_xyxy(ltrb: torch.Tensor, tx: torch.Tensor, ty: torch.Tensor) -> torch.Tensor:
    l, t, r, b = ltrb.unbind(-1)
    return torch.stack([tx - l, ty - t, tx + r, ty + b], dim=-1)


def compute_losses(out: dict, targets: dict, cfg, router_weight: float = 1.0) -> tuple[torch.Tensor, dict]:
    """out: model output on a batch; targets: stacked target tensors.

    targets keys: router [B,N], valid [B,N], cls [B,N], box [B,N,4],
    center [B,N], click [B,N,2].
    """
    logits = out["router_logits"]  # [B,N]
    idx = out["sel_idx"]  # [B,M]
    b, n = logits.shape
    b, m = idx.shape

    # ---- router: soft binary UI mask + sparsity prior towards the budget
    t_router = targets["router"]
    loss_router = F.binary_cross_entropy_with_logits(logits, t_router)
    rho = m / float(n)
    loss_sparsity = (torch.sigmoid(logits).mean() - rho).abs()

    # ---- gather targets for the hard top-M foveal tokens
    def gather(t):
        return t.gather(1, idx)

    valid = gather(targets["valid"])  # [B,M] bool
    cls_t = gather(targets["cls"])  # [B,M] long
    box_t = targets["box"].gather(1, idx.unsqueeze(-1).expand(-1, -1, 4))
    center_t = gather(targets["center"])
    click_t = targets["click"].gather(1, idx.unsqueeze(-1).expand(-1, -1, 2))
    coords = out["sel_coords"]  # [B,M,2] normalized x,y
    tx, ty = coords[..., 0], coords[..., 1]

    # ---- centerness (Gaussian target) focal BCE on every foveal token
    loss_center = sigmoid_focal_bce(out["center"], center_t, gamma=2.0)

    # ---- dense positive-token box regression (GIoU + L1) & click
    loss_box = logits.new_tensor(0.0)
    loss_click = logits.new_tensor(0.0)
    if valid.any():
        vf = valid.float()
        w = vf * (0.25 + 0.75 * center_t)
        wsum = w.sum().clamp(min=1e-6)
        pred_xyxy = ltrb_to_xyxy(out["box"], tx, ty)
        tgt_xyxy = torch.stack(
            [
                tx - box_t[..., 0],
                ty - box_t[..., 1],
                tx + box_t[..., 2],
                ty + box_t[..., 3],
            ],
            dim=-1,
        )
        giou = giou_loss(pred_xyxy, tgt_xyxy)
        l1 = F.smooth_l1_loss(out["box"], box_t, reduction="none", beta=0.02).sum(-1)
        loss_box = ((giou + 0.5 * l1) * w).sum() / wsum

        click_l1 = F.smooth_l1_loss(out["click"], click_t, reduction="none", beta=0.01).sum(-1)
        loss_click = (10.0 * click_l1 * w).sum() / wsum

    # ---- UI class CE on positive tokens
    loss_cls = logits.new_tensor(0.0)
    if valid.any():
        cw = torch.tensor(CLASS_WEIGHTS, device=logits.device, dtype=logits.dtype)
        loss_cls = F.cross_entropy(
            out["cls"][valid], cls_t[valid], weight=cw, label_smoothing=0.03
        )

    total = (
        router_weight * loss_router
        + 0.02 * loss_sparsity
        + 1.0 * loss_center
        + 2.0 * loss_box
        + 1.0 * loss_cls
        + 1.0 * loss_click
    )
    stats = {
        "loss": total.detach(),
        "loss_router": loss_router.detach(),
        "loss_sparsity": loss_sparsity.detach(),
        "loss_center": loss_center.detach(),
        "loss_box": loss_box.detach(),
        "loss_cls": loss_cls.detach(),
        "loss_click": loss_click.detach(),
        "pos_rate": valid.float().mean().detach(),
        "router_mean": torch.sigmoid(logits.detach()).mean(),
    }
    return total, stats
