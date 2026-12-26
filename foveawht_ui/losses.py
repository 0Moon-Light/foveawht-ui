"""Losses for FoveaWHT-UI v2 (focal/ranking router + focal centre + GIoU/L1 + CE + click + coarse cards)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

# class weights for the 5 UI classes (button, input, icon, text, card):
# icons have the fewest positive tiles, cards dominate background boxes.
CLASS_WEIGHTS = (1.0, 1.0, 1.8, 1.0, 0.6)

ROUTER_RANK_WEIGHT = 0.10
ROUTER_DICE_WEIGHT = 0.20
ROUTER_RANK_K = 256
ROUTER_RANK_MARGIN = 1.0
COARSE_CENTER_W = 1.0
COARSE_BOX_W = 2.0
COARSE_CLICK_W = 1.0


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


def router_losses(logits: torch.Tensor, t_router: torch.Tensor,
                  rank_weight: float = ROUTER_RANK_WEIGHT,
                  dice_weight: float = ROUTER_DICE_WEIGHT,
                  rank_k: int = ROUTER_RANK_K,
                  margin: float = ROUTER_RANK_MARGIN):
    """Focal + soft-Dice + hard-negative pairwise ranking for the foveal router.

    Focal down-weights the ~95% easy background tiles; Dice directly optimises
    foreground overlap; ranking forces the 256 highest-target tiles of every
    screen to score above that screen's 256 hardest background negatives (the
    tiles that would otherwise steal Top-M budget).
    """
    logits_f = logits.float()
    t = t_router.float()
    loss_focal = sigmoid_focal_bce(logits_f, t, gamma=2.0)
    p = torch.sigmoid(logits_f)
    inter = (p * t).sum(dim=1)
    loss_dice = (1.0 - (2.0 * inter + 1.0) / (p.sum(dim=1) + t.sum(dim=1) + 1.0)).mean()

    b, n = logits_f.shape
    kp = min(int(rank_k), n)
    pos_score = t * (t >= 0.5).to(t.dtype)
    pos_idx = torch.topk(pos_score, kp, dim=1).indices
    pos_valid = pos_score.gather(1, pos_idx) > 0
    pos_logits = logits_f.gather(1, pos_idx)  # [B,kp]
    neg_mask = t <= 0.0
    neg_scores = logits_f.masked_fill(~neg_mask, -1e4)
    neg_idx = torch.topk(neg_scores, kp, dim=1).indices
    neg_valid = neg_mask.gather(1, neg_idx)
    neg_logits = logits_f.gather(1, neg_idx)  # [B,kp]
    diff = margin - (pos_logits[:, :, None] - neg_logits[:, None, :])
    hinge = F.relu(diff)
    mask = (pos_valid[:, :, None] & neg_valid[:, None, :]).to(logits_f.dtype)
    denom = mask.sum().clamp(min=1.0)
    loss_rank = (hinge * mask).sum() / denom

    loss = loss_focal + dice_weight * loss_dice + rank_weight * loss_rank
    return loss, loss_focal, loss_dice, loss_rank


def compute_losses(out: dict, targets: dict, cfg, router_weight: float = 1.0,
                   router_rank_weight: float = ROUTER_RANK_WEIGHT,
                   router_dice_weight: float = ROUTER_DICE_WEIGHT,
                   router_rank_k: int = ROUTER_RANK_K,
                   router_margin: float = ROUTER_RANK_MARGIN) -> tuple[torch.Tensor, dict]:
    """out: model output on a batch; targets: stacked target tensors.

    targets keys: router [B,N], valid [B,N], cls [B,N], box [B,N,4],
    center [B,N], click [B,N,2]; optional coarse keys ccenter/cvalid/cbox/cclick.
    """
    logits = out["router_logits"]  # [B,N]
    idx = out["sel_idx"]  # [B,M]
    b, n = logits.shape
    b, m = idx.shape

    # ---- router: focal + dice + pairwise ranking, plus sparsity prior
    t_router = targets["router"]
    loss_router, lr_focal, lr_dice, lr_rank = router_losses(
        logits, t_router, rank_weight=router_rank_weight, dice_weight=router_dice_weight,
        rank_k=router_rank_k, margin=router_margin)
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
    coords = out["sel_coords"].float()  # [B,M,2] normalized x,y
    tx, ty = coords[..., 0], coords[..., 1]

    # ---- centerness (Gaussian target) focal BCE on every foveal token
    loss_center = sigmoid_focal_bce(out["center"].float(), center_t.float(), gamma=2.0)

    # ---- dense positive-token box regression (GIoU + L1) & click
    loss_box = logits.new_tensor(0.0)
    loss_click = logits.new_tensor(0.0)
    if valid.any():
        vf = valid.float()
        w = vf * (0.25 + 0.75 * center_t.float())
        wsum = w.sum().clamp(min=1e-6)
        pred_xyxy = ltrb_to_xyxy(out["box"].float(), tx, ty)
        tgt_xyxy = torch.stack(
            [
                tx - box_t[..., 0].float(),
                ty - box_t[..., 1].float(),
                tx + box_t[..., 2].float(),
                ty + box_t[..., 3].float(),
            ],
            dim=-1,
        )
        giou = giou_loss(pred_xyxy, tgt_xyxy)
        l1 = F.smooth_l1_loss(out["box"].float(), box_t.float(), reduction="none", beta=0.02).sum(-1)
        loss_box = ((giou + 0.5 * l1) * w).sum() / wsum

        click_l1 = F.smooth_l1_loss(out["click"].float(), click_t.float(), reduction="none", beta=0.01).sum(-1)
        loss_click = (10.0 * click_l1 * w).sum() / wsum

    # ---- UI class CE on positive tokens
    loss_cls = logits.new_tensor(0.0)
    if valid.any():
        cw = torch.tensor(CLASS_WEIGHTS, device=logits.device, dtype=torch.float32)
        loss_cls = F.cross_entropy(
            out["cls"].float()[valid], cls_t[valid], weight=cw, label_smoothing=0.03
        )

    # ---- coarse card head on the 8x8 periphery tokens
    loss_ccenter = logits.new_tensor(0.0)
    loss_cbox = logits.new_tensor(0.0)
    loss_cclick = logits.new_tensor(0.0)
    c_out = out.get("coarse")
    if c_out is not None and "ccenter" in targets:
        ct = targets["ccenter"].float()  # [B,64]
        cv = targets["cvalid"].bool()
        loss_ccenter = sigmoid_focal_bce(c_out["center"].float(), ct, gamma=2.0)
        if cv.any():
            cc = out["coarse_coords"].float()  # [64,2]
            ctx = cc[:, 0].unsqueeze(0).expand(b, -1)
            cty = cc[:, 1].unsqueeze(0).expand(b, -1)
            cbox_t = targets["cbox"].float()
            cclick_t = targets["cclick"].float()
            w = cv.float() * (0.25 + 0.75 * ct)
            wsum = w.sum().clamp(min=1e-6)
            pred_xyxy = ltrb_to_xyxy(c_out["box"].float(), ctx, cty)
            tgt_xyxy = torch.stack(
                [
                    ctx - cbox_t[..., 0],
                    cty - cbox_t[..., 1],
                    ctx + cbox_t[..., 2],
                    cty + cbox_t[..., 3],
                ],
                dim=-1,
            )
            giou = giou_loss(pred_xyxy, tgt_xyxy)
            l1 = F.smooth_l1_loss(c_out["box"].float(), cbox_t, reduction="none", beta=0.02).sum(-1)
            loss_cbox = ((giou + 0.5 * l1) * w).sum() / wsum
            cl1 = F.smooth_l1_loss(c_out["click"].float(), cclick_t, reduction="none", beta=0.01).sum(-1)
            loss_cclick = (10.0 * cl1 * w).sum() / wsum

    total = (
        router_weight * loss_router
        + 0.02 * loss_sparsity
        + 1.0 * loss_center
        + 2.0 * loss_box
        + 1.0 * loss_cls
        + 1.0 * loss_click
        + COARSE_CENTER_W * loss_ccenter
        + COARSE_BOX_W * loss_cbox
        + COARSE_CLICK_W * loss_cclick
    )
    stats = {
        "loss": total.detach(),
        "loss_router": loss_router.detach(),
        "loss_router_focal": lr_focal.detach(),
        "loss_router_dice": lr_dice.detach(),
        "loss_router_rank": lr_rank.detach(),
        "loss_sparsity": loss_sparsity.detach(),
        "loss_center": loss_center.detach(),
        "loss_box": loss_box.detach(),
        "loss_cls": loss_cls.detach(),
        "loss_click": loss_click.detach(),
        "loss_ccenter": loss_ccenter.detach(),
        "loss_cbox": loss_cbox.detach(),
        "loss_cclick": loss_cclick.detach(),
        "pos_rate": valid.float().mean().detach(),
        "router_mean": torch.sigmoid(logits.detach()).mean(),
    }
    return total, stats
