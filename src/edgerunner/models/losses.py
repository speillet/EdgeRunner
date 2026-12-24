"""Calcul des losses sur tenseurs, indépendant du réseau et de Lightning."""

from collections.abc import Callable

import torch
from torch import Tensor

from ..data.types import Targets


def soft_dice(logits: Tensor, target: Tensor, smooth: float = 1.0) -> Tensor:
    """1 - Dice des probabilités, sur tous les pixels donnés ensemble.

    Calculé sur le lot entier et non par patch : un patch sans route donnerait une perte
    proche de 1 dès la moindre probabilité. En float32, même sous autocast.
    """
    with torch.autocast(logits.device.type, enabled=False):
        prob, target = torch.sigmoid(logits.float()), target.float()
        overlap = (prob * target).sum()
        return 1.0 - (2.0 * overlap + smooth) / (prob.sum() + target.sum() + smooth)


def compute_losses(
    mask_logits: Tensor,
    topo_logits: Tensor,
    targets: Targets,
    mask_criterion: Callable[[Tensor, Tensor], Tensor],
    topo_criterion: Callable[[Tensor, Tensor], Tensor],
    *,
    mask_weight: float = 1.0,
    keypoint_weight: float = 1.0,
    road_dice_weight: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Critère masque réduit en scalaire ; critère topo non réduit, comme dans SAM-Road.

    Perte masque : `mask_weight` × (critère, où le canal des carrefours compte
    `keypoint_weight` fois, + `road_dice_weight` × Dice des routes). Les valeurs par défaut
    redonnent la perte de SAM-Road.

    Les pixels sans image et les paires invalides ne contribuent pas. Les lots entièrement
    invalides conservent une loss nulle différentiable.
    """
    gt_masks = torch.stack([targets["keypoint_mask"], targets["road_mask"]], dim=-1)
    pixels = targets["pixel_valid"]
    if pixels.any():
        logits, truth = mask_logits[pixels], gt_masks[pixels].float()  # [N, 2] (carrefour, route)
        if keypoint_weight == 1.0:
            mask_loss = mask_criterion(logits, truth)
        else:
            keypoint = mask_criterion(logits[:, 0], truth[:, 0])
            mask_loss = (keypoint_weight * keypoint + mask_criterion(logits[:, 1], truth[:, 1])) / 2
        if road_dice_weight:
            mask_loss = mask_loss + road_dice_weight * soft_dice(logits[:, 1], truth[:, 1])
        mask_loss = mask_weight * mask_loss
    else:
        mask_loss = mask_logits.sum() * 0.0
    topo = topo_criterion(topo_logits, targets["connected"].float().unsqueeze(-1))
    weights = targets["valid"].float().unsqueeze(-1)
    topo_loss = (topo * weights).sum() / weights.sum().clamp(min=1.0)
    return mask_loss, topo_loss
