"""Losses sur petits tenseurs CPU : aucun modèle, checkpoint ou fichier requis."""

import math

import pytest
import torch
from torch.nn import BCEWithLogitsLoss

from edgerunner.data.types import Targets
from edgerunner.models.losses import compute_losses, soft_dice


@pytest.mark.parametrize("empty", [False, True])
def test_mask_loss_ignores_invalid_pixels_and_preserves_gradients(empty: bool) -> None:
    logits = torch.zeros((1, 2, 2, 2), requires_grad=True)
    topo = torch.zeros((1, 1, 2, 1), requires_grad=True)
    pixels = torch.tensor([[[not empty, False], [False, False]]])
    targets: Targets = {
        "keypoint_mask": torch.zeros((1, 2, 2)),
        "road_mask": torch.ones((1, 2, 2)),
        "pixel_valid": pixels,
        "connected": torch.zeros((1, 1, 2), dtype=torch.bool),
        "valid": torch.zeros((1, 1, 2), dtype=torch.bool),
    }
    criterion = BCEWithLogitsLoss()
    mask_loss, topo_loss = compute_losses(
        logits, topo, targets, criterion, BCEWithLogitsLoss(reduction="none")
    )
    assert mask_loss.item() == pytest.approx(0 if empty else math.log(2))
    assert topo_loss.item() == 0
    targets["road_mask"][~pixels] = 0
    targets["keypoint_mask"][~pixels] = 1
    with torch.no_grad():
        logits[~pixels] = 20
    changed, _ = compute_losses(
        logits, topo, targets, criterion, BCEWithLogitsLoss(reduction="none")
    )
    torch.testing.assert_close(mask_loss, changed)
    (changed + topo_loss).backward()
    assert logits.grad[~pixels].count_nonzero() == 0
    assert topo.grad.count_nonzero() == 0
    if not empty:
        assert logits.grad[pixels].abs().sum() > 0


def test_topology_loss_is_normalized_by_valid_pairs() -> None:
    logits = torch.zeros((1, 1, 1, 2), requires_grad=True)
    topo = torch.tensor([[[[0.0], [math.log(3)], [20.0]]]], requires_grad=True)
    targets: Targets = {
        "keypoint_mask": torch.zeros((1, 1, 1)),
        "road_mask": torch.zeros((1, 1, 1)),
        "pixel_valid": torch.ones((1, 1, 1), dtype=torch.bool),
        "connected": torch.tensor([[[True, True, False]]]),
        "valid": torch.tensor([[[True, True, False]]]),
    }
    _, loss = compute_losses(
        logits, topo, targets, BCEWithLogitsLoss(), BCEWithLogitsLoss(reduction="none")
    )
    assert loss.item() == pytest.approx((-math.log(0.5) - math.log(0.75)) / 2)
    loss.backward()
    torch.testing.assert_close(topo.grad, torch.tensor([[[[-0.25], [-0.125], [0.0]]]]))


def _mask_targets(pixel_valid: torch.Tensor | None = None) -> Targets:
    road = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]])
    return {
        "keypoint_mask": torch.tensor([[[0.0, 1.0], [0.0, 0.0]]]),
        "road_mask": road,
        "pixel_valid": torch.ones_like(road, dtype=torch.bool)
        if pixel_valid is None
        else pixel_valid,
        "connected": torch.zeros((1, 1, 1), dtype=torch.bool),
        "valid": torch.zeros((1, 1, 1), dtype=torch.bool),
    }


def _mask_loss(logits: torch.Tensor, targets: Targets, **weights: float) -> torch.Tensor:
    topo = torch.zeros((1, 1, 1, 1))
    bce = BCEWithLogitsLoss()
    return compute_losses(
        logits, topo, targets, bce, BCEWithLogitsLoss(reduction="none"), **weights
    )[0]


def test_soft_dice_goes_from_one_to_zero() -> None:
    target = torch.tensor([1.0, 1.0, 0.0, 0.0])
    # smooth = 1: 1 - (2 x 1 + 1) / (2 + 2 + 1) at probability 0.5 everywhere
    assert soft_dice(torch.zeros(4), target).item() == pytest.approx(0.4)
    assert soft_dice(torch.tensor([30.0, 30, -30, -30]), target).item() == pytest.approx(0)
    assert soft_dice(torch.full((4,), -30.0), torch.zeros(4)).item() == pytest.approx(0)


def test_mask_weights_combine_the_terms() -> None:
    logits = torch.randn((1, 2, 2, 2), generator=torch.Generator().manual_seed(0))
    targets, bce = _mask_targets(), BCEWithLogitsLoss()
    keypoint = bce(logits[..., 0], targets["keypoint_mask"])
    road = bce(logits[..., 1], targets["road_mask"])
    dice = soft_dice(logits[..., 1], targets["road_mask"])
    torch.testing.assert_close(_mask_loss(logits, targets), (keypoint + road) / 2)
    torch.testing.assert_close(
        _mask_loss(logits, targets, mask_weight=5, keypoint_weight=4, road_dice_weight=0.5),
        5 * ((4 * keypoint + road) / 2 + 0.5 * dice),
    )


def test_road_dice_ignores_invalid_pixels_and_the_keypoint_channel() -> None:
    pixels = torch.tensor([[[True, True], [True, False]]])
    logits = torch.zeros((1, 2, 2, 2), requires_grad=True)
    extra = _mask_loss(logits, _mask_targets(pixels), road_dice_weight=1.0) - _mask_loss(
        logits, _mask_targets(pixels)
    )
    extra.backward()
    assert logits.grad is not None
    assert logits.grad[~pixels].count_nonzero() == 0
    assert logits.grad[..., 0].abs().max() < 1e-7
    assert logits.grad[0, 0, 0, 1] < 0 < logits.grad[0, 0, 1, 1]  # road pushed up, rest down
    empty = _mask_loss(logits, _mask_targets(torch.zeros_like(pixels)), road_dice_weight=1.0)
    assert empty.item() == 0
