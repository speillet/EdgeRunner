"""SAMRoadModule on CPU at 256 px with a stub SAM checkpoint (only the position embedding)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from edgerunner.data.augment import ColorJitter
from edgerunner.data.dataset import collate

from .test_dataset import make, sam_cfg

pytestmark = [pytest.mark.slow, pytest.mark.integration]


@pytest.fixture(scope="module")
def module(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    from edgerunner.models.sam_road import SAMRoadModule

    ckpt = tmp_path_factory.mktemp("sam") / "stub.pth"
    torch.save({"image_encoder.pos_embed": torch.zeros(1, 64, 64, 768)}, ckpt)
    cfg = dict(
        sam_cfg(256, 0.4),
        SAM_VERSION="vit_b",
        SAM_CKPT_PATH=str(ckpt),
        PATCH_SIZE=256,
        BASE_LR=1e-3,
        ENCODER_LR_FACTOR=0.1,
        TOPONET_VERSION="normal",
    )
    return SAMRoadModule(cfg, lr_milestones=[3, 6])  # hparam of former checkpoints: ignored


def test_losses_finite_and_safe_without_roads(module, toy: Path) -> None:  # noqa: ANN001
    batch = collate([make(toy, ["0"])[i] for i in range(2)])
    batch = module.on_after_batch_transfer(batch, 0)
    assert batch["rgb"].dtype == torch.float32
    mask_loss, topo_loss, scores, _ = module._losses(batch)
    assert torch.isfinite(mask_loss) and torch.isfinite(topo_loss) and topo_loss > 0
    assert scores.shape == (2, 256, 256, 2)

    batch["valid"] = torch.zeros_like(batch["valid"])  # road-less batch
    _, topo_loss, _, _ = module._losses(batch)
    assert topo_loss.item() == 0.0


def test_adamw_with_warmup_and_cosine(module, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    monkeypatch.setattr(module, "_trainer", SimpleNamespace(estimated_stepping_batches=100))
    conf = module.configure_optimizers()
    opt, sched = conf["optimizer"], conf["lr_scheduler"]["scheduler"]
    assert isinstance(opt, torch.optim.AdamW) and conf["lr_scheduler"]["interval"] == "step"
    pos = module.image_encoder.pos_embed  # the only encoder tensor of the stub checkpoint
    (encoder,) = [g for g in opt.param_groups if any(p is pos for p in g["params"])]
    assert encoder["weight_decay"] == 0.0 and encoder["initial_lr"] == pytest.approx(1e-4)
    assert {g["weight_decay"] for g in opt.param_groups} == {0.0, 0.05}
    assert all(p.ndim > 1 for g in opt.param_groups if g["weight_decay"] for p in g["params"])
    assert max(sched.get_last_lr()) == pytest.approx(1e-3 / 3)  # warmup: 3 % of 100 steps
    assert "lr_milestones" not in module.hparams and module.hparams.cfg["PATCH_SIZE"] == 256


def test_colour_augmentation_on_training_batches_only(
    module, toy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: ANN001
    monkeypatch.setattr(module, "_color", ColorJitter(p=1.0))
    raw = collate([make(toy, ["4"])[0]])
    rgb = raw["rgb"].float()
    module.eval()
    try:
        assert torch.equal(module.on_after_batch_transfer(dict(raw), 0)["rgb"], rgb)
    finally:
        module.train()
    out = module.on_after_batch_transfer(dict(raw), 0)["rgb"]
    assert out.shape == rgb.shape and not torch.equal(out, rgb)
    assert (out[~raw["pixel_valid"]] == 0).all()


@pytest.mark.parametrize("empty", [False, True])
def test_invalid_pixels_do_not_contribute_to_iou(
    module, toy: Path, monkeypatch: pytest.MonkeyPatch, empty: bool
) -> None:  # noqa: ANN001
    batch = module.on_after_batch_transfer(collate([make(toy, ["0"])[0]]), 0)
    pixels = torch.zeros_like(batch["pixel_valid"])
    if not empty:
        pixels[:, :128] = True
    batch["pixel_valid"] = pixels
    batch["valid"].zero_()
    logits = torch.zeros((1, 256, 256, 2), requires_grad=True)
    topo = torch.zeros((*batch["valid"].shape, 1), requires_grad=True)
    monkeypatch.setattr(
        module, "forward", lambda *args: (logits, logits.sigmoid(), topo, topo.sigmoid())
    )
    monkeypatch.setattr(module, "log_dict", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "_log_images", lambda *args: None)
    for metric in (module.keypoint_iou, module.road_iou, module.keypoint_ap, module.road_ap):
        metric.reset()
    module.validation_step(batch, 0)
    for metric in (module.keypoint_iou, module.road_iou):
        assert metric.confmat.sum().item() == pixels.sum().item()
        metric.reset()
    for metric in (module.keypoint_ap, module.road_ap):  # binned: one matrix per threshold
        assert metric.confmat[0].sum().item() == pixels.sum().item()
        metric.reset()
    module.topo_f1.reset()
