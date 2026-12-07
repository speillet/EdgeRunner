"""SAM-Road as a Hydra-configured LightningModule.

Subclass of upstream `SAMRoad` (network, losses, metrics, test step and optimizer groups reused).
Overridden: batch casting (the dataset ships uint8) and colour augmentation of the training
batches, train / val steps (topology loss safe on road-less batches, no pdb, images logged to
TensorBoard instead of wandb tables, threshold-free AP for the checkpoint choice) and the
optimizer (AdamW on the upstream groups, LR per step: linear warmup then cosine).
"""

from __future__ import annotations

import contextlib
import io
import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any

import addict
import torch
import torch.nn.functional as F  # noqa: N812
import torchvision
from lightning.pytorch.loggers import TensorBoardLogger
from torchmetrics.classification import BinaryAveragePrecision

from .._sam_road import sam_model
from ..data.augment import ColorJitter, color_jitter
from ..data.types import Batch
from .losses import compute_losses
from .schedule import decay_groups, lr_factor, warmup_steps

SAMRoad = sam_model().SAMRoad
log = logging.getLogger(__name__)

# keys of the `optim` config section (AdamW and LR schedule); ema_decay is read by
# edgerunner.train (EMA callback), not here
OPTIM = {"weight_decay": 0.05, "warmup_frac": 0.03, "min_lr_factor": 0.01, "ema_decay": None}
AP_THRESHOLDS = 100  # binned AP: constant memory over the whole validation set
AP_MAX_PIXELS = 1 << 20  # per batch and mask; a regular stride beyond


class SAMRoadModule(SAMRoad):
    def __init__(
        self,
        cfg: Mapping[str, Any],
        optim: Mapping[str, Any] | None = None,
        augment: Mapping[str, Any] | None = None,
        viz_n: int = 4,
        viz_size: int = 256,
        provenance: Mapping[str, Any] | None = None,
        lr_milestones: Sequence[int] | None = None,
        lr_gamma: float | None = None,
    ):
        """`cfg`: upstream SAM-Road config keys (SAM_VERSION, SAM_CKPT_PATH, PATCH_SIZE, ...).

        `optim`: keys of `OPTIM` (AdamW weight decay, warmup share, final LR factor).
        `augment`: colour augmentation of the training batches (`data.augment.ColorJitter`).
        `provenance` (code and index versions, see `train.provenance`) is only stored in the
        hyper-parameters, hence in every checkpoint and in tb/hparams.yaml.
        `lr_milestones` / `lr_gamma`: hyper-parameters of checkpoints made with the former step
        schedule, accepted so that they still load, and ignored.
        """
        with contextlib.redirect_stdout(io.StringIO()):  # upstream pprints every parameter name
            super().__init__(addict.Dict(cfg))
        n_fresh = sum(1 for k, _ in self.named_parameters() if k not in self.matched_param_names)
        log.info(
            "SAM checkpoint %s: %d tensors loaded, %d fresh",
            cfg["SAM_CKPT_PATH"],
            len(self.matched_param_names),
            n_fresh,
        )
        self._optim = {**OPTIM, **(optim or {})}
        self._color = ColorJitter(**(augment or {}))
        self._color_rng: torch.Generator | None = None
        self.road_ap = BinaryAveragePrecision(thresholds=AP_THRESHOLDS)
        self.keypoint_ap = BinaryAveragePrecision(thresholds=AP_THRESHOLDS)
        self.save_hyperparameters(ignore=["lr_milestones", "lr_gamma"])

    def on_after_batch_transfer(self, batch: Batch, dataloader_idx: int) -> Batch:
        batch["rgb"] = batch["rgb"].float()  # 0-255
        batch["keypoint_mask"] = batch["keypoint_mask"].float()  # {0,1}
        batch["road_mask"] = batch["road_mask"].float()
        if self.training and self._color.color:  # train batches only (eval mode in validation)
            batch["rgb"] = color_jitter(
                batch["rgb"], batch["pixel_valid"], self._color, self._color_generator()
            )
        return batch

    def _color_generator(self) -> torch.Generator:
        """CPU generator of the colour draws, one stream per rank (seed_everything seeds every
        rank alike)."""
        if self._color_rng is None:
            seed = torch.initial_seed() + self.global_rank
            self._color_rng = torch.Generator().manual_seed(seed)
        return self._color_rng

    def _losses(self, batch: Batch) -> tuple[torch.Tensor, ...]:
        valid = batch["valid"]
        mask_logits, mask_scores, topo_logits, topo_scores = self(
            batch["rgb"], batch["graph_points"], batch["pairs"], valid
        )
        mask_loss, topo_loss = compute_losses(
            mask_logits, topo_logits, batch, self.mask_criterion, self.topo_criterion
        )
        return mask_loss, topo_loss, mask_scores, topo_scores

    def training_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        mask_loss, topo_loss, _, _ = self._losses(batch)
        loss = mask_loss + topo_loss
        self.log_dict(
            {"train_mask_loss": mask_loss, "train_topo_loss": topo_loss, "train_loss": loss},
            on_step=True,
            on_epoch=False,
            prog_bar=True,
            batch_size=batch["rgb"].shape[0],
        )
        if batch_idx == 0:  # once per epoch: what the network sees after augmentation
            self._log_train_images(batch)
        return loss

    def validation_step(self, batch: Batch, batch_idx: int) -> None:
        mask_loss, topo_loss, mask_scores, topo_scores = self._losses(batch)
        self.log_dict(
            {
                "val_mask_loss": mask_loss,
                "val_topo_loss": topo_loss,
                "val_loss": mask_loss + topo_loss,
            },
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            batch_size=batch["rgb"].shape[0],
        )
        if batch_idx == 0:
            self._log_images(batch, mask_scores)

        pixels = batch["pixel_valid"]
        if pixels.any():
            keypoint = mask_scores[..., 0][pixels].float(), batch["keypoint_mask"][pixels].int()
            road = mask_scores[..., 1][pixels].float(), batch["road_mask"][pixels].int()
            self.keypoint_iou.update(*keypoint)
            self.road_iou.update(*road)
            stride = math.ceil(keypoint[0].numel() / AP_MAX_PIXELS)
            self.keypoint_ap.update(keypoint[0][::stride], keypoint[1][::stride])
            self.road_ap.update(road[0][::stride], road[1][::stride])
        valid = batch["valid"].int()
        topo_gt = (1 - valid) * -1 + valid * batch["connected"].int()  # -1 = ignored padding
        self.topo_f1.update(topo_scores, topo_gt.unsqueeze(-1))

    def on_validation_epoch_end(self) -> None:
        """Upstream IoU and topo F1, plus the threshold-free AP of both masks and `val_select`,
        their mean with topo F1, which chooses the checkpoints."""
        road_ap, keypoint_ap = self.road_ap.compute(), self.keypoint_ap.compute()
        topo_f1 = self.topo_f1.compute()  # before the upstream hook resets it
        self.log_dict(
            {
                "road_ap": road_ap,
                "keypoint_ap": keypoint_ap,
                "val_select": (road_ap + keypoint_ap + topo_f1) / 3,
            },
            sync_dist=True,
        )
        self.road_ap.reset()
        self.keypoint_ap.reset()
        super().on_validation_epoch_end()

    def _tensorboards(self) -> list[TensorBoardLogger]:
        if not self.trainer.is_global_zero:
            return []
        return [lg for lg in self.loggers if isinstance(lg, TensorBoardLogger)]

    def _log_train_images(self, batch: Batch) -> None:
        tbs = self._tensorboards()
        if not tbs:
            return
        n = min(self.hparams.viz_n, batch["rgb"].shape[0])
        rgb = batch["rgb"][:n].detach().permute(0, 3, 1, 2) / 255.0
        size = (self.hparams.viz_size,) * 2
        rgb = F.interpolate(rgb.float(), size=size, mode="area")
        grid = torchvision.utils.make_grid(rgb, nrow=n, pad_value=1.0)
        for tb in tbs:
            tb.experiment.add_image("train/augmented", grid.clamp(0, 1).cpu(), self.global_step)

    def _log_images(self, batch: Batch, mask_scores: torch.Tensor) -> None:
        """Rows of rgb | gt keypoint | gt road | pred keypoint | pred road."""
        tbs = self._tensorboards()
        if not tbs:
            return
        n = min(self.hparams.viz_n, batch["rgb"].shape[0])
        rgb = batch["rgb"][:n].permute(0, 3, 1, 2) / 255.0
        maps = [
            batch["keypoint_mask"][:n],
            batch["road_mask"][:n],
            mask_scores[:n, ..., 0],
            mask_scores[:n, ..., 1],
        ]
        cols = [rgb] + [m.unsqueeze(1).expand(-1, 3, -1, -1) for m in maps]
        size = (self.hparams.viz_size,) * 2
        tiles = torch.stack([F.interpolate(c.float(), size=size, mode="area") for c in cols], 1)
        grid = torchvision.utils.make_grid(tiles.flatten(0, 1), nrow=len(cols), pad_value=1.0)
        for tb in tbs:
            tb.experiment.add_image("val/masks", grid.clamp(0, 1).cpu(), self.global_step)

    def configure_optimizers(self) -> dict[str, Any]:
        """AdamW on the upstream parameter groups (same LRs), then per step: linear warmup over
        `warmup_frac` of all steps and cosine down to `min_lr_factor` × each group's LR."""
        with contextlib.redirect_stdout(io.StringIO()):  # upstream prints the group sizes
            upstream = super().configure_optimizers()["optimizer"]
        o = self._optim
        positions = {id(p) for k, p in self.named_parameters() if "pos" in k.rsplit(".", 1)[-1]}
        groups = decay_groups(upstream.param_groups, float(o["weight_decay"]), positions)
        optimizer = torch.optim.AdamW(groups)
        total = self.trainer.estimated_stepping_batches
        if not math.isfinite(total):
            raise ValueError("the LR schedule needs a length: set trainer.max_epochs or max_steps")
        total = int(total)
        warmup, floor = warmup_steps(total, float(o["warmup_frac"])), float(o["min_lr_factor"])
        log.info("LR schedule: %d steps, %d of warmup, final factor %g", total, warmup, floor)
        sched = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: lr_factor(step, total, warmup, floor)
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": sched, "interval": "step"}}
