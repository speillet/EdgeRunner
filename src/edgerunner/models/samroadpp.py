"""SAM-Road++ (Yin et al., arXiv 2411.16733) as a LightningModule, on top of SAM-Road.

Subclass of SAM-Road's `SAMRoad` (htcr/sam_road, MIT), as on the SAM-Road branch of this
repository: SAM ViT encoder with the SA-1B weights (position embeddings resized to the patch),
light mask decoder and optimizer parameter groups come from upstream. SAM-Road++ changes the
topology classifier (`topology.TopoNetPP`): in training, target nodes are resampled on the
predicted masks (§4.2), and the classifier also reads the road mask along the extended line of
each pair (§4.3). As on the SAM-Road branch, pixels without image are left out of the losses,
training batches are colour-augmented on the GPU, and validation logs IoU, AP and topology F1.

Written from the paper and from SAM-Road: the SAM-Road++ code has no licence. The paper gives its
settings in pixels at 1 m/px; they come here in pixels at the patch GSD (configs/train.yaml
converts metres). Differences with the paper and its code (docs/audit_phase1.md):

- labels: the sampled nodes keep SAM-Road's 1 px noise, which the SAM-Road++ code removes, and
  pairs are drawn within NEIGHBOR_RADIUS (64 m) instead of 16 px: both belong to the frozen
  labels (data/labels.py, configs/data.yaml);
- resampling scores keypoint plus road probability, as the code (the paper says the road mask),
  never moves a node onto a pixel without image, and breaks ties towards the node;
- the classifier reads the masks without gradient, and the pair offset in neighbour radii
  rather than pixels, so that it does not depend on the GSD;
- graph thresholds stay at 0.5 (`infer`): the paper tunes them on the validation set, here the
  fold that gives the score;
- configs/train.yaml trains with AdamW, a linear warmup over 3 % of the steps and a cosine down
  to 1 % (weight decay 0.05), not with the paper's constant-LR Adam (the defaults of `OPTIM`):
  at a trial's short budget the latter left most graphs empty on the local pilot.
"""

from __future__ import annotations

import contextlib
import io
import logging
import math
from collections.abc import Mapping
from typing import Any

import addict
import torch
import torch.nn.functional as F  # noqa: N812
import torchvision
from lightning.pytorch.loggers import TensorBoardLogger
from torch import Tensor
from torchmetrics.classification import BinaryAveragePrecision

from ..data.augment import ColorJitter, color_jitter
from ..data.types import Batch
from .losses import compute_losses
from .schedule import decay_groups, lr_factor, warmup_steps
from .topology import TopoNetPP, line_profile, move_to_peaks
from .upstream import sam_road_model

SAMRoad = sam_road_model().SAMRoad
log = logging.getLogger(__name__)

# SAM-Road++ keys of the model config, with the paper values (§5.3, pixels at 1 m/px)
PLUS = {
    "NODE_RESAMPLING": True,  # training: target nodes moved to the mask maxima (§4.2)
    "RESAMPLE_RADIUS": 8,  # r, largest move of a target node
    "EXTENDED_LINE": True,  # classifier input: road mask along the extended pair line (§4.3)
    "EXTEND_LENGTH": 8,  # each extension, beyond the source and beyond the target
    "LINE_WIDTH": 3,  # width of the sampled line, "to simulate a road"
    "EXTEND_SAMPLES": 15,  # n, per extension
    "LINE_SAMPLES": 20,  # m, between the two nodes
    # training losses (models/losses.py); these defaults give SAM-Road's loss
    "MASK_LOSS_WEIGHT": 1.0,  # whole mask loss, against the topology loss
    "KEYPOINT_LOSS_WEIGHT": 1.0,  # keypoint channel of the mask criterion
    "ROAD_DICE_WEIGHT": 0.0,  # soft Dice on the road mask, added to the criterion
}
LINE_ACROSS = 3  # samples across the line width
# `optim` section: the paper trains with Adam at the base LR, i.e. AdamW without weight decay and
# with a constant LR; ema_decay is read by edgerunner.train (EMA callback)
OPTIM = {"weight_decay": 0.0, "warmup_frac": 0.0, "min_lr_factor": 1.0, "ema_decay": None}
AP_THRESHOLDS = 100  # binned AP: constant memory over the whole validation set
AP_MAX_PIXELS = 1 << 20  # per batch and mask; a regular stride beyond


class SAMRoadPP(SAMRoad):
    def __init__(
        self,
        cfg: Mapping[str, Any],
        optim: Mapping[str, Any] | None = None,
        augment: Mapping[str, Any] | None = None,
        infer: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
        viz_n: int = 4,
        viz_size: int = 256,
    ):
        """`cfg`: SAM-Road keys (SAM_VERSION, SAM_CKPT_PATH, PATCH_SIZE, BASE_LR,
        ENCODER_LR_FACTOR, NEIGHBOR_RADIUS...) and the SAM-Road++ keys of `PLUS`, distances in
        pixels at the patch GSD. `optim`: keys of `OPTIM`. `augment`: colour augmentation of the
        training batches (`data.augment.ColorJitter`). `infer` (graph extraction,
        `models.inference.GraphParams`) and `provenance` are only stored with the
        hyper-parameters, hence in every checkpoint.
        """
        cfg = {**PLUS, **cfg}
        if cfg.get("USE_SAM_DECODER") or cfg.get("NO_SAM"):
            raise ValueError("SAMRoadPP decodes the masks with SAM-Road's light decoder only")
        with contextlib.redirect_stdout(io.StringIO()):  # upstream prints every parameter name
            super().__init__(addict.Dict(cfg))
        line = (2 * int(cfg["EXTEND_SAMPLES"]) + int(cfg["LINE_SAMPLES"])) * LINE_ACROSS
        self.topo_net = TopoNetPP(
            self.map_decoder[0].in_channels, line if cfg["EXTENDED_LINE"] else 0
        )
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
        self.save_hyperparameters()

    # --- network ---

    def forward(
        self,
        rgb: Tensor,
        graph_points: Tensor,
        pairs: Tensor,
        valid: Tensor,
        pixel_valid: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Mask logits and probabilities [B, H, W, 2] (keypoint, road), then the classifier
        logits and probabilities [B, S, Q, 1] of `pairs`. Target nodes are resampled in training
        only, as in the paper."""
        x = (rgb.permute(0, 3, 1, 2) - self.pixel_mean) / self.pixel_std
        embeddings = self.image_encoder(x)
        mask_logits = self.map_decoder(embeddings).permute(0, 2, 3, 1)
        mask_scores = torch.sigmoid(mask_logits)
        resample = self.training and bool(self.config.NODE_RESAMPLING)
        topo_logits = self.topology(
            embeddings, mask_scores.detach(), graph_points, pairs, valid, pixel_valid, resample
        )
        return mask_logits, mask_scores, topo_logits, torch.sigmoid(topo_logits)

    def topology(
        self,
        embeddings: Tensor,
        masks: Tensor,
        points: Tensor,
        pairs: Tensor,
        valid: Tensor,
        pixel_valid: Tensor | None = None,
        resample: bool = False,
    ) -> Tensor:
        """Classifier logits [B, S, Q, 1] of `pairs` [B, S, Q, 2], indices into `points` [B, N, 2],
        from the image embeddings and the predicted masks [B, H, W, 2] (keypoint, road), which
        get no gradient from here.

        With `resample`, each target node first moves to the most probable node pixel (keypoint
        plus road probability) within RESAMPLE_RADIUS, never onto a pixel without image. The
        moved node gives the target features, the offset and the end of the extended line.
        """
        cfg = self.config
        batch, samples, queries, _ = pairs.shape
        index = pairs.reshape(batch, samples * queries, 2).long()
        rows = torch.arange(batch, device=points.device)[:, None]
        features = self.bilinear_sampler(embeddings, points)
        source, source_features = points[rows, index[..., 0]], features[rows, index[..., 0]]
        if resample:
            radius = float(cfg.RESAMPLE_RADIUS)
            nodes = move_to_peaks(points, masks.detach().sum(-1), radius, pixel_valid)
            target = nodes[rows, index[..., 1]]
            target_features = self.bilinear_sampler(embeddings, target)
        else:
            target, target_features = points[rows, index[..., 1]], features[rows, index[..., 1]]
        offset = (target - source) / float(cfg.NEIGHBOR_RADIUS)
        if cfg.EXTENDED_LINE:
            line = line_profile(
                source,
                target,
                masks.detach()[..., 1],
                extend=float(cfg.EXTEND_LENGTH),
                width=float(cfg.LINE_WIDTH),
                n_extend=int(cfg.EXTEND_SAMPLES),
                n_between=int(cfg.LINE_SAMPLES),
                n_across=LINE_ACROSS,
            )
        else:
            line = offset.new_zeros(batch, samples * queries, 0)
        return self.topo_net(source_features, target_features, offset, line, valid)

    def infer_topology(
        self, embeddings: Tensor, masks: Tensor, points: Tensor, pairs: Tensor, valid: Tensor
    ) -> Tensor:
        """Inference: classifier probabilities [B, S, Q] of `pairs`, nodes left in place."""
        return torch.sigmoid(self.topology(embeddings, masks, points, pairs, valid))[..., 0]

    def infer_toponet(self, *args: Any, **kwargs: Any) -> Tensor:
        raise NotImplementedError("SAM-Road++ also reads the masks: use infer_topology")

    # --- training and validation ---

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
            self._color_rng = torch.Generator().manual_seed(torch.initial_seed() + self.global_rank)
        return self._color_rng

    def _losses(self, batch: Batch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        mask_logits, mask_scores, topo_logits, topo_scores = self(
            batch["rgb"],
            batch["graph_points"],
            batch["pairs"],
            batch["valid"],
            batch["pixel_valid"],
        )
        mask_loss, topo_loss = compute_losses(
            mask_logits,
            topo_logits,
            batch,
            self.mask_criterion,
            self.topo_criterion,
            mask_weight=float(self.config.MASK_LOSS_WEIGHT),
            keypoint_weight=float(self.config.KEYPOINT_LOSS_WEIGHT),
            road_dice_weight=float(self.config.ROAD_DICE_WEIGHT),
        )
        return mask_loss, topo_loss, mask_scores, topo_scores

    def training_step(self, batch: Batch, batch_idx: int) -> Tensor:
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
        topo_gt = (1 - valid) * -1 + valid * batch["connected"].int()  # -1: ignored padding
        self.topo_f1.update(topo_scores, topo_gt.unsqueeze(-1))

    def on_validation_epoch_end(self) -> None:
        """Upstream IoU and topology F1, the threshold-free AP of both masks, and `val_select`,
        their mean with topology F1, a single number to follow the run."""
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

    # --- TensorBoard images ---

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
        rgb = F.interpolate(rgb.float(), size=(self.hparams.viz_size,) * 2, mode="area")
        grid = torchvision.utils.make_grid(rgb, nrow=n, pad_value=1.0)
        for tb in tbs:
            tb.experiment.add_image("train/augmented", grid.clamp(0, 1).cpu(), self.global_step)

    def _log_images(self, batch: Batch, mask_scores: Tensor) -> None:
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

    # --- optimizer ---

    def configure_optimizers(self) -> dict[str, Any]:
        """AdamW on the upstream parameter groups (encoder at BASE_LR × ENCODER_LR_FACTOR), then
        per step: linear warmup over `warmup_frac` of the steps and cosine down to
        `min_lr_factor` × each group's LR. The defaults (no decay, no warmup, factor 1) give the
        paper's Adam at a constant LR."""
        with contextlib.redirect_stdout(io.StringIO()):  # upstream prints the group sizes
            upstream = super().configure_optimizers()["optimizer"]
        o = self._optim
        positions = {id(p) for k, p in self.named_parameters() if "pos" in k.rsplit(".", 1)[-1]}
        groups = decay_groups(upstream.param_groups, float(o["weight_decay"]), positions)
        optimizer = torch.optim.AdamW(groups)
        total = self.trainer.estimated_stepping_batches
        if not math.isfinite(total):
            raise ValueError("the LR schedule needs a length: set trainer.max_steps")
        total = int(total)
        warmup, floor = warmup_steps(total, float(o["warmup_frac"])), float(o["min_lr_factor"])
        log.info("LR schedule: %d steps, %d of warmup, final factor %g", total, warmup, floor)
        sched = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: lr_factor(step, total, warmup, floor)
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": sched, "interval": "step"}}
