"""Training entry point: `just train key=value ...` (keys of configs/train.yaml)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import hydra
import lightning.pytorch as pl
import torch
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import (
    EarlyStopping,
    EMAWeightAveraging,
    LearningRateMonitor,
    ModelCheckpoint,
    WeightAveraging,
)
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from .data.dataset import make_loaders

REPO = Path(__file__).resolve().parents[2]


def plain(node: Any) -> dict[str, Any]:
    """Config node → resolved plain dict."""
    return cast(dict[str, Any], OmegaConf.to_container(node, resolve=True))


def build_loaders(cfg: DictConfig) -> tuple[DataLoader, DataLoader]:
    return make_loaders(
        cfg.data_root, plain(cfg.model), gsd=cfg.gsd, seed=cfg.seed, **plain(cfg.data)
    )


def provenance(data_root: str) -> dict[str, Any]:
    """Versions a run depends on: git commits (repo, sam_road) and hashes of the data index."""

    def git(*args: str) -> str:
        try:
            run = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
        except OSError:  # no git on this machine
            return ""
        return run.stdout.strip()

    out: dict[str, Any] = {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "sam_road": git("-C", "third_party/sam_road", "rev-parse", "HEAD"),
    }
    for name in ("tiles", "windows"):
        index = Path(data_root, "index", f"{name}.parquet").read_bytes()
        out[f"{name}_sha256"] = hashlib.sha256(index).hexdigest()[:16]
    return out


def ema_callback(optim: Any, accelerator: str = "auto") -> EMAWeightAveraging | None:
    """EMA of the weights when `optim.ema_decay` is set: validation and checkpoints use it.

    Kept on the GPU when training on one: Lightning would place it where the model sits when the
    callback is set up, still the CPU, and copy every weight there after each step. "cuda" is the
    device of the rank (DDP selects it before that setup).
    """
    decay = optim.get("ema_decay")
    if not decay:
        return None
    gpu = accelerator in ("auto", "gpu", "cuda") and torch.cuda.is_available()
    return EMAWeightAveraging(device="cuda" if gpu else None, decay=float(decay))


def early_stop_callback(stop: Any) -> EarlyStopping | None:
    """Stops the run once `stop.monitor` has not improved for `stop.patience` validations (one per
    epoch); none without a monitor.

    The LR schedule still spans trainer.max_epochs: an early stop ends the run before the LR is
    down. The checkpoints keep the best epoch on val_select, whatever the monitor.
    """
    if not stop or not stop.get("monitor"):
        return None
    return EarlyStopping(
        monitor=stop["monitor"],
        mode=stop.get("mode", "min"),
        patience=int(stop["patience"]),
        min_delta=float(stop.get("min_delta", 0.0)),
        verbose=True,  # the log says when and why the run stopped
        log_rank_zero_only=True,
    )


def score_best(
    trainer: pl.Trainer, model: pl.LightningModule, val_dl: DataLoader
) -> Mapping[str, float]:
    """Validation metrics of the best checkpoint, kept out of the logs: they would end the
    validation curves with a point of another checkpoint.

    Weight averaging callbacks are dropped first: their validation hooks would swap the weights
    of the best checkpoint (the average at its epoch) with the average at the end of the run.
    """
    trainer.loggers = []
    run = cast(Any, trainer)  # Trainer.callbacks is set at run time: unknown to pyright
    run.callbacks = [c for c in run.callbacks if not isinstance(c, WeightAveraging)]
    (metrics,) = trainer.validate(model, val_dl, ckpt_path="best", verbose=False)
    return metrics


@hydra.main(config_path="../../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    from .models.sam_road import SAMRoadModule

    pl.seed_everything(cfg.seed, workers=True)
    torch.backends.cudnn.benchmark = True  # fixed input shapes
    torch.set_float32_matmul_precision("high")
    out = HydraConfig.get().runtime.output_dir
    train_dl, val_dl = build_loaders(cfg)
    model = SAMRoadModule(
        plain(cfg.model),
        optim=plain(cfg.optim),
        augment=plain(cfg.augment),
        provenance=provenance(cfg.data_root),
    )
    ckpt = ModelCheckpoint(  # val_select: mean of road AP, keypoint AP and topo F1
        f"{out}/ckpt",
        "{epoch:02d}-{val_select:.4f}",
        monitor="val_select",
        mode="max",
        save_top_k=3,
        save_last=True,
    )
    callbacks = [ckpt, LearningRateMonitor("step")]
    for extra in (
        ema_callback(cfg.optim, cfg.trainer.accelerator),
        early_stop_callback(cfg.get("early_stop")),
    ):
        if extra is not None:
            callbacks.append(extra)
    trainer = pl.Trainer(
        **plain(cfg.trainer),
        logger=TensorBoardLogger(out, name="tb", version="", default_hp_metric=False),
        callbacks=callbacks,
    )
    if cfg.clearml and trainer.is_global_zero:  # mirrors the TensorBoard logs
        from clearml import Task

        task = Task.init(
            project_name=cfg.clearml_project,
            task_name=cfg.run_name,
            auto_connect_frameworks={"pytorch": False, "tensorboard": True},
            reuse_last_task_id=False,
        )
        task.connect(plain(cfg), name="hydra")
    trainer.fit(model, train_dl, val_dl, ckpt_path=cfg.ckpt_path)
    if ckpt.best_model_path:  # none under fast_dev_run
        # score of the run (one fold of the cross-validation): best checkpoint on the val folds
        metrics = score_best(trainer, model, val_dl)
        if trainer.is_global_zero:
            folds = [str(f) for f in cfg.data.val_folds]
            summary = {"val_folds": folds, "best_ckpt": ckpt.best_model_path}
            Path(out, "metrics.json").write_text(json.dumps({**summary, **metrics}, indent=2))


if __name__ == "__main__":
    main()
