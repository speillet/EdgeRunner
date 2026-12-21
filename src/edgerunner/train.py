"""Train SAM-Road++ for a fixed number of steps: configs/train.yaml over configs/data.yaml.

    uv run python -m edgerunner.train [--config FILE] [--out DIR] [key=value ...]

`--config` defaults to configs/train.yaml; a trial passes its own copy. configs/data.yaml
(frozen) brings the data protocol, and the training config may override its training keys. The
validation patches keep the seed of data.yaml, as in edgerunner.evaluate. The run directory gets
config.yaml (resolved), tb/ (TensorBoard), last.ckpt (the weights after exactly `steps`
optimizer steps, which edgerunner.validate scores) and train.json, plus clearml.json when a
ClearML task mirrors the TensorBoard logs (edgerunner.tracking: CLEARML_* variables).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import Callback, EMAWeightAveraging, LearningRateMonitor
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import DictConfig, OmegaConf

from . import tracking
from .data.dataset import IGNSamRoadDataset, make_loaders
from .smoke import check_val

REPO = Path(__file__).resolve().parents[2]
DATA_CONFIG = REPO / "configs" / "data.yaml"
TRAIN_CONFIG = REPO / "configs" / "train.yaml"
SET_BY_STEPS = ("max_steps", "max_epochs", "val_check_interval", "check_val_every_n_epoch")


def plain(node: Any) -> dict[str, Any]:
    """Config node → resolved plain dict."""
    return cast(dict[str, Any], OmegaConf.to_container(node, resolve=True))


def load_config(
    config: str | Path = TRAIN_CONFIG, overrides: list[str] | None = None
) -> tuple[DictConfig, int]:
    """(configs/data.yaml, then `config`, then the `key=value` overrides; seed of the
    validation patches, the one of configs/data.yaml)."""
    protocol = OmegaConf.load(DATA_CONFIG)
    cfg = OmegaConf.merge(
        protocol, OmegaConf.load(config), OmegaConf.from_dotlist(list(overrides or []))
    )
    assert isinstance(cfg, DictConfig)
    for key in ("steps", "seed"):
        if key not in cfg:
            raise ValueError(f"{config}: `{key}` missing")
    return cfg, int(protocol.seed)


def model_config(cfg: DictConfig) -> dict[str, Any]:
    """SAM-Road keys of the label generator (data.yaml `upstream`), the model keys and the GSD."""
    return {**plain(cfg.upstream), **plain(cfg.model), "GSD": float(cfg.gsd)}


def provenance(data_root: str | Path) -> dict[str, Any]:
    """Versions a run depends on: git commits (repo, sam_road) and hashes of the data index."""

    def git(*args: str) -> str:
        try:
            run = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
        except OSError:  # no git on this machine
            return ""
        return run.stdout.strip() if run.returncode == 0 else ""

    out: dict[str, Any] = {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "sam_road": git("-C", "third_party/sam_road", "rev-parse", "HEAD"),
    }
    for name in ("tiles", "windows"):
        index = Path(data_root, "index", f"{name}.parquet").read_bytes()
        out[f"{name}_sha256"] = hashlib.sha256(index).hexdigest()
    return out


def ema_callback(optim: Any, accelerator: str = "auto") -> EMAWeightAveraging | None:
    """EMA of the weights when `optim.ema_decay` is set: validation and last.ckpt use it.

    Kept on the GPU when training on one: Lightning would place it where the model sits when the
    callback is set up, still the CPU, and copy every weight there after each step. "cuda" is the
    device of the rank (DDP selects it before that setup).
    """
    decay = optim.get("ema_decay")
    if not decay:
        return None
    gpu = accelerator in ("auto", "gpu", "cuda") and torch.cuda.is_available()
    return EMAWeightAveraging(device="cuda" if gpu else None, decay=float(decay))


def main(argv: list[str] | None = None, callbacks: Sequence[Callback] = ()) -> Path:
    """Train, then return the path of last.ckpt; `callbacks` join those of the run
    (edgerunner.debug times the steps with one)."""
    from .models.samroadpp import SAMRoadPP

    parser = argparse.ArgumentParser(description="Train SAM-Road++ for `steps` steps.")
    parser.add_argument("--config", type=Path, default=TRAIN_CONFIG)
    parser.add_argument("--out", type=Path, help="run directory (default outputs/train/<time>)")
    parser.add_argument("overrides", nargs="*", help="key=value, e.g. data_root=data/toy")
    args = parser.parse_intermixed_args(argv)
    cfg, eval_seed = load_config(args.config, args.overrides)
    out = args.out or Path("outputs/train", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))

    pl.seed_everything(int(cfg.seed), workers=True)
    torch.backends.cudnn.benchmark = True  # fixed input shapes
    torch.set_float32_matmul_precision("high")
    train_dl, val_dl = make_loaders(
        cfg.data_root, plain(cfg.upstream), gsd=cfg.gsd, seed=eval_seed, **plain(cfg.data)
    )
    assert isinstance(val_dl.dataset, IGNSamRoadDataset)
    check_val(val_dl.dataset, [str(f) for f in cfg.data.val_folds])
    origin = provenance(cfg.data_root)
    model = SAMRoadPP(
        model_config(cfg),
        optim=plain(cfg.optim),
        augment=plain(cfg.augment),
        infer=plain(cfg.infer),
        provenance=origin,
    )
    trainer_kw = {k: v for k, v in plain(cfg.trainer).items() if k not in SET_BY_STEPS}
    val_every = cfg.get("val_every")
    if val_every:  # in steps, across epochs (an epoch is data.samples_per_epoch patches)
        trainer_kw.update(val_check_interval=int(val_every), check_val_every_n_epoch=None)
    run_callbacks: list[Callback] = [LearningRateMonitor("step"), *callbacks]
    ema = ema_callback(cfg.optim, str(cfg.trainer.get("accelerator", "auto")))
    if ema is not None:
        run_callbacks.append(ema)
    trainer = pl.Trainer(
        **trainer_kw,
        max_steps=int(cfg.steps),
        max_epochs=-1,
        enable_checkpointing=False,  # last.ckpt only, written below
        logger=TensorBoardLogger(out, name="tb", version="", default_hp_metric=False),
        callbacks=run_callbacks,
    )
    if trainer.is_global_zero:
        out.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, out / "config.yaml", resolve=True)
        # ClearML task mirroring TensorBoard, when configured (edgerunner.tracking)
        job = os.environ.get("SLURM_JOB_ID")
        tags = [
            f"commit:{origin['commit'][:7]}" if origin["commit"] else "",
            f"job:{job}" if job else "",
        ]
        tracking.start(plain(cfg), out, tags)
    start = time.time()
    trainer.fit(model, train_dl, val_dl if val_every else None)
    trainer.save_checkpoint(out / "last.ckpt")
    if trainer.is_global_zero:
        summary = {"steps": trainer.global_step, "seconds": round(time.time() - start, 1)}
        (out / "train.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(out / "last.ckpt")
    return out / "last.ckpt"


if __name__ == "__main__":
    main()
