"""Train SAM-Road++ for a fixed number of steps: configs/train.yaml over configs/data.yaml.

    uv run python -m edgerunner.train [--config FILE] [--out DIR] [--resume] [--ckpt-minutes M]
        [key=value ...]

`--config` defaults to configs/train.yaml; a trial passes its own copy. configs/data.yaml
(frozen) brings the data protocol, and the training config may override its training keys. The
validation patches keep the seed of data.yaml, as in edgerunner.evaluate. The run directory gets
config.yaml (resolved), tb/ (TensorBoard), last.ckpt (the weights after exactly `steps`
optimizer steps, which edgerunner.validate scores) and train.json, plus clearml.json when a
ClearML task mirrors the TensorBoard logs (edgerunner.tracking: CLEARML_* variables).

A long run survives an interruption. Every `--ckpt-minutes` (30) it overwrites ckpt/last.ckpt, for
a job killed without warning. Under Slurm, the job's SIGUSR1 (sbatch --signal, sent before the time
limit) makes Lightning save hpc_ckpt_<n>.ckpt and requeue the job, at most MAX_REQUEUES times.
With `--resume`, a run continues from the newest of these checkpoints in `--out`; they are deleted
once last.ckpt is written. A resumed run reaches the same steps but draws other patches after the
restart: it is not bit-identical to an uninterrupted one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import time
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, cast

import lightning.pytorch as pl
import torch
from lightning.fabric.plugins.environments.slurm import SLURMEnvironment
from lightning.pytorch.callbacks import (
    Callback,
    EMAWeightAveraging,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import DictConfig, OmegaConf

from . import tracking
from .data.dataset import IGNSamRoadDataset, make_loaders
from .smoke import check_val

REPO = Path(__file__).resolve().parents[2]
DATA_CONFIG = REPO / "configs" / "data.yaml"
TRAIN_CONFIG = REPO / "configs" / "train.yaml"
SET_BY_STEPS = ("max_steps", "max_epochs", "val_check_interval", "check_val_every_n_epoch")
CKPT_MINUTES = 30.0  # periodic ckpt/last.ckpt, for a job killed without warning
MAX_REQUEUES = 3  # Slurm requeues of one job before it is left to time out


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


def resume_path(out: Path) -> Path | None:
    """Newest checkpoint an interrupted run left in `out`: hpc_ckpt_<n>.ckpt (Lightning, before a
    Slurm requeue) or ckpt/last.ckpt (periodic). None for a fresh run."""
    found = [p for p in [*out.glob("hpc_ckpt_*.ckpt"), out / "ckpt" / "last.ckpt"] if p.is_file()]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def periodic_checkpoint(out: Path, minutes: float) -> ModelCheckpoint | None:
    """ckpt/last.ckpt every `minutes` of training, overwritten; None when `minutes` <= 0."""
    if minutes <= 0:
        return None
    return ModelCheckpoint(
        dirpath=out / "ckpt",
        save_top_k=0,
        save_last=True,
        train_time_interval=timedelta(minutes=minutes),
        enable_version_counter=False,
    )


def requeue_plugin() -> SLURMEnvironment | None:
    """Under Slurm, the auto-requeue of Lightning, off once the job was requeued MAX_REQUEUES
    times (SLURM_RESTART_COUNT): a run too slow for its time limit must not loop."""
    if not SLURMEnvironment.detect():
        return None
    restarts = int(os.environ.get("SLURM_RESTART_COUNT") or 0)
    return SLURMEnvironment(auto_requeue=restarts < MAX_REQUEUES)


def shield_from_requeue_signal(requeue: bool) -> None:
    """Slurm sends SIGUSR1 to every process of the job step. It would kill the DataLoader workers
    and multiprocessing's resource tracker while Lightning saves the checkpoint of the requeue. They
    come from the forkserver, and an ignored signal stays ignored across exec: start the forkserver
    with SIGUSR1 ignored, then give the signal back to Lightning in this process. Once the requeues
    are used up (`requeue` False), this process ignores it too: the job runs on to its time limit
    (TIMEOUT) instead of dying 5 min before it."""
    from multiprocessing import forkserver

    previous = signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    forkserver.ensure_running()  # make_loaders uses the forkserver context
    if requeue:
        signal.signal(signal.SIGUSR1, previous)


def main(argv: list[str] | None = None, callbacks: Sequence[Callback] = ()) -> Path:
    """Train, then return the path of last.ckpt; `callbacks` join those of the run
    (edgerunner.debug times the steps with one)."""
    from .models.samroadpp import SAMRoadPP

    parser = argparse.ArgumentParser(description="Train SAM-Road++ for `steps` steps.")
    parser.add_argument("--config", type=Path, default=TRAIN_CONFIG)
    parser.add_argument("--out", type=Path, help="run directory (default outputs/train/<time>)")
    parser.add_argument(
        "--resume", action="store_true", help="continue from the newest checkpoint in --out"
    )
    parser.add_argument(
        "--ckpt-minutes",
        type=float,
        default=CKPT_MINUTES,
        help=f"periodic ckpt/last.ckpt (default {CKPT_MINUTES:g}; 0: none)",
    )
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
    periodic = periodic_checkpoint(out, args.ckpt_minutes)
    if periodic is not None:
        run_callbacks.append(periodic)
    resume = resume_path(out) if args.resume else None
    requeue = requeue_plugin()
    if requeue is not None:
        shield_from_requeue_signal(requeue.auto_requeue)
    trainer = pl.Trainer(
        **trainer_kw,
        max_steps=int(cfg.steps),
        max_epochs=-1,
        enable_checkpointing=periodic is not None,  # last.ckpt itself is written below
        default_root_dir=out,  # where Lightning saves hpc_ckpt_<n>.ckpt before a requeue
        plugins=requeue,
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
        tracking.start(plain(cfg), out, tags, resume=resume is not None)
    start = time.time()
    trainer.fit(model, train_dl, val_dl if val_every else None, ckpt_path=resume)
    trainer.save_checkpoint(out / "last.ckpt")
    if trainer.is_global_zero:
        shutil.rmtree(out / "ckpt", ignore_errors=True)  # last.ckpt supersedes them (~1 GB each)
        for hpc in out.glob("hpc_ckpt_*.ckpt"):
            hpc.unlink()
        summary = {
            "steps": trainer.global_step,
            "seconds": round(time.time() - start, 1),  # since the last (re)start
            "resumed_from": None if resume is None else resume.relative_to(out).as_posix(),
            "slurm_restarts": int(os.environ.get("SLURM_RESTART_COUNT") or 0),
        }
        (out / "train.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(out / "last.ckpt")
    return out / "last.ckpt"


if __name__ == "__main__":
    main()
