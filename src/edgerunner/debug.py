"""Pipeline check, for debugging only: a training config cut to a few steps, trained, then scored.

    uv run python -m edgerunner.debug [--config FILE] [--out DIR] [--max-patches N] [key=value ...]
    just debug [key=value ...]            this machine's GPU, no Slurm (data/toy by default)
    just cluster debug [key=value ...]    sbatch/debug.slurm: DDP on 1 node x 3 A40, as a trial

The run takes the training config of a trial (configs/train.yaml by default) with DEBUG on top:
20 steps, a validation pass at steps 10 and 20 on 8 patches, then edgerunner.validate on
`--max-patches` patches. The `key=value` overrides come last and win, up to MAX_STEPS steps: a
longer run is a trial (sbatch/trial.slurm). A debug score never counts: the run goes to
outputs/debug/<time> or $DS/runs/debug_<job>, never into results.tsv, and debug.json marks it.
debug.json also gives the seconds per step and their extrapolation to the `steps` of the config:
the training time of a trial on this hardware, validation passes and data copy not included, when
the run keeps the gsd, patch size and batch size of the config (`changed_from_config` is empty).
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import Callback
from omegaconf import OmegaConf

from . import train, validate

DEBUG = (
    "steps=20",
    "val_every=10",
    "data.val_max_patches=8",  # patches of the validation passes during training
    "trainer.log_every_n_steps=1",
)
MAX_STEPS = 200
WARMUP_STEPS = 5  # not timed: data workers starting, cudnn benchmark
STEP_COST = ("gsd", "patch_size", "data.batch_size")  # same values: same work in each step


class StepTimer(Callback):
    """Seconds between consecutive training steps, validation passes left out; peak GPU memory."""

    def __init__(self) -> None:
        self.intervals: list[float] = []
        self.peak_gib: float | None = None
        self.gpu: str | None = None  # None: trained on the CPU
        self._last: float | None = None
        self._steps = 0

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if pl_module.device.type == "cuda":
            torch.cuda.synchronize(pl_module.device)  # the step's kernels, not only their launch
        now = time.perf_counter()
        self._steps += 1
        if self._last is not None and self._steps > WARMUP_STEPS:
            self.intervals.append(now - self._last)
        self._last = now

    def on_validation_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._last = None  # the step after a validation pass is not timed

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if pl_module.device.type == "cuda":
            self.peak_gib = torch.cuda.max_memory_allocated(pl_module.device) / 2**30
            self.gpu = torch.cuda.get_device_name(pl_module.device)


def _leave_process_group() -> tuple[int, int]:
    """(rank, world size) of the DDP run; the process group is closed, rank 0 scores alone."""
    dist = torch.distributed
    if not (dist.is_available() and dist.is_initialized()):
        return 0, 1
    rank, world = dist.get_rank(), dist.get_world_size()
    dist.destroy_process_group()
    return rank, world


def main(argv: list[str] | None = None) -> Path | None:
    parser = argparse.ArgumentParser(
        description="Debug run: a few steps of a training config, then its score (never a trial)."
    )
    parser.add_argument("--config", type=Path, default=train.TRAIN_CONFIG)
    parser.add_argument("--out", type=Path, help="run directory (default outputs/debug/<time>)")
    parser.add_argument("--max-patches", type=int, default=8, help="patches scored (default 8)")
    parser.add_argument("overrides", nargs="*", help="key=value, applied after the debug ones")
    args = parser.parse_intermixed_args(argv)
    overrides = [*DEBUG, *args.overrides]
    cfg, _ = train.load_config(args.config, overrides)
    if int(cfg.steps) > MAX_STEPS:
        parser.error(f"steps={cfg.steps} > {MAX_STEPS}: a longer run is a trial (trial.slurm)")
    trial_cfg = train.load_config(args.config)[0]
    budget = int(trial_cfg.steps)  # the steps of a trial with this config
    changed = [k for k in STEP_COST if OmegaConf.select(cfg, k) != OmegaConf.select(trial_cfg, k)]
    out = args.out or Path("outputs/debug", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))

    timer = StepTimer()
    ckpt = train.main(["--config", str(args.config), "--out", str(out), *overrides], [timer])
    rank, world = _leave_process_group()
    if rank != 0:
        return None
    gc.collect()  # the trainer, its model and its data workers, before scoring on the same GPU
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    origin = train.provenance(cfg.data_root)
    commit = (origin["commit"] or "unknown") + ("-dirty" if origin["dirty"] else "")
    metrics_path = validate.main(
        [str(ckpt), "--config", str(out / "config.yaml"), "--out", str(out), "--commit", commit]
        + ["--data-root", str(cfg.data_root), "--max-patches", str(args.max_patches)]
    )
    metrics = json.loads(metrics_path.read_text())
    step_s = statistics.median(timer.intervals) if timer.intervals else None
    report: dict[str, Any] = {
        "debug": True,  # never a trial score
        "commit": commit,
        "steps": metrics["steps"],
        "processes": world,
        "gpu": timer.gpu,
        "seconds_per_step": None if step_s is None else round(step_s, 3),
        "budget_steps": budget,
        "budget_hours": None if step_s is None else round(budget * step_s / 3600, 2),
        "changed_from_config": changed,  # not empty: budget_hours is not a trial's time
        "peak_gpu_gib": None if timer.peak_gib is None else round(timer.peak_gib, 2),
        "patches": metrics["patches"],
        "graph_f1": metrics["graph_f1"],
    }
    (out / "debug.json").write_text(json.dumps(report, indent=2) + "\n")
    if step_s is None:
        timing = "too few steps to time"
    else:
        timing = (
            f"{step_s:.2f} s/step: the {budget} steps of {args.config.name} would train in "
            f"{report['budget_hours']} h (validation passes and data copy not included"
        )
        timing += f"; {', '.join(changed)} changed: not a trial's time)" if changed else ")"
    peak = report["peak_gpu_gib"]
    memory = "no GPU" if peak is None else f"peak GPU memory {peak} GiB"
    print(
        f"debug run {out}: {report['steps']} steps on {world} x {report['gpu'] or 'CPU'}, "
        f"{timing}; {memory}; graph F1 {report['graph_f1']} "
        f"on {report['patches']} patches (debug only, never a trial score)"
    )
    return out / "debug.json"


if __name__ == "__main__":
    main()
