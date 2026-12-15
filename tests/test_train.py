"""Callbacks du point d'entraînement : EMA des poids, arrêt anticipé et score du meilleur
checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from hydra import compose, initialize_config_dir
from lightning.pytorch.callbacks import (
    EarlyStopping,
    EMAWeightAveraging,
    ModelCheckpoint,
    WeightAveraging,
)
from omegaconf import OmegaConf

from edgerunner.train import early_stop_callback, ema_callback, score_best

CONFIGS = str(Path(__file__).resolve().parents[1] / "configs")


@pytest.mark.parametrize("stop", [None, {"monitor": None, "patience": 10}])
def test_no_early_stop_without_a_monitor(stop: dict | None) -> None:
    assert early_stop_callback(None if stop is None else OmegaConf.create(stop)) is None


def test_early_stop_on_val_loss_by_default() -> None:
    """configs/train.yaml: stop after 10 epochs without a lower val_loss."""
    with initialize_config_dir(CONFIGS, version_base="1.3"):
        cfg = compose("train")
    stop = early_stop_callback(cfg.early_stop)
    assert isinstance(stop, EarlyStopping)
    assert (stop.monitor, stop.mode, stop.patience, stop.min_delta) == ("val_loss", "min", 10, 0)


def test_early_stop_on_val_select() -> None:
    stop = early_stop_callback(
        OmegaConf.create({"monitor": "val_select", "mode": "max", "patience": 5})
    )
    assert isinstance(stop, EarlyStopping)
    assert (stop.monitor, stop.mode, stop.patience) == ("val_select", "max", 5)


@pytest.mark.parametrize("decay", [None, 0])
def test_no_ema_unless_a_decay_is_set(decay: float | None) -> None:
    assert ema_callback(OmegaConf.create({"ema_decay": decay})) is None
    assert ema_callback(OmegaConf.create({"weight_decay": 0.05})) is None  # former configs


def test_ema_on_cpu_when_training_on_cpu() -> None:
    ema = ema_callback(OmegaConf.create({"ema_decay": 0.999}), accelerator="cpu")
    assert isinstance(ema, EMAWeightAveraging) and ema._device is None


class FakeTrainer:
    """What score_best uses of a Trainer; records the callbacks active during validate."""

    def __init__(self, callbacks: list[Any]) -> None:
        self.loggers: list[Any] = [object()]
        self.callbacks = callbacks
        self.seen: tuple[list[Any], str] | None = None

    def validate(self, model: Any, dl: Any, ckpt_path: str, verbose: bool) -> list[dict]:
        self.seen = (list(self.callbacks), ckpt_path)
        return [{"val_select": 0.5}]


def test_best_checkpoint_scored_without_the_weight_average() -> None:
    """The EMA callback would swap the loaded best weights with the average at the end."""
    ckpt = ModelCheckpoint()
    trainer = FakeTrainer([ckpt, EMAWeightAveraging(decay=0.9)])
    metrics = score_best(trainer, None, None)  # type: ignore[arg-type]
    assert metrics == {"val_select": 0.5} and trainer.loggers == []
    assert trainer.seen is not None
    callbacks, ckpt_path = trainer.seen
    assert ckpt_path == "best" and callbacks == [ckpt]
    assert not any(isinstance(c, WeightAveraging) for c in callbacks)
