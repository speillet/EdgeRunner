"""Callbacks du point d'entraînement : EMA des poids et score du meilleur checkpoint."""

from __future__ import annotations

from typing import Any

import pytest
from lightning.pytorch.callbacks import EMAWeightAveraging, ModelCheckpoint, WeightAveraging
from omegaconf import OmegaConf

from edgerunner.train import ema_callback, score_best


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
