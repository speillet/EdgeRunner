"""SAMRoadPP on CPU at 256 px with a stub SAM checkpoint (only the position embedding), then the
training and validation entry points on the synthetic tiles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from edgerunner.data.dataset import collate

from .test_dataset import make, sam_cfg

pytestmark = [pytest.mark.slow, pytest.mark.integration]


@pytest.fixture(scope="module")
def stub(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("sam") / "stub.pth"
    torch.save({"image_encoder.pos_embed": torch.zeros(1, 64, 64, 768)}, path)
    return path


@pytest.fixture(scope="module")
def module(stub: Path) -> Any:
    from edgerunner.models.samroadpp import SAMRoadPP

    torch.manual_seed(0)
    cfg = dict(
        sam_cfg(256, 0.4),
        SAM_VERSION="vit_b",
        SAM_CKPT_PATH=str(stub),
        BASE_LR=1e-3,
        ENCODER_LR_FACTOR=0.1,
        GSD=0.4,
        RESAMPLE_RADIUS=20,  # 8 m at 0.4 m/px, as configs/train.yaml
        EXTEND_LENGTH=20,
        LINE_WIDTH=8,
    )
    infer = {"road_nms": 40.0, "keypoint_nms": 20.0}
    return SAMRoadPP(cfg, infer=infer, augment={"color": False})


def batch_of(module: Any, toy: Path, n: int = 2) -> dict[str, Any]:
    return module.on_after_batch_transfer(collate([make(toy, ["0"])[i] for i in range(n)]), 0)


def test_losses_are_finite_and_safe_without_roads(module: Any, toy: Path) -> None:
    module.train()
    batch = batch_of(module, toy)
    mask_loss, topo_loss, scores, topo = module._losses(batch)
    assert torch.isfinite(mask_loss) and torch.isfinite(topo_loss) and topo_loss > 0
    assert scores.shape == (2, 256, 256, 2) and topo.shape == (*batch["valid"].shape, 1)
    (mask_loss + topo_loss).backward()
    assert module.topo_net.pair_proj.weight.grad is not None
    module.zero_grad()
    batch["valid"] = torch.zeros_like(batch["valid"])  # road-less batch
    assert module._losses(batch)[1].item() == 0.0


def test_target_nodes_move_in_training_only(
    module: Any, toy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import edgerunner.models.samroadpp as samroadpp

    calls: list[float] = []
    original = samroadpp.move_to_peaks

    def spy(points: torch.Tensor, scores: torch.Tensor, radius: float, *args: Any) -> Any:
        calls.append(radius)
        return original(points, scores, radius, *args)

    monkeypatch.setattr(samroadpp, "move_to_peaks", spy)
    batch = batch_of(module, toy, 1)
    args = (batch["rgb"], batch["graph_points"], batch["pairs"], batch["valid"])
    with torch.no_grad():
        module.eval()
        module(*args, batch["pixel_valid"])
        assert calls == []
        module.train()
        module(*args, batch["pixel_valid"])
        assert calls == [20.0]
        monkeypatch.setitem(module.config, "NODE_RESAMPLING", False)  # ablation of Table 4
        module(*args, batch["pixel_valid"])
        assert calls == [20.0]


def test_adam_at_a_constant_lr_as_in_the_paper(
    module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "_trainer", SimpleNamespace(estimated_stepping_batches=10))
    conf = module.configure_optimizers()
    opt, sched = conf["optimizer"], conf["lr_scheduler"]["scheduler"]
    assert isinstance(opt, torch.optim.AdamW) and conf["lr_scheduler"]["interval"] == "step"
    assert {g["weight_decay"] for g in opt.param_groups} == {0.0}
    first = sched.get_last_lr()
    assert sorted(set(first)) == pytest.approx([1e-4, 1e-3])  # encoder, then the rest
    for _ in range(5):
        opt.step()
        sched.step()
    assert sched.get_last_lr() == pytest.approx(first)


def test_reloaded_checkpoint_predicts_what_the_evaluation_scores(
    module: Any, toy: Path, tmp_path: Path
) -> None:
    from edgerunner.models.inference import GraphParams, Predictor, load_checkpoint

    path = tmp_path / "model.ckpt"
    hp = dict(module.hparams)
    torch.save({"hyper_parameters": hp, "state_dict": module.state_dict(), "global_step": 7}, path)
    model, meta = load_checkpoint(path)
    assert meta["global_step"] == 7 and not model.training
    assert model.hparams["cfg"]["SAM_CKPT_PATH"] == hp["cfg"]["SAM_CKPT_PATH"]
    batch = collate([make(toy, ["4"], mode="eval")[0]])
    params = GraphParams.from_config(model.hparams["infer"], model.hparams["cfg"])
    # low thresholds: an untrained network gives nodes, pairs and edges to check
    predict = Predictor(model, GraphParams(**{**params.__dict__, "road_threshold": 0.0}))
    (pred,) = predict(batch["rgb"])
    assert pred.road.shape == pred.keypoint.shape == (256, 256)
    assert len(pred.points) > 1 and pred.points.shape[1] == 2
    if len(pred.edges):
        assert pred.edges.min() >= 0 and pred.edges.max() < len(pred.points)
    scores = pred.score_topology(batch["graph_points"][0], batch["pairs"][0], batch["valid"][0])
    assert scores.shape == batch["valid"][0].shape
    assert np.all((scores >= 0) & (scores <= 1)) and not scores[~batch["valid"][0].numpy()].any()


def test_train_then_validate_on_the_synthetic_tiles(
    stub: Path, toy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The chain of a trial: a training config, 2 steps, last.ckpt, then metrics.json."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from edgerunner import train, validate

    for name in ("CLEARML", "CLEARML_API_HOST"):  # ClearML off: TensorBoard only
        monkeypatch.delenv(name, raising=False)

    config = OmegaConf.load(train.TRAIN_CONFIG)
    config.steps, config.seed, config.val_every, config.sam_ckpt = 2, 7, 2, str(stub)
    trial = tmp_path / "train.yaml"
    OmegaConf.save(config, trial)  # interpolations kept, as a trial's copy
    run = tmp_path / "run"
    overrides = [
        f"data_root={toy}",
        "patch_size=256",  # 512 COG px: the size of the toy eval windows
        "data.batch_size=1",
        "data.num_workers=0",
        "data.samples_per_epoch=4",
        "data.val_max_patches=1",
        "upstream.TOPO_SAMPLE_NUM=16",
        "trainer.accelerator=cpu",
        "trainer.precision=32-true",
    ]
    ckpt = train.main(["--config", str(trial), "--out", str(run), *overrides])
    assert ckpt == run / "last.ckpt" and ckpt.is_file()
    assert json.loads((run / "train.json").read_text())["steps"] == 2
    assert OmegaConf.load(run / "config.yaml").model.RESAMPLE_RADIUS == 20  # 8 m at 0.4 m/px
    out = validate.main(
        [str(ckpt), "--config", str(trial), "--out", str(run), "--commit", "a" * 40]
        + ["--data-root", str(toy), "--max-patches", "2"]
    )
    metrics = json.loads(out.read_text())
    assert metrics["steps"] == 2 and metrics["seed"] == 7 and metrics["commit"] == "a" * 40
    assert metrics["config_sha256"] == hashlib.sha256(trial.read_bytes()).hexdigest()
    assert metrics["folds"] == ["0"] and metrics["patch_size"] == 256 and metrics["patches"] == 2
    assert "graph_f1" in metrics

    # the final scores join the training curves of the run; no ClearML task without its keys
    events = EventAccumulator(str(run / "tb"))
    events.Reload()
    scalars = events.Tags()["scalars"]
    assert "val_loss" in scalars and "final/road_ap" in scalars  # train_loss: every 20 steps
    [point] = events.Scalars("final/road_ap")
    assert (point.step, point.value) == (2, pytest.approx(metrics["road_ap"]))
    assert not (run / "clearml.json").exists()
