"""configs/data.yaml: metre settings resolve at the run GSD, loaders build from it."""

from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from edgerunner.smoke import build_loaders, load_config


def test_metres_follow_gsd() -> None:
    m = OmegaConf.to_container(load_config().upstream, resolve=True)
    assert (m["PATCH_SIZE"], m["NEIGHBOR_RADIUS"], m["ROAD_NMS_RADIUS"]) == (1024, 160, 40)
    m = OmegaConf.to_container(load_config(["gsd=0.8", "patch_size=512"]).upstream, resolve=True)
    assert (m["PATCH_SIZE"], m["NEIGHBOR_RADIUS"], m["ROAD_NMS_RADIUS"]) == (512, 80, 20)


@pytest.mark.integration
def test_loaders_from_config(toy: Path) -> None:
    c = load_config(
        [
            f"data_root={toy}",
            "patch_size=256",
            "data.num_workers=0",
            "data.batch_size=2",
            "data.val_max_patches=2",
            "upstream.TOPO_SAMPLE_NUM=16",
        ]
    )
    train_dl, val_dl = build_loaders(c)
    batch = next(iter(train_dl))
    assert batch["rgb"].shape == (2, 256, 256, 3) and batch["pairs"].shape[1] == 16
    assert len(val_dl.dataset) == 2


@pytest.mark.integration
def test_loaders_stop_on_an_empty_validation(toy: Path) -> None:
    """A 256 px patch at 0.8 m covers 1024 COG px, more than the 512 px toy eval windows."""
    c = load_config([f"data_root={toy}", "gsd=0.8", "patch_size=256", "data.num_workers=0"])
    with pytest.raises(ValueError, match=r"1024 COG px.*\(512 COG px.*patch_size <= 128"):
        build_loaders(c)
