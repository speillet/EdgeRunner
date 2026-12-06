"""Evaluation: graph extraction from masks, checkpoint lookup, report on the toy set."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.spatial
import torch

from edgerunner.models.inference import (
    GraphParams,
    edges_from_scores,
    graph_points,
    neighbour_pairs,
)

pytestmark = pytest.mark.integration  # loads the sam_road submodule

P = GraphParams(keypoint_nms=5, road_nms=20, neighbor_radius=50, max_neighbors=4)


def test_graph_points_keep_the_keypoint_and_space_road_points() -> None:
    road = np.zeros((128, 128), np.float32)
    road[60:63, 10:118] = 0.9
    keypoint = np.zeros_like(road)
    keypoint[59:64, 62:67] = 0.8
    keypoint[61, 64] = 0.95
    pts = graph_points(keypoint, road, P)
    assert [64, 61] in pts.tolist()
    assert set(pts[:, 1]) <= {60, 61, 62} and len(pts) >= 4
    assert scipy.spatial.distance.pdist(pts).min() > P.road_nms


def test_neighbour_pairs_within_radius_and_padding() -> None:
    pairs, valid = neighbour_pairs(np.array([[0, 0], [30, 0], [60, 0], [200, 0]], float), P)
    assert pairs.shape == (4, 4, 2) and valid.sum(1).tolist() == [1, 2, 1, 0]
    assert pairs[0, 0].tolist() == [0, 1]
    assert (pairs[3, :, 1] == 3).all()  # no neighbour: the point with itself, invalid


def test_edges_average_both_directions() -> None:
    pairs, valid = neighbour_pairs(np.array([[0, 0], [30, 0], [60, 0]], float), P)
    scores = np.zeros(valid.shape)
    for i, j, s in ((0, 1, 0.9), (1, 0, 0.3), (1, 2, 0.2), (2, 1, 0.4)):
        scores[i, np.flatnonzero(valid[i] & (pairs[i, :, 1] == j))[0]] = s
    edges, mean = edges_from_scores(pairs, valid, scores, 0.5)
    assert edges.tolist() == [[0, 1]] and mean == pytest.approx([0.6])  # 1-2: 0.3 < 0.5


def test_resolve_prefers_the_best_checkpoint_even_after_a_move(tmp_path: Path) -> None:
    from edgerunner.evaluate import resolve

    run = tmp_path / "run"
    (run / "ckpt").mkdir(parents=True)
    (run / ".hydra").mkdir()
    (run / ".hydra" / "config.yaml").write_text("{}")
    best = run / "ckpt" / "epoch=03-val_loss=0.1000.ckpt"
    for f in (best, run / "ckpt" / "last.ckpt"):
        f.touch()
    (run / "metrics.json").write_text(json.dumps({"best_ckpt": f"/old/run/ckpt/{best.name}"}))
    assert resolve(run) == (best, run)
    assert resolve(run / "ckpt" / "last.ckpt") == (run / "ckpt" / "last.ckpt", run)
    (run / "metrics.json").unlink()
    assert resolve(run)[0] == run / "ckpt" / "last.ckpt"


@pytest.mark.slow
def test_report_on_the_toy_set(tmp_path: Path, toy: Path) -> None:
    import geopandas as gpd

    from edgerunner.evaluate import evaluate
    from edgerunner.models.sam_road import SAMRoadModule

    from .test_dataset import sam_cfg

    stub = tmp_path / "stub.pth"
    torch.save({"image_encoder.pos_embed": torch.zeros(1, 64, 64, 768)}, stub)
    cfg = dict(sam_cfg(256, 0.4), SAM_VERSION="vit_b", SAM_CKPT_PATH=str(stub), BASE_LR=1e-3,
               ENCODER_LR_FACTOR=0.1)  # fmt: skip
    module = SAMRoadModule(cfg, provenance={"commit": "abc"})
    run = tmp_path / "run"
    (run / "ckpt").mkdir(parents=True)
    ckpt = {"state_dict": module.state_dict(), "hyper_parameters": dict(module.hparams)}
    torch.save(ckpt, run / "ckpt" / "last.ckpt")
    stub.unlink()  # the evaluation must not need the SAM weights of the training node
    (run / ".hydra").mkdir()
    (run / ".hydra" / "config.yaml").write_text("patch_size: 256\ndata:\n  val_folds: ['4']\n")

    overrides = [f"data_root={toy}", "data.num_workers=0", "data.batch_size=3", "eval.figures=3"]
    out = evaluate(run, overrides, device="cpu")

    assert out == run / "eval_4"
    m = json.loads((out / "metrics.json").read_text())
    assert m["patches"] == 4 and m["provenance"]["commit"] == "abc"
    assert set(m["best_thresholds"]) == {"road", "keypoint", "topo"}
    assert {"graph_f1", "graph_precision", "graph_recall", "road_iou", "topo_f1"} <= set(m)
    assert len(pd.read_csv(out / "patches.csv")) == 4
    page = (out / "report.html").read_text()
    figures = sorted((out / "figures").glob("*.jpg"))
    assert figures and all(f"figures/{f.name}" in page for f in figures)
    patches = gpd.read_file(out / "predictions.gpkg", layer="patches")
    assert patches.crs.to_epsg() == 2154 and len(patches) == 4
    assert np.allclose(patches.geometry.area, (256 * 0.4) ** 2)  # 102.4 m sides
