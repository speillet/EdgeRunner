from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from torch import Tensor

from edgerunner.evaluate import evaluate, tree_sha256


def empty_graph(images: Tensor) -> list[SimpleNamespace]:
    assert images.ndim == 4 and images.shape[-1] == 3
    return [
        SimpleNamespace(
            road=np.zeros(rgb.shape[:2]),
            keypoint=np.zeros(rgb.shape[:2]),
            points=np.empty((0, 2)),
            edges=np.empty((0, 2), dtype=int),
            score_topology=lambda points, pairs, valid: np.zeros(valid.shape),
        )
        for rgb in images
    ]


def test_trials_use_the_same_fold_and_patches_across_training_seeds(toy: Path, tmp_path: Path):
    results = []
    for seed in (9, 17):
        cfg = tmp_path / "train.yaml"
        cfg.write_text(f"seed: {seed}\n")
        out = evaluate(
            empty_graph,
            toy,
            tmp_path / str(seed),
            commit="abc123",
            training_config=cfg,
            steps=8,
            gsd=0.8,
            patch_size=128,
            max_patches=2,
        )
        result = json.loads(out.read_text())
        assert result["seed"] == seed
        assert result["config_sha256"] == hashlib.sha256(cfg.read_bytes()).hexdigest()
        assert result["folds"] == ["0"]
        assert result["patches"] == 2
        assert result["tolerance_m"] == 5
        assert result["steps"] == 8
        assert result["graph_f1"] == 0 and result["graph_precision"] is None
        results.append(result)
    assert results[0]["patches_sha256"] == results[1]["patches_sha256"]
    assert results[0]["bdtopo_sha256"] == results[1]["bdtopo_sha256"]
    assert results[0]["bdtopo_sha256"] == tree_sha256(toy / "bdtopo" / "troncon")


def test_bdtopo_fingerprint_follows_file_contents_and_names(tmp_path: Path) -> None:
    part = tmp_path / "troncon" / "dept=99"
    part.mkdir(parents=True)
    (part / "a.parquet").write_bytes(b"roads")
    first = tree_sha256(tmp_path / "troncon")
    assert tree_sha256(tmp_path / "troncon") == first
    (part / "a.parquet").write_bytes(b"roadz")  # re-exported file
    changed = tree_sha256(tmp_path / "troncon")
    assert changed != first
    (part / "a.parquet").rename(part / "b.parquet")
    assert tree_sha256(tmp_path / "troncon") not in (first, changed)
    (part / "b.parquet").rename(part / "a.parquet")
    (tmp_path / "troncon" / "dept=98").mkdir()
    (tmp_path / "troncon" / "dept=98" / "stale.parquet").write_bytes(b"old")  # left on the NVMe
    assert tree_sha256(tmp_path / "troncon") != changed
    with pytest.raises(FileNotFoundError):
        tree_sha256(tmp_path / "missing")


def test_incomplete_predictions_do_not_write_a_score(toy: Path, tmp_path: Path) -> None:
    cfg = tmp_path / "train.yaml"
    cfg.write_text("seed: 9\n")
    with pytest.raises(ValueError, match="zip"):
        evaluate(
            lambda _: [],
            toy,
            tmp_path,
            commit="abc123",
            training_config=cfg,
            steps=8,
            gsd=0.8,
            patch_size=128,
            max_patches=2,
        )
    assert not (tmp_path / "metrics.json").exists()


def test_predicted_edge_matches_the_toy_road(toy: Path, tmp_path: Path) -> None:
    cfg = tmp_path / "train.yaml"
    cfg.write_text("seed: 9\n")

    def horizontal_edge(images: Tensor) -> list[SimpleNamespace]:
        predictions = empty_graph(images)
        for prediction in predictions:
            prediction.points = np.array([[64, 62], [120, 62]])
            prediction.edges = np.array([[0, 1]])
        return predictions

    out = evaluate(
        horizontal_edge,
        toy,
        tmp_path,
        commit="abc123",
        training_config=cfg,
        steps=8,
        gsd=0.8,
        patch_size=128,
        max_patches=1,
    )
    result = json.loads(out.read_text())
    assert result["graph_precision"] == 1
    assert 0 < result["graph_recall"] < 1
    assert result["graph_f1"] > 0
