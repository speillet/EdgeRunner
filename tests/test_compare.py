"""Comparaison des runs à partir de leurs metrics.json et rapports d'évaluation."""

import json
import math
from pathlib import Path

import pytest

from edgerunner.compare import compare


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_one_column_per_run_with_its_training_and_eval_scores(tmp_path: Path) -> None:
    ref, full, running = tmp_path / "ref", tmp_path / "full", tmp_path / "running"
    write(ref / "metrics.json", {"val_folds": ["0"], "best_ckpt": "a.ckpt", "val_select": 0.5})
    write(full / "metrics.json", {"val_select": 0.6, "road_ap": 0.7})
    report = {
        "run": "x",
        "graph_f1": 0.8,
        "road_iou": None,  # NaN in the report
        "provenance": {"dirty": False},
        "best_thresholds": {"road": {"threshold": 0.4, "f1": 0.9}, "topo": {"f1": None}},
    }
    write(full / "eval_0" / "metrics.json", report)
    write(full / "eval_ext_test" / "metrics.json", {"graph_f1": 0.7})
    running.mkdir()  # no file yet: empty column

    table = compare([ref, full, running])
    assert list(table.columns) == ["ref", "full", "running"]
    assert list(table.index) == [
        "val_select",
        "road_ap",
        "eval_0.graph_f1",
        "eval_0.road_best_f1",
        "eval_ext_test.graph_f1",
    ]
    assert table.loc["eval_0.road_best_f1", "full"] == pytest.approx(0.9)
    assert table.loc["val_select", "ref"] == pytest.approx(0.5)
    assert math.isnan(table.loc["road_ap", "ref"]) and table["running"].isna().all()


def test_cross_validation_directory_gives_the_mean_of_its_folds(tmp_path: Path) -> None:
    for k, score in ((0, 0.4), (1, 0.6)):
        write(tmp_path / "cv" / f"fold{k}" / "metrics.json", {"val_select": score})
    table = compare([tmp_path / "cv"])
    assert table.loc["val_select", "cv"] == pytest.approx(0.5)
    assert table.loc["folds", "cv"] == 2


def test_same_folder_names_keep_their_paths(tmp_path: Path) -> None:
    a, b = tmp_path / "a" / "run", tmp_path / "b" / "run"
    write(a / "metrics.json", {"val_select": 0.1})
    write(b / "metrics.json", {"val_select": 0.2})
    assert list(compare([a, b]).columns) == [str(a), str(b)]


def test_missing_run_directory_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        compare([tmp_path / "typo"])
