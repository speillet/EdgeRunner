"""Scores of edgerunner.metrics on hand-made rasters."""

from __future__ import annotations

import math

import numpy as np
import pytest

from edgerunner import metrics


def line(row: int, c0: int = 10, c1: int = 90, size: int = 100) -> np.ndarray:
    img = np.zeros((size, size), np.uint8)
    img[row, c0:c1] = 1
    return img


def test_confusion_ignores_invalid_pixels() -> None:
    pred = np.array([[1, 1], [0, 0]], bool)
    target = np.array([[1, 0], [1, 0]], bool)
    valid = np.array([[True, False], [True, True]])
    assert metrics.confusion(pred, target, valid) == {"tp": 1, "fp": 0, "fn": 1}


@pytest.mark.parametrize(("offset", "matched"), [(2, True), (6, False)])
def test_centreline_match_within_tolerance(offset: int, matched: bool) -> None:
    valid = np.ones((100, 100), bool)
    m = metrics.centreline_match(line(50 + offset), line(50), valid, tol=3)
    assert m["pred"] == m["gt"] == 80
    assert m["pred_matched"] == m["gt_matched"] == (80 if matched else 0)


def test_extra_prediction_lowers_precision_only() -> None:
    valid = np.ones((100, 100), bool)
    pred = line(50) | line(20, 10, 50)  # the road + 40 px elsewhere
    match = metrics.centreline_match(pred, line(50), valid, 3)
    s = metrics.scores({f"graph_{k}": v for k, v in match.items()})
    assert s["graph_recall"] == 1.0
    assert s["graph_precision"] == pytest.approx(80 / 120)
    assert s["graph_f1"] == pytest.approx(2 * (2 / 3) / (1 + 2 / 3))


def test_invalid_pixels_are_not_scored() -> None:
    valid = np.ones((100, 100), bool)
    valid[:, 50:] = False
    m = metrics.centreline_match(line(50), line(50), valid, 3)
    assert m["pred"] == m["gt"] == 40


def test_f1_rules_without_road_or_prediction() -> None:
    nothing = metrics.scores({"road_tp": 0, "road_fp": 0, "road_fn": 0})
    assert math.isnan(nothing["road_f1"]) and math.isnan(nothing["road_iou"])
    only_fp = metrics.scores({"road_tp": 0, "road_fp": 5, "road_fn": 0})
    assert only_fp["road_f1"] == 0.0 and math.isnan(only_fp["road_recall"])


def test_pr_curve_finds_the_separating_threshold() -> None:
    prob = np.array([0.1, 0.2, 0.3, 0.71, 0.8, 0.9])
    target = np.array([0, 0, 0, 1, 1, 1])
    c = metrics.pr_curve(metrics.histograms(prob, target))
    assert c["best_f1"] == 1.0 and 0.3 < c["best_threshold"] <= 0.71
    assert c["recall"][0] == 1.0 and c["precision"][0] == 0.5  # threshold 0: all positive


def test_average_precision_weights_new_recall_at_each_threshold() -> None:
    hist = metrics.histograms(np.array([0.9, 0.8, 0.7, 0.1]), np.array([1, 0, 1, 0]))
    assert metrics.average_precision(hist) == pytest.approx((1 + 2 / 3) / 2)
    assert math.isnan(metrics.average_precision(hist * np.array([[1], [0]])))
