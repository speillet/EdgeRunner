"""States of the centreline pixels in edgerunner.diagnose, on small arrays."""

import numpy as np

from edgerunner import metrics
from edgerunner.diagnose import STATES, pixel_states, precision_at_recall


def test_each_miss_gets_its_cause() -> None:
    size, y = 120, 60
    graph, road = np.zeros((size, size), np.uint8), np.zeros((size, size), np.float32)
    graph[y, :20] = 1  # found up to x = 19 + 5
    road[y, :90] = 0.9  # mask up to x = 89 + 5
    points = np.array([[40.0, float(y)]])  # node within 10 px of x = 40
    state, peak = pixel_states(graph, road, points, threshold=0.5, tol=5, node_radius=10)
    names = [STATES[state[y, x]] for x in (0, 24, 35, 50, 51, 94, 95)]
    assert names == ["found", "found", "edge", "edge", "node", "node", "mask"]
    assert peak[y, 94] == np.float32(0.9) and peak[y, 95] == 0


def test_an_empty_prediction_is_missed_by_the_mask() -> None:
    empty = np.zeros((16, 16), np.uint8)
    state, _ = pixel_states(empty, empty.astype(np.float32), np.zeros((0, 2)), 0.5, 5, 10)
    assert (state == STATES.index("mask")).all()


def test_precision_is_read_on_the_curve_at_each_recall() -> None:
    prob = np.array([0.999, 0.9, 0.8, 0.7, 0.6, 0.1])
    target = np.array([1, 1, 0, 1, 0, 1])
    hist = metrics.histograms(prob, target)
    # one of the 4 positives is in the top bin: the curve starts at a recall of 0.25
    assert precision_at_recall(hist, (0.2, 0.5, 0.75, 1.0)) == {
        "0.2": None,
        "0.5": 1.0,
        "0.75": 0.75,
        "1.0": 0.6667,
    }
