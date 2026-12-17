"""Window labels: geometry → masks / sat2graph graph / SAM-Road topology samples."""

from __future__ import annotations

import addict
import numpy as np
import pytest
import scipy.ndimage
import shapely
from affine import Affine

from edgerunner.data.labels import (
    LabelConfig,
    WindowGraphLabeler,
    centreline,
    render_window,
    topo_labels,
)
from edgerunner.data.roads import Roads
from edgerunner.data.transforms import mirror_points

pytestmark = pytest.mark.integration

GSD, P = 0.4, 256
INV = ~(Affine.translation(1000, 2000) @ Affine.scale(GSD, -GSD))  # patch (0, 0) at x=1000 y=2000
CFG = LabelConfig()
SAM = addict.Dict(
    PATCH_SIZE=P,
    TOPO_SAMPLE_NUM=64,
    ROAD_NMS_RADIUS=40,
    NEIGHBOR_RADIUS=160,
    MAX_NEIGHBOR_QUERIES=16,
)


def w(r: float, c: float) -> tuple[float, float]:
    """Patch pixel (row, col) → world (x, y)."""
    return 1000 + c * GSD, 2000 - r * GSD


def roads(*lines: list[tuple[float, float]]) -> Roads:
    return Roads.from_geoms([shapely.LineString([w(*p) for p in line]) for line in lines])


T_JUNCTION = roads([(128, -600), (128, 100)], [(128, 100), (128, 200)], [(128, 100), (700, 100)])


def test_t_junction_keypoints_and_border() -> None:
    lab = render_window(T_JUNCTION, INV, P, GSD, CFG)
    kp, road = lab.keypoint_mask, lab.road_mask
    assert kp.shape == road.shape == (P, P)
    assert kp[128, 100] == 1  # junction
    assert kp[128, 200] == 1  # dead end inside the patch
    assert kp[:, :20].max() == 0 and kp[236:, :].max() == 0  # roads leaving: no fake endpoint
    m = lab.margin
    assert m == 160 and len(lab.graph[(128 + m, 100 + m)]) == 3


def test_centreline_is_the_graph_1_px_wide_inside_the_road_mask() -> None:
    lab = render_window(T_JUNCTION, INV, P, GSD, CFG)
    line = centreline(lab, P)
    assert line[128, :201].all() and line[128:, 100].all()
    assert line.sum() == 201 + 127  # the two branches, junction counted once
    assert not (line & ~lab.road_mask.astype(bool)).any()


def test_road_mask_is_3_m_wide() -> None:
    road = render_window(T_JUNCTION, INV, P, GSD, CFG).road_mask
    col = road[:, 150]
    assert col[128] == 1 and 6 <= col.sum() <= 10  # 3 m = 8 px at 0.4 m


@pytest.mark.parametrize("frac", [0.0, 0.1, 0.5, 0.7, 0.9])
def test_roads_fall_in_the_pixel_that_holds_them(frac: float) -> None:
    """Pixel k covers [k, k + 1): a road at continuous column 10.7 is drawn in column 10."""
    vertical = roads([(-50, 10 + frac), (300, 10 + frac)])
    horizontal = roads([(20 + frac, -50), (20 + frac, 300)])
    one_px = LabelConfig(road_width_m=GSD)
    lab = render_window(vertical, INV, P, GSD, one_px)
    assert np.flatnonzero(lab.road_mask.any(0)).tolist() == [10]
    assert np.flatnonzero(centreline(lab, P).any(0)).tolist() == [10]
    lab = render_window(horizontal, INV, P, GSD, one_px)
    assert np.flatnonzero(lab.road_mask.any(1)).tolist() == [20]


def test_real_width_option() -> None:
    r = Roads.from_geoms([shapely.LineString([w(128, -600), w(128, 900)])], [10.0])
    road = render_window(r, INV, P, GSD, LabelConfig(road_width_m=None)).road_mask
    assert 23 <= road[:, 150].sum() <= 27  # 10 m = 25 px


def test_bridge_is_a_crossover_not_a_junction() -> None:
    lab = render_window(
        roads([(128, -600), (128, 900)], [(-600, 128), (900, 128)]), INV, P, GSD, CFG
    )
    assert lab.keypoint_mask[118:139, 118:139].max() == 0
    gen = WindowGraphLabeler(SAM, lab.graph, 10, 10, 80)
    m = lab.margin
    assert any(np.hypot(x - 128 - m, y - 128 - m) < 1 for x, y in gen.crossover_points)
    pts, _ = gen.sample_patch(((m, m), (m + P, m + P)))
    assert np.hypot(pts[:, 0] - 128, pts[:, 1] - 128).min() > 5  # excluded around the crossing


def test_parallel_roads_are_never_connected() -> None:
    lab = render_window(
        roads([(100, -600), (100, 900)], [(150, -600), (150, 900)]), INV, P, GSD, CFG
    )
    pts, samples = topo_labels(SAM, lab, P, GSD, CFG, seed=0)
    n_conn = 0
    for pairs, connected, valid in samples:
        for (s, t), c, v in zip(pairs, connected, valid, strict=True):
            if v:
                same_road = abs(pts[s, 1] - pts[t, 1]) < 10
                assert not (c and not same_road)
                n_conn += c
    assert n_conn > 0


@pytest.mark.parametrize("rot", [0, 1, 2, 3])
def test_points_follow_rotation(rot: int) -> None:
    lab = render_window(T_JUNCTION, INV, P, GSD, CFG)
    pts, _ = topo_labels(SAM, lab, P, GSD, CFG, rot=rot, seed=rot)
    road = np.rot90(lab.road_mask, rot, (0, 1))
    rc = np.clip(np.rint(pts[:, ::-1]).astype(int), 0, P - 1)  # (x, y) → (row, col)
    assert road[rc[:, 0], rc[:, 1]].mean() > 0.9


@pytest.mark.parametrize("rot", [0, 1, 2, 3])
def test_points_follow_rotation_and_mirror(rot: int) -> None:
    lab = render_window(T_JUNCTION, INV, P, GSD, CFG)
    pts, _ = topo_labels(SAM, lab, P, GSD, CFG, rot=rot, seed=rot)
    road = np.rot90(lab.road_mask, rot, (0, 1))[:, ::-1]
    rc = np.clip(np.rint(mirror_points(pts, P)[:, ::-1]).astype(int), 0, P - 1)
    assert road[rc[:, 0], rc[:, 1]].mean() > 0.9


def no_noise(monkeypatch: pytest.MonkeyPatch) -> None:
    """sample_patch adds N(0, 1 px) to the points: zero, the points are the graph's."""
    monkeypatch.setattr(np.random, "normal", lambda loc, scale, size: np.zeros(size))


@pytest.mark.parametrize("rot", [1, 2, 3])
def test_rotated_points_are_the_rotated_pixels(rot: int, monkeypatch: pytest.MonkeyPatch) -> None:
    no_noise(monkeypatch)
    lab = render_window(T_JUNCTION, INV, P, GSD, CFG)
    pts0, samples0 = topo_labels(SAM, lab, P, GSD, CFG, seed=1)
    pts, samples = topo_labels(SAM, lab, P, GSD, CFG, rot=rot, seed=1)
    x, y = pts0[:, 0], pts0[:, 1]  # np.rot90(a, 1, (0, 1)) sends pixel (x, y) to (y, P - 1 - x)
    expected = {1: (y, P - 1 - x), 2: (P - 1 - x, P - 1 - y), 3: (P - 1 - y, x)}[rot]
    np.testing.assert_allclose(pts, np.stack(expected, axis=1))
    assert samples == samples0  # same draws: only the coordinates turn


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("rot", [0, 1, 2, 3])
def test_keypoints_sit_at_the_centre_of_their_disks(
    rot: int, flip: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_noise(monkeypatch)
    lab = render_window(T_JUNCTION, INV, P, GSD, CFG)
    pts, _ = topo_labels(SAM, lab, P, GSD, CFG, rot=rot, seed=rot)
    kp = np.rot90(lab.keypoint_mask, rot, (0, 1))
    if flip:
        pts, kp = mirror_points(pts, P), kp[:, ::-1]
    disks, n = scipy.ndimage.label(kp)
    assert n == 2  # junction and dead end, both kept by the NMS
    for row, col in scipy.ndimage.center_of_mass(kp, disks, range(1, n + 1)):
        assert np.abs(pts - [col, row]).max(axis=1).min() < 0.25


def test_empty_window_gives_padding_sample() -> None:
    lab = render_window(Roads.from_geoms([]), INV, P, GSD, CFG)
    pts, samples = topo_labels(SAM, lab, P, GSD, CFG)
    assert pts.shape == (1, 2) and len(samples) == SAM.TOPO_SAMPLE_NUM
    assert not any(any(valid) for _, _, valid in samples)


def test_same_footprint_at_coarser_gsd() -> None:
    inv2 = ~(Affine.translation(1000, 2000) @ Affine.scale(0.8, -0.8))
    lab = render_window(T_JUNCTION, inv2, P // 2, 0.8, CFG)
    assert lab.keypoint_mask[64, 50] == 1 and lab.keypoint_mask[64, 100] == 1
