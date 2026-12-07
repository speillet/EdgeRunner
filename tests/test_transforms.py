import numpy as np

from edgerunner.data.transforms import mirror_points, visible_pairs


def test_visible_pairs_checks_both_endpoints_and_image_bounds() -> None:
    pixels = np.ones((3, 4), dtype=bool)
    pixels[1, 2] = False
    points = np.array([[0, 0], [1, 1], [2, 1], [-1, 0], [4, 1], [1, 3]])
    pairs = np.array([[[0, 1], [0, 2], [2, 1], [0, 3], [0, 4], [5, 1]]])
    assert visible_pairs(points, pairs, pixels).tolist() == [
        [True, False, False, False, False, False]
    ]


def test_mirror_points_follow_the_flipped_pixels() -> None:
    img = np.zeros((5, 5), dtype=bool)
    img[1, 3] = True  # row 1, col 3: point (x=3, y=1)
    points = np.array([[3.0, 1.0], [0.0, 4.0]])
    mirrored = mirror_points(points, 5)
    assert mirrored.tolist() == [[1.0, 1.0], [4.0, 4.0]]
    x, y = mirrored[0].astype(int)
    assert img[:, ::-1][y, x]
    assert points.tolist() == [[3.0, 1.0], [0.0, 4.0]]  # input untouched
