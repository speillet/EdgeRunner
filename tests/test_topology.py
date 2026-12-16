"""SAM-Road++ topology parts on small CPU tensors: no SAM, Lightning or file."""

import torch

from edgerunner.models.topology import TopoNetPP, line_profile, move_to_peaks


def test_targets_move_to_the_highest_pixel_within_the_radius() -> None:
    scores = torch.zeros(1, 32, 32)
    scores[0, 12, 15] = 0.9  # (x=15, y=12), 3.6 px from the first point
    scores[0, 25, 25] = 1.0  # higher, but beyond the radius of both points
    points = torch.tensor([[[12.0, 10.0], [30.2, 2.7]]])
    moved = move_to_peaks(points, scores, radius=4)
    assert moved[0].tolist() == [[15.0, 12.0], [30.0, 3.0]]  # second one: flat, only rounded


def test_pixels_without_image_are_never_chosen() -> None:
    scores = torch.zeros(1, 16, 16)
    scores[0, 5, 9], scores[0, 5, 3] = 1.0, 0.5
    valid = torch.ones(1, 16, 16, dtype=torch.bool)
    valid[0, :, 8:] = False
    assert move_to_peaks(torch.tensor([[[6.0, 5.0]]]), scores, 3.5, valid)[0, 0].tolist() == [3, 5]
    point = torch.tensor([[[6.4, 5.2]]])
    assert torch.equal(move_to_peaks(point, scores, 3.5, torch.zeros_like(valid)), point)


def test_ties_go_to_the_nearest_pixel_without_gradient() -> None:
    scores = torch.zeros(1, 16, 16)
    scores[0, 8, 2] = scores[0, 8, 12] = 1.0
    points = torch.tensor([[[10.0, 8.0]]], requires_grad=True)
    moved = move_to_peaks(points, scores, 8)
    assert moved[0, 0].tolist() == [12.0, 8.0] and not moved.requires_grad


def test_extended_line_reads_the_road_between_and_beyond_the_nodes() -> None:
    road = torch.zeros(1, 64, 64)
    road[0, 29:32, 8:40] = 1.0  # 3 px wide road from x = 8 to 39, centred on y = 30
    source = torch.tensor([[[20.0, 30.0], [24.0, 30.0]]])
    target = torch.tensor([[[30.0, 30.0], [36.0, 30.0]]])
    profile = line_profile(source, target, road, extend=8, width=3)
    assert profile.shape == (1, 2, (2 * 15 + 20) * 3)
    along = profile.view(2, 50, 3)
    assert torch.allclose(along[0], torch.ones(50, 3))  # the road goes on past both nodes
    assert torch.allclose(along[1, :35], torch.ones(35, 3))  # before the source, then between
    assert along[1, -3:].max() == 0  # the road stops 3 px after the second target


def test_extended_line_follows_a_rotated_image() -> None:
    road = torch.rand(1, 48, 48)
    source, target = torch.tensor([[[10.0, 20.0]]]), torch.tensor([[[30.0, 24.5]]])

    def rotate(p: torch.Tensor) -> torch.Tensor:  # np.rot90 / torch.rot90 of the image
        return torch.stack([p[..., 1], 47 - p[..., 0]], -1)

    expected = line_profile(source, target, road, extend=6, width=3)
    rotated = line_profile(rotate(source), rotate(target), road.rot90(1, (1, 2)), 6, 3)
    torch.testing.assert_close(rotated, expected)
    assert torch.isfinite(line_profile(source, source, road, 6, 3)).all()  # node with itself


def test_toponet_masks_the_padding_pairs() -> None:
    torch.manual_seed(0)
    net = TopoNetPP(feature_dim=8, line_dim=6).eval()
    valid = torch.tensor([[[True, False], [False, False]]])  # second sample: no valid pair
    source, target = torch.randn(1, 4, 8), torch.randn(1, 4, 8)
    offset, line = torch.randn(1, 4, 2), torch.rand(1, 4, 6)
    logits = net(source, target, offset, line, valid)
    assert logits.shape == (1, 2, 2, 1) and torch.isfinite(logits).all()
    padded = source.clone()
    padded[0, 1] += 10.0  # the padding pair of the first sample
    torch.testing.assert_close(net(padded, target, offset, line, valid)[0, 0, 0], logits[0, 0, 0])
    no_line = TopoNetPP(8, 0)(source, target, offset, line[..., :0], valid)
    assert no_line.shape == (1, 2, 2, 1)
