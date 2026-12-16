"""Topology parts of SAM-Road++ (Yin et al., arXiv 2411.16733), in plain PyTorch.

- `move_to_peaks`: node-guided resampling (§4.2). In training, each target node moves to the most
  probable pixel of the predicted mask near it, as the nodes found by NMS at inference.
- `line_profile`: the "extended-line" input (§4.3). The road mask is sampled along the segment
  between two nodes and along its extensions beyond both nodes.
- `TopoNetPP`: SAM-Road's connectivity classifier (htcr/sam_road `TopoNet`, MIT) reading these
  inputs.

Written from the paper: the authors' code has no licence. Coordinates are (x, y) pixels of the
patch, pixel centres at integers, as `graph_points` in edgerunner.data and the inference NMS.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn


def move_to_peaks(
    points: Tensor, scores: Tensor, radius: float, pixel_valid: Tensor | None = None
) -> Tensor:
    """Node-guided resampling: each point moved to the highest `scores` pixel within `radius`.

    points float [B, N, 2] (x, y), scores [B, H, W], pixel_valid bool [B, H, W]: pixels without
    image are never chosen. Returns float [B, N, 2], on pixel centres. Ties go to the pixel
    nearest to the point, so a flat score map only rounds the points. A point with no valid pixel
    within `radius` keeps its position. No gradient flows through the move.
    """
    _, height, width = scores.shape
    span = torch.arange(-int(radius), int(radius) + 1, device=points.device)
    dy, dx = torch.meshgrid(span, span, indexing="ij")
    disk = dx.square() + dy.square() <= radius * radius
    offsets = torch.stack([dx[disk], dy[disk]], -1)  # [K, 2] (x, y)
    candidates = points.detach().round().long().unsqueeze(2) + offsets  # [B, N, K, 2]
    x, y = candidates[..., 0], candidates[..., 1]
    usable = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    flat = (y.clamp(0, height - 1) * width + x.clamp(0, width - 1)).flatten(1)
    values = scores.detach().float().flatten(1).gather(1, flat).view(usable.shape)
    if pixel_valid is not None:
        usable &= pixel_valid.flatten(1).gather(1, flat).view(usable.shape)
    # a 1e-4 handicap at `radius` breaks ties towards the centre, below any real score gap
    values = values - 1e-4 * offsets.square().sum(-1) / max(radius * radius, 1.0)
    best = values.masked_fill(~usable, float("-inf")).argmax(-1)  # [B, N]
    moved = candidates.gather(2, best[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
    return torch.where(usable.any(-1, keepdim=True), moved.to(points.dtype), points.detach())


def line_profile(
    source: Tensor,
    target: Tensor,
    road: Tensor,
    extend: float,
    width: float,
    n_extend: int = 15,
    n_between: int = 20,
    n_across: int = 3,
) -> Tensor:
    """Extended-line features of node pairs: road probabilities along each extended segment.

    source, target float [B, M, 2] (x, y); road [B, H, W] probabilities. Along the line, in this
    order: `n_extend` samples over the `extend` px before the source, `n_between` from the source
    to the target (both included), `n_extend` over the `extend` px after the target. Each sample
    takes `n_across` values over `width` px across the line, as a road of that width. Outside the
    patch, values are 0. Returns float [B, M, (2 n_extend + n_between) × n_across].
    """
    batch, height, width_px = road.shape
    kw = {"device": road.device, "dtype": torch.float32}
    source, target = source.float(), target.float()
    delta = target - source
    length = delta.norm(dim=-1, keepdim=True)
    # direction of the pair; any for a node paired with itself (padding queries)
    along = torch.where(
        length > 1e-6, delta / length.clamp(min=1e-6), torch.tensor([1.0, 0.0], **kw)
    )
    normal = torch.stack([-along[..., 1], along[..., 0]], -1)
    steps = torch.arange(1, n_extend + 1, **kw) * (extend / max(n_extend, 1))
    fractions = torch.linspace(0.0, 1.0, n_between, **kw)
    positions = torch.cat(
        [
            source[:, :, None] - along[:, :, None] * steps.flip(0)[:, None],  # far → near
            source[:, :, None] + delta[:, :, None] * fractions[:, None],
            target[:, :, None] + along[:, :, None] * steps[:, None],
        ],
        2,
    )  # [B, M, L, 2]
    half = width / 2 - width / (2 * n_across)  # centres of n_across equal bins over the width
    across = torch.linspace(-half, half, n_across, **kw)
    samples = positions[:, :, :, None] + normal[:, :, None, None] * across[:, None]
    size = torch.tensor([width_px, height], **kw)
    grid = (samples.flatten(2, 3) + 0.5) / size * 2.0 - 1.0  # pixel centres for align_corners
    values = F.grid_sample(road.float()[:, None], grid, align_corners=False, padding_mode="zeros")
    return values[:, 0]  # [B, M, L × n_across]


class TopoNetPP(nn.Module):
    """SAM-Road's TopoNet (htcr/sam_road, MIT) with the SAM-Road++ pair input.

    Same transformer as upstream (128 hidden units, 4 heads, 3 layers, attention within each
    sample of pairs), applied to: the features of the source node and of the target node (moved by
    resampling in training), their offset in neighbour radii, and the extended-line profile.
    """

    def __init__(self, feature_dim: int, line_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.feature_proj = nn.Linear(feature_dim, hidden)
        self.pair_proj = nn.Linear(2 * hidden + 2 + line_dim, hidden)
        layer = nn.TransformerEncoderLayer(
            hidden, nhead=4, dim_feedforward=hidden, dropout=0.1, batch_first=True
        )
        # no nested tensors: the output keeps the padding pairs, as the input
        self.transformer = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.output_proj = nn.Linear(hidden, 1)

    def forward(
        self, source: Tensor, target: Tensor, offset: Tensor, line: Tensor, valid: Tensor
    ) -> Tensor:
        """source, target [B, S × Q, D] node features, offset [B, S × Q, 2], line [B, S × Q, L]
        (L = line_dim, possibly 0), valid bool [B, S, Q] → logits [B, S, Q, 1]."""
        batch, samples, queries = valid.shape
        pair = torch.cat(
            [F.relu(self.feature_proj(source)), F.relu(self.feature_proj(target)), offset, line],
            -1,
        )
        pair = F.relu(self.pair_proj(pair)).view(batch * samples, queries, -1)
        keep = valid.reshape(batch * samples, queries)
        keep = keep | ~keep.any(-1, keepdim=True)  # a sample without valid pair: no NaN
        pair = self.transformer(pair, src_key_padding_mask=~keep)
        return self.output_proj(pair).view(batch, samples, queries, 1)
