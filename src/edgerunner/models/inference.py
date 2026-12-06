"""Trained SAM-Road on patches: probability masks, then the road graph (points + TopoNet edges).

Per-patch part of sam_road's `inferencer.infer_one_img`, rewritten (that module parses the
command line at import): points = keypoint then road maxima after NMS (`extract_graph_points`),
pairs = neighbours within NEIGHBOR_RADIUS, edges = pairs whose TopoNet score passes a threshold.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import scipy.spatial
import torch

from .._sam_road import graph_utils
from ..data.types import Batch
from .sam_road import SAMRoadModule

SAM_EMBED_DIM = {"vit_b": 768, "vit_l": 1024, "vit_h": 1280}


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> SAMRoadModule:
    """Lightning checkpoint → module in eval mode, with its training hyper-parameters.

    The checkpoint holds every weight; the upstream constructor still opens SAM_CKPT_PATH (a
    path of the training node), so it gets a stub with the only tensor it requires.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    hp = dict(ckpt["hyper_parameters"])
    cfg = dict(hp.pop("cfg"))
    with tempfile.TemporaryDirectory() as tmp:
        stub = Path(tmp) / "sam_stub.pth"
        dim = SAM_EMBED_DIM[cfg["SAM_VERSION"]]
        torch.save({"image_encoder.pos_embed": torch.zeros(1, 64, 64, dim)}, stub)
        model = SAMRoadModule({**cfg, "SAM_CKPT_PATH": str(stub)}, **hp)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval().to(device)


@dataclass(frozen=True)
class GraphParams:
    """Probability thresholds, and radii in pixels at the patch GSD."""

    road_threshold: float = 0.5
    keypoint_threshold: float = 0.5
    topo_threshold: float = 0.5
    keypoint_nms: float = 20.0
    road_nms: float = 40.0
    neighbor_radius: float = 160.0
    max_neighbors: int = 16


@dataclass
class PatchPrediction:
    road: np.ndarray  # float32 [P, P] probability
    keypoint: np.ndarray  # float32 [P, P]
    points: np.ndarray  # float [N, 2] (x, y) pixels
    edges: np.ndarray  # int [E, 2] indices into points, i < j
    edge_scores: np.ndarray  # float [E]
    topo_scores: np.ndarray  # float [S, Q] TopoNet on the pairs of the batch (BD TOPO samples)


def _maxima(prob: np.ndarray, threshold: float, radius: float) -> np.ndarray:
    rc = np.argwhere(prob > threshold)
    if not len(rc):
        return np.zeros((0, 2))
    return graph_utils.nms_points(rc[:, ::-1].astype(float), prob[rc[:, 0], rc[:, 1]], radius)


def graph_points(keypoint: np.ndarray, road: np.ndarray, p: GraphParams) -> np.ndarray:
    """(x, y) of the graph nodes: intersections first, then road points at least road_nms apart."""
    kps = _maxima(keypoint, p.keypoint_threshold, p.keypoint_nms)
    rds = _maxima(road, p.road_threshold, p.road_nms)
    pts = np.concatenate([kps, rds])
    if not len(pts):
        return pts
    priority = np.concatenate([np.ones(len(kps)), np.zeros(len(rds))])
    return graph_utils.nms_points(pts, priority, p.road_nms)


def neighbour_pairs(points: np.ndarray, p: GraphParams) -> tuple[np.ndarray, np.ndarray]:
    """TopoNet queries: each point with its max_neighbors nearest within neighbor_radius.

    Returns pairs [N, K, 2] (source, target) and valid [N, K]; padding pairs a point with itself.
    """
    n = len(points)
    _, idx = scipy.spatial.KDTree(points).query(
        points, k=p.max_neighbors + 1, distance_upper_bound=p.neighbor_radius
    )
    idx = np.asarray(idx)[:, 1:]  # the nearest is the point itself
    valid = idx < n
    src = np.broadcast_to(np.arange(n)[:, None], idx.shape)
    return np.stack([src, np.where(valid, idx, src)], -1), valid


def edges_from_scores(
    pairs: np.ndarray, valid: np.ndarray, scores: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Undirected edges whose mean score over (i, j) and (j, i) exceeds `threshold`."""
    ij, s = pairs[valid], scores[valid]
    lo, hi = ij.min(1), ij.max(1)
    keep = lo != hi
    if not keep.any():
        return np.zeros((0, 2), int), np.zeros(0)
    keys, inverse = np.unique(np.stack([lo[keep], hi[keep]], 1), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    mean = np.bincount(inverse, s[keep]) / np.bincount(inverse)
    sel = mean > threshold
    return keys[sel], mean[sel]


def _topo(model: SAMRoadModule, emb: torch.Tensor, *arrays: Any) -> np.ndarray:
    """TopoNet scores [B, S, Q]; pairs with no valid neighbour (NaN) or cut by the fast path → 0."""
    points, pairs, valid = (torch.as_tensor(a, device=emb.device) for a in arrays)
    scores = model.infer_toponet(emb, points.float(), pairs.long(), valid.bool())[..., 0]
    out = torch.zeros(valid.shape, device=emb.device)
    q = scores.shape[-1]  # the transformer fast path may drop trailing padding pairs
    out[..., :q] = torch.nan_to_num(scores.float(), nan=0.0)
    return out.cpu().numpy()


@torch.no_grad()
def predict(model: SAMRoadModule, batch: Batch, params: GraphParams) -> list[PatchPrediction]:
    """Masks and graph of every patch of `batch`, plus TopoNet on its BD TOPO pairs."""
    device = next(model.parameters()).device
    amp = torch.autocast("cuda", torch.float16, enabled=device.type == "cuda")
    with amp:
        masks, emb = model.infer_masks_and_img_features(batch["rgb"].to(device).float())
        topo = _topo(model, emb, batch["graph_points"], batch["pairs"], batch["valid"])
    masks = masks.float().cpu().numpy()
    out = []
    for i in range(len(masks)):
        keypoint, road = masks[i, ..., 0], masks[i, ..., 1]
        points = graph_points(keypoint, road, params)
        edges, edge_scores = np.zeros((0, 2), int), np.zeros(0)
        if len(points) > 1:
            pairs, valid = neighbour_pairs(points, params)
            with amp:
                scores = _topo(model, emb[i : i + 1], points[None], pairs[None], valid[None])[0]
            edges, edge_scores = edges_from_scores(pairs, valid, scores, params.topo_threshold)
        out.append(PatchPrediction(road, keypoint, points, edges, edge_scores, topo[i]))
    return out


def draw_graph(points: np.ndarray, edges: np.ndarray, size: int, thickness: int = 1) -> np.ndarray:
    """uint8 [size, size] raster of the edges (1 on the lines)."""
    img = np.zeros((size, size), np.uint8)
    for i, j in edges:
        a, b = np.rint(points[i]).astype(int), np.rint(points[j]).astype(int)
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 1, thickness)
    return img
