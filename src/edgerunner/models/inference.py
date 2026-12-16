"""Road graph of a trained SAM-Road++, and the `predict` function of edgerunner.evaluate.

Per patch, as in SAM-Road++ §4.4 and the SAM-Road inferencer (rewritten from the SAM-Road branch
of this repository): the graph nodes are the maxima of the keypoint mask then of the road mask,
each after a threshold and an NMS (radii r2 and r1); every node queries its neighbours within
NEIGHBOR_RADIUS, the classifier scores each pair with its extended line, and an edge is kept
when the mean score of both directions passes a threshold.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import scipy.spatial
import torch
from torch import Tensor

from .._sam_road import graph_utils
from .samroadpp import SAMRoadPP

SAM_EMBED_DIM = {"vit_b": 768, "vit_l": 1024, "vit_h": 1280}


@dataclass(frozen=True)
class GraphParams:
    """Probability thresholds, and radii in pixels at the patch GSD (paper, §5.3: r1 = 16 px for
    the road mask and r2 = 8 px for the keypoint mask, at 1 m/px)."""

    road_threshold: float = 0.5
    keypoint_threshold: float = 0.5
    topo_threshold: float = 0.5
    road_nms: float = 40.0
    keypoint_nms: float = 20.0
    neighbor_radius: float = 160.0
    max_neighbors: int = 16

    @classmethod
    def from_config(cls, infer: Mapping[str, Any], cfg: Mapping[str, Any]) -> GraphParams:
        """`infer` section of configs/train.yaml, and the model config for the neighbourhood."""
        return cls(
            **{k: float(v) for k, v in infer.items()},
            neighbor_radius=float(cfg["NEIGHBOR_RADIUS"]),
            max_neighbors=int(cfg["MAX_NEIGHBOR_QUERIES"]),
        )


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
    """Classifier queries: each point with its max_neighbors nearest within neighbor_radius.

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


@dataclass
class PatchPrediction:
    """A patch as edgerunner.evaluate scores it (its `Prediction` protocol)."""

    road: np.ndarray  # float32 [P, P] probability
    keypoint: np.ndarray  # float32 [P, P]
    points: np.ndarray  # float [N, 2] (x, y) pixels
    edges: np.ndarray  # int [E, 2] indices into points, i < j
    edge_scores: np.ndarray  # float [E]
    scorer: Callable[[Any, Any, Any], np.ndarray] = field(repr=False)

    def score_topology(self, points: Tensor, pairs: Tensor, valid: Tensor, /) -> np.ndarray:
        """Classifier probabilities [S, Q] of given pairs of nodes, from this patch's image."""
        return self.scorer(points, pairs, valid)


class Predictor:
    """`predict` of edgerunner.evaluate: images uint8 [B, P, P, 3] → one prediction per patch."""

    def __init__(self, model: SAMRoadPP, params: GraphParams) -> None:
        self.model, self.params = model.eval(), params
        self.device = next(model.parameters()).device

    def _autocast(self) -> torch.autocast:
        return torch.autocast(self.device.type, torch.bfloat16, enabled=self.device.type == "cuda")

    @torch.no_grad()
    def __call__(self, images: Tensor) -> list[PatchPrediction]:
        with self._autocast():
            masks, embeddings = self.model.infer_masks_and_img_features(
                images.to(self.device).float()
            )
        masks = masks.float()
        out = []
        for i in range(len(masks)):
            emb, mask = embeddings[i : i + 1], masks[i : i + 1]
            keypoint, road = (mask[0, ..., c].cpu().numpy() for c in (0, 1))
            points = graph_points(keypoint, road, self.params)
            edges, edge_scores = np.zeros((0, 2), int), np.zeros(0)
            if len(points) > 1:
                pairs, valid = neighbour_pairs(points, self.params)
                scores = self._scores(emb, mask, points, pairs, valid)
                edges, edge_scores = edges_from_scores(
                    pairs, valid, scores, self.params.topo_threshold
                )
            scorer = partial(self._scores, emb, mask)
            out.append(PatchPrediction(road, keypoint, points, edges, edge_scores, scorer))
        return out

    @torch.no_grad()
    def _scores(
        self, embeddings: Tensor, masks: Tensor, points: Any, pairs: Any, valid: Any
    ) -> np.ndarray:
        """Classifier probabilities [S, Q] of one patch's pairs (arrays or tensors); 0 when
        padding."""

        def batched(a: Any, dtype: torch.dtype) -> Tensor:
            return torch.as_tensor(np.asarray(a), dtype=dtype, device=self.device)[None]

        mask = batched(valid, torch.bool)
        with self._autocast():
            scores = self.model.infer_topology(
                embeddings, masks, batched(points, torch.float32), batched(pairs, torch.long), mask
            )
        return (torch.nan_to_num(scores.float(), nan=0.0) * mask)[0].cpu().numpy()


def load_checkpoint(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[SAMRoadPP, dict[str, Any]]:
    """Lightning checkpoint → (module in eval mode, with its training hyper-parameters; `epoch`
    and `global_step` of the checkpoint).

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
        model = SAMRoadPP({**cfg, "SAM_CKPT_PATH": str(stub)}, **hp)
    model.load_state_dict(ckpt["state_dict"])
    model.hparams["cfg"]["SAM_CKPT_PATH"] = cfg["SAM_CKPT_PATH"]  # the training one, not the stub
    meta = {k: ckpt.get(k) for k in ("epoch", "global_step")}
    return model.eval().to(device), meta
