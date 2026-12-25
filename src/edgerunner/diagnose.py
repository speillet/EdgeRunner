"""Where a checkpoint loses its graph recall: roads the mask misses, or edges the graph drops.

    python -m edgerunner.diagnose RUN/last.ckpt --out DIR [--data-root DIR] [--max-patches N]
    bash sbatch/submit.sh diagnose $DS/runs/<job_id>               (= just cluster diagnose, 1 A40)

A diagnostic, never a score, on the patches of edgerunner.evaluate (fold 0). Each BD TOPO
centreline pixel gets one state:

- found: the predicted graph passes within 5 m (the recall of metrics.json);
- mask: missed, and no road probability above the threshold within 5 m;
- node: missed, mask present, but no graph node within road_nms;
- edge: missed, mask and node present, so the classifier or the node pairs dropped the road.

diagnose.json counts these states in all, by BD TOPO nature and by local brightness, and gives the
highest road probability within 5 m of the `mask` pixels: near the threshold, the mask hesitates;
near 0, it does not see the road. `road_precision_at_recall` follows the road pixels along their
precision-recall curve, to tell a better mask from one that only moved along the same curve.
The thresholds are read, never tuned here (program.md).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
import shapely
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from . import metrics
from .data.dataset import EvalPatches, IGNSamRoadDataset, collate_eval
from .data.roads import _dataset, _wkb
from .evaluate import DATA_CONFIG, FOLD, TOLERANCE_M, _graph_mask

STATES = ("found", "mask", "node", "edge")
PROBABILITY_BINS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
RECALLS = (0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)  # of the road pixels
BRIGHTNESS_BINS = (0, 40, 60, 80, 100, 130, 256)  # mean grey level within 5 m, 0-255


def _disk(radius: float) -> np.ndarray:
    r = int(radius)
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    return (x * x + y * y <= radius * radius).astype(np.uint8)


def _near(mask: np.ndarray, radius: float) -> np.ndarray:
    """Pixels within `radius` px of the true pixels of `mask`."""
    if not mask.any():
        return np.zeros(mask.shape, bool)
    away = (~mask.astype(bool)).astype(np.uint8)
    return cv2.distanceTransform(away, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= radius


def pixel_states(
    graph: np.ndarray,
    road: np.ndarray,
    points: np.ndarray,
    threshold: float,
    tol: float,
    node_radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """State (index in STATES) that a centreline pixel would have at each pixel of the patch, and
    the highest road probability within `tol` px."""
    peak = cv2.dilate(road.astype(np.float32), _disk(tol))
    nodes = np.zeros(graph.shape, bool)
    if len(points):
        x, y = np.rint(points).astype(int).T
        nodes[y.clip(0, graph.shape[0] - 1), x.clip(0, graph.shape[1] - 1)] = True
    state = np.where(_near(nodes, node_radius), STATES.index("edge"), STATES.index("node"))
    state[peak <= threshold] = STATES.index("mask")
    state[_near(graph, tol)] = STATES.index("found")
    return state, peak


def nature_raster(vector_uri: str, tf: Any, size: int, names: dict[str, int]) -> np.ndarray:
    """Index in `names` (filled on the way) of the BD TOPO nature of the nearest-drawn road at each
    pixel, -1 away from the roads. Lines are 5 m wide: only read it on the centreline."""
    import pyarrow.compute as pc

    (xa, ya), (xb, yb) = tf @ (0, 0), tf @ (size, size)
    rect = (min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb))
    box = (
        (pc.field("bbox", "xmax") >= rect[0])
        & (pc.field("bbox", "xmin") <= rect[2])
        & (pc.field("bbox", "ymax") >= rect[1])
        & (pc.field("bbox", "ymin") <= rect[3])
    )
    table = _dataset(vector_uri).to_table(columns=["geometry", "nature"], filter=box)
    out = np.full((size, size), -1, np.int32)
    width = max(1, round(5.0 / abs(tf.a)))
    if not len(table):
        return out
    for geom, nature in zip(_wkb(table["geometry"]), table["nature"].to_pylist(), strict=True):
        index = names.setdefault(str(nature), len(names))
        for part in shapely.get_parts(shapely.clip_by_rect(geom, *rect)):
            if part.geom_type == "LineString":
                xy = shapely.get_coordinates(part)
                cols, rows = ~tf @ (xy[:, 0], xy[:, 1])
                line = np.rint(np.stack([cols, rows], 1)).astype(np.int32)
                cv2.polylines(out, [line], False, index, thickness=width)
    return out


def precision_at_recall(hist: np.ndarray, recalls: tuple[float, ...]) -> dict[str, float | None]:
    """Precision at the highest threshold that reaches each recall; None where the recall is
    already exceeded at the top threshold, so that the curve has no point there."""
    curve = metrics.pr_curve(hist)
    precision = cast(np.ndarray, curve["precision"])
    recall = cast(np.ndarray, curve["recall"])  # decreasing with the threshold
    out: dict[str, float | None] = {}
    for r in recalls:
        reached = np.flatnonzero(recall >= r)
        k = int(reached[-1]) if len(reached) else -1
        known = 0 <= k < len(recall) - 1 or (k >= 0 and recall[k] == r)
        out[str(r)] = round(float(precision[k]), 4) if known else None
    return out


def _shares(counts: np.ndarray) -> dict[str, Any]:
    total = int(counts.sum())
    shares = {
        s: round(float(c) / total, 4) if total else None
        for s, c in zip(STATES, counts, strict=True)
    }
    return {"pixels": total, **shares}


def diagnose(
    checkpoint: Path, out: Path, data_root: str | Path, max_patches: int | None = None
) -> Path:
    import torch

    from .models.inference import GraphParams, Predictor, load_checkpoint

    model, meta = load_checkpoint(checkpoint, "cuda" if torch.cuda.is_available() else "cpu")
    hp = model.hparams
    gsd, size = float(hp["cfg"]["GSD"]), int(hp["cfg"]["PATCH_SIZE"])
    params = GraphParams.from_config(hp.get("infer") or {}, hp["cfg"])
    predict, tol = Predictor(model, params), TOLERANCE_M / gsd
    data = OmegaConf.load(DATA_CONFIG)
    data.gsd, data.patch_size = gsd, size
    ds = IGNSamRoadDataset(
        data_root,
        [FOLD],
        cast(Mapping[str, Any], OmegaConf.to_container(data.upstream, resolve=True)),
        labels=cast(Mapping[str, Any], OmegaConf.to_container(data.data.labels, resolve=True)),
        mode="eval",
        gsd=gsd,
        seed=data.seed,
        max_patches=max_patches or data.data.val_max_patches,
    )
    total = np.zeros(len(STATES), np.int64)
    by_nature: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(len(STATES), np.int64))
    by_light = np.zeros((len(BRIGHTNESS_BINS) - 1, len(STATES)), np.int64)
    peaks = np.zeros(len(PROBABILITY_BINS) - 1, np.int64)
    hist = np.zeros((2, metrics.BINS), np.int64)
    names: dict[str, int] = {}
    vector_uri = f"{data_root}/bdtopo/troncon"
    loader = DataLoader(
        EvalPatches(ds),
        batch_size=1,
        num_workers=8,
        collate_fn=collate_eval,
        multiprocessing_context="forkserver",
    )
    patches = 0
    try:
        for batch, (extra,) in loader:
            (pred,) = predict(batch["rgb"])
            patches += 1
            pixels = batch["pixel_valid"][0].numpy()
            hist += metrics.histograms(pred.road[pixels], batch["road_mask"][0].numpy()[pixels])
            line = (extra["centreline"] > 0) & batch["pixel_valid"][0].numpy()
            if not line.any():
                continue
            graph = (_graph_mask(pred, line.shape) > 0) & batch["pixel_valid"][0].numpy()
            state, peak = pixel_states(
                graph, pred.road, pred.points, params.road_threshold, tol, params.road_nms
            )
            state, peak = state[line], peak[line]
            total += np.bincount(state, minlength=len(STATES))
            nature = nature_raster(vector_uri, extra["transform"], size, names)[line]
            for index in np.unique(nature):
                by_nature[int(index)] += np.bincount(state[nature == index], minlength=len(STATES))
            grey = cv2.cvtColor(batch["rgb"][0].numpy(), cv2.COLOR_RGB2GRAY).astype(np.float32)
            disk = _disk(tol).astype(np.float32)
            light = cv2.filter2D(grey, -1, disk / disk.sum())[line]
            which = np.digitize(light, BRIGHTNESS_BINS[1:-1])
            for k in range(len(by_light)):
                by_light[k] += np.bincount(state[which == k], minlength=len(STATES))
            missed = peak[state == STATES.index("mask")]
            peaks += np.histogram(missed, PROBABILITY_BINS)[0]
    finally:
        ds.close()
    label = {v: k for k, v in names.items()} | {-1: "unknown"}
    light_names = [
        f"{a}-{b}" for a, b in zip(BRIGHTNESS_BINS[:-1], BRIGHTNESS_BINS[1:], strict=True)
    ]
    peak_names = [
        f"{a}-{b}" for a, b in zip(PROBABILITY_BINS[:-1], PROBABILITY_BINS[1:], strict=True)
    ]
    ranked = sorted(by_nature.items(), key=lambda kv: -kv[1].sum())
    result = {
        "checkpoint": str(checkpoint),
        "steps": meta.get("global_step"),
        "patches": patches,
        "tolerance_m": TOLERANCE_M,
        "road_threshold": params.road_threshold,
        "road_ap": metrics.average_precision(hist),
        "road_precision_at_recall": precision_at_recall(hist, RECALLS),
        "all": _shares(total),
        "by_nature": {label[k]: _shares(v) for k, v in ranked},
        "by_brightness": {n: _shares(v) for n, v in zip(light_names, by_light, strict=True)},
        "mask_missed_peak_probability": {
            n: round(float(c) / max(1, int(peaks.sum())), 4)
            for n, c in zip(peak_names, peaks, strict=True)
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "diagnose.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(path.read_text())
    return path


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Where a checkpoint loses its graph recall.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="directory of diagnose.json")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--max-patches", type=int, help="default: data.val_max_patches")
    a = parser.parse_args(argv)
    return diagnose(a.checkpoint, a.out, a.data_root, a.max_patches)


if __name__ == "__main__":
    main()
