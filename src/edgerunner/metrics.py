"""Scores of a predicted road graph against BD TOPO, from counts that add up over patches.

- masks (`road_*`, `keypoint_*`): pixels of the valid area at a probability threshold;
- graph (`graph_*`): relaxed precision (share of the predicted centreline within `tol` of the
  BD TOPO centreline) and recall (share of the BD TOPO centreline within `tol` of the
  prediction), the usual road extraction scores, tolerant to the BD TOPO offset;
- topology (`topo_*`): TopoNet decisions on the pairs sampled from BD TOPO, as in validation.
Ratios of counts summed over patches weigh each patch by its amount of road.
"""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np

BINS = 100  # probability histograms → precision / recall curves


def confusion(pred: np.ndarray, target: np.ndarray, valid: np.ndarray) -> dict[str, int]:
    """TP / FP / FN of boolean maps restricted to `valid`."""
    p, t = pred[valid].astype(bool), target[valid].astype(bool)
    return {"tp": int((p & t).sum()), "fp": int((p & ~t).sum()), "fn": int((~p & t).sum())}


def centreline_match(
    pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, tol: float
) -> dict[str, int]:
    """Centreline pixels (1 px wide rasters) of each graph, and those within `tol` px of the
    other one."""
    pred, gt = (pred > 0) & valid, (gt > 0) & valid

    def near(lines: np.ndarray) -> np.ndarray:  # pixels within tol of `lines`
        if not lines.any():
            return np.zeros_like(lines)
        dist = cv2.distanceTransform((~lines).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        return dist <= tol

    return {
        "pred": int(pred.sum()),
        "pred_matched": int((pred & near(gt)).sum()),
        "gt": int(gt.sum()),
        "gt_matched": int((gt & near(pred)).sum()),
    }


def _ratio(num: float, den: float) -> float:
    return num / den if den else float("nan")


def _f1(precision: float, recall: float, any_pred: bool, any_gt: bool) -> float:
    if not (any_pred or any_gt):
        return float("nan")  # nothing to score
    if not (any_pred and any_gt) or precision + recall == 0:
        return 0.0  # only false positives, or only misses
    return 2 * precision * recall / (precision + recall)


def scores(counts: Mapping[str, float]) -> dict[str, float]:
    """Counts (`<name>_tp/fp/fn` and `graph_pred/pred_matched/gt/gt_matched`) → ratios."""
    out: dict[str, float] = {}
    for name in ("road", "keypoint", "topo"):
        if f"{name}_tp" not in counts:
            continue
        tp, fp, fn = (counts[f"{name}_{k}"] for k in ("tp", "fp", "fn"))
        p, r = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
        out[f"{name}_precision"], out[f"{name}_recall"] = p, r
        out[f"{name}_f1"] = _f1(p, r, tp + fp > 0, tp + fn > 0)
        if name != "topo":
            out[f"{name}_iou"] = _ratio(tp, tp + fp + fn)
    if "graph_pred" in counts:
        n_pred, n_gt = counts["graph_pred"], counts["graph_gt"]
        p = _ratio(counts["graph_pred_matched"], n_pred)
        r = _ratio(counts["graph_gt_matched"], n_gt)
        out["graph_precision"], out["graph_recall"] = p, r
        out["graph_f1"] = _f1(p, r, n_pred > 0, n_gt > 0)
    return out


def histograms(prob: np.ndarray, target: np.ndarray) -> np.ndarray:
    """[2, BINS] counts of the probabilities of negatives (row 0) and positives (row 1)."""
    edges = np.linspace(0.0, 1.0, BINS + 1)
    target = target.astype(bool)
    return np.stack([np.histogram(prob[~target], edges)[0], np.histogram(prob[target], edges)[0]])


def average_precision(hist: np.ndarray) -> float:
    """Area under the stepwise precision-recall curve at the histogram thresholds."""
    total = hist[1].sum()
    if not total:
        return float("nan")
    positives = np.cumsum(hist[1, ::-1])
    predictions = positives + np.cumsum(hist[0, ::-1])
    precision = np.divide(
        positives, predictions, out=np.zeros_like(positives, float), where=predictions > 0
    )
    return float(precision @ hist[1, ::-1] / total)


def pr_curve(hist: np.ndarray) -> dict[str, np.ndarray | float]:
    """Precision / recall at the thresholds k / BINS (positive when prob >= threshold), best F1."""
    neg = np.cumsum(hist[0][::-1])[::-1].astype(float)  # negatives at or above each bin
    pos = np.cumsum(hist[1][::-1])[::-1].astype(float)
    precision = np.divide(pos, pos + neg, out=np.full(BINS, np.nan), where=pos + neg > 0)
    recall = pos / pos[0] if pos[0] else np.full(BINS, np.nan)
    with np.errstate(invalid="ignore"):
        f1 = 2 * precision * recall / (precision + recall)
    best = int(np.nanargmax(f1)) if np.isfinite(f1).any() else 0
    return {
        "threshold": np.arange(BINS) / BINS,
        "precision": precision,
        "recall": recall,
        "best_threshold": best / BINS,
        "best_f1": float(f1[best]) if np.isfinite(f1[best]) else float("nan"),
    }
