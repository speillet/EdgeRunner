"""Score the fixed fold 0 from model predictions and write a trial's metrics.json."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol, cast

import cv2
import numpy as np
from omegaconf import OmegaConf
from torch import Tensor
from torch.utils.data import DataLoader

from . import metrics
from .data.dataset import EvalPatches, IGNSamRoadDataset, collate_eval

DATA_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "data.yaml"
# sha256 of the reference $DS/index, as `sha256sum tiles.parquet windows.parquet` prints them
INDEX_REFERENCE = DATA_CONFIG.with_name("index.sha256")
FOLD = "0"
TOLERANCE_M = 5.0
THRESHOLD = 0.5


def index_matches_reference(indexes: Mapping[str, str], reference: Path) -> bool | None:
    """Whether `indexes` ({tiles,windows}_sha256) equal the reference; None without a reference."""
    if not reference.exists():
        return None
    expected = {}
    for line in reference.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            digest, name = line.split()
            expected[f"{Path(name.lstrip('*')).stem}_sha256"] = digest.lower()
    if set(expected) != {"tiles_sha256", "windows_sha256"}:
        raise ValueError(f"{reference}: expected the sha256 of tiles.parquet and windows.parquet")
    return all(indexes[key] == digest for key, digest in expected.items())


class Prediction(Protocol):
    road: np.ndarray  # [P, P] probabilities
    keypoint: np.ndarray  # [P, P] probabilities
    points: np.ndarray  # [N, 2] predicted node coordinates (x, y), in pixels
    edges: np.ndarray  # [E, 2] indices into the predicted points

    def score_topology(self, points: Tensor, pairs: Tensor, valid: Tensor, /) -> np.ndarray:
        """Score the supplied BD TOPO queries from this patch's image features."""
        ...


def tree_sha256(root: Path) -> str:
    """sha256 of the sorted (relative path, file sha256) pairs of every file under `root`."""
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a directory")
    digest = hashlib.sha256()
    files = sorted((p.relative_to(root).as_posix(), p) for p in root.rglob("*") if p.is_file())
    for name, path in files:
        file_hash = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(1 << 20):
                file_hash.update(chunk)
        digest.update(f"{name}\t{file_hash.hexdigest()}\n".encode())
    return digest.hexdigest()


def _graph_mask(prediction: Prediction, shape: tuple[int, ...]) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    if not np.isfinite(prediction.points).all():
        raise ValueError("graph: expected finite point coordinates")
    if np.any((prediction.edges < 0) | (prediction.edges >= len(prediction.points))):
        raise ValueError("graph: edge indexes an unknown point")
    segments = np.rint(prediction.points[prediction.edges]).astype(np.int32)
    for (x0, y0), (x1, y1) in segments:
        cv2.line(mask, (int(x0), int(y0)), (int(x1), int(y1)), 1, 1)
    return mask


def _score(ds: EvalPatches, predict: Callable[[Tensor], Iterable[Prediction]]) -> dict[str, float]:
    totals: Counter[str] = Counter()
    hist = {name: np.zeros((2, metrics.BINS), np.int64) for name in ("road", "keypoint")}
    for batch, extras in DataLoader(ds, batch_size=1, collate_fn=collate_eval):
        for i, (pred, extra) in enumerate(zip(predict(batch["rgb"]), extras, strict=True)):
            pixels = batch["pixel_valid"][i].numpy()
            for name, prob, target in (
                ("road", pred.road, batch["road_mask"][i].numpy()),
                ("keypoint", pred.keypoint, batch["keypoint_mask"][i].numpy()),
            ):
                counts = _confusion(name, prob, target, pixels)
                totals.update({f"{name}_{key}": value for key, value in counts.items()})
                hist[name] += metrics.histograms(prob[pixels], target[pixels])
            graph = metrics.centreline_match(
                _graph_mask(pred, pixels.shape),
                extra["centreline"],
                pixels,
                TOLERANCE_M / ds.ds.gsd,
            )
            totals.update({f"graph_{key}": value for key, value in graph.items()})
            # Query reference pairs only after scoring the independent image prediction.
            queries = batch["valid"][i]
            topo = pred.score_topology(batch["graph_points"][i], batch["pairs"][i], queries)
            counts = _confusion("topo", topo, batch["connected"][i].numpy(), queries.numpy())
            totals.update({f"topo_{key}": value for key, value in counts.items()})
    return metrics.scores(totals) | {
        f"{name}_ap": metrics.average_precision(h) for name, h in hist.items()
    }


def _confusion(
    name: str, prob: np.ndarray, target: np.ndarray, valid: np.ndarray
) -> dict[str, int]:
    if prob.shape != target.shape:
        raise ValueError(f"{name}: probabilities {prob.shape}, target {target.shape}")
    observed = prob[valid]
    if not np.all((observed >= 0) & (observed <= 1)):
        raise ValueError(f"{name}: expected probabilities between 0 and 1")
    return metrics.confusion(prob >= THRESHOLD, target, valid)


def evaluate(
    predict: Callable[[Tensor], Iterable[Prediction]],
    data_root: str | Path,
    output_dir: str | Path,
    *,
    commit: str,
    training_config: str | Path,
    steps: int,
    gsd: float | None = None,
    patch_size: int | None = None,
    max_patches: int | None = None,
) -> Path:
    """Evaluate the same subset for every training seed and record data and run provenance."""
    if steps < 1:
        raise ValueError("expected at least one completed training step")
    data_root = Path(data_root)
    indexes = {
        f"{name}_sha256": hashlib.sha256(
            (data_root / "index" / f"{name}.parquet").read_bytes()
        ).hexdigest()
        for name in ("tiles", "windows")
    }
    matches = index_matches_reference(indexes, INDEX_REFERENCE)  # before scoring: fails fast
    # the whole region: a tile on a department border reads its neighbour's roads too
    indexes["bdtopo_sha256"] = tree_sha256(data_root / "bdtopo" / "troncon")
    training_yaml = Path(training_config).read_bytes()
    seed = int(OmegaConf.create(training_yaml.decode("utf-8")).seed)
    cfg = OmegaConf.load(DATA_CONFIG)
    gsd = float(cfg.gsd) if gsd is None else gsd
    patch_size = int(cfg.patch_size) if patch_size is None else patch_size
    cfg.gsd = gsd
    cfg.patch_size = patch_size
    upstream = cast(Mapping[str, Any], OmegaConf.to_container(cfg.upstream, resolve=True))
    labels = cast(Mapping[str, Any], OmegaConf.to_container(cfg.data.labels, resolve=True))
    ds = IGNSamRoadDataset(
        data_root,
        [FOLD],
        upstream,
        labels=labels,
        mode="eval",
        gsd=gsd,
        seed=cfg.seed,
        max_patches=cfg.data.val_max_patches if max_patches is None else max_patches,
    )
    try:
        if not len(ds):
            raise ValueError(f"no evaluation patch in fold {FOLD}")
        values = _score(EvalPatches(ds), predict)
    finally:
        ds.close()
    result = {
        "commit": commit,
        "config_sha256": hashlib.sha256(training_yaml).hexdigest(),
        "seed": seed,
        "steps": steps,
        "folds": [FOLD],
        "evaluation_seed": int(cfg.seed),
        "patches": len(ds),
        "patches_sha256": hashlib.sha256(json.dumps(ds.patches).encode()).hexdigest(),
        "gsd": gsd,
        "patch_size": patch_size,
        "tolerance_m": TOLERANCE_M,
        "threshold": THRESHOLD,
        **indexes,
        "index_matches_reference": matches,
        **{name: value if math.isfinite(value) else None for name, value in values.items()},
    }
    output = Path(output_dir) / "metrics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(result, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    return output
