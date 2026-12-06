"""Report on a trained model: scores, figures and georeferenced graph of the validation patches.

    just evaluate outputs/samroad/<date> data_root=data/toy     # run directory or .ckpt
    bash sbatch/submit.sh eval $DS/runs/samroad_<job>           # cluster, 1 GPU
Config: configs/train.yaml, then the run's .hydra/config.yaml (its gsd, patch size, folds...),
then the key=value overrides (`eval.*`, `data.val_folds`, `data.val_max_patches`, `data_root`...).
Checkpoint: the best one of the run (its metrics.json), else ckpt/last.ckpt.
Writes in <run>/eval_<folds> (or --out): report.html (open it in a browser), metrics.json,
patches.csv (one row per patch), predictions.gpkg (layers `edges`: predicted graph, `patches`:
footprints with their scores; EPSG:2154, for QGIS over the orthophotos) and figures/.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
import pandas as pd
import shapely
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from . import metrics, px, report
from .data.dataset import EvalPatches, IGNSamRoadDataset, collate_eval
from .models.inference import GraphParams, PatchPrediction, draw_graph, load_checkpoint, predict

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
# data.* keys of the loaders, not of the dataset (as in make_loaders)
LOADER_KEYS = {"train_folds", "val_folds", "batch_size", "num_workers", "samples_per_epoch"}
TABLE = [
    *("tile_id", "row_off", "col_off", "graph_f1", "graph_precision", "graph_recall"),
    *("road_iou", "keypoint_iou", "topo_f1", "points", "edges"),
]


def resolve(target: str | Path) -> tuple[Path, Path | None]:
    """(checkpoint, run directory) of a run directory or of a .ckpt inside <run>/ckpt/."""
    target = Path(target)
    if target.is_file():
        run = target.parent.parent
        return target, run if (run / ".hydra" / "config.yaml").is_file() else None
    ckpt = target / "ckpt" / "last.ckpt"
    if (target / "metrics.json").is_file():
        best = Path(json.loads((target / "metrics.json").read_text()).get("best_ckpt") or "")
        for cand in (best, target / "ckpt" / best.name):  # the run folder may have moved
            if best.name and cand.is_file():
                ckpt = cand
                break
    if not ckpt.is_file():
        raise FileNotFoundError(f"no checkpoint in {target}/ckpt")
    return ckpt, target


def load_config(run: Path | None, overrides: Sequence[str]) -> DictConfig:
    """Repository defaults < the run's saved config < key=value overrides."""
    defaults = cast(DictConfig, OmegaConf.load(CONFIGS / "train.yaml"))
    cfg = OmegaConf.masked_copy(defaults, [str(k) for k in defaults if k != "hydra"])
    saved = run / ".hydra" / "config.yaml" if run else None
    if saved and saved.is_file():
        cfg = OmegaConf.merge(cfg, OmegaConf.load(saved))
    cfg = cast(DictConfig, cfg)
    cfg.merge_with_dotlist(list(overrides))
    return cfg


def graph_params(ev: Any, sam_cfg: dict[str, Any], gsd: float) -> GraphParams:
    """Thresholds of `eval`, radii of the checkpoint (pixels at its GSD)."""
    return GraphParams(
        road_threshold=ev.road_threshold,
        keypoint_threshold=ev.keypoint_threshold,
        topo_threshold=ev.topo_threshold,
        keypoint_nms=px(ev.keypoint_nms_m, gsd),
        road_nms=sam_cfg["ROAD_NMS_RADIUS"],
        neighbor_radius=sam_cfg["NEIGHBOR_RADIUS"],
        max_neighbors=sam_cfg["MAX_NEIGHBOR_QUERIES"],
    )


def score_patch(
    batch: dict[str, Any],
    i: int,
    pred: PatchPrediction,
    gt_line: np.ndarray,
    p: GraphParams,
    tol: float,
    hist: dict[str, np.ndarray],
) -> dict[str, int]:
    """Counts of patch i (see `metrics.scores`); adds its probabilities to the histograms."""
    valid = batch["pixel_valid"][i].numpy()
    counts: dict[str, int] = {}
    for name, prob, thr in (
        ("road", pred.road, p.road_threshold),
        ("keypoint", pred.keypoint, p.keypoint_threshold),
    ):
        gt = batch[f"{name}_mask"][i].numpy() > 0
        counts |= {f"{name}_{k}": v for k, v in metrics.confusion(prob >= thr, gt, valid).items()}
        hist[name] += metrics.histograms(prob[valid], gt[valid])
    pairs, connected = batch["valid"][i].numpy(), batch["connected"][i].numpy()
    topo = metrics.confusion(pred.topo_scores >= p.topo_threshold, connected, pairs)
    counts |= {f"topo_{k}": v for k, v in topo.items()}
    hist["topo"] += metrics.histograms(pred.topo_scores[pairs], connected[pairs])
    pred_line = draw_graph(pred.points, pred.edges, len(valid))
    graph = metrics.centreline_match(pred_line, gt_line, valid, tol)
    return counts | {f"graph_{k}": v for k, v in graph.items()}


def georeference(pred: PatchPrediction, tf: Any, size: int) -> tuple[list[Any], Any]:
    """Predicted edges as L93 LineStrings through the pixel centres, and the patch footprint."""
    lines = []
    if len(pred.edges):
        x, y = tf @ (pred.points[:, 0] + 0.5, pred.points[:, 1] + 0.5)
        lines = cast(np.ndarray, shapely.linestrings(np.stack([x, y], -1)[pred.edges])).tolist()
    (xa, ya), (xb, yb) = tf @ (0, 0), tf @ (size, size)
    return lines, shapely.box(min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb))


def pick_figures(f1: pd.Series, n: int) -> list[tuple[str, list[int]]]:
    """Patches to draw, by graph F1: worst, typical and best (n / 3 each, no duplicate)."""
    order = f1.dropna().sort_values().index.tolist()
    k = n // 3
    if not order or not k:
        return []
    typical = [order[int(j)] for j in np.linspace(0, len(order) - 1, k + 2)[1:-1]]
    seen: set[int] = set()
    out = []
    for name, idx in (
        ("Pires patches", order[:k]),
        ("Patches typiques", typical),
        ("Meilleurs patches", order[::-1][:k]),
    ):
        idx = [i for i in idx if i not in seen]
        seen.update(idx)
        if idx:
            out.append((name, idx))
    return out


def write_gpkg(path: Path, layers: dict[str, Any]) -> None:
    """GeoPackage written locally then copied: SQLite locking is unreliable on the CIFS store."""
    import geopandas as gpd

    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / path.name
        for name, frame in layers.items():
            if len(frame):
                gpd.GeoDataFrame(frame, crs="EPSG:2154").to_file(local, layer=name, driver="GPKG")
        if local.exists():
            shutil.copyfile(local, path)


def _clean(v: Any) -> Any:  # NaN → null in metrics.json
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, float):
        return None if math.isnan(v) else v
    return v


@dataclass
class Scored:
    table: pd.DataFrame
    totals: Counter[str]
    hist: dict[str, np.ndarray]
    edges: list[dict[str, Any]] = field(default_factory=list)
    seconds: float = 0.0


def score_all(model: Any, loader: DataLoader, p: GraphParams, tol: float, size: int) -> Scored:
    hist = {k: np.zeros((2, metrics.BINS), np.int64) for k in ("road", "keypoint", "topo")}
    rows, totals, edges, footprints, seconds = [], Counter[str](), [], [], 0.0
    for batch, extras in loader:
        t0 = time.perf_counter()
        preds = predict(model, batch, p)
        seconds += time.perf_counter() - t0
        for i, (pred, extra) in enumerate(zip(preds, extras, strict=True)):
            counts = score_patch(batch, i, pred, extra["centreline"], p, tol, hist)
            totals.update(counts)
            lines, footprint = georeference(pred, extra["transform"], size)
            meta = {k: batch[k][i] for k in ("tile_id", "row_off", "col_off")}
            edges += [
                {**meta, "score": float(s), "geometry": g}
                for g, s in zip(lines, pred.edge_scores, strict=True)
            ]
            footprints.append(footprint)
            rows.append(
                {
                    **meta,
                    "points": len(pred.points),
                    "edges": len(pred.edges),
                    **counts,
                    **metrics.scores(counts),
                }
            )
    table = pd.DataFrame(rows)
    table["geometry"] = footprints
    return Scored(table, totals, hist, edges, seconds)


def draw_gallery(
    model: Any, ds: EvalPatches, scored: Scored, p: GraphParams, tol: float, out: Path, n: int
) -> list[tuple[str, list[tuple[str, str]]]]:
    """Figures of the picked patches (predicted again: nothing kept in memory in the first pass)."""
    table = scored.table
    table["figure"] = ""
    gallery = []
    for section, idx in pick_figures(table["graph_f1"], n):
        items = []
        for i in idx:
            item, extra = ds[i]
            pred = predict(model, collate_eval([(item, extra)])[0], p)[0]
            r = table.loc[i]
            title = (
                f"{r.tile_id} r{r.row_off} c{r.col_off} | graphe F1 {r.graph_f1:.2f} "
                f"P {r.graph_precision:.2f} R {r.graph_recall:.2f} | IoU route {r.road_iou:.2f}"
            )
            img = report.patch_figure(
                item["rgb"].numpy(),
                item["pixel_valid"].numpy(),
                pred,
                extra["centreline"],
                tol,
                p.keypoint_threshold,
                title,
            )
            rank = (table.figure != "").sum() + 1
            name = f"figures/{rank:03d}_{r.tile_id}_{r.row_off}_{r.col_off}.jpg"
            cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            table.loc[i, "figure"] = name
            items.append((name, title))
        gallery.append((section, items))
    return gallery


def summary_lines(
    s: dict[str, float], p: GraphParams, tol_m: float
) -> list[tuple[str, float, str]]:
    return [
        ("Graphe : F1", s["graph_f1"], "moyenne harmonique de la précision et du rappel"),
        (
            "Graphe : précision",
            s["graph_precision"],
            f"part du graphe prédit à moins de {tol_m:g} m d'une route BD TOPO",
        ),
        (
            "Graphe : rappel",
            s["graph_recall"],
            f"part des routes BD TOPO à moins de {tol_m:g} m du graphe prédit",
        ),
        ("Masque route : IoU", s["road_iou"], f"pixels de probabilité ≥ {p.road_threshold:g}"),
        ("Masque route : précision", s["road_precision"], "part des pixels prédits qui sont route"),
        ("Masque route : rappel", s["road_recall"], "part des pixels route retrouvés"),
        ("Masque carrefours : IoU", s["keypoint_iou"], "carrefours et extrémités de route"),
        (
            "Topologie : F1",
            s["topo_f1"],
            "TopoNet sur les paires tirées de la BD TOPO (= topo_f1 de la validation)",
        ),
        (
            "Graphe : F1 moyen par patch",
            s["graph_f1_mean_per_patch"],
            "chaque patch compte autant, quelle que soit sa quantité de routes",
        ),
    ]


def evaluate(
    target: str | Path,
    overrides: Sequence[str] = (),
    out: str | Path | None = None,
    device: str | None = None,
) -> Path:
    """Scores the validation patches of a checkpoint and writes the report; returns its folder."""
    ckpt, run = resolve(target)
    cfg = load_config(run, overrides)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(ckpt, device)
    sam_cfg = dict(model.hparams["cfg"])
    size, gsd, ev = int(sam_cfg["PATCH_SIZE"]), float(cfg.gsd), cfg.eval
    if size != cfg.patch_size:
        raise ValueError(f"checkpoint patches of {size} px, config {cfg.patch_size}: set gsd/patch")
    p, tol_m = graph_params(ev, sam_cfg, gsd), float(ev.tolerance_m)
    tol = tol_m / gsd
    folds = [str(f) for f in cfg.data.val_folds]
    out = Path(
        out or (run / f"eval_{'_'.join(folds)}" if run else Path("outputs/eval") / ckpt.stem)
    )
    (out / "figures").mkdir(parents=True, exist_ok=True)

    data = cast(dict[str, Any], OmegaConf.to_container(cfg.data, resolve=True))
    kw = {k: v for k, v in data.items() if k not in LOADER_KEYS | {"val_max_patches"}}
    ds = EvalPatches(
        IGNSamRoadDataset(
            cfg.data_root,
            folds,
            sam_cfg,
            mode="eval",
            gsd=gsd,
            seed=cfg.seed,
            max_patches=data["val_max_patches"],
            **kw,
        )
    )
    workers = int(data["num_workers"])
    loader = DataLoader(
        ds,
        batch_size=int(data["batch_size"]),
        num_workers=workers,
        collate_fn=collate_eval,
        multiprocessing_context="forkserver" if workers else None,
    )
    scored = score_all(model, loader, p, tol, size)
    table, n = scored.table, len(scored.table)
    if not n:
        raise ValueError(f"no eval patch in folds {folds}")
    summary = metrics.scores(scored.totals)
    summary["graph_f1_mean_per_patch"] = float(table["graph_f1"].mean())
    curves = {k: metrics.pr_curve(h) for k, h in scored.hist.items()}
    gallery = draw_gallery(model, ds, scored, p, tol, out, int(ev.figures))

    write_gpkg(
        out / "predictions.gpkg",
        {"edges": pd.DataFrame(scored.edges), "patches": table[[*TABLE, "geometry"]]},
    )
    table.drop(columns=["geometry", "figure"]).to_csv(out / "patches.csv", index=False)
    provenance = dict(model.hparams.get("provenance") or {})
    result = {
        "checkpoint": str(ckpt),
        "run": str(run) if run else None,
        "folds": folds,
        "patches": n,
        "gsd": gsd,
        "patch_size": size,
        "eval": OmegaConf.to_container(ev),
        "seconds_per_patch": scored.seconds / n,
        "provenance": provenance,
        **summary,
        "best_thresholds": {
            k: {"threshold": c["best_threshold"], "f1": c["best_f1"]} for k, c in curves.items()
        },
    }
    (out / "metrics.json").write_text(json.dumps(_clean(result), indent=2))

    images = []
    if run and report.training_curves(run / "tb", out / "curves.png"):
        images.append(("Entraînement", "curves.png"))
    used = {"road": p.road_threshold, "keypoint": p.keypoint_threshold, "topo": p.topo_threshold}
    report.pr_figure(curves, used, out / "pr.png")
    images.append(
        ("Précision / rappel selon le seuil (point : seuil utilisé, croix : meilleur F1)", "pr.png")
    )
    report.f1_histogram(table["graph_f1"].tolist(), out / "f1_hist.png")
    images.append(("F1 du graphe par patch", "f1_hist.png"))
    meta = {
        "Checkpoint": ckpt,
        "Run": run or "–",
        "Folds évalués": ", ".join(folds),
        "Patches": n,
        "GSD / patch": f"{gsd:g} m / {size} px",
        "Seuils route / carrefour / topo": f"{p.road_threshold:g} / {p.keypoint_threshold:g} / "
        f"{p.topo_threshold:g}",
        "Tolérance du graphe": f"{tol_m:g} m",
        "Commit": provenance.get("commit", "–"),
        "Temps du modèle": f"{1000 * scored.seconds / n:.0f} ms par patch ({device})",
    }
    shown = table.sort_values("graph_f1", na_position="last")[[*TABLE, "figure"]].head(500)
    links = ["metrics.json", "patches.csv", "predictions.gpkg"]
    report.write_html(out, meta, summary_lines(summary, p, tol_m), images, gallery, shown, links)
    print(
        f"{n} patches, folds {folds}: graph F1 {summary['graph_f1']:.3f} "
        f"(P {summary['graph_precision']:.3f}, R {summary['graph_recall']:.3f}), "
        f"road IoU {summary['road_iou']:.3f}, topo F1 {summary['topo_f1']:.3f}\n"
        f"report: {out / 'report.html'}"
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluation report of a trained checkpoint.")
    p.add_argument("target", help="run directory ($DS/runs/samroad_<job>) or .ckpt file")
    p.add_argument("--out", help="output folder (default: <run>/eval_<folds>)")
    p.add_argument("overrides", nargs="*", help="key=value, e.g. data_root=... eval.tolerance_m=3")
    a = p.parse_intermixed_args()
    evaluate(a.target, a.overrides, a.out)


if __name__ == "__main__":
    main()
