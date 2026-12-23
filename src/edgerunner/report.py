"""Visual report of a SAM-Road++ checkpoint: its predicted graph against BD TOPO, patch by patch.

    uv run python -m edgerunner.report RUN/last.ckpt [--out DIR] [--data-root DIR]
        [--max-patches N] [--figures N] [--folds 0 ...] [--infer KEY=VALUE ...]
    bash sbatch/submit.sh report $DS/runs/<job_id> [options]      (= just cluster report, 1 A40)

Ported from the SAM-Road branch (its report.py and the report part of its evaluate.py) to the
SAM-Road++ predictor of edgerunner.models.inference. A diagnostic, never a score: the score of a
run stays the metrics.json of edgerunner.validate, and this module writes report.json, never
metrics.json. By default it reads the patches that edgerunner.evaluate scores (fold 0, the subset
of configs/data.yaml) and counts with that module's functions: its totals then give the scores of
metrics.json, which report.html recalls with the run's own graph F1.

Writes in --out (default: report/ beside the checkpoint): report.html (open it in a browser),
report.json, patches.csv (one row per patch), predictions.gpkg (layer `edges`: the predicted
graph; layer `patches`: footprints and scores; EPSG:2154, for QGIS over the orthophotos) and
figures/.

Patch figure, left to right: the image; the predicted graph over the darkened image (green within
the tolerance of BD TOPO, red otherwise, BD TOPO missed in blue, BD TOPO found as a thin white
line, nodes in yellow); the road probability (keypoints above their threshold outlined in cyan).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import html
import json
import math
import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import cv2
import numpy as np
import pandas as pd
import shapely
from matplotlib.figure import Figure
from omegaconf import OmegaConf
from torch import Tensor
from torch.utils.data import DataLoader

from . import metrics
from .data.dataset import EvalPatches, IGNSamRoadDataset, collate_eval
from .evaluate import DATA_CONFIG, FOLD, THRESHOLD, TOLERANCE_M, _confusion, _graph_mask

if TYPE_CHECKING:
    from .models.inference import GraphParams, PatchPrediction

Predict = Callable[[Tensor], Iterable["PatchPrediction"]]

RESERVED_FOLDS = ("test", "ext_test")  # final assessment only (CLAUDE.md)
INFER_KEYS = ("road_threshold", "keypoint_threshold", "topo_threshold", "road_nms", "keypoint_nms")
TABLE = [
    *("tile_id", "row_off", "col_off", "graph_f1", "graph_precision", "graph_recall"),
    *("road_iou", "keypoint_iou", "topo_f1", "points", "edges"),
]
GREEN, RED, BLUE, WHITE, YELLOW, CYAN = (
    (60, 220, 60),
    (40, 40, 255),
    (255, 140, 20),
    (235, 235, 235),
    (0, 230, 255),
    (255, 255, 0),
)  # BGR
LEGEND = (  # OpenCV's fonts have no accents
    "vert: graphe predit correct | rouge: fausse detection | bleu: route BD TOPO manquee | "
    "blanc: BD TOPO retrouvee | jaune: noeuds"
)


# --- figures ---


def draw_graph(points: np.ndarray, edges: np.ndarray, size: int, thickness: int = 1) -> np.ndarray:
    """uint8 [size, size] raster of the graph: 1 along its edges, through the rounded points."""
    mask = np.zeros((size, size), np.uint8)
    for (x0, y0), (x1, y1) in np.rint(points[edges]).astype(np.int32):
        cv2.line(mask, (int(x0), int(y0)), (int(x1), int(y1)), 1, thickness)
    return mask


def _distance(lines: np.ndarray) -> np.ndarray:
    if not lines.any():
        return np.full(lines.shape, np.inf, np.float32)
    return cv2.distanceTransform((lines == 0).astype(np.uint8), cv2.DIST_L2, 5)


def _text_bar(text: str, width: int, scale: float) -> np.ndarray:
    bar = np.full((int(34 * scale) + 8, width, 3), 32, np.uint8)
    cv2.putText(
        bar,
        text,
        (8, int(26 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8 * scale,
        WHITE,
        1,
        cv2.LINE_AA,
    )
    return bar


def patch_figure(
    rgb: np.ndarray,
    valid: np.ndarray,
    pred: PatchPrediction,
    gt_line: np.ndarray,
    tol: float,
    keypoint_threshold: float,
    title: str,
) -> np.ndarray:
    """BGR uint8 image of one patch (see the module docstring); `tol` in pixels."""
    size = rgb.shape[0]
    thick = max(1, round(size / 400))
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    dark = (bgr * 0.5).astype(np.uint8)
    dark[~valid] = 90

    pred_line = draw_graph(pred.points, pred.edges, size)
    d_pred, d_gt = _distance(pred_line), _distance(gt_line)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * thick + 1,) * 2)
    gt_thick = cv2.dilate(gt_line, kernel) > 0
    pred_thick = draw_graph(pred.points, pred.edges, size, 2 * thick + 1) > 0
    graph = dark.copy()
    graph[(gt_line > 0) & (d_pred <= tol)] = WHITE
    graph[gt_thick & (d_pred > tol + thick)] = BLUE
    graph[pred_thick & (d_gt <= tol + thick)] = GREEN
    graph[pred_thick & (d_gt > tol + thick)] = RED
    for x, y in np.rint(pred.points).astype(int):
        cv2.circle(graph, (int(x), int(y)), thick + 1, YELLOW, -1)

    heat = cv2.applyColorMap(
        (np.clip(pred.road, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO
    )
    grey = cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    prob = cv2.addWeighted(heat, 0.7, grey, 0.3, 0)
    contours, _ = cv2.findContours(
        (pred.keypoint > keypoint_threshold).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(prob, contours, -1, CYAN, thick)

    gap = np.full((size, max(4, size // 128), 3), 255, np.uint8)
    panels = np.hstack([bgr, gap, graph, gap, prob])
    scale = max(0.45, size / 1100)
    return np.vstack(
        [
            _text_bar(title, panels.shape[1], scale),
            panels,
            _text_bar(LEGEND, panels.shape[1], scale),
        ]
    )


def training_curves(tb_dir: Path, out: Path) -> bool:
    """Losses, validation metrics and learning rate logged to TensorBoard → PNG (False if none)."""
    if not any(tb_dir.glob("events.out.tfevents.*")):
        return False
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags()["scalars"]
    groups = [
        ("Pertes", ["train_loss", "val_loss", "val_mask_loss", "val_topo_loss"]),
        (
            "Métriques de validation",
            ["val_select", "road_ap", "keypoint_ap", "topo_f1", "road_iou", "keypoint_iou"],
        ),
        ("Taux d'apprentissage", sorted(t for t in tags if t.startswith("lr-"))),
    ]
    groups = [(name, [t for t in ts if t in tags]) for name, ts in groups]
    groups = [g for g in groups if g[1]]
    if not groups:
        return False
    fig = Figure(figsize=(6 * len(groups), 4))
    axes = fig.subplots(1, len(groups), squeeze=False)
    for ax, (name, ts) in zip(axes[0], groups, strict=True):
        for tag in ts:
            ev = ea.Scalars(tag)
            steps, values = np.array([e.step for e in ev]), np.array([e.value for e in ev])
            if tag == "train_loss" and len(values) > 20:  # noisy: raw + moving average
                ax.plot(steps, values, alpha=0.25, color="C0")
                k = max(1, len(values) // 20)
                values = np.convolve(values, np.ones(k) / k, mode="same")
            ax.plot(steps, values, label=tag, marker="o" if len(values) < 30 else None)
        ax.set(title=name, xlabel="pas d'optimisation")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    return True


def pr_figure(
    curves: Mapping[str, Mapping[str, Any]], current: Mapping[str, float], out: Path
) -> None:
    """Precision-recall curves; dot = threshold used, cross = best F1."""
    fig = Figure(figsize=(6, 5))
    ax = fig.subplots()
    for k, (name, c) in enumerate(curves.items()):
        p, r, color = c["precision"], c["recall"], f"C{k}"
        ax.plot(
            r,
            p,
            color=color,
            label=f"{name} : F1 max {c['best_f1']:.3f} au seuil {c['best_threshold']:.2f}",
        )
        i = min(len(p) - 1, int(current[name] * len(p)))
        j = min(len(p) - 1, int(c["best_threshold"] * len(p)))
        ax.plot(r[i], p[i], "o", color=color)
        ax.plot(r[j], p[j], "x", color=color, markersize=9)
    ax.set(xlabel="rappel", ylabel="précision", xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=110)


def f1_histogram(values: Sequence[float], out: Path) -> None:
    fig = Figure(figsize=(6, 3.2))
    ax = fig.subplots()
    v = np.asarray(values, float)
    ax.hist(v[np.isfinite(v)], bins=20, range=(0, 1), color="C2", edgecolor="white")
    ax.set(xlabel="F1 du graphe par patch", ylabel="patches")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out, dpi=110)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return "–" if math.isnan(v) else f"{v:.3f}"
    return html.escape(str(v))


def write_html(
    out_dir: Path,
    meta: Mapping[str, Any],
    summary: Sequence[tuple[str, float, str]],
    images: Sequence[tuple[str, str]],
    gallery: Sequence[tuple[str, Sequence[tuple[str, str]]]],
    table: pd.DataFrame,
    links: Sequence[str],
) -> Path:
    """report.html: metadata, summary (label, value, definition), images (title, file),
    gallery (section, [(file, caption)]), per-patch table (column `figure` = file or '')."""
    e = html.escape
    meta_rows = "".join(f"<tr><th>{e(k)}</th><td>{_fmt(v)}</td></tr>" for k, v in meta.items())
    sum_rows = "".join(
        f"<tr><th>{e(label)}</th><td class=num>{_fmt(v)}</td><td>{e(d)}</td></tr>"
        for label, v, d in summary
    )
    imgs = "".join(f"<h3>{e(t)}</h3><img src='{e(f)}' class=plot>" for t, f in images)
    sections = "".join(
        f"<h3>{e(name)}</h3><div class=grid>"
        + "".join(
            f"<figure><a href='{e(f)}'><img src='{e(f)}' loading=lazy></a>"
            f"<figcaption>{e(c)}</figcaption></figure>"
            for f, c in figs
        )
        + "</div>"
        for name, figs in gallery
    )
    cols = [c for c in table.columns if c != "figure"]
    head = "".join(f"<th>{e(c)}</th>" for c in cols)
    body = "".join(
        "<tr>"
        + "".join(f"<td>{_fmt(r[c])}</td>" for c in cols)
        + (f"<td><a href='{e(r['figure'])}'>figure</a></td>" if r["figure"] else "<td></td>")
        + "</tr>"
        for r in table.to_dict("records")
    )
    files = " · ".join(f"<a href='{e(f)}'>{e(f)}</a>" for f in links)
    page = f"""<!doctype html><html lang=fr><meta charset=utf-8>
<title>EdgeRunner – rapport SAM-Road++</title>
<style>body{{font-family:sans-serif;margin:24px;max-width:1500px}}
table{{border-collapse:collapse;margin:8px 0}}td,th{{border:1px solid #ccc;padding:3px 8px;
text-align:left;font-size:13px}}.num{{text-align:right;font-weight:bold}}
.plot{{max-width:100%}}.grid figure{{margin:0 0 18px}}.grid img{{width:100%}}
figcaption{{font-size:13px;color:#333}}</style>
<h1>Rapport SAM-Road++</h1>
<p>Diagnostic visuel : le score du run reste le <code>metrics.json</code> de
<code>edgerunner.validate</code>. Fichiers : {files}</p>
<table>{meta_rows}</table>
<h2>Résumé</h2><table>{sum_rows}</table>
<h2>Courbes</h2>
<p>Seuils indicatifs : les choisir sur le fold 0 reviendrait à les régler sur le fold qui donne
le score, ce que <code>program.md</code> exclut pour la boucle.</p>{imgs}
<h2>Galerie</h2><p>Gauche : image ; milieu : graphe prédit (vert correct, rouge fausse détection,
bleu route BD TOPO manquée, blanc BD TOPO retrouvée, jaune nœuds) ; droite : probabilité de route
(carrefours détectés entourés en cyan).</p>{sections}
<h2>Patches (du pire au meilleur F1 du graphe)</h2>
<table><tr>{head}<th></th></tr>{body}</table></html>
"""
    path = out_dir / "report.html"
    path.write_text(page, encoding="utf-8")
    return path


# --- scores ---


def score_patch(
    batch: Mapping[str, Any],
    i: int,
    pred: PatchPrediction,
    centreline: np.ndarray,
    tol: float,
    hist: dict[str, np.ndarray],
) -> dict[str, int]:
    """Counts of patch i, made as edgerunner.evaluate makes them; adds its probabilities to
    `hist` (road, keypoint and topo). `tol` in pixels."""
    pixels = batch["pixel_valid"][i].numpy()
    counts: dict[str, int] = {}
    for name, prob, target in (
        ("road", pred.road, batch["road_mask"][i].numpy()),
        ("keypoint", pred.keypoint, batch["keypoint_mask"][i].numpy()),
    ):
        counts |= {f"{name}_{k}": v for k, v in _confusion(name, prob, target, pixels).items()}
        hist[name] += metrics.histograms(prob[pixels], target[pixels])
    graph = metrics.centreline_match(_graph_mask(pred, pixels.shape), centreline, pixels, tol)
    counts |= {f"graph_{k}": v for k, v in graph.items()}
    queries = batch["valid"][i]
    topo = pred.score_topology(batch["graph_points"][i], batch["pairs"][i], queries)
    connected, asked = batch["connected"][i].numpy(), queries.numpy()
    counts |= {f"topo_{k}": v for k, v in _confusion("topo", topo, connected, asked).items()}
    hist["topo"] += metrics.histograms(topo[asked], connected[asked])
    return counts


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


def write_gpkg(path: Path, layers: Mapping[str, Any]) -> None:
    """GeoPackage written locally then copied: SQLite locking is unreliable on the CIFS store."""
    import geopandas as gpd

    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / path.name
        for name, frame in layers.items():
            if len(frame):
                gpd.GeoDataFrame(frame, crs="EPSG:2154").to_file(local, layer=name, driver="GPKG")
        if local.exists():
            shutil.copyfile(local, path)


def _clean(v: Any) -> Any:  # NaN → null in report.json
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


def score_all(predict: Predict, loader: DataLoader, tol: float, size: int) -> Scored:
    hist = {k: np.zeros((2, metrics.BINS), np.int64) for k in ("road", "keypoint", "topo")}
    rows, totals, edges, footprints, seconds = [], Counter[str](), [], [], 0.0
    for batch, extras in loader:
        t0 = time.perf_counter()
        preds = list(predict(batch["rgb"]))
        seconds += time.perf_counter() - t0
        for i, (pred, extra) in enumerate(zip(preds, extras, strict=True)):
            counts = score_patch(batch, i, pred, extra["centreline"], tol, hist)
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
    predict: Predict,
    ds: EvalPatches,
    scored: Scored,
    params: GraphParams,
    tol: float,
    out: Path,
    n: int,
) -> list[tuple[str, list[tuple[str, str]]]]:
    """Figures of the picked patches (predicted again: nothing kept in memory in the first pass)."""
    table = scored.table
    table["figure"] = ""
    gallery = []
    for section, idx in pick_figures(table["graph_f1"], n):
        items = []
        for i in idx:
            item, extra = ds[i]
            (pred,) = predict(collate_eval([(item, extra)])[0]["rgb"])
            r = table.loc[i]
            title = (
                f"{r.tile_id} r{r.row_off} c{r.col_off} | graphe F1 {r.graph_f1:.2f} "
                f"P {r.graph_precision:.2f} R {r.graph_recall:.2f} | IoU route {r.road_iou:.2f}"
            )
            img = patch_figure(
                item["rgb"].numpy(),
                item["pixel_valid"].numpy(),
                pred,
                extra["centreline"],
                tol,
                params.keypoint_threshold,
                title,
            )
            rank = (table.figure != "").sum() + 1
            name = f"figures/{rank:03d}_{r.tile_id}_{r.row_off}_{r.col_off}.jpg"
            cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            table.loc[i, "figure"] = name
            items.append((name, title))
        gallery.append((section, items))
    return gallery


def summary_lines(s: Mapping[str, float], tol_m: float) -> list[tuple[str, float, str]]:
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
        ("Masque route : AP", s["road_ap"], "aire sous la courbe précision-rappel des pixels"),
        ("Masque route : IoU", s["road_iou"], f"pixels de probabilité ≥ {THRESHOLD:g}"),
        ("Masque route : précision", s["road_precision"], "part des pixels prédits qui sont route"),
        ("Masque route : rappel", s["road_recall"], "part des pixels route retrouvés"),
        ("Masque carrefours : IoU", s["keypoint_iou"], "carrefours et extrémités de route"),
        ("Masque carrefours : rappel", s["keypoint_recall"], "part des carrefours retrouvés"),
        (
            "Topologie : F1",
            s["topo_f1"],
            "classifieur sur les paires tirées de la BD TOPO (topo_f1 de metrics.json)",
        ),
        (
            "Graphe : F1 moyen par patch",
            s["graph_f1_mean_per_patch"],
            "chaque patch compte autant, quelle que soit sa quantité de routes",
        ),
    ]


def parse_infer(items: Sequence[str]) -> dict[str, float]:
    """`key=value` settings of the graph extraction (keys of the `infer` section)."""
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or key not in INFER_KEYS:
            raise ValueError(f"{item}: expected key=value, key among {', '.join(INFER_KEYS)}")
        out[key] = float(value)
    return out


def make_report(
    checkpoint: str | Path,
    out: str | Path | None = None,
    *,
    data_root: str | Path | None = None,
    folds: Sequence[str] = (FOLD,),
    max_patches: int | None = None,
    figures: int = 24,
    infer: Mapping[str, float] | None = None,
    workers: int = 4,
    device: str | None = None,
) -> Path:
    """Scores `checkpoint` on the eval patches of `folds` and writes the report; returns its
    folder. Patches, labels and counts are those of edgerunner.evaluate."""
    import torch

    from .models.inference import GraphParams, Predictor, load_checkpoint

    checkpoint = Path(checkpoint)
    run = checkpoint.parent
    out = Path(out) if out else run / "report"
    folds = [str(f) for f in folds]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_checkpoint(checkpoint, device)
    hp = model.hparams
    cfg = hp["cfg"]
    gsd, size = float(cfg["GSD"]), int(cfg["PATCH_SIZE"])
    params = GraphParams.from_config({**(hp.get("infer") or {}), **(infer or {})}, cfg)
    predict = Predictor(model, params)

    data = OmegaConf.load(DATA_CONFIG)  # as edgerunner.evaluate: patches and labels of the protocol
    data.gsd, data.patch_size = gsd, size
    upstream = cast(Mapping[str, Any], OmegaConf.to_container(data.upstream, resolve=True))
    labels = cast(Mapping[str, Any], OmegaConf.to_container(data.data.labels, resolve=True))
    ds = IGNSamRoadDataset(
        data.data_root if data_root is None else data_root,
        folds,
        upstream,
        labels=labels,
        mode="eval",
        gsd=gsd,
        seed=data.seed,
        max_patches=data.data.val_max_patches if max_patches is None else max_patches,
    )
    tol = TOLERANCE_M / gsd
    (out / "figures").mkdir(parents=True, exist_ok=True)
    try:
        if not len(ds):
            raise ValueError(f"no evaluation patch in folds {folds}")
        patches_sha256 = hashlib.sha256(json.dumps(ds.patches).encode()).hexdigest()
        evals = EvalPatches(ds)
        loader = DataLoader(
            evals,
            batch_size=1,  # as edgerunner.evaluate: the same predictions
            num_workers=workers,
            collate_fn=collate_eval,
            multiprocessing_context="forkserver" if workers else None,
        )
        scored = score_all(predict, loader, tol, size)
        gallery = draw_gallery(predict, evals, scored, params, tol, out, figures)
    finally:
        ds.close()
    table, n = scored.table, len(scored.table)

    summary = metrics.scores(scored.totals) | {
        f"{name}_ap": metrics.average_precision(scored.hist[name]) for name in ("road", "keypoint")
    }
    summary["graph_f1_mean_per_patch"] = float(table["graph_f1"].mean())
    curves = {k: metrics.pr_curve(h) for k, h in scored.hist.items()}
    official_path = run / "metrics.json"
    official = json.loads(official_path.read_text()) if official_path.is_file() else None
    same_patches = official.get("patches_sha256") == patches_sha256 if official else None
    official_f1 = official.get("graph_f1") if official else None
    provenance = dict(hp.get("provenance") or {})
    settings = dataclasses.asdict(params)

    write_gpkg(
        out / "predictions.gpkg",
        {"edges": pd.DataFrame(scored.edges), "patches": table[[*TABLE, "geometry"]]},
    )
    table.drop(columns=["geometry", "figure"]).to_csv(out / "patches.csv", index=False)
    result = {
        "checkpoint": str(checkpoint),
        "steps": meta.get("global_step"),
        "commit": provenance.get("commit"),
        "folds": folds,
        "patches": n,
        "patches_sha256": patches_sha256,
        "same_patches_as_metrics_json": same_patches,
        "gsd": gsd,
        "patch_size": size,
        "tolerance_m": TOLERANCE_M,
        "mask_threshold": THRESHOLD,
        "infer": settings,
        "infer_overrides": dict(infer or {}),
        "seconds_per_patch": scored.seconds / n,
        **summary,
        "best_thresholds": {
            k: {"threshold": c["best_threshold"], "f1": c["best_f1"]} for k, c in curves.items()
        },
    }
    (out / "report.json").write_text(json.dumps(_clean(result), indent=2) + "\n")

    images = []
    if training_curves(run / "tb", out / "curves.png"):
        images.append(("Entraînement", "curves.png"))
    used = {k: settings[f"{k}_threshold"] for k in ("road", "keypoint", "topo")}
    pr_figure(curves, used, out / "pr.png")
    images.append(
        (
            "Précision et rappel selon le seuil (point : seuil de l'extraction du graphe, "
            "croix : meilleur F1)",
            "pr.png",
        )
    )
    f1_histogram(table["graph_f1"].tolist(), out / "f1_hist.png")
    images.append(("F1 du graphe par patch", "f1_hist.png"))
    yes_no = {True: "oui", False: "non", None: "– (pas de metrics.json à côté du checkpoint)"}
    header = {
        "Checkpoint": checkpoint,
        "Pas": meta.get("global_step", "–"),
        "Commit": provenance.get("commit", "–"),
        "Folds": ", ".join(folds),
        "Patches": n,
        "Mêmes patches que metrics.json": yes_no[same_patches],
        "Graph F1 de metrics.json": "–" if official_f1 is None else official_f1,
        "GSD / patch": f"{gsd:g} m / {size} px",
        "Seuils route / carrefour / topo": " / ".join(f"{v:g}" for v in used.values()),
        "Seuils changés (--infer)": ", ".join(f"{k}={v:g}" for k, v in (infer or {}).items())
        or "aucun",
        "Tolérance du graphe": f"{TOLERANCE_M:g} m",
        "Temps du modèle": f"{1000 * scored.seconds / n:.0f} ms par patch ({device})",
    }
    shown = table.sort_values("graph_f1", na_position="last")[[*TABLE, "figure"]].head(500)
    links = ["report.json", "patches.csv", "predictions.gpkg"]
    write_html(out, header, summary_lines(summary, TOLERANCE_M), images, gallery, shown, links)
    print(
        f"{n} patches, folds {folds}: graph F1 {summary['graph_f1']:.3f} "
        f"(P {summary['graph_precision']:.3f}, R {summary['graph_recall']:.3f}), "
        f"road AP {summary['road_ap']:.3f}, topo F1 {summary['topo_f1']:.3f}\n"
        f"report: {out / 'report.html'}"
    )
    return out


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description="Visual report of a SAM-Road++ checkpoint.")
    p.add_argument("checkpoint", type=Path, help="e.g. $DS/runs/<job_id>/last.ckpt")
    p.add_argument("--out", type=Path, help="default: report/ beside the checkpoint")
    p.add_argument("--data-root", help="default: data_root of configs/data.yaml")
    p.add_argument("--folds", nargs="+", default=[FOLD], help=f"default: {FOLD}")
    p.add_argument("--final", action="store_true", help="allow test and ext_test (final report)")
    p.add_argument(
        "--max-patches", type=int, help="default: data.val_max_patches (those of metrics.json)"
    )
    p.add_argument("--figures", type=int, default=24, help="patches drawn (worst, typical, best)")
    p.add_argument(
        "--infer",
        nargs="+",
        default=[],
        metavar="KEY=VALUE",
        help=f"graph settings instead of the checkpoint's: {', '.join(INFER_KEYS)}",
    )
    p.add_argument("--workers", type=int, default=4, help="data loader processes")
    a = p.parse_args(argv)
    if not a.checkpoint.is_file():
        p.error(f"{a.checkpoint}: no such checkpoint")
    reserved = sorted(set(a.folds) & set(RESERVED_FOLDS))
    if reserved and not a.final:
        p.error(f"folds {', '.join(reserved)}: final assessment only, pass --final")
    try:
        infer = parse_infer(a.infer)
    except ValueError as error:
        p.error(str(error))
    return make_report(
        a.checkpoint,
        a.out,
        data_root=a.data_root,
        folds=a.folds,
        max_patches=a.max_patches,
        figures=a.figures,
        infer=infer,
        workers=a.workers,
    )


if __name__ == "__main__":
    main()
