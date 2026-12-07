"""Figures and HTML report of `edgerunner.evaluate` (PNG / JPEG next to a static report.html).

Patch figure, left to right: the image; the predicted graph over the darkened image (green within
the tolerance of BD TOPO, red otherwise, BD TOPO missed in blue, BD TOPO found as a thin white
line, nodes in yellow); the road probability (keypoints above their threshold outlined in cyan).
"""

from __future__ import annotations

import html
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .models.inference import draw_graph

if TYPE_CHECKING:
    from .models.inference import PatchPrediction

GREEN, RED, BLUE, WHITE, YELLOW, CYAN = (
    (60, 220, 60),
    (40, 40, 255),
    (255, 140, 20),
    (235, 235, 235),
    (0, 230, 255),
    (255, 255, 0),
)  # BGR
LEGEND = (
    "vert: graphe predit correct | rouge: fausse detection | bleu: route BD TOPO manquee | "
    "blanc: BD TOPO retrouvee | jaune: noeuds"
)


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
    """BGR uint8 image of one patch (see the module docstring)."""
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
<title>EdgeRunner – évaluation</title>
<style>body{{font-family:sans-serif;margin:24px;max-width:1500px}}
table{{border-collapse:collapse;margin:8px 0}}td,th{{border:1px solid #ccc;padding:3px 8px;
text-align:left;font-size:13px}}.num{{text-align:right;font-weight:bold}}
.plot{{max-width:100%}}.grid figure{{margin:0 0 18px}}.grid img{{width:100%}}
figcaption{{font-size:13px;color:#333}}</style>
<h1>Évaluation EdgeRunner</h1><p>Fichiers : {files}</p>
<table>{meta_rows}</table>
<h2>Résumé</h2><table>{sum_rows}</table>
<h2>Courbes</h2>{imgs}
<h2>Galerie</h2><p>Gauche : image ; milieu : graphe prédit (vert correct, rouge fausse détection,
bleu route BD TOPO manquée, blanc BD TOPO retrouvée, jaune nœuds) ; droite : probabilité de route
(carrefours détectés entourés en cyan).</p>{sections}
<h2>Patches (du pire au meilleur F1 du graphe)</h2>
<table><tr>{head}<th></th></tr>{body}</table></html>
"""
    path = out_dir / "report.html"
    path.write_text(page, encoding="utf-8")
    return path
