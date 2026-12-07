"""Runs side by side: one column per run directory, one row per score.

    just compare $DS/runs/samroad_ref_<job> $DS/runs/samroad_<job> $DS/runs/samroad_noaug_<job>
Rows: the numbers of <run>/metrics.json (best checkpoint on the val folds, written by
edgerunner.train; for a cross-validation directory, their mean over its fold*/ and `folds`),
then the scores of each report <run>/eval_<folds>/metrics.json (edgerunner.evaluate), prefixed by
its folder: eval_0.graph_f1, eval_ext_test.graph_f1... A run without a file has empty cells.
`--out file.csv` also writes the table.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from .cv import numbers, summarize

# scores of an evaluation report, besides best_thresholds.<output>.f1
EVAL_KEYS = (
    *("graph_f1", "graph_precision", "graph_recall", "graph_f1_mean_per_patch"),
    *("road_iou", "road_f1", "keypoint_iou", "keypoint_f1", "topo_f1"),
)


def training_scores(run: Path) -> dict[str, float]:
    """metrics.json of a run, or the mean over the folds of a cross-validation directory."""
    if (run / "metrics.json").is_file():
        return numbers(json.loads((run / "metrics.json").read_text()))
    if any(run.glob("fold*/metrics.json")):
        table = summarize(run)
        return {**table.loc["mean"].dropna().to_dict(), "folds": len(table) - 2}
    return {}


def eval_scores(report: Mapping[str, Any]) -> dict[str, float]:
    """Global scores of an evaluate report, and the F1 of each output at its best threshold."""
    out = numbers({k: report.get(k) for k in EVAL_KEYS})
    for name, best in (report.get("best_thresholds") or {}).items():
        out |= numbers({f"{name}_best_f1": (best or {}).get("f1")})
    return out


def run_scores(run: Path) -> dict[str, float]:
    scores = training_scores(run)
    for path in sorted(run.glob("eval_*/metrics.json")):
        report = eval_scores(json.loads(path.read_text()))
        scores |= {f"{path.parent.name}.{k}": v for k, v in report.items()}
    return scores


def compare(runs: Sequence[str | Path]) -> pd.DataFrame:
    """Scores (rows, in order of first appearance) × runs (columns, named after their folder,
    or the path given when two folders share a name)."""
    paths = [Path(r) for r in runs]
    for path in paths:
        if not path.is_dir():
            raise FileNotFoundError(f"no run directory {path}")
    names = [p.name for p in paths]
    if len(set(names)) < len(names):
        names = [str(r) for r in runs]
    columns = {name: run_scores(path) for name, path in zip(names, paths, strict=True)}
    rows = list(dict.fromkeys(k for scores in columns.values() for k in scores))
    return pd.DataFrame(columns, index=rows, dtype=float)


def main() -> None:
    p = argparse.ArgumentParser(description="Scores of several runs side by side.")
    p.add_argument("runs", nargs="+", help="run directories (or cross-validation directories)")
    p.add_argument("--out", help="also write the table to this CSV file")
    a = p.parse_args()
    table = compare(a.runs)
    print(table.round(4).to_string())
    if a.out:
        table.to_csv(a.out)
        print(f"→ {a.out}")


if __name__ == "__main__":
    main()
