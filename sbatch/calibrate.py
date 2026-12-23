#!/usr/bin/env python3
r"""Phase 1 calibration (ROADMAP): the reference config over several seeds, and variants of it.

    python sbatch/calibrate.py plan $DS/trials/calib-001 --steps 2000 --seeds 42 43 44 45 46 \
        --variant reference \
        --variant paper-optim optim.weight_decay=0.0 optim.warmup_frac=0.0 optim.min_lr_factor=1.0
    python sbatch/calibrate.py submit $DS/trials/calib-001
    sbatch/wait_wave.sh <job ids of plan.tsv> > .waves/calib-001.tsv
    python sbatch/trial_results.py collect .waves/calib-001.tsv $DS/runs
    python sbatch/calibrate.py summary $DS/trials/calib-001 --runs $DS/runs

`plan` writes, per variant and seed, the configs/train.yaml of HEAD with `steps`, `seed` and the
variant's overrides, then its trial archive (trial_snapshot.prepare, HEAD as base and trial).
`submit` submits the archives not yet submitted (sbatch/submit.sh trial, at most --limit) and
records each job in results.tsv. `summary` reads the collected states and graph F1 in results.tsv
and the road AP of each metrics.json. A trial whose road AP stays under 0.15 did not learn the
road mask (wiki/findings/optimiseur-budget-court.md): it is counted apart. The proposed noise
threshold is the standard deviation of the reference variant's graph F1 (the first variant),
without its failures to learn.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

try:  # run as a script: sbatch/ is on sys.path
    import trial_results
    import trial_snapshot
except ImportError:  # imported as sbatch.calibrate (tests)
    from sbatch import trial_results, trial_snapshot

REPO = Path(__file__).resolve().parents[1]
PLAN = "plan.tsv"
PLAN_FIELDS = ("variant", "seed", "steps", "bundle", "job_id")
FAILED_ROAD_AP = 0.15  # under it, the road mask was not learned


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True)


def _read_plan(out: Path) -> list[dict[str, str]]:
    with (out / PLAN).open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def _write_plan(out: Path, rows: list[dict[str, str]]) -> None:
    with tempfile.NamedTemporaryFile("w", newline="", dir=out, delete=False) as stream:
        writer = csv.DictWriter(stream, PLAN_FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    Path(stream.name).replace(out / PLAN)


def _has_key(cfg: DictConfig, key: str) -> bool:
    node: Any = cfg
    *parents, leaf = key.split(".")
    for part in parents:
        if not isinstance(node, DictConfig) or part not in node:
            return False
        node = node[part]
    return isinstance(node, DictConfig) and leaf in node


def trial_config(repo: Path, steps: int, seed: int, overrides: list[str]) -> str:
    """configs/train.yaml of HEAD with `steps`, `seed` and `overrides` (key=value), unresolved."""
    train = OmegaConf.create(_git(repo, "show", "HEAD:configs/train.yaml"))
    known = OmegaConf.merge(OmegaConf.create(_git(repo, "show", "HEAD:configs/data.yaml")), train)
    for item in overrides:
        key = item.split("=", 1)[0]
        if "=" not in item or not _has_key(known, key):
            raise ValueError(f"{item}: expected key=value, key of configs/train.yaml or data.yaml")
    cfg = OmegaConf.merge(train, OmegaConf.from_dotlist(overrides))
    cfg.steps, cfg.seed = steps, seed
    return OmegaConf.to_yaml(cfg)


def plan(repo: Path, out: Path, steps: int, seeds: list[int], variants: list[list[str]]) -> Path:
    """One config and one trial archive per variant and seed, listed in out/plan.tsv."""
    if (out / PLAN).exists():
        raise ValueError(f"{out / PLAN} exists: choose another folder")
    names = [name for name, *_ in variants]
    if len(set(names)) != len(names) or not all(re.fullmatch(r"[\w.-]+", n) for n in names):
        raise ValueError("variant names: distinct, letters, digits, '.', '_' or '-'")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, *overrides in variants:
            for seed in seeds:
                config = Path(tmp) / f"{name}-s{seed}.yaml"
                config.write_text(trial_config(repo, steps, seed, overrides))
                bundle = f"{name}-s{seed}"
                trial_snapshot.prepare(repo, "HEAD", "HEAD", config, out / bundle)
                rows.append(
                    {"variant": name, "seed": str(seed), "steps": str(steps), "bundle": bundle}
                )
    _write_plan(out, [{**row, "job_id": ""} for row in rows])
    return out / PLAN


def submit(repo: Path, out: Path, registry: Path, limit: int | None = None) -> list[str]:
    """Submit the plan's archives not yet submitted and record each job in results.tsv."""
    dirty = [
        line[3:]
        for line in _git(repo, "status", "--porcelain").splitlines()
        if line[3:] != "results.tsv"
    ]
    if dirty:  # submit.sh copies this tree as the jobs' infrastructure
        raise ValueError(f"the checkout is not clean: {', '.join(dirty)}")
    rows, submitted = _read_plan(out), []
    for row in rows:
        if row["job_id"] or (limit is not None and len(submitted) >= limit):
            continue
        bundle = out / row["bundle"]
        result = subprocess.run(
            ["bash", "sbatch/submit.sh", "trial", str(bundle)],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )
        match = re.search(r"Submitted batch job (\d+)", result.stdout)
        if not match:
            raise ValueError(f"no job ID in the output of submit.sh: {result.stdout.strip()}")
        row["job_id"] = match.group(1)
        trial_results.record(registry, row["job_id"], bundle / "manifest.json", int(row["steps"]))
        _write_plan(out, rows)  # after each job: an interruption loses no job ID
        submitted.append(row["job_id"])
    return submitted


def summary(out: Path, registry: Path, runs: Path) -> str:
    """Graph F1 per variant over the collected trials, failures to learn counted apart."""
    with registry.open(newline="") as stream:
        results = {r["job_id"]: r for r in csv.DictReader(stream, delimiter="\t")}
    variants: dict[str, list[dict[str, Any]]] = {}
    for row in _read_plan(out):
        result = results.get(row["job_id"], {})
        metrics_path = runs / row["job_id"] / "metrics.json"
        road_ap = None
        if row["job_id"] and metrics_path.exists():
            road_ap = json.loads(metrics_path.read_text()).get("road_ap")
        score = result.get("graph_f1", "NA")
        variants.setdefault(row["variant"], []).append(
            {
                "status": result.get("status", "unsubmitted" if not row["job_id"] else "?"),
                "graph_f1": None if score in ("", "NA") else float(score),
                "failed": road_ap is not None and road_ap < FAILED_ROAD_AP,
            }
        )

    def learned(trials: list[dict[str, Any]]) -> list[float]:
        return [t["graph_f1"] for t in trials if t["graph_f1"] is not None and not t["failed"]]

    def stats(values: list[float]) -> str:
        if not values:
            return "n=0"
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        mean, low, high = statistics.mean(values), min(values), max(values)
        return f"n={len(values)} mean={mean:.3f} sd={sd:.3f} min={low:.3f} max={high:.3f}"

    lines = []
    for name, trials in variants.items():
        scored = [t["graph_f1"] for t in trials if t["graph_f1"] is not None]
        counts = sorted(Counter(t["status"] for t in trials).items())
        states = ", ".join(f"{state} {n}" for state, n in counts)
        failed = sum(t["failed"] for t in trials)
        lines += [
            f"{name}: {len(trials)} trials ({states}), road AP < {FAILED_ROAD_AP}: {failed}",
            f"  graph F1, all scored: {stats(scored)}",
            f"  graph F1, without the failures to learn: {stats(learned(trials))}",
        ]
    reference = next(iter(variants), None)
    if reference:
        values = learned(variants[reference])
        label = f"noise threshold (sd of {reference}, without the failures to learn)"
        if len(values) > 1:
            lines.append(f"{label}: {statistics.stdev(values):.3f}")
        else:
            lines.append(f"{label}: needs 2 scored trials that learned, has {len(values)}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--registry", type=Path, default=trial_results.REGISTRY)
    commands = parser.add_subparsers(dest="action", required=True)
    p = commands.add_parser("plan", help="configs and trial archives, one per variant and seed")
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument(
        "--variant",
        nargs="+",
        action="append",
        metavar=("NAME", "KEY=VALUE"),
        help="a name, then the overrides of configs/train.yaml (first variant: the reference)",
    )
    s = commands.add_parser("submit", help="submit and record the archives not yet submitted")
    s.add_argument("out", type=Path)
    s.add_argument("--limit", type=int, help="at most this many submissions")
    r = commands.add_parser("summary", help="graph F1 per variant and proposed noise threshold")
    r.add_argument("out", type=Path)
    r.add_argument("--runs", type=Path, required=True, help="run folders, usually $DS/runs")
    args = parser.parse_args()
    try:
        if args.action == "plan":
            print(plan(REPO, args.out, args.steps, args.seeds, args.variant or [["reference"]]))
        elif args.action == "submit":
            for job_id in submit(REPO, args.out, args.registry, args.limit):
                print(job_id)
        else:
            print(summary(args.out, args.registry, args.runs))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
