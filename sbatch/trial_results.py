#!/usr/bin/env python3
"""Record submitted trials and collect scores with matching provenance."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

REGISTRY = Path(__file__).resolve().parents[1] / "results.tsv"
FIELDS = ("job_id", "commit", "config_sha256", "steps", "status", "exit_code", "graph_f1")
WAVE_FIELDS = ("job_id", "state", "exit_code")
MISSING = "NA"
TERMINAL_STATES = {
    "BOOT_FAIL",
    "CANCELLED",
    "COMPLETED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "REVOKED",
    "TIMEOUT",
}


def _read_table(path: Path, fields: tuple[str, ...]) -> dict[str, dict[str, str]]:
    rows = {}
    with path.open(newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        if tuple(next(reader, [])) != fields:
            raise ValueError(f"{path}: expected columns {', '.join(fields)}")
        for values in reader:
            if len(values) != len(fields):
                raise ValueError(f"{path}:{reader.line_num}: unexpected column count")
            job_id = values[0]
            if not re.fullmatch(r"[1-9][0-9]*(_[0-9]+)?", job_id):
                raise ValueError(f"{path}:{reader.line_num}: invalid job ID {job_id!r}")
            if job_id in rows:
                raise ValueError(f"{path}:{reader.line_num}: duplicate job ID {job_id}")
            rows[job_id] = dict(zip(fields, values, strict=True))
    return rows


def _read_registry(registry: Path) -> dict[str, dict[str, str]]:
    return _read_table(registry, FIELDS) if registry.exists() else {}


@contextmanager
def _locked(registry: Path) -> Iterator[None]:
    registry.parent.mkdir(parents=True, exist_ok=True)
    with registry.with_name(f".{registry.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _write_registry(registry: Path, rows: dict[str, dict[str, str]]) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", newline="", dir=registry.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(FIELDS)
            writer.writerows([row[field] for field in FIELDS] for row in rows.values())
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(registry)
        finally:
            temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def record(registry: Path, job_id: str, manifest: Path, steps: int) -> None:
    """Persist the job ID and expected score provenance immediately after submission."""
    if not re.fullmatch(r"[1-9][0-9]*(_[0-9]+)?", job_id) or steps < 1:
        raise ValueError("expected a Slurm job ID and a positive step budget")
    metadata = _read_json(manifest)
    commit, config_sha256 = str(metadata["commit"]), str(metadata["config_sha256"])
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
        raise ValueError(f"{manifest}: expected a full Git commit hash")
    if not re.fullmatch(r"[0-9a-f]{64}", config_sha256):
        raise ValueError(f"{manifest}: expected a SHA-256 configuration hash")
    expected = {"commit": commit, "config_sha256": config_sha256, "steps": str(steps)}

    with _locked(registry):
        rows = _read_registry(registry)
        if job_id in rows:
            if any(rows[job_id][field] != value for field, value in expected.items()):
                raise ValueError(f"job {job_id} is already registered for another trial")
            return
        rows[job_id] = {
            "job_id": job_id,
            **expected,
            "status": "submitted",
            "exit_code": MISSING,
            "graph_f1": MISSING,
        }
        _write_registry(registry, rows)


def pending(registry: Path) -> list[str]:
    """Return submitted job IDs in registration order for resuming a wave."""
    return [
        job_id for job_id, row in _read_registry(registry).items() if row["status"] == "submitted"
    ]


def _score(path: Path, expected: dict[str, str]) -> str:
    metrics = _read_json(path)
    for field in ("commit", "config_sha256"):
        if metrics.get(field) != expected[field]:
            raise ValueError(f"{path}: unexpected {field}")
    steps = metrics.get("steps")
    if type(steps) is not int or steps != int(expected["steps"]):
        raise ValueError(f"{path}: expected {expected['steps']} completed steps")
    if metrics.get("folds") != ["0"] or metrics.get("tolerance_m") != 5:
        raise ValueError(f"{path}: expected evaluation on fold 0 at 5 metres")
    score = metrics["graph_f1"]
    if score is None:
        return MISSING
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1:
        raise ValueError(f"{path}: expected a finite graph_f1 between 0 and 1")
    return str(score)


def collect(registry: Path, wave: Path, runs: Path) -> None:
    """Record final job states and import scores only from matching completed runs."""
    final = _read_table(wave, WAVE_FIELDS)
    with _locked(registry):
        rows = _read_registry(registry)
        changed = False
        for job_id, job in final.items():
            state, exit_code = job["state"], job["exit_code"] or MISSING
            if state not in TERMINAL_STATES:
                raise ValueError(f"job {job_id} has no final state: {state}")
            if job_id not in rows:
                raise ValueError(f"job {job_id} is absent from {registry}")
            row = rows[job_id]
            if row["status"] != "submitted":
                if (row["status"], row["exit_code"]) != (state, exit_code):
                    raise ValueError(f"job {job_id} already has a different final state")
                continue
            score = _score(runs / job_id / "metrics.json", row) if state == "COMPLETED" else MISSING
            row.update(status=state, exit_code=exit_code, graph_f1=score)
            changed = True
        if changed:
            _write_registry(registry, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    actions = parser.add_subparsers(dest="action", required=True)
    submit = actions.add_parser("record", help="record a submitted job")
    submit.add_argument("job_id")
    submit.add_argument("manifest", type=Path)
    submit.add_argument("steps", type=int)
    actions.add_parser("pending", help="print jobs whose final state is pending")
    finish = actions.add_parser("collect", help="read final states and verified scores")
    finish.add_argument("wave", type=Path, help="TSV emitted by wait_wave.sh")
    finish.add_argument("runs", type=Path, help="directory containing <job_id>/metrics.json")
    args = parser.parse_args()
    try:
        if args.action == "record":
            record(args.registry, args.job_id, args.manifest, args.steps)
        elif args.action == "collect":
            collect(args.registry, args.wave, args.runs)
        else:
            for job_id in pending(args.registry):
                print(job_id)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
