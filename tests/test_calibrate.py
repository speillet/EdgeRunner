"""sbatch/calibrate.py: configs per variant and seed, submission, summary of the trials."""

from __future__ import annotations

import hashlib
import json
import shutil
import statistics
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from sbatch import calibrate

REPO = Path(__file__).resolve().parents[1]
REFERENCE = ["reference"]
PAPER = [
    "paper-optim",
    "optim.weight_decay=0.0",
    "optim.warmup_frac=0.0",
    "optim.min_lr_factor=1.0",
]
FAKE_SUBMIT = """#!/bin/bash
# counts the submissions and answers like sbatch
n=$(( $(cat "$(dirname "$0")/../.submitted" 2>/dev/null || echo 4000) + 1 ))
echo "$n" > "$(dirname "$0")/../.submitted"
echo "Submitted batch job $n"
"""


def git(repo: Path, *args: str) -> str:
    identity = ["-c", "user.name=EdgeRunner test", "-c", "user.email=edgerunner@example.invalid"]
    return subprocess.check_output(
        ["git", "-C", str(repo), *identity, "-c", "commit.gpgsign=false", *args], text=True
    )


@pytest.fixture
def prepare_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """trial_snapshot.prepare writes a minimal archive (config, manifest) and logs its revisions."""
    calls: list[tuple[str, str]] = []

    def prepare(repo: Path, base: str, trial: str, config: Path, bundle: Path) -> Path:
        calls.append((base, trial))
        bundle.mkdir()
        data = config.read_bytes()
        (bundle / "train.yaml").write_bytes(data)
        manifest = {"commit": "c" * 40, "config_sha256": hashlib.sha256(data).hexdigest()}
        (bundle / "manifest.json").write_text(json.dumps(manifest))
        return bundle

    monkeypatch.setattr(calibrate.trial_snapshot, "prepare", prepare)
    return calls


@pytest.fixture
def repo(tmp_path: Path, prepare_calls: list[tuple[str, str]]) -> Path:
    """A clean checkout with the real configs and a fake submit.sh."""
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    (repo / "sbatch").mkdir()
    for name in ("train.yaml", "data.yaml"):
        shutil.copy(REPO / "configs" / name, repo / "configs" / name)
    (repo / "sbatch" / "submit.sh").write_text(FAKE_SUBMIT)
    (repo / ".gitignore").write_text(".submitted\n")
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "reference")
    return repo


def config(out: Path, bundle: str) -> dict[str, Any]:
    return yaml.safe_load((out / bundle / "train.yaml").read_text())


def test_plan_writes_one_config_and_archive_per_variant_and_seed(
    repo: Path, tmp_path: Path, prepare_calls: list[tuple[str, str]]
) -> None:
    out = tmp_path / "calib"
    calibrate.plan(repo, out, 2000, [42, 43], [REFERENCE, PAPER])
    rows = calibrate._read_plan(out)
    assert [(r["variant"], r["seed"], r["job_id"]) for r in rows] == [
        ("reference", "42", ""),
        ("reference", "43", ""),
        ("paper-optim", "42", ""),
        ("paper-optim", "43", ""),
    ]
    reference, paper = config(out, "reference-s43"), config(out, "paper-optim-s42")
    assert (reference["steps"], reference["seed"], paper["seed"]) == (2000, 43, 42)
    assert reference["optim"]["warmup_frac"] == 0.03 and paper["optim"]["warmup_frac"] == 0.0
    assert paper["optim"]["min_lr_factor"] == 1.0
    assert reference["model"]["RESAMPLE_RADIUS"] == "${px:8,${gsd}}"  # left to the run's GSD
    assert set(prepare_calls) == {("HEAD", "HEAD")}  # nothing frozen can differ


def test_plan_refuses_unknown_keys_and_an_existing_plan(repo: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="optim.warmup_fraction"):
        calibrate.plan(repo, tmp_path / "a", 10, [42], [["typo", "optim.warmup_fraction=0.1"]])
    calibrate.plan(repo, tmp_path / "b", 10, [42], [["bigger", "data.batch_size=8"]])  # data.yaml
    assert config(tmp_path / "b", "bigger-s42")["data"]["batch_size"] == 8
    with pytest.raises(ValueError, match="exists"):
        calibrate.plan(repo, tmp_path / "b", 10, [42], [REFERENCE])


def test_submit_records_each_job_once_and_respects_the_limit(repo: Path, tmp_path: Path):
    out, registry = tmp_path / "calib", tmp_path / "results.tsv"
    calibrate.plan(repo, out, 2000, [42, 43, 44], [REFERENCE])
    assert calibrate.submit(repo, out, registry, limit=2) == ["4001", "4002"]
    assert calibrate.submit(repo, out, registry) == ["4003"]
    assert calibrate.submit(repo, out, registry) == []  # every archive already submitted
    assert [r["job_id"] for r in calibrate._read_plan(out)] == ["4001", "4002", "4003"]
    lines = registry.read_text().splitlines()
    assert len(lines) == 4 and all("\t2000\tsubmitted\t" in line for line in lines[1:])


def test_submit_refuses_a_dirty_checkout(repo: Path, tmp_path: Path) -> None:
    calibrate.plan(repo, tmp_path / "calib", 10, [42], [REFERENCE])
    (repo / "configs" / "train.yaml").write_text("steps: 1\n")
    with pytest.raises(ValueError, match="not clean: configs/train.yaml"):
        calibrate.submit(repo, tmp_path / "calib", tmp_path / "results.tsv")


def collected(
    registry: Path, runs: Path, scores: dict[str, float | None], road_ap: dict[str, float]
) -> None:
    """Writes what trial_results.py collect would: states and graph F1, then each metrics.json."""
    lines = registry.read_text().splitlines()
    rows = [lines[0]]
    for line in lines[1:]:
        job = line.split("\t", 1)[0]
        state = "FAILED" if scores[job] is None else "COMPLETED"
        f1 = "NA" if scores[job] is None else str(scores[job])
        rows.append(line.replace("\tsubmitted\tNA\tNA", f"\t{state}\t0:0\t{f1}"))
    registry.write_text("\n".join(rows) + "\n")
    for job, ap in road_ap.items():
        (runs / job).mkdir(parents=True)
        (runs / job / "metrics.json").write_text(json.dumps({"road_ap": ap}))


def test_summary_counts_failures_to_learn_apart(repo: Path, tmp_path: Path) -> None:
    out, registry, runs = tmp_path / "calib", tmp_path / "results.tsv", tmp_path / "runs"
    calibrate.plan(repo, out, 2000, [42, 43, 44], [REFERENCE, PAPER])
    calibrate.submit(repo, out, registry)  # jobs 4001-4006
    scores = {"4001": 0.6, "4002": 0.7, "4003": 0.0, "4004": 0.1, "4005": None, "4006": 0.3}
    road_ap = {"4001": 0.45, "4002": 0.5, "4003": 0.11, "4004": 0.3, "4006": 0.35}
    collected(registry, runs, scores, road_ap)

    text = calibrate.summary(out, registry, runs)
    assert "reference: 3 trials (COMPLETED 3), road AP < 0.15: 1" in text
    assert "paper-optim: 3 trials (COMPLETED 2, FAILED 1), road AP < 0.15: 0" in text
    assert "without the failures to learn: n=2 mean=0.650" in text
    threshold = statistics.stdev([0.6, 0.7])  # 4003 did not learn the road mask
    label = "noise threshold (sd of reference, without the failures to learn)"
    assert f"{label}: {threshold:.3f}" in text


def test_summary_needs_two_reference_trials_that_learned(repo: Path, tmp_path: Path) -> None:
    out, registry, runs = tmp_path / "calib", tmp_path / "results.tsv", tmp_path / "runs"
    calibrate.plan(repo, out, 2000, [42, 43], [REFERENCE])
    calibrate.submit(repo, out, registry)  # jobs 4001-4002
    collected(registry, runs, {"4001": 0.6, "4002": 0.0}, {"4001": 0.45, "4002": 0.11})

    text = calibrate.summary(out, registry, runs)
    assert "without the failures to learn): needs 2 scored trials that learned, has 1" in text
