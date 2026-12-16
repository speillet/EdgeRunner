"""Verify that a resumed wave only records scores with matching provenance."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from sbatch.trial_results import collect, pending, record

COMMIT = "a" * 40
CONFIG_SHA256 = "b" * 64
SCRIPT = Path(__file__).resolve().parents[1] / "sbatch" / "trial_results.py"


@pytest.fixture
def trial(tmp_path: Path) -> tuple[Path, Path, Path]:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"commit": COMMIT, "config_sha256": CONFIG_SHA256}))
    return tmp_path / "results.tsv", manifest, tmp_path / "runs"


def write_metrics(runs: Path, job: str, **overrides: object) -> None:
    target = runs / job / "metrics.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {
                "commit": COMMIT,
                "config_sha256": CONFIG_SHA256,
                "steps": 16,
                "folds": ["0"],
                "tolerance_m": 5,
                "graph_f1": 0.0,
                **overrides,
            }
        )
    )


def test_collect_distinguishes_a_zero_score_from_a_failed_job(
    trial: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    registry, manifest, runs = trial
    record(registry, "11", manifest, 16)
    record(registry, "12", manifest, 16)
    record(registry, "11", manifest, 16)  # repeating registration preserves the IDs
    assert pending(registry) == ["11", "12"]
    write_metrics(runs, "11")
    wave = tmp_path / "wave.tsv"
    wave.write_text("job_id\tstate\texit_code\n12\tOUT_OF_MEMORY\t1:0\n11\tCOMPLETED\t0:0\n")
    collect(registry, wave, runs)
    assert not pending(registry)
    with registry.open(newline="") as stream:
        complete, failed = csv.DictReader(stream, delimiter="\t")
    assert (complete["job_id"], complete["status"], complete["graph_f1"]) == (
        "11",
        "COMPLETED",
        "0.0",
    )
    assert (failed["job_id"], failed["status"], failed["graph_f1"]) == ("12", "OUT_OF_MEMORY", "NA")

    snapshot = registry.read_bytes()
    collect(registry, wave, runs)
    record(registry, "11", manifest, 16)
    assert registry.read_bytes() == snapshot


def test_collect_preserves_a_completed_run_with_an_undefined_score(
    trial: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    registry, manifest, runs = trial
    record(registry, "11", manifest, 16)
    write_metrics(runs, "11", graph_f1=None)
    wave = tmp_path / "wave.tsv"
    wave.write_text("job_id\tstate\texit_code\n11\tCOMPLETED\t0:0\n")
    collect(registry, wave, runs)
    assert not pending(registry)
    with registry.open(newline="") as stream:
        row = next(csv.DictReader(stream, delimiter="\t"))
    assert (row["status"], row["graph_f1"]) == ("COMPLETED", "NA")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("commit", "a different commit", "unexpected commit"),
        ("config_sha256", "d" * 64, "unexpected config_sha256"),
        ("steps", 15, "expected 16 completed steps"),
        ("folds", ["1"], "expected evaluation on fold 0"),
        ("tolerance_m", 25, "expected evaluation on fold 0"),
        ("graph_f1", float("nan"), "expected a finite graph_f1"),
        ("graph_f1", True, "expected a finite graph_f1"),
    ],
)
def test_invalid_score_leaves_the_wave_pending(
    trial: tuple[Path, Path, Path], tmp_path: Path, field: str, value: object, message: str
) -> None:
    registry, manifest, runs = trial
    record(registry, "11", manifest, 16)
    record(registry, "12", manifest, 16)
    write_metrics(runs, "11", **{field: value})
    wave = tmp_path / "wave.tsv"
    wave.write_text("job_id\tstate\texit_code\n12\tFAILED\t1:0\n11\tCOMPLETED\t0:0\n")
    original = registry.read_bytes()
    with pytest.raises(ValueError, match=message):
        collect(registry, wave, runs)
    assert registry.read_bytes() == original
    assert pending(registry) == ["11", "12"]


def test_concurrent_recording_keeps_every_job(trial: tuple[Path, Path, Path]) -> None:
    registry, manifest, _ = trial

    def submit(job: int) -> None:
        subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--registry",
                str(registry),
                "record",
                str(job),
                str(manifest),
                "16",
            ],
            check=True,
            timeout=10,
        )

    jobs = list(range(101, 109))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(submit, jobs))
    assert sorted(pending(registry)) == [str(job) for job in jobs]
