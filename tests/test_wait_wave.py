"""Exercise Slurm accounting responses without a controller."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "sbatch" / "wait_wave.sh"


@pytest.fixture
def accounting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sacct = bin_dir / "sacct"
    sacct.write_text(
        """#!/bin/bash
set -euo pipefail
printf '%s\n' "$*" >> "$ACCOUNTING/calls"
query=$(wc -l < "$ACCOUNTING/calls")
if [[ -f "$ACCOUNTING/error" ]]; then
  echo "slurmdbd unavailable" >&2
  exit 1
fi
if [[ -f "$ACCOUNTING/slow" ]]; then sleep 30; fi
if [[ -f "$ACCOUNTING/$query" ]]; then cat "$ACCOUNTING/$query"; fi
"""
    )
    sacct.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("ACCOUNTING", str(tmp_path))
    monkeypatch.setenv("WAIT_WAVE_INTERVAL_SECONDS", "1")
    monkeypatch.setenv("WAIT_WAVE_TIMEOUT_SECONDS", "8")
    return tmp_path


def wait_for(*ids: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", str(SCRIPT), *ids], capture_output=True, text=True, timeout=10)


def test_waits_until_every_allocation_has_its_final_state(accounting: Path) -> None:
    (accounting / "1").write_text("12|PREEMPTED|0:0\n13_2.batch|COMPLETED|0:0\n")
    (accounting / "2").write_text("12|PENDING|0:0\n13_2|COMPLETING|0:0\n")
    (accounting / "3").write_text(
        "13_2|CANCELLED by 1000|0:15\n12|COMPLETED|0:0\n12|RESIZING|0:0\n"
    )
    result = wait_for("12", "13_2", "12")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "job_id\tstate\texit_code",
        "12\tCOMPLETED\t0:0",
        "13_2\tCANCELLED\t0:15",
    ]
    assert (accounting / "calls").read_text().splitlines() == [
        "--allocations --noheader --parsable2 --jobs=12,13_2 --format=JobID%40,State%40,ExitCode"
    ] * 3


def test_terminal_failures_are_reported_as_job_states(accounting: Path) -> None:
    states = ["FAILED", "OUT_OF_MEMORY", "TIMEOUT", "PREEMPTED", "CANCELLED+"]
    ids = [str(i) for i in range(1, len(states) + 1)]
    (accounting / "1").write_text(
        "".join(f"{job_id}|{state}|1:0\n" for job_id, state in zip(ids, states, strict=True))
    )
    result = wait_for(*ids)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[1:] == [
        f"{job_id}\t{state.removesuffix('+')}\t1:0"
        for job_id, state in zip(ids, states, strict=True)
    ]


def test_timeout_names_jobs_without_a_final_state(
    accounting: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (accounting / "1").write_text("12|RUNNING|0:0\n")
    (accounting / "2").write_text("12|RUNNING|0:0\n")
    monkeypatch.setenv("WAIT_WAVE_TIMEOUT_SECONDS", "1")
    result = wait_for("12", "13")
    assert result.returncode == 124
    assert "12=RUNNING 13=MISSING" in result.stderr
    assert not result.stdout


def test_accounting_error_is_distinct_from_a_failed_job(accounting: Path) -> None:
    (accounting / "error").touch()
    result = wait_for("12")
    assert result.returncode == 2
    assert "slurmdbd unavailable" in result.stderr
    assert "Unable to query Slurm accounting for jobs 12" in result.stderr
    assert not result.stdout


def test_timeout_also_bounds_an_accounting_query(
    accounting: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (accounting / "slow").touch()
    monkeypatch.setenv("WAIT_WAVE_TIMEOUT_SECONDS", "1")
    result = wait_for("12")
    assert result.returncode == 124
    assert "Timed out waiting for Slurm jobs: 12" in result.stderr
    assert not result.stdout


def test_invalid_job_id_is_rejected_before_accounting(accounting: Path) -> None:
    result = wait_for("12", "--allusers")
    assert result.returncode == 2
    assert "Invalid Slurm job ID" in result.stderr
    assert not (accounting / "calls").exists()
