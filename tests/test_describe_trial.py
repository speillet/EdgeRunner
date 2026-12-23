"""Slurm name and comment of the trials: sbatch/describe_trial.py and sbatch/submit.sh."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from sbatch.describe_trial import describe, job_name

REPO = Path(__file__).resolve().parents[1]
BASE = "steps: 100   # budget\nseed: 42\noptim:\n  weight_decay: 0.05\n  warmup_frac: 0.03\n"


def git(repo: Path, *args: str) -> str:
    identity = ["-c", "user.name=EdgeRunner test", "-c", "user.email=edgerunner@example.invalid"]
    return subprocess.check_output(
        ["git", "-C", str(repo), *identity, "-c", "commit.gpgsign=false", *args], text=True
    ).strip()


@pytest.fixture
def clone(tmp_path: Path) -> Path:
    """What submit.sh needs of a checkout, with one commit."""
    clone = tmp_path / "clone"
    (clone / "sbatch").mkdir(parents=True)
    for name in ("submit.sh", "describe_trial.py"):
        shutil.copy(REPO / "sbatch" / name, clone / "sbatch")
    (clone / "sbatch/trial.slurm").touch()
    (clone / "configs").mkdir()
    (clone / "configs/train.yaml").write_text(BASE)
    (clone / "third_party/sam_road").mkdir(parents=True)
    for name in ("graph_utils.py", "dataset.py"):
        (clone / "third_party/sam_road" / name).touch()
    (clone / ".gitignore").write_text("/logs\n__pycache__\n")
    git(clone, "init", "-q")
    git(clone, "add", ".")
    git(clone, "commit", "-qm", "base")
    return clone


def make_bundle(folder: Path, config: str, base: str, commit: str) -> Path:
    folder.mkdir(parents=True)
    (folder / "train.yaml").write_text(config)
    (folder / "manifest.json").write_text(json.dumps({"base_commit": base, "commit": commit}))
    return folder


@pytest.mark.parametrize(
    ("folder", "seed", "name"),
    [
        ("lr-constant-s42", 42, "42-lr-constant"),
        ("reference-s43", 43, "43-reference"),
        ("007-2-cldice", 42, "42-cldice"),  # the wave is in the comment
        ("007-2", 42, "42-007-2"),
        ("perte équilibrée", 42, "42-perte-équilibrée"),
        ("a-very-long-variant-name-s42", 42, "42-a-very-long-variant-n"),
    ],
)
def test_job_name_starts_with_the_seed_then_the_variant(folder: str, seed: int, name: str) -> None:
    assert job_name(Path("/trials/wave") / folder, seed) == name


def test_comment_lists_the_changed_parameters_and_the_changed_code(
    clone: Path, tmp_path: Path
) -> None:
    base, wave = git(clone, "rev-parse", "HEAD"), tmp_path / "ar-007"
    # reformatted as OmegaConf writes it: only the values count
    same = "seed: 42\nsteps: 100\noptim:\n  warmup_frac: 0.03\n  weight_decay: 0.05\n"
    control = make_bundle(wave / "reference-s42", same, base, base)
    assert describe(clone, control) == ("42-reference", "ar-007: base config")

    config = BASE.replace("0.05", "0.0").replace("seed: 42", "seed: 43") + "loss: dice\n"
    git(clone, "commit", "-q", "--allow-empty", "-m", "clDice loss")
    commit = git(clone, "rev-parse", "HEAD")
    trial = make_bundle(wave / "cldice-s43", config, base, commit)
    assert describe(clone, trial) == (
        "43-cldice",
        "ar-007: loss=dice (base absent), optim.weight_decay=0.0 (base 0.05), seed=43 (base 42), "
        f"commit {commit[:7]} clDice loss",
    )


@pytest.mark.skipif(shutil.which("rsync") is None, reason="submit.sh copies with rsync")
def test_submit_names_the_trial_job_and_submits_even_without_a_description(
    clone: Path, tmp_path: Path
) -> None:
    base = git(clone, "rev-parse", "HEAD")
    bundle = make_bundle(tmp_path / "ar-007/no-decay-s42", BASE.replace("0.05", "0.0"), base, base)
    fake_bin, calls = tmp_path / "bin", tmp_path / "calls.txt"
    fake_bin.mkdir()
    for path, text in (
        (fake_bin / "sbatch", '#!/bin/bash\nprintf "%s\\n" "$@" > "$CALLS"\n'),
        (tmp_path / "env/bin/python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n'),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "CODE": str(tmp_path / "store"),
        "CONDA_ENV": str(tmp_path / "env"),
        "CALLS": str(calls),
    }

    def submit(*args: str) -> subprocess.CompletedProcess[str]:
        command = ["bash", str(clone / "sbatch/submit.sh"), "trial", *args]
        return subprocess.run(command, env=env, capture_output=True, text=True, check=True)

    submit(str(bundle), "key=value")
    assert calls.read_text().splitlines() == [
        "--job-name=42-no-decay",
        "--comment=ar-007: optim.weight_decay=0.0 (base 0.05)",
        "sbatch/trial.slurm",
        str(bundle),
        "key=value",
    ]
    (bundle / "manifest.json").unlink()
    assert "keeps the name trial" in submit(str(bundle)).stderr
    assert calls.read_text().splitlines() == ["sbatch/trial.slurm", str(bundle)]


def test_the_log_keeps_its_name_whatever_the_job_name() -> None:
    assert "#SBATCH --output=logs/trial_%j.out" in (REPO / "sbatch/trial.slurm").read_text()
