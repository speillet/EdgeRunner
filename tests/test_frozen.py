from __future__ import annotations

import json
import shutil
import subprocess
from functools import partial
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_claude_settings_protect_every_frozen_path() -> None:
    settings = json.loads((REPO / ".claude" / "settings.json").read_text())
    rules = set(settings["permissions"]["deny"])
    paths = (REPO / "frozen.txt").read_text().splitlines()
    for path in paths:
        if path and not path.startswith("#"):
            pattern = f"{path}**" if path.endswith("/") else path
            assert f"Edit(/{pattern})" in rules


def run_git(cwd: Path, *args: str) -> str:
    """git in `cwd`, without the user's identity, signing or hooks."""
    return subprocess.check_output(
        [
            "git",
            "-c",
            "user.name=EdgeRunner test",
            "-c",
            "user.email=edgerunner@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            *args,
        ],
        cwd=cwd,
        text=True,
    ).strip()


def test_frozen_check_rejects_a_dependency_update(tmp_path: Path) -> None:
    """Labels and scores depend on OpenCV, Shapely, SciPy, GDAL...: their pins are frozen."""
    git = partial(run_git, tmp_path)
    git("init", "-q")
    (tmp_path / "sbatch").mkdir()
    shutil.copyfile(REPO / "sbatch" / "check_frozen.sh", tmp_path / "sbatch" / "check_frozen.sh")
    shutil.copyfile(REPO / "frozen.txt", tmp_path / "frozen.txt")
    for name in ("uv.lock", "sbatch/requirements.txt", "pyproject.toml"):
        (tmp_path / name).write_text("opencv 4.10\n")
    git("add", ".")
    git("commit", "-qm", "reference")
    base = git("rev-parse", "HEAD")
    check = ["bash", str(tmp_path / "sbatch" / "check_frozen.sh"), "HEAD", base]

    (tmp_path / "pyproject.toml").write_text("opencv 4.11\n")  # CI's `uv sync --locked` guards it
    git("commit", "-qam", "declare a newer bound")
    subprocess.run(check, check=True)
    for name in ("uv.lock", "sbatch/requirements.txt"):
        (tmp_path / name).write_text("opencv 4.11\n")
    git("commit", "-qam", "update the lock")
    blocked = subprocess.run(check, capture_output=True, text=True)
    assert blocked.returncode == 1
    assert "uv.lock" in blocked.stderr and "sbatch/requirements.txt" in blocked.stderr


def test_frozen_check_uses_base_list_and_detects_renamed_paths(tmp_path: Path) -> None:
    git = partial(run_git, tmp_path)
    git("init", "-q")
    (tmp_path / "sbatch").mkdir()
    script = tmp_path / "sbatch" / "check_frozen.sh"
    shutil.copyfile(REPO / "sbatch" / script.name, script)
    (tmp_path / "frozen.txt").write_text("frozen.txt\nindex/\n")
    (tmp_path / "index").mkdir()
    (tmp_path / "index" / "folds.txt").write_text("0\n")
    git("add", ".")
    git("commit", "-qm", "reference")
    base = git("rev-parse", "HEAD")

    (tmp_path / "train.yaml").write_text("steps: 10\n")
    git("add", "train.yaml")
    git("commit", "-qm", "training change")
    subprocess.run(["bash", str(script), "HEAD", base], check=True)

    git("mv", "index/folds.txt", "folds.txt")
    (tmp_path / "frozen.txt").write_text("train.yaml\n")
    git("add", "frozen.txt")
    git("commit", "-qm", "move protected file and change manifest")
    blocked = subprocess.run(["bash", str(script), "HEAD", base], capture_output=True, text=True)
    assert blocked.returncode == 1
    assert "index/folds.txt" in blocked.stderr
    assert "frozen.txt" in blocked.stderr
