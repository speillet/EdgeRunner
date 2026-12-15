from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_frozen_check_uses_base_list_and_detects_renamed_paths(tmp_path: Path) -> None:
    def git(*args: str) -> str:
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
            cwd=tmp_path,
            text=True,
        ).strip()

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
