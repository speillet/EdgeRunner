"""Exercise the actual cluster shell blocks without SLURM, conda or real transfers."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("fail_copy", [False, True])
def test_staging_propagates_background_copy_failure(tmp_path: Path, fail_copy: bool) -> None:
    script = Path(__file__).resolve().parents[1] / "sbatch/stage_data.sh"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    rsync = fake_bin / "rsync"
    rsync.write_text(
        '#!/bin/bash\nfor arg in "$@"; do\n'
        '  if [[ "$arg" == --files-from=* ]]; then\n'
        '    cat "${arg#--files-from=}" >> "$COPIED"\n'
        '    if [ "$FAIL_COPY" = 1 ] && [[ "$arg" == *_aa ]]; then exit 23; fi\n'
        "  fi\ndone\n"
    )
    rsync.chmod(0o755)
    tiles = tmp_path / "tiles.txt"
    tiles.write_text("".join(f"tile_{i}.tif\n" for i in range(16)))
    copied = tmp_path / "copied.txt"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "DS": str(tmp_path / "store"),
        "NVME": str(tmp_path / "nvme"),
        "INDEX_DIR": str(tmp_path / "index"),
        "CKPT": "sam.pth",
        "TILES": str(tiles),
        "SLURM_JOB_ID": f"edgerunner_test_{os.getpid()}_{int(fail_copy)}",
        "COPIED": str(copied),
        "FAIL_COPY": str(int(fail_copy)),
    }
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
    assert (result.returncode != 0) == fail_copy, result.stderr
    assert sorted(copied.read_text().splitlines()) == sorted(tiles.read_text().splitlines())
    assert ("COG staging failed" in result.stderr) == fail_copy
    assert not list(Path("/tmp").glob(f"samroad_{env['SLURM_JOB_ID']}_*"))


@pytest.mark.parametrize("stale", [False, True])
def test_jobs_refuse_a_conda_env_built_from_other_pins(tmp_path: Path, stale: bool) -> None:
    repo = Path(__file__).resolve().parents[1]
    conda_env = tmp_path / "env"
    conda_env.mkdir()
    pins = (repo / "sbatch/requirements.txt").read_text()
    (conda_env / "edgerunner-requirements.txt").write_text(pins + ("torch==0\n" if stale else ""))
    env = {
        **os.environ,
        "SLURM_SUBMIT_DIR": str(repo),
        "SLURM_JOB_ID": "1",
        "SLURM_JOB_NAME": "test",
        "SLURM_JOB_NODELIST": "node",
        "DS": str(tmp_path / "store"),  # no SAM checkpoint: an accepted env stops at that check
        "CONDA_ENV": str(conda_env),
        "CLEARML": "0",
    }
    result = subprocess.run(
        ["bash", "-c", "source sbatch/common.sh"], cwd=repo, env=env, capture_output=True, text=True
    )
    assert result.returncode == 1, result.stderr
    assert ("missing or stale: bash sbatch/setup_env.sh" in result.stdout) == stale
    assert ("checkpoints/sam_vit_b_01ec64.pth" in result.stdout) != stale


def test_submit_refuses_to_sync_into_a_foreign_directory(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    foreign = tmp_path / "store"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("precious")
    result = subprocess.run(
        ["bash", str(repo / "sbatch/submit.sh"), "dev"],
        env={**os.environ, "CODE": str(foreign)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "not a copy of EdgeRunner" in result.stderr
    assert [p.name for p in foreign.iterdir()] == ["keep.txt"]
