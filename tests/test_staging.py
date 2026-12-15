"""Exercise the actual cluster shell blocks without SLURM, conda or real transfers."""

from __future__ import annotations

import os
import shutil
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


# what rsync prints on the store for a new commit (2026-12-15): chmod refused, content copied
REFUSED = (
    'rsync: [generator] failed to set permissions on "{code}/.git/objects/4d": '
    "Operation not permitted (1)\n"
    'rsync: [receiver] failed to set permissions on "{code}/.git/objects/4d/.68aa71.q6elfw": '
    "Operation not permitted (1)\n"
    "rsync error: some files/attrs were not transferred (see previous errors) (code 23) at "
    "main.c(1381) [sender=3.2.8]\n"
)
NO_SPACE = 'rsync: [receiver] write failed on "{code}/src/a.py": No space left on device (28)\n'


@pytest.mark.parametrize(
    ("rc", "errors", "submitted"),
    [
        (0, "", True),
        (23, REFUSED, True),
        (23, NO_SPACE + REFUSED, False),
        (12, "rsync error: error in rsync protocol data stream (code 12)\n", False),
    ],
)
def test_submit_tolerates_only_refused_attributes(
    tmp_path: Path, rc: int, errors: str, submitted: bool
) -> None:
    """Code 23 of rsync submits only when every error is a refused chmod or utime."""
    repo = Path(__file__).resolve().parents[1]
    clone = tmp_path / "clone"  # submit.sh relinks the logs/ of its clone: not the real one
    (clone / "sbatch").mkdir(parents=True)
    shutil.copy(repo / "sbatch/submit.sh", clone / "sbatch")
    (clone / "sbatch/dev.slurm").touch()
    for f in ("graph_utils.py", "sam/segment_anything/__init__.py"):
        (clone / "third_party/sam_road" / f).parent.mkdir(parents=True, exist_ok=True)
        (clone / "third_party/sam_road" / f).touch()
    (clone / ".gitignore").write_text("/logs\n")
    code, fake_bin, calls = tmp_path / "store", tmp_path / "bin", tmp_path / "sbatch.txt"
    fake_bin.mkdir()
    (fake_bin / "rsync").write_text(f'#!/bin/bash\nprintf %s "$RSYNC_ERRORS" >&2\nexit {rc}\n')
    (fake_bin / "sbatch").write_text('#!/bin/bash\necho "$PWD $*" > "$CALLS"\n')
    for exe in fake_bin.iterdir():
        exe.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "CODE": str(code),
        "RSYNC_ERRORS": errors.format(code=code),
        "CALLS": str(calls),
    }
    result = subprocess.run(
        ["bash", str(clone / "sbatch/submit.sh"), "dev", "seed=7"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == (0 if submitted else rc), result.stderr
    if submitted:
        assert calls.read_text().split() == [str(code), "sbatch/dev.slurm", "seed=7"]
    else:
        assert not calls.exists() and "nothing submitted" in result.stderr
    tolerated = rc == 23 and submitted
    assert ("attributes of 2 new files" in result.stderr) == tolerated
    assert ("failed to set permissions" in result.stderr) == (rc == 23 and not submitted)
    assert ("No space left" in result.stderr) == ("No space left" in errors)


def job_overrides(tmp_path: Path, mode: str) -> tuple[str, list[str]]:
    """Run name and Hydra overrides that sbatch/<mode>.slurm hands to `run_train`."""
    repo = Path(__file__).resolve().parents[1]
    (tmp_path / "sbatch").mkdir(exist_ok=True)
    (tmp_path / "sbatch/common.sh").write_text(
        'run_train() { printf "%s\\n" "${RUN_NAME:-samroad}" "$@"; }\n'
    )
    env = {k: v for k, v in os.environ.items() if k != "RUN_NAME"}
    result = subprocess.run(
        ["bash", str(repo / f"sbatch/{mode}.slurm"), "seed=7"],
        env={**env, "SLURM_SUBMIT_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    name, *overrides = result.stdout.splitlines()
    return name, overrides


def test_recipe_jobs_differ_only_by_their_settings(tmp_path: Path) -> None:
    """A typo in the overrides of a job would only show on the cluster: compose them here."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    configs = str(Path(__file__).resolve().parents[1] / "configs")
    names, cfgs = {}, {}
    for mode in ("train", "train_noaug", "train_ref"):
        names[mode], overrides = job_overrides(tmp_path, mode)
        assert overrides[-1] == "seed=7"  # overrides given at submission come last: they win
        with initialize_config_dir(configs, version_base="1.3"):
            cfgs[mode] = OmegaConf.to_container(compose("train", overrides=overrides))
    assert names == {"train": "samroad", "train_noaug": "samroad_noaug", "train_ref": "samroad_ref"}

    full, noaug, ref = cfgs["train"], cfgs["train_noaug"], cfgs["train_ref"]
    assert full["augment"]["color"] and full["data"]["flip"] and full["optim"]["weight_decay"] > 0
    # the ablation: same length and optimizer, augmentations off
    assert not noaug["augment"]["color"] and not noaug["data"]["flip"]
    noaug["augment"]["color"], noaug["data"]["flip"] = True, True
    assert noaug == full
    # the reference: shorter, plain Adam from the full LR, augmentations off
    assert ref["trainer"]["max_epochs"] < full["trainer"]["max_epochs"]
    assert ref["optim"]["weight_decay"] == ref["optim"]["warmup_frac"] == 0
    assert not ref["augment"]["color"] and not ref["data"]["flip"]
