"""edgerunner.train survives an interruption: periodic checkpoint, resume, Slurm auto-requeue."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from lightning.pytorch.callbacks import Callback

from edgerunner import train

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def drop_checkpoints(tmp_path: Path) -> Iterator[None]:
    """A checkpoint of the ViT-B weighs ~1 GB: none left in pytest's kept temporary directories."""
    yield
    for ckpt in tmp_path.rglob("*.ckpt"):
        ckpt.unlink()


@pytest.fixture(scope="module")
def stub(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("sam") / "stub.pth"
    torch.save({"image_encoder.pos_embed": torch.zeros(1, 64, 64, 768)}, path)
    return path


@pytest.fixture
def cpu(stub: Path, toy: Path) -> list[str]:
    """Overrides for a CPU run on the toy tiles (256 px: the size of their eval windows)."""
    return [
        f"data_root={toy}",
        f"sam_ckpt={stub}",
        "patch_size=256",
        "data.batch_size=1",
        "data.num_workers=0",
        "data.samples_per_epoch=8",
        "upstream.TOPO_SAMPLE_NUM=16",
        "val_every=null",
        "trainer.accelerator=cpu",
        "trainer.precision=32-true",
    ]


@pytest.mark.slow
@pytest.mark.integration
def test_a_resumed_run_goes_on_from_its_checkpoint(cpu: list[str], tmp_path: Path) -> None:
    first = tmp_path / "first"
    train.main(["--out", str(first), *cpu, "steps=2"])
    run = tmp_path / "run"  # a job killed after its periodic checkpoint at step 2
    (run / "ckpt").mkdir(parents=True)
    shutil.copy(first / "last.ckpt", run / "ckpt" / "last.ckpt")

    ckpt = train.main(["--out", str(run), "--resume", *cpu, "steps=3"])
    summary = json.loads((run / "train.json").read_text())
    assert summary["steps"] == 3 and summary["resumed_from"] == "ckpt/last.ckpt"
    assert torch.load(ckpt, map_location="cpu", weights_only=False)["global_step"] == 3
    assert not (run / "ckpt").exists()  # superseded by last.ckpt


@pytest.mark.slow
@pytest.mark.integration
def test_without_resume_a_left_checkpoint_is_ignored(cpu: list[str], tmp_path: Path) -> None:
    """A run directory used again by hand starts over unless asked to resume."""
    run = tmp_path / "run"
    (run / "ckpt").mkdir(parents=True)
    (run / "ckpt" / "last.ckpt").write_bytes(b"not a checkpoint")
    train.main(["--out", str(run), *cpu, "steps=1"])
    assert json.loads((run / "train.json").read_text())["resumed_from"] is None


@pytest.mark.slow
@pytest.mark.integration
def test_the_periodic_checkpoint_is_written_during_training(cpu: list[str], tmp_path: Path) -> None:
    run = tmp_path / "run"
    seen: list[bool] = []

    class Probe(Callback):
        def on_train_end(self, trainer: object, pl_module: object) -> None:
            seen.append((run / "ckpt" / "last.ckpt").is_file())

    train.main(["--out", str(run), "--ckpt-minutes", "1e-9", *cpu, "steps=2"], [Probe()])
    assert seen == [True]  # written while training
    assert not (run / "ckpt").exists() and (run / "last.ckpt").is_file()


def test_the_newest_checkpoint_of_the_run_wins(tmp_path: Path) -> None:
    assert train.resume_path(tmp_path) is None
    (tmp_path / "ckpt").mkdir()
    for age, name in enumerate(["ckpt/last.ckpt", "hpc_ckpt_2.ckpt", "hpc_ckpt_1.ckpt"]):
        (tmp_path / name).write_bytes(b"")
        os.utime(tmp_path / name, (1e9 - age, 1e9 - age))
    assert train.resume_path(tmp_path) == tmp_path / "ckpt" / "last.ckpt"
    os.utime(tmp_path / "hpc_ckpt_2.ckpt", (2e9, 2e9))  # saved before the last requeue
    assert train.resume_path(tmp_path) == tmp_path / "hpc_ckpt_2.ckpt"


def test_the_requeues_of_a_job_are_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("SLURM_NTASKS", "SLURM_JOB_NAME", "SLURM_RESTART_COUNT", "SLURM_NTASKS_PER_NODE"):
        monkeypatch.delenv(name, raising=False)
    assert train.requeue_plugin() is None  # not under Slurm
    # as in sbatch/trial.slurm; MASTER_* set here so that monkeypatch restores what Lightning sets
    for name, value in (
        ("SLURM_NTASKS", "3"),
        ("SLURM_NTASKS_PER_NODE", "3"),
        ("SLURM_JOB_NAME", "trial"),
        ("MASTER_ADDR", "127.0.0.1"),
        ("MASTER_PORT", "12910"),
    ):
        monkeypatch.setenv(name, value)
    plugin = train.requeue_plugin()
    assert plugin is not None and plugin.auto_requeue
    monkeypatch.setenv("SLURM_RESTART_COUNT", str(train.MAX_REQUEUES))
    plugin = train.requeue_plugin()
    assert plugin is not None and not plugin.auto_requeue


SHIELD = """
import signal
from multiprocessing import forkserver
from edgerunner.train import shield_from_requeue_signal
shield_from_requeue_signal({requeue})
status = open(f"/proc/{{forkserver._forkserver._forkserver_pid}}/status").read().splitlines()
ignored = int(next(line for line in status if line.startswith("SigIgn:")).split()[1], 16)
print(bool(ignored & 1 << signal.SIGUSR1 - 1), signal.getsignal(signal.SIGUSR1) == signal.SIG_IGN)
"""


@pytest.mark.skipif(not Path("/proc/self/status").is_file(), reason="reads /proc")
@pytest.mark.parametrize("requeue", [True, False])
def test_the_data_workers_ignore_the_requeue_signal(requeue: bool) -> None:
    """Slurm signals every process of the step. The forkserver, parent of the DataLoader workers,
    ignores SIGUSR1; this process keeps it for Lightning unless the requeues are used up. A fresh
    interpreter: another test may already have started the forkserver."""
    code = SHIELD.format(requeue=requeue)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["True", str(not requeue)]


def test_the_trial_job_is_requeued_before_its_time_limit() -> None:
    job = (REPO / "sbatch" / "trial.slurm").read_text()
    for directive in ("--requeue", "--signal=SIGUSR1@300", "--open-mode=append"):
        assert f"#SBATCH {directive}\n" in job
    assert (
        "resume=(--resume)" in job
        and '"--resume"' in (REPO / "src/edgerunner/train.py").read_text()
    )
