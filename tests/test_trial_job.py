"""sbatch/trial.slurm without Slurm: a bundle of this working tree, a fake store and srun, CPU.

The job unpacks the bundle into $DS/runs/<job_id>/trial, trains for the `steps` of its config,
scores the checkpoint, and trial_results.py then collects that score as it will on the cluster.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
SAM_ROAD = REPO / "third_party" / "sam_road"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive(path: Path, root: Path, prefix: str, members: list[Path]) -> str:
    """Tar of `members` under `prefix`, as `git archive` in sbatch/trial_snapshot.py."""

    def drop_caches(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        return None if "__pycache__" in info.name else info

    with tarfile.open(path, "w") as tar:
        for member in members:
            tar.add(member, prefix + member.relative_to(root).as_posix(), filter=drop_caches)
    return sha256(path)


def make_bundle(bundle: Path, config: Path, commit: str) -> None:
    """The files of sbatch/trial_snapshot.py prepare, from the working tree instead of a commit."""
    bundle.mkdir()
    sam = SAM_ROAD / "sam"
    archives = {
        "edgerunner.tar": archive(
            bundle / "edgerunner.tar", REPO, "", [REPO / "src", REPO / "configs"]
        ),
        "sam_road.tar": archive(
            bundle / "sam_road.tar",
            SAM_ROAD,
            "third_party/sam_road/",
            [SAM_ROAD / f for f in ("model.py", "graph_utils.py", "dataset.py")],
        ),
        "sam.tar": archive(
            bundle / "sam.tar", sam, "third_party/sam_road/sam/", [sam / "segment_anything"]
        ),
    }
    shutil.copyfile(config, bundle / "train.yaml")
    manifest = {
        "base_commit": "b" * 40,
        "commit": commit,
        "submodules": {},
        "config_sha256": sha256(config),
        "archives_sha256": archives,
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.skipif(shutil.which("rsync") is None, reason="stage_data.sh copies with rsync")
def test_trial_job_trains_scores_and_is_collected(toy: Path, tmp_path: Path) -> None:
    from sbatch.trial_results import collect, record

    store, nvme, code = tmp_path / "store", tmp_path / "nvme", tmp_path / "code"
    for name in ("index", "cog"):
        shutil.copytree(toy / name, store / name)
    shutil.copytree(toy / "bdtopo" / "troncon", store / "bdtopo" / "toy" / "troncon")
    (store / "checkpoints").mkdir()
    stub = {"image_encoder.pos_embed": torch.zeros(1, 64, 64, 768)}
    torch.save(stub, store / "checkpoints" / "sam_vit_b_01ec64.pth")
    shutil.copytree(REPO / "sbatch", code / "sbatch", ignore=shutil.ignore_patterns("__pycache__"))
    conda = tmp_path / "env"
    executable(conda / "bin" / "python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    shutil.copyfile(REPO / "sbatch/requirements.txt", conda / "edgerunner-requirements.txt")
    executable(
        tmp_path / "bin" / "srun",
        '#!/bin/bash\nwhile [[ "$1" == --* ]]; do shift; done\nexec "$@"\n',
    )

    config = OmegaConf.load(REPO / "configs" / "train.yaml")
    config.steps, config.seed, config.val_every = 2, 7, None
    trial = tmp_path / "trial.yaml"
    OmegaConf.save(config, trial)
    commit = "c" * 40
    make_bundle(tmp_path / "bundle", trial, commit)

    job = str(os.getpid())
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("OUT", "RUN_NAME", "INDEX_DIR", "SAM_ROAD_DIR", "PYTHONPATH")
    }
    env.update(
        PATH=f"{tmp_path / 'bin'}:{env['PATH']}",
        BDTOPO_REGIONS="toy",
        SLURM_SUBMIT_DIR=str(code),
        SLURM_JOB_ID=job,
        SLURM_JOB_NAME="trial",
        SLURM_JOB_NODELIST="node",
        SLURM_JOB_NUM_NODES="1",
        SLURM_NTASKS_PER_NODE="1",
        SLURM_CPUS_PER_TASK="2",
        DS=str(store),
        CONDA_ENV=str(conda),
        NVME=str(nvme),
    )
    checks = [  # a CPU run on the toy tiles: 256 px patches, the size of their eval windows
        "trainer.accelerator=cpu",
        "trainer.precision=32-true",
        "trainer.strategy=auto",
        "patch_size=256",
        "data.batch_size=1",
        "data.num_workers=0",
        "data.samples_per_epoch=4",
        "upstream.TOPO_SAMPLE_NUM=16",
    ]
    result = subprocess.run(
        ["bash", str(code / "sbatch" / "trial.slurm"), str(tmp_path / "bundle"), *checks],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]

    run = store / "runs" / job
    assert (run / "trial" / "manifest.json").is_file() and (run / "last.ckpt").is_file()
    assert (run / "trial" / "src" / "third_party" / "sam_road" / "model.py").is_file()
    metrics = json.loads((run / "metrics.json").read_text())
    assert (metrics["commit"], metrics["steps"], metrics["seed"]) == (commit, 2, 7)
    assert metrics["config_sha256"] == sha256(trial) and metrics["patch_size"] == 256

    registry, wave = tmp_path / "results.tsv", tmp_path / "wave.tsv"
    record(registry, job, tmp_path / "bundle" / "manifest.json", 2)
    wave.write_text(f"job_id\tstate\texit_code\n{job}\tCOMPLETED\t0:0\n")
    collect(registry, wave, store / "runs")
    (row,) = registry.read_text().splitlines()[1:]
    job_id, recorded, _, steps, status, _, score = row.split("\t")
    assert (job_id, recorded, steps, status) == (job, commit, "2", "COMPLETED")
    f1 = metrics["graph_f1"]
    assert score == ("NA" if f1 is None else str(f1))  # as trial_results.py writes it


def test_trial_job_needs_a_bundle() -> None:
    result = subprocess.run(
        ["bash", str(REPO / "sbatch" / "trial.slurm")], capture_output=True, text=True
    )
    assert result.returncode != 0 and "usage: bash sbatch/submit.sh trial <bundle>" in result.stderr


def test_trial_job_has_one_task_per_gpu() -> None:
    """run_ddp starts one rank per task, and the trainer gets as many devices."""
    text = (REPO / "sbatch" / "trial.slurm").read_text()
    tasks = re.search(r"#SBATCH --ntasks-per-node=(\d+)", text)
    gpus = re.search(r"#SBATCH --gres=gpu:(\d+)", text)
    assert tasks and gpus and tasks.group(1) == gpus.group(1)
