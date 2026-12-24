"""sbatch/trial.slurm without Slurm: a bundle of this working tree, a fake store and srun, CPU.

The job unpacks the bundle into $DS/runs/<job_id>/trial, trains for the `steps` of its config,
scores the checkpoint, and trial_results.py then collects that score as it will on the cluster.
The copy of the reference checkout has a protocol a CPU can run on the toy tiles, and
sbatch/check_protocol.py holds the trial to it.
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
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
SAM_ROAD = REPO / "third_party" / "sam_road"
# configs/data.yaml of the reference checkout: the toy tiles on CPU, 2 patches scored
CPU_PROTOCOL = {
    "patch_size": 256,  # the size of their eval windows at 0.4 m/px
    "data.batch_size": 1,
    "data.val_max_patches": 2,
    "upstream.TOPO_SAMPLE_NUM": 16,
}
CHECKS = [  # overrides after the bundle: none on a protocol key
    "trainer.accelerator=cpu",
    "trainer.strategy=auto",
    "data.num_workers=0",
    "data.samples_per_epoch=4",
]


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


def make_bundle(bundle: Path, config: Path, commit: str, tree: Path) -> None:
    """The files of sbatch/trial_snapshot.py prepare, from `tree` instead of a commit."""
    bundle.mkdir()
    sam = SAM_ROAD / "sam"
    archives = {
        "edgerunner.tar": archive(
            bundle / "edgerunner.tar", tree, "", [tree / "src", tree / "configs"]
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


def reference_checkout(code: Path) -> None:
    """The copy of the reference checkout that submit.sh makes, with the CPU protocol."""
    for name in ("sbatch", "src", "configs"):
        shutil.copytree(REPO / name, code / name, ignore=shutil.ignore_patterns("__pycache__"))
    data = OmegaConf.load(REPO / "configs" / "data.yaml")
    for key, value in CPU_PROTOCOL.items():
        OmegaConf.update(data, key, value)
    OmegaConf.save(data, code / "configs" / "data.yaml")
    train = OmegaConf.load(REPO / "configs" / "train.yaml")
    train.trainer.precision = "32-true"
    OmegaConf.save(train, code / "configs" / "train.yaml")


@dataclass
class Cluster:
    """A fake store and node, with the reference checkout in `code`."""

    tmp: Path
    store: Path
    code: Path
    env: dict[str, str]

    def bundle(
        self, name: str, settings: Mapping[str, object] = {}, tree: Path | None = None
    ) -> Path:
        """A trial: the reference's configs/train.yaml with `settings` (dotted keys)."""
        config = OmegaConf.load(self.code / "configs" / "train.yaml")
        for key, value in {"steps": 2, "seed": 7, "val_every": None, **settings}.items():
            OmegaConf.update(config, key, value)
        path = self.tmp / f"{name}.yaml"
        OmegaConf.save(config, path)
        make_bundle(self.tmp / name, path, "c" * 40, tree or self.code)
        return self.tmp / name

    def run(self, bundle: Path, *overrides: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(self.code / "sbatch" / "trial.slurm"), str(bundle), *CHECKS, *overrides],
            env=self.env,
            cwd=self.tmp,
            capture_output=True,
            text=True,
        )

    @property
    def runs(self) -> Path:
        return self.store / "runs" / self.env["SLURM_JOB_ID"]


@pytest.fixture
def cluster(toy: Path, tmp_path: Path) -> Cluster:
    store, nvme, code = tmp_path / "store", tmp_path / "nvme", tmp_path / "code"
    for name in ("index", "cog"):
        shutil.copytree(toy / name, store / name)
    shutil.copytree(toy / "bdtopo" / "troncon", store / "bdtopo" / "toy" / "troncon")
    (store / "checkpoints").mkdir()
    stub = {"image_encoder.pos_embed": torch.zeros(1, 64, 64, 768)}
    torch.save(stub, store / "checkpoints" / "sam_vit_b_01ec64.pth")
    reference_checkout(code)
    conda = tmp_path / "env"
    executable(conda / "bin" / "python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    shutil.copyfile(REPO / "sbatch/requirements.txt", conda / "edgerunner-requirements.txt")
    executable(
        tmp_path / "bin" / "srun",
        '#!/bin/bash\nwhile [[ "$1" == --* ]]; do shift; done\nexec "$@"\n',
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("OUT", "RUN_NAME", "INDEX_DIR", "SAM_ROAD_DIR", "PYTHONPATH")
    }
    env.update(
        PATH=f"{tmp_path / 'bin'}:{env['PATH']}",
        BDTOPO_REGIONS="toy",
        SLURM_SUBMIT_DIR=str(code),
        SLURM_JOB_ID=str(os.getpid()),
        SLURM_JOB_NAME="trial",
        SLURM_JOB_NODELIST="node",
        SLURM_JOB_NUM_NODES="1",
        SLURM_NTASKS_PER_NODE="1",
        SLURM_CPUS_PER_TASK="2",
        DS=str(store),
        CONDA_ENV=str(conda),
        NVME=str(nvme),
    )
    return Cluster(tmp_path, store, code, env)


rsync = pytest.mark.skipif(shutil.which("rsync") is None, reason="stage_data.sh copies with rsync")


@pytest.mark.slow
@pytest.mark.integration
@rsync
def test_trial_job_trains_scores_and_is_collected(cluster: Cluster) -> None:
    from sbatch.trial_results import collect, record

    bundle = cluster.bundle("trial")
    result = cluster.run(bundle)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert "keeps the evaluation protocol" in result.stdout

    run, job = cluster.runs, cluster.env["SLURM_JOB_ID"]
    assert (run / "trial" / "manifest.json").is_file() and (run / "last.ckpt").is_file()
    assert (run / "trial" / "src" / "third_party" / "sam_road" / "model.py").is_file()
    metrics = json.loads((run / "metrics.json").read_text())
    assert (metrics["commit"], metrics["steps"], metrics["seed"]) == ("c" * 40, 2, 7)
    assert metrics["config_sha256"] == sha256(bundle / "train.yaml")
    assert (metrics["patch_size"], metrics["patches"]) == (256, 2)

    registry, wave = cluster.tmp / "results.tsv", cluster.tmp / "wave.tsv"
    record(registry, job, bundle / "manifest.json", 2)
    wave.write_text(f"job_id\tstate\texit_code\n{job}\tCOMPLETED\t0:0\n")
    collect(registry, wave, cluster.store / "runs")
    (row,) = registry.read_text().splitlines()[1:]
    job_id, recorded, _, steps, status, _, score = row.split("\t")
    assert (job_id, recorded, steps, status) == (job, "c" * 40, "2", "COMPLETED")
    f1 = metrics["graph_f1"]
    assert score == ("NA" if f1 is None else str(f1))  # as trial_results.py writes it


@pytest.mark.integration
@rsync
@pytest.mark.parametrize(
    ("settings", "overrides", "refused"),
    [
        ({"infer.road_threshold": 0.3}, [], "infer.road_threshold is 0.3 in the trial"),
        ({"data.train_folds": ["0", "1"]}, [], "data.train_folds is"),
        ({}, ["patch_size=512"], "patch_size is 512 in the trial, 256 in the base"),
    ],
)
def test_trial_job_refuses_a_protocol_key_before_training(
    cluster: Cluster, settings: dict[str, object], overrides: list[str], refused: str
) -> None:
    result = cluster.run(cluster.bundle("trial", settings), *overrides)
    assert result.returncode != 0
    assert f"protocol: {refused}" in result.stderr, result.stdout[-3000:] + result.stderr[-3000:]
    assert not (cluster.runs / "config.yaml").exists()  # no training started
    assert not (cluster.runs / "metrics.json").exists()


@pytest.mark.slow
@pytest.mark.integration
@rsync
def test_trial_job_rejects_a_score_on_other_patches(cluster: Cluster) -> None:
    """A trial's own validate.py scores one patch instead of data.val_max_patches."""
    tree = cluster.tmp / "trial_tree"
    shutil.copytree(cluster.code, tree)
    validate = tree / "src" / "edgerunner" / "validate.py"
    text = validate.read_text()
    assert text.count("max_patches=args.max_patches,") == 1
    validate.write_text(text.replace("max_patches=args.max_patches,", "max_patches=1,"))

    result = cluster.run(cluster.bundle("trial", tree=tree))
    assert result.returncode != 0
    assert "protocol: patches is 1 in the score, 2 in data.val_max_patches" in result.stderr, (
        result.stdout[-3000:] + result.stderr[-3000:]
    )
    assert (cluster.runs / "metrics.rejected.json").is_file()
    assert not (cluster.runs / "metrics.json").exists()  # nothing for trial_results.py to collect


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
