"""edgerunner.debug and sbatch/debug.slurm: a short run, its score and debug.json, never a trial."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from tests.test_trial_job import executable

REPO = Path(__file__).resolve().parents[1]
CPU = [  # a CPU run on the toy tiles: 256 px patches, the size of their eval windows
    "patch_size=256",
    "data.batch_size=1",
    "data.num_workers=0",
    "upstream.TOPO_SAMPLE_NUM=16",
    "trainer.accelerator=cpu",
    "trainer.precision=32-true",
]


@pytest.fixture(scope="module")
def stub(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("sam") / "sam_vit_b_01ec64.pth"
    torch.save({"image_encoder.pos_embed": torch.zeros(1, 64, 64, 768)}, path)
    return path


def test_a_debug_run_longer_than_the_cap_is_refused(tmp_path: Path) -> None:
    from edgerunner import debug

    with pytest.raises(SystemExit) as exit_info:
        debug.main(["--out", str(tmp_path / "run"), f"steps={debug.MAX_STEPS + 1}"])
    assert exit_info.value.code == 2 and not (tmp_path / "run").exists()


@pytest.mark.slow
@pytest.mark.integration
def test_debug_run_trains_scores_and_reports(stub: Path, toy: Path, tmp_path: Path) -> None:
    from edgerunner import debug, train

    run = tmp_path / "run"
    report_path = debug.main(
        ["--out", str(run), "--max-patches", "2", f"data_root={toy}", f"sam_ckpt={stub}", *CPU]
        + ["steps=7", "val_every=6"]  # the step after the validation pass is not timed
    )
    assert report_path == run / "debug.json" and (run / "last.ckpt").is_file()
    report = json.loads(report_path.read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    assert report["debug"] is True and report["steps"] == metrics["steps"] == 7
    assert report["processes"] == 1 and report["gpu"] is None and report["peak_gpu_gib"] is None
    assert report["seconds_per_step"] > 0 and report["patches"] == metrics["patches"] == 2
    assert report["budget_steps"] == OmegaConf.load(train.TRAIN_CONFIG).steps
    assert report["changed_from_config"] == ["patch_size", "data.batch_size"]
    assert report["graph_f1"] == metrics["graph_f1"]


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.skipif(shutil.which("rsync") is None, reason="stage_data.sh copies with rsync")
def test_debug_job_runs_the_submitted_code_on_folds_0_and_1(
    stub: Path, toy: Path, tmp_path: Path
) -> None:
    store, nvme, code = tmp_path / "store", tmp_path / "nvme", tmp_path / "code"
    for name in ("index", "cog"):
        shutil.copytree(toy / name, store / name)
    shutil.copytree(toy / "bdtopo" / "troncon", store / "bdtopo" / "toy" / "troncon")
    (store / "checkpoints").mkdir()
    shutil.copyfile(stub, store / "checkpoints" / "sam_vit_b_01ec64.pth")
    shutil.copytree(REPO / "sbatch", code / "sbatch", ignore=shutil.ignore_patterns("__pycache__"))
    for part in ("src", "configs"):  # the code that submit.sh copies to the store
        shutil.copytree(REPO / part, code / part, ignore=shutil.ignore_patterns("__pycache__"))
    conda = tmp_path / "env"
    executable(conda / "bin" / "python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    shutil.copyfile(REPO / "sbatch/requirements.txt", conda / "edgerunner-requirements.txt")
    srun = '#!/bin/bash\nwhile [[ "$1" == --* ]]; do shift; done\nexec "$@"\n'
    executable(tmp_path / "bin" / "srun", srun)

    job = str(os.getpid())
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("OUT", "RUN_NAME", "INDEX_DIR", "FOLDS", "SAM_ROAD_DIR", "PYTHONPATH")
    }
    env.update(
        PATH=f"{tmp_path / 'bin'}:{env['PATH']}",
        BDTOPO_REGIONS="toy",
        SLURM_SUBMIT_DIR=str(code),
        SLURM_JOB_ID=job,
        SLURM_JOB_NAME="debug",
        SLURM_JOB_NODELIST="node",
        SLURM_JOB_NUM_NODES="1",
        SLURM_NTASKS_PER_NODE="1",
        SLURM_CPUS_PER_TASK="2",
        DS=str(store),
        CONDA_ENV=str(conda),
        NVME=str(nvme),
        SAM_ROAD_DIR=str(REPO / "third_party" / "sam_road"),  # the copy has no submodule here
    )
    checks = [*CPU, "trainer.strategy=auto", "steps=2", "--max-patches", "1"]
    result = subprocess.run(
        ["bash", str(code / "sbatch" / "debug.slurm"), *checks],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]

    run = store / "runs" / f"debug_{job}"
    report = json.loads((run / "debug.json").read_text())
    assert report["debug"] is True and report["steps"] == 2 and report["patches"] == 1
    assert OmegaConf.load(run / "config.yaml").data.train_folds == ["1"]
    tiles = pd.read_parquet(store / "index" / "tiles.parquet")
    cogs = nvme / "cog"
    copied = {p.relative_to(cogs).as_posix() for p in cogs.rglob("*") if p.is_file()}
    assert copied == set(tiles[tiles["fold"].astype(str).isin(["0", "1"])]["uri"])
    assert not (store / "runs" / job).exists()  # never where trial_results.py collects
