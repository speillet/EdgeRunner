"""edgerunner.report and sbatch/report.slurm: figures, then the report of a checkpoint on the
synthetic tiles, whose scores are those of edgerunner.evaluate."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from affine import Affine

from edgerunner import report

from .test_dataset import sam_cfg
from .test_trial_job import executable

REPO = Path(__file__).resolve().parents[1]
# an untrained network: no threshold, so that the graph has nodes and edges to draw and export
LOW = {"road_threshold": 0.0, "topo_threshold": 0.0}


def test_pick_figures_worst_typical_best_without_duplicates() -> None:
    f1 = pd.Series([0.9, np.nan, 0.1, 0.5, 0.3, 0.7, 0.2])
    picked = report.pick_figures(f1, 6)
    sections = ["Pires patches", "Patches typiques", "Meilleurs patches"]
    assert [name for name, _ in picked] == sections
    assert picked[0][1] == [2, 6] and picked[2][1] == [0, 5]  # F1 0.1, 0.2 then 0.9, 0.7
    indexes = [i for _, idx in picked for i in idx]
    assert len(indexes) == len(set(indexes)) and 1 not in indexes  # NaN: nothing to score
    assert report.pick_figures(f1, 2) == []


def test_patch_figure_colours_the_graph_against_bd_topo() -> None:
    size = 64
    gt = np.zeros((size, size), np.uint8)
    gt[10, 5:59] = 1  # found by the first predicted edge
    gt[20:41, 30] = 1  # far from both edges: missed
    pred = SimpleNamespace(
        points=np.array([[5.0, 10.0], [58.0, 10.0], [5.0, 50.0], [58.0, 50.0]]),
        edges=np.array([[0, 1], [2, 3]]),
        road=np.zeros((size, size), np.float32),
        keypoint=np.zeros((size, size), np.float32),
    )
    rgb = np.full((size, size, 3), 100, np.uint8)
    valid = np.ones((size, size), bool)
    image = report.patch_figure(rgb, valid, pred, gt, 3.0, 0.5, "patch")  # type: ignore[arg-type]
    bar = report._text_bar("patch", 1, max(0.45, size / 1100)).shape[0]
    gap = max(4, size // 128)
    graph = image[bar : bar + size, size + gap : 2 * size + gap]
    assert tuple(graph[10, 20]) == report.GREEN  # predicted, within the tolerance of BD TOPO
    assert tuple(graph[50, 20]) == report.RED  # predicted, no road there
    assert tuple(graph[30, 30]) == report.BLUE  # BD TOPO the graph misses
    assert image.shape[1] == 3 * size + 2 * gap


def test_georeference_goes_through_the_pixel_centres() -> None:
    tf = Affine(0.4, 0.0, 1000.0, 0.0, -0.4, 2000.0)
    pred = SimpleNamespace(points=np.array([[0.0, 0.0], [10.0, 0.0]]), edges=np.array([[0, 1]]))
    lines, footprint = report.georeference(pred, tf, 256)  # type: ignore[arg-type]
    assert np.allclose(np.asarray(lines[0].coords), [[1000.2, 1999.8], [1004.2, 1999.8]])
    assert np.allclose(footprint.bounds, [1000.0, 2000.0 - 102.4, 1102.4, 2000.0])


def test_cli_refuses_reserved_folds_and_unknown_settings(tmp_path: Path) -> None:
    ckpt = tmp_path / "last.ckpt"
    ckpt.touch()
    for args in (["--folds", "0", "test"], ["--infer", "nms=3"], ["--infer", "road_threshold"]):
        with pytest.raises(SystemExit) as exit_info:
            report.main([str(ckpt), *args])
        assert exit_info.value.code == 2
    assert report.parse_infer(["topo_threshold=0.4"]) == {"topo_threshold": 0.4}
    assert not (tmp_path / "report").exists()


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """last.ckpt of an untrained SAM-Road++ at 256 px and 0.4 m, as edgerunner.train saves it."""
    from edgerunner.models.samroadpp import SAMRoadPP

    tmp = tmp_path_factory.mktemp("run")
    stub = tmp / "stub.pth"
    torch.save({"image_encoder.pos_embed": torch.zeros(1, 64, 64, 768)}, stub)
    torch.manual_seed(0)
    cfg = dict(
        sam_cfg(256, 0.4),
        SAM_VERSION="vit_b",
        SAM_CKPT_PATH=str(stub),
        BASE_LR=1e-3,
        ENCODER_LR_FACTOR=0.1,
        GSD=0.4,
        RESAMPLE_RADIUS=20,
        EXTEND_LENGTH=20,
        LINE_WIDTH=8,
    )
    infer = {"road_nms": 40.0, "keypoint_nms": 20.0}
    module = SAMRoadPP(cfg, infer=infer, augment={"color": False}, provenance={"commit": "c" * 40})
    path = tmp / "last.ckpt"
    hp = dict(module.hparams)
    torch.save({"hyper_parameters": hp, "state_dict": module.state_dict(), "global_step": 7}, path)
    stub.unlink()  # the report must not need the SAM weights of the training node
    return path


@pytest.mark.slow
@pytest.mark.integration
def test_report_scores_the_patches_of_metrics_json(
    checkpoint: Path, toy: Path, tmp_path: Path
) -> None:
    import geopandas as gpd

    from edgerunner.evaluate import evaluate
    from edgerunner.models.inference import GraphParams, Predictor, load_checkpoint

    run = tmp_path / "run"
    run.mkdir()
    shutil.copyfile(checkpoint, run / "last.ckpt")
    model, _ = load_checkpoint(run / "last.ckpt")
    params = GraphParams.from_config({**model.hparams["infer"], **LOW}, model.hparams["cfg"])
    config = tmp_path / "train.yaml"
    config.write_text("seed: 7\n")
    official = evaluate(
        Predictor(model, params),
        toy,
        run,
        commit="c" * 40,
        training_config=config,
        steps=7,
        gsd=0.4,
        patch_size=256,
        max_patches=3,
    )
    before = official.read_bytes()

    out = report.make_report(
        run / "last.ckpt",
        data_root=toy,
        max_patches=3,
        figures=3,
        infer=LOW,
        workers=0,
        device="cpu",
    )

    assert out == run / "report" and official.read_bytes() == before
    assert not (out / "metrics.json").exists()  # a diagnostic, never a score
    scores, expected = json.loads((out / "report.json").read_text()), json.loads(before)
    assert scores["patches"] == expected["patches"] == 3 and scores["folds"] == ["0"]
    assert scores["patches_sha256"] == expected["patches_sha256"]
    assert scores["same_patches_as_metrics_json"] is True
    for name in ("graph_f1", "graph_precision", "road_ap", "keypoint_ap", "road_iou", "topo_f1"):
        if expected[name] is None:  # undefined in both (NaN written as null)
            assert scores[name] is None, name
        else:
            assert scores[name] == pytest.approx(expected[name]), name
    assert scores["steps"] == 7 and scores["commit"] == "c" * 40
    assert scores["infer"]["road_threshold"] == 0.0 and scores["infer_overrides"] == LOW
    assert set(scores["best_thresholds"]) == {"road", "keypoint", "topo"}

    table = pd.read_csv(out / "patches.csv")
    assert len(table) == 3 and {"tile_id", "graph_f1", "points", "edges"} <= set(table)
    page = (out / "report.html").read_text()
    figures = sorted((out / "figures").glob("*.jpg"))
    assert figures and all(f"figures/{f.name}" in page for f in figures)
    assert "<th>Mêmes patches que metrics.json</th><td>oui</td>" in page
    for name in ("pr.png", "f1_hist.png"):
        assert (out / name).is_file() and name in page
    patches = gpd.read_file(out / "predictions.gpkg", layer="patches")
    assert patches.crs.to_epsg() == 2154 and len(patches) == 3
    assert np.allclose(patches.geometry.area, (256 * 0.4) ** 2)  # 102.4 m sides
    edges = gpd.read_file(out / "predictions.gpkg", layer="edges")
    assert len(edges) == table["edges"].sum() and edges.geometry.within(patches.union_all()).all()


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.skipif(shutil.which("rsync") is None, reason="stage_data.sh copies with rsync")
def test_report_job_writes_beside_the_run_from_fold_0(
    checkpoint: Path, toy: Path, tmp_path: Path
) -> None:
    store, nvme, code = tmp_path / "store", tmp_path / "nvme", tmp_path / "code"
    for name in ("index", "cog"):
        shutil.copytree(toy / name, store / name)
    shutil.copytree(toy / "bdtopo" / "troncon", store / "bdtopo" / "toy" / "troncon")
    (store / "checkpoints").mkdir()
    torch.save(
        {"image_encoder.pos_embed": torch.zeros(1, 64, 64, 768)},
        store / "checkpoints" / "sam_vit_b_01ec64.pth",
    )
    run = store / "runs" / "4242"
    shutil.copytree(toy / "index", run / "index")  # the index the run was scored on
    shutil.copyfile(checkpoint, run / "last.ckpt")
    shutil.copytree(REPO / "sbatch", code / "sbatch", ignore=shutil.ignore_patterns("__pycache__"))
    for part in ("src", "configs"):  # the code that submit.sh copies to the store
        shutil.copytree(REPO / part, code / part, ignore=shutil.ignore_patterns("__pycache__"))
    conda = tmp_path / "env"
    executable(conda / "bin" / "python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    shutil.copyfile(REPO / "sbatch/requirements.txt", conda / "edgerunner-requirements.txt")
    srun = '#!/bin/bash\nwhile [[ "$1" == --* ]]; do shift; done\nexec "$@"\n'
    executable(tmp_path / "bin" / "srun", srun)

    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("OUT", "RUN_NAME", "INDEX_DIR", "FOLDS", "SAM_ROAD_DIR", "PYTHONPATH")
    }
    env.update(
        PATH=f"{tmp_path / 'bin'}:{env['PATH']}",
        BDTOPO_REGIONS="toy",
        SLURM_SUBMIT_DIR=str(code),
        SLURM_JOB_ID=str(os.getpid()),
        SLURM_JOB_NAME="report",
        SLURM_JOB_NODELIST="node",
        SLURM_JOB_NUM_NODES="1",
        SLURM_NTASKS_PER_NODE="1",
        SLURM_CPUS_PER_TASK="2",
        CUDA_VISIBLE_DEVICES="",  # CPU, as the CI
        DS=str(store),
        CONDA_ENV=str(conda),
        NVME=str(nvme),
        SAM_ROAD_DIR=str(REPO / "third_party" / "sam_road"),  # the copy has no submodule here
    )
    options = ["--max-patches", "2", "--figures", "3", "--workers", "0", "--infer"]
    options += [f"{k}={v}" for k, v in LOW.items()]
    result = subprocess.run(
        ["bash", str(code / "sbatch" / "report.slurm"), str(run), *options],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]

    assert json.loads((run / "report" / "report.json").read_text())["patches"] == 2
    assert (run / "report" / "report.html").is_file() and not (run / "metrics.json").exists()
    tiles = pd.read_parquet(store / "index" / "tiles.parquet")
    cogs = nvme / "cog"
    copied = {p.relative_to(cogs).as_posix() for p in cogs.rglob("*") if p.is_file()}
    assert copied == set(tiles[tiles["fold"].astype(str) == "0"]["uri"])
    assert not (store / "runs" / f"report_{os.getpid()}").exists()  # nothing beside the run
