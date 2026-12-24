"""sbatch/check_protocol.py: a trial's config and score against the protocol of the reference."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import DictConfig, OmegaConf

from sbatch.check_protocol import PROTOCOL, config_differences, metrics_differences

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "sbatch" / "check_protocol.py"
JOB = [  # the overrides of sbatch/trial.slurm on the cluster
    "data_root=/var/nvme/me/edgerunner",
    "data.num_workers=10",
    "sam_ckpt=/var/nvme/me/edgerunner/sam_vit_b_01ec64.pth",
    "trainer.devices=3",
    "trainer.num_nodes=1",
    "trainer.strategy=ddp",
]
SCORE = REPO / "wiki" / "references" / "11207.json"  # the reference, seed 42, on the cluster


def trial(tmp_path: Path, **settings: object) -> Path:
    """configs/train.yaml with `settings` (dotted keys written with __)."""
    config = OmegaConf.load(REPO / "configs" / "train.yaml")
    for key, value in settings.items():
        OmegaConf.update(config, key.replace("__", "."), value)
    path = tmp_path / "train.yaml"
    OmegaConf.save(config, path)
    return path


def check(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=REPO
    )


def test_the_base_and_the_job_keep_the_protocol() -> None:
    assert config_differences(REPO / "configs" / "train.yaml", overrides=JOB) == []


def test_a_trial_may_change_the_model_and_the_optimizer(tmp_path: Path) -> None:
    config = trial(
        tmp_path,
        optim__weight_decay=0.0,
        optim__min_lr_factor=1.0,
        model__EXTENDED_LINE=False,
        seed=43,
        steps=500,
        augment__p=0.5,
        data__samples_per_epoch=10000,
    )
    assert config_differences(config, overrides=JOB) == []


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("gsd", 0.8),
        ("patch_size", 512),
        ("neighbor_radius_m", 32),
        ("data.train_folds", ["0", "1", "2", "3", "4"]),
        ("data.val_folds", ["test"]),
        ("data.labels.road_width_m", 5.0),
        ("upstream.TOPO_SAMPLE_NUM", 256),
        ("infer.road_threshold", 0.3),
        ("infer.keypoint_nms", 12),
        ("data.batch_size", 8),
        ("trainer.accumulate_grad_batches", 2),
        ("trainer.precision", "32-true"),
    ],
)
def test_a_protocol_key_is_refused(tmp_path: Path, key: str, value: object) -> None:
    differences = config_differences(trial(tmp_path, **{key.replace(".", "__"): value}))
    assert differences and differences[0].startswith(f"{key} is {json.dumps(value)} in the trial")


def test_every_protocol_key_is_tested() -> None:
    tested = {"gsd", "patch_size", "neighbor_radius_m", "data.train_folds", "data.val_folds"}
    tested |= {"data.labels", "upstream", "infer", "data.batch_size"}
    tested |= {"trainer.accumulate_grad_batches", "trainer.precision"}
    assert set(PROTOCOL) == tested


def test_an_override_of_the_command_is_refused_too() -> None:
    differences = config_differences(REPO / "configs" / "train.yaml", overrides=[*JOB, "gsd=0.8"])
    assert differences[0] == "gsd is 0.8 in the trial, 0.4 in the base"
    # what follows from the GSD is shown too: here the NMS radii in pixels
    assert "infer.road_nms is 20 in the trial, 40 in the base" in differences


def test_values_compare_once_resolved(tmp_path: Path) -> None:
    """40 px is ${px:16,${gsd}} at 0.4 m/px: the same graph is scored."""
    assert config_differences(trial(tmp_path, infer__road_nms=40, gsd=0.40)) == []


def test_a_missing_section_is_refused(tmp_path: Path) -> None:
    config = OmegaConf.load(REPO / "configs" / "train.yaml")
    assert isinstance(config, DictConfig)
    del config["infer"]
    OmegaConf.save(config, tmp_path / "train.yaml")
    differences = config_differences(tmp_path / "train.yaml")
    assert "infer.road_threshold is absent in the trial, 0.5 in the base" in differences


def test_a_new_key_in_a_protocol_section_is_refused(tmp_path: Path) -> None:
    differences = config_differences(trial(tmp_path, infer__min_edge_m=5))
    assert differences == ["infer.min_edge_m is 5 in the trial, absent in the base"]


def test_the_trials_data_yaml_counts(tmp_path: Path) -> None:
    data = OmegaConf.load(REPO / "configs" / "data.yaml")
    data.data.train_folds = ["0"]
    OmegaConf.save(data, tmp_path / "data.yaml")
    differences = config_differences(REPO / "configs" / "train.yaml", data=tmp_path / "data.yaml")
    assert differences == [
        'data.train_folds is ["0"] in the trial, ["1", "2", "3", "4"] in the base'
    ]


def test_the_scores_of_the_cluster_keep_the_protocol() -> None:
    for score in sorted((REPO / "wiki" / "references").glob("1*.json")):
        assert metrics_differences(json.loads(score.read_text())) == [], score


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [("patches", 500, 1000), ("gsd", 0.8, 0.4), ("patch_size", 512, 1024)],
)
def test_a_score_on_other_patches_is_refused(field: str, value: object, expected: object) -> None:
    metrics = {**json.loads(SCORE.read_text()), field: value}
    (difference,) = metrics_differences(metrics)
    assert difference.startswith(f"{field} is {value} in the score, {expected} in ")


def test_a_score_without_its_patches_is_refused() -> None:
    metrics = json.loads(SCORE.read_text())
    del metrics["patches"]
    assert metrics_differences(metrics) == [
        "patches is absent in the score, 1000 in data.val_max_patches of configs/data.yaml"
    ]


def test_command_line(tmp_path: Path) -> None:
    ok = check("config", "configs/train.yaml", *JOB)
    assert ok.returncode == 0 and "keeps the evaluation protocol" in ok.stdout

    refused = check("config", str(trial(tmp_path, infer__topo_threshold=0.4)), *JOB)
    assert refused.returncode == 1
    lines = refused.stderr.splitlines()
    assert lines[0] == "protocol: infer.topo_threshold is 0.4 in the trial, 0.5 in the base"
    assert "departs from the evaluation protocol" in lines[-1]

    assert check("metrics", str(SCORE)).returncode == 0
    (tmp_path / "metrics.json").write_text(json.dumps({**json.loads(SCORE.read_text()), "gsd": 1}))
    assert check("metrics", str(tmp_path / "metrics.json")).returncode == 1


def test_an_unreadable_file_fails_the_check(tmp_path: Path) -> None:
    missing = check("metrics", str(tmp_path / "metrics.json"))
    assert missing.returncode == 1 and missing.stderr.startswith("protocol: cannot check")
    for text in ("infer:\n  road_nms: ${px:16,${nope}}\n", "infer: [\n"):
        (tmp_path / "train.yaml").write_text(text)
        broken = check("config", str(tmp_path / "train.yaml"))
        assert broken.returncode == 1 and broken.stderr.startswith("protocol: cannot check")
