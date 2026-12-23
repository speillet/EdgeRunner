#!/usr/bin/env python3
"""Refuse a trial that departs from the evaluation protocol: in its config, or in its score.

    python sbatch/check_protocol.py config .worktrees/ar-<NNN>-<k>/configs/train.yaml
    python sbatch/check_protocol.py config --data <trial>/src/configs/data.yaml \
        <trial>/train.yaml [key=value...]
    python sbatch/check_protocol.py metrics $DS/runs/<job_id>/metrics.json

`config` merges a trial's training config over configs/data.yaml, then the overrides of its
training command, as edgerunner.train does, and compares the PROTOCOL keys with those of this
checkout's configs/data.yaml and configs/train.yaml: the reference, which submits the jobs.
sbatch/trial.slurm runs it before training. `metrics` compares the patches a score comes from
with those of configs/data.yaml: the trial's own edgerunner.validate chooses them, and
sbatch/trial.slurm runs it after scoring. Values are compared once interpolations are resolved:
`road_nms: 40` equals `${px:16,${gsd}}` at 0.4 m/px.

Exit code 1, with one `protocol:` line per difference, when the trial departs from the protocol
(program.md, « Pistes exclues »).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))  # this checkout's package, even under a trial's PYTHONPATH
import edgerunner  # noqa: E402, F401  (registers the ${px:metres,gsd} resolver)

DATA = REPO / "configs" / "data.yaml"
TRAIN = REPO / "configs" / "train.yaml"

# program.md, « Pistes exclues »: the patches, the folds, the labels and the graph that is scored,
# then what sets the computation of a step (trials compare at the same number of steps)
PROTOCOL = (
    "gsd",
    "patch_size",
    "neighbor_radius_m",
    "data.train_folds",  # fold 0 is scored
    "data.val_folds",  # validation during training: never test or ext_test
    "data.labels",
    "upstream",
    "infer",
    "data.batch_size",
    "trainer.accumulate_grad_batches",
    "trainer.precision",
)
# field of metrics.json: the configs/data.yaml key it must equal. 1000 patches on the cluster data
# (wiki/references/11207.json): fold 0 has more windows than data.val_max_patches.
SCORED_ON = {
    "gsd": "gsd",
    "patch_size": "patch_size",
    "evaluation_seed": "seed",
    "patches": "data.val_max_patches",
}
ABSENT = object()


def _value(cfg: DictConfig, key: str) -> Any:
    node = OmegaConf.select(cfg, key, default=ABSENT)
    if isinstance(node, DictConfig | ListConfig):
        return OmegaConf.to_container(node, resolve=True)
    return node


def _leaves(key: str, value: Any) -> dict[str, Any]:
    """`key` and its value, or the dotted keys and values of a section: one line per setting."""
    if not isinstance(value, dict) or not value:
        return {key: value}
    return {
        leaf: setting
        for name, child in value.items()
        for leaf, setting in _leaves(f"{key}.{name}", child).items()
    }


def _show(value: Any) -> str:
    return "absent" if value is ABSENT else json.dumps(value, ensure_ascii=False)


def config_differences(
    train: Path,
    data: Path = DATA,
    overrides: Sequence[str] = (),
    reference_train: Path = TRAIN,
    reference_data: Path = DATA,
) -> list[str]:
    """The PROTOCOL keys whose value in the trial differs from the reference."""
    trial = OmegaConf.merge(
        OmegaConf.load(data), OmegaConf.load(train), OmegaConf.from_dotlist(list(overrides))
    )
    reference = OmegaConf.merge(OmegaConf.load(reference_data), OmegaConf.load(reference_train))
    assert isinstance(trial, DictConfig) and isinstance(reference, DictConfig)
    differences = []
    for key in PROTOCOL:
        ours, theirs = _leaves(key, _value(trial, key)), _leaves(key, _value(reference, key))
        for leaf in [*theirs, *(leaf for leaf in ours if leaf not in theirs)]:
            mine, base = ours.get(leaf, ABSENT), theirs.get(leaf, ABSENT)
            if mine != base:
                differences.append(
                    f"{leaf} is {_show(mine)} in the trial, {_show(base)} in the base"
                )
    return differences


def metrics_differences(metrics: Mapping[str, Any], reference_data: Path = DATA) -> list[str]:
    """The fields of a metrics.json whose value differs from configs/data.yaml."""
    protocol = OmegaConf.load(reference_data)
    assert isinstance(protocol, DictConfig)
    differences = []
    for field, key in SCORED_ON.items():
        scored, expected = metrics.get(field, ABSENT), _value(protocol, key)
        if scored != expected:
            differences.append(
                f"{field} is {_show(scored)} in the score, {_show(expected)} in {key} of"
                " configs/data.yaml"
            )
    return differences


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Refuse a trial that departs from the evaluation protocol."
    )
    commands = parser.add_subparsers(dest="action", required=True)
    config = commands.add_parser("config", help="a trial's training config, before training")
    config.add_argument("train", type=Path, help="the trial's configs/train.yaml")
    config.add_argument(
        "overrides", nargs="*", metavar="KEY=VALUE", help="overrides of the training command"
    )
    config.add_argument(
        "--data", type=Path, default=DATA, help="the trial's configs/data.yaml (default: ours)"
    )
    score = commands.add_parser("metrics", help="a trial's metrics.json, after scoring")
    score.add_argument("metrics", type=Path)
    args = parser.parse_args(argv)
    checked = args.train if args.action == "config" else args.metrics
    try:
        if args.action == "config":
            differences = config_differences(args.train, args.data, args.overrides)
        else:
            differences = metrics_differences(json.loads(args.metrics.read_text()))
    except (OSError, ValueError, yaml.YAMLError, OmegaConfBaseException) as error:
        parser.exit(1, f"protocol: cannot check {checked}: {error}\n")
    for difference in differences:
        print(f"protocol: {difference}", file=sys.stderr)
    if differences:
        parser.exit(
            1,
            f"protocol: {checked} departs from the evaluation protocol"
            " (program.md, « Pistes exclues »)\n",
        )
    print(f"protocol: {checked} keeps the evaluation protocol")


if __name__ == "__main__":
    main()
