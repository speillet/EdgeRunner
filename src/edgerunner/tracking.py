"""Where a run's results go besides its files: TensorBoard always, ClearML when configured.

TensorBoard: edgerunner.train logs the training (<run>/tb); `tensorboard()` adds the final scores
of edgerunner.validate as `final/<score>` at the checkpoint's step.

ClearML is on with CLEARML=1, or when CLEARML is unset and CLEARML_API_HOST is set: on the
cluster the keys come from .env (CLEARML_API_HOST, CLEARML_WEB_HOST, CLEARML_FILES_HOST,
CLEARML_API_ACCESS_KEY, CLEARML_API_SECRET_KEY), since jobs cannot read ~/clearml.conf in /home.
CLEARML=0 turns it off. A ClearML failure never stops a run: an unreachable server or refused
keys only log a warning.

- `start()`: on the global rank 0 of edgerunner.train, a task that mirrors TensorBoard (scalars,
  images) and holds the resolved config. Its id goes to <run>/clearml.json.
- `report()`: the final scores as single values of that task, reopened when edgerunner.validate
  runs in another process (sbatch/trial.slurm).

Project: CLEARML_PROJECT (default road_extraction/EdgeRunner/SAMRoadPP). Task name:
CLEARML_TASK_NAME (default the name of the run directory).
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)
PROJECT = "road_extraction/EdgeRunner/SAMRoadPP"
RECORD = "clearml.json"
SCORES = ("graph_", "road_", "keypoint_", "topo_")  # metrics.json keys of scores, not provenance


def scores(metrics: Mapping[str, Any]) -> dict[str, float]:
    """The scores of a metrics.json (graph, masks, topology), without the undefined ones."""
    return {
        key: float(value)
        for key, value in metrics.items()
        if key.startswith(SCORES) and isinstance(value, int | float) and not isinstance(value, bool)
    }


def tensorboard(values: Mapping[str, float], out: Path, step: int) -> None:
    """`final/<score>` scalars in <run>/tb, next to the training curves."""
    from torch.utils.tensorboard import SummaryWriter

    with SummaryWriter(log_dir=str(out / "tb")) as writer:
        for name, value in values.items():
            writer.add_scalar(f"final/{name}", value, step)


def wanted() -> bool:
    flag = os.environ.get("CLEARML", "")
    if flag == "0":
        return False
    return flag == "1" or bool(os.environ.get("CLEARML_API_HOST"))


def _reachable(timeout: float = 5.0) -> bool:
    """Whether the API server answers; any HTTP answer counts (refused keys fail in Task.init)."""
    host = os.environ.get("CLEARML_API_HOST")
    if not host:
        return True  # server and keys from clearml.conf: ClearML finds them itself
    try:
        urllib.request.urlopen(f"{host.rstrip('/')}/debug.ping", timeout=timeout)
    except urllib.error.HTTPError:
        return True
    except (OSError, ValueError) as error:  # URLError is an OSError
        log.warning("ClearML off: %s unreachable (%s); is its host in no_proxy?", host, error)
        return False
    return True


def start(
    config: Mapping[str, Any], out: Path, tags: Iterable[str] = (), resume: bool = False
) -> Any | None:
    """The ClearML task of a training run, or None when ClearML is off or fails. A resumed run
    (edgerunner.train --resume) continues the task of <run>/clearml.json."""
    if not wanted() or not _reachable():
        return None
    project = os.environ.get("CLEARML_PROJECT", PROJECT)
    name = os.environ.get("CLEARML_TASK_NAME", out.name)
    previous = None
    if resume and (out / RECORD).is_file():
        try:
            previous = json.loads((out / RECORD).read_text())
        except (OSError, ValueError) as error:
            log.warning("ClearML: %s unreadable (%s), new task", out / RECORD, error)
    try:
        from clearml import Task

        if previous is None:
            again: dict[str, Any] = {"reuse_last_task_id": False}
        else:  # the same task, its curves continued
            project, name = previous["project"], previous["name"]
            again = {"continue_last_task": previous["task_id"]}
        task = Task.init(
            project_name=project,
            task_name=name,
            tags=[tag for tag in tags if tag] or None,
            auto_connect_arg_parser=False,
            auto_connect_frameworks={"tensorboard": True, "pytorch": False},  # no checkpoints
            **again,
        )
        task.connect(dict(config), name="config")
        out.mkdir(parents=True, exist_ok=True)
        record = {"task_id": task.id, "project": project, "name": name}
        (out / RECORD).write_text(json.dumps(record, indent=2) + "\n")
    except Exception as error:  # logging never stops a run
        log.warning("ClearML off: %s", error)
        return None
    return task


def report(values: Mapping[str, float], out: Path) -> None:
    """Final scores into the ClearML task that edgerunner.train opened for this run, if any."""
    record = out / RECORD
    if not values or not record.is_file() or not wanted():
        return
    try:
        from clearml import Task

        task = Task.current_task()  # edgerunner.debug: train and validate in one process
        reopened = task is None
        if reopened:
            if not _reachable():
                return
            info = json.loads(record.read_text())
            task = Task.init(
                project_name=info["project"],
                task_name=info["name"],
                continue_last_task=info["task_id"],
                auto_connect_arg_parser=False,
                auto_connect_frameworks=False,
                auto_resource_monitoring=False,
            )
        logger = task.get_logger()
        for name, value in values.items():
            logger.report_single_value(name, value)
        logger.flush()
        if reopened:
            task.close()
    except Exception as error:  # logging never stops a run
        log.warning("ClearML: final scores not reported (%s)", error)
