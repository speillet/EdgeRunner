"""edgerunner.tracking with a fake clearml package: when ClearML is on, what the task gets."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from edgerunner import tracking


class FakeLogger:
    def __init__(self) -> None:
        self.values: dict[str, float] = {}
        self.flushed = False

    def report_single_value(self, name: str, value: float) -> None:
        self.values[name] = value

    def flush(self) -> None:
        self.flushed = True


class FakeTask:
    def __init__(self, kwargs: dict[str, Any]) -> None:
        self.kwargs, self.id, self.closed = kwargs, "task-1", False
        self.connected: list[tuple[str | None, Any]] = []
        self.logger = FakeLogger()

    def connect(self, obj: Any, name: str | None = None) -> Any:
        self.connected.append((name, obj))
        return obj

    def get_logger(self) -> FakeLogger:
        return self.logger

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def clearml(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A fake `clearml` package; `state.inits` lists the tasks that Task.init made."""
    state = SimpleNamespace(inits=[], current=None, error=None)

    class Task:
        @staticmethod
        def init(**kwargs: Any) -> FakeTask:
            if state.error:
                raise state.error
            state.inits.append(FakeTask(kwargs))
            return state.inits[-1]

        @staticmethod
        def current_task() -> FakeTask | None:
            return state.current

    module = types.ModuleType("clearml")
    module.Task = Task  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "clearml", module)
    for name in ("CLEARML", "CLEARML_API_HOST", "CLEARML_PROJECT", "CLEARML_TASK_NAME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("no_proxy", "*")  # the reachability check must not go through a proxy
    return state


def test_clearml_is_off_without_keys_or_with_clearml_0(
    clearml: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert not tracking.wanted() and tracking.start({}, tmp_path / "run") is None
    monkeypatch.setenv("CLEARML_API_HOST", "http://clearml.invalid:8008")
    monkeypatch.setenv("CLEARML", "0")
    assert not tracking.wanted() and tracking.start({}, tmp_path / "run") is None
    assert clearml.inits == [] and not (tmp_path / "run").exists()


def test_the_task_mirrors_tensorboard_and_is_recorded_in_the_run(
    clearml: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CLEARML", "1")  # keys from clearml.conf: no server check
    run = tmp_path / "4242"
    task = tracking.start({"steps": 2, "seed": 42}, run, ["commit:abc1234", ""])
    assert task is clearml.inits[0]
    assert task.kwargs == {
        "project_name": tracking.PROJECT,
        "task_name": "4242",
        "tags": ["commit:abc1234"],
        "reuse_last_task_id": False,
        "auto_connect_arg_parser": False,
        "auto_connect_frameworks": {"tensorboard": True, "pytorch": False},
    }
    assert task.connected == [("config", {"steps": 2, "seed": 42})]
    record = json.loads((run / tracking.RECORD).read_text())
    assert record == {"task_id": "task-1", "project": tracking.PROJECT, "name": "4242"}


def test_project_and_task_name_come_from_the_environment(
    clearml: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CLEARML", "1")
    monkeypatch.setenv("CLEARML_PROJECT", "p/trials")
    monkeypatch.setenv("CLEARML_TASK_NAME", "trial_4242_abc1234")
    tracking.start({}, tmp_path / "4242")
    assert clearml.inits[0].kwargs["project_name"] == "p/trials"
    assert clearml.inits[0].kwargs["task_name"] == "trial_4242_abc1234"


def test_a_resumed_run_continues_its_task(
    clearml: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """edgerunner.train --resume after a Slurm requeue: the same task, not a second one."""
    monkeypatch.setenv("CLEARML", "1")
    record = {"task_id": "task-0", "project": "p/trials", "name": "trial_4242_abc1234"}
    (tmp_path / tracking.RECORD).write_text(json.dumps(record))
    tracking.start({"steps": 2}, tmp_path, resume=True)
    [task] = clearml.inits
    assert task.kwargs["continue_last_task"] == "task-0"
    assert "reuse_last_task_id" not in task.kwargs
    assert (task.kwargs["project_name"], task.kwargs["task_name"]) == ("p/trials", record["name"])


def test_an_unreachable_server_turns_clearml_off(
    clearml: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("CLEARML_API_HOST", "http://127.0.0.1:9")  # discard port: refused
    assert tracking.start({}, tmp_path / "run") is None
    assert clearml.inits == [] and "unreachable" in caplog.text


def test_a_clearml_error_never_stops_the_run(
    clearml: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("CLEARML", "1")
    clearml.error = RuntimeError("invalid credentials")
    assert tracking.start({}, tmp_path / "run") is None
    assert "invalid credentials" in caplog.text
    (tmp_path / "run").mkdir(exist_ok=True)
    (tmp_path / "run" / tracking.RECORD).write_text('{"task_id": "t", "project": "p", "name": "n"}')
    tracking.report({"graph_f1": 0.5}, tmp_path / "run")  # reopening fails: a warning only
    assert "not reported" in caplog.text


def test_validate_reopens_the_task_of_the_training(
    clearml: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """sbatch/trial.slurm: train and validate are two processes."""
    monkeypatch.setenv("CLEARML", "1")
    record = {"task_id": "task-1", "project": "p/trials", "name": "trial_4242_abc1234"}
    (tmp_path / tracking.RECORD).write_text(json.dumps(record))
    tracking.report({"graph_f1": 0.5, "road_ap": 0.7}, tmp_path)
    [task] = clearml.inits
    assert task.kwargs["continue_last_task"] == "task-1"
    assert (task.kwargs["project_name"], task.kwargs["task_name"]) == ("p/trials", record["name"])
    assert task.kwargs["auto_connect_frameworks"] is False
    assert task.logger.values == {"graph_f1": 0.5, "road_ap": 0.7} and task.logger.flushed
    assert task.closed


def test_a_debug_run_reports_to_the_task_of_its_process(
    clearml: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """edgerunner.debug: train and validate in one process, the task still open."""
    monkeypatch.setenv("CLEARML", "1")
    clearml.current = FakeTask({})
    (tmp_path / tracking.RECORD).write_text('{"task_id": "task-1", "project": "p", "name": "n"}')
    tracking.report({"graph_f1": 0.5}, tmp_path)
    assert clearml.inits == [] and clearml.current.logger.values == {"graph_f1": 0.5}
    assert not clearml.current.closed  # closed when the process ends


def test_no_report_without_a_task_from_the_training(
    clearml: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CLEARML", "1")
    tracking.report({"graph_f1": 0.5}, tmp_path)
    assert clearml.inits == []


def test_scores_leave_out_provenance_and_undefined_values() -> None:
    metrics = {
        "graph_f1": None,
        "graph_recall": 0.25,
        "road_ap": 0.7,
        "topo_f1": 1,
        "steps": 2000,
        "commit": "c" * 40,
        "patches_sha256": "d" * 64,
        "tolerance_m": 5.0,
    }
    assert tracking.scores(metrics) == {"graph_recall": 0.25, "road_ap": 0.7, "topo_f1": 1.0}


def test_final_scores_join_the_training_curves(tmp_path: Path) -> None:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    tracking.tensorboard({"graph_f1": 0.5, "road_ap": 0.7}, tmp_path, 2000)
    events = EventAccumulator(str(tmp_path / "tb"))
    events.Reload()
    assert sorted(events.Tags()["scalars"]) == ["final/graph_f1", "final/road_ap"]
    [point] = events.Scalars("final/graph_f1")
    assert (point.step, point.value) == (2000, 0.5)
