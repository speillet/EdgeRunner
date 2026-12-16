"""Verify trial archives on a store that only accepts file contents."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from sbatch.trial_snapshot import prepare, unpack

REPO = Path(__file__).resolve().parents[1]


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=EdgeRunner test",
            "-c",
            "user.email=edgerunner@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            *args,
        ],
        text=True,
    ).strip()


def commit(repo: Path, message: str) -> str:
    git(repo, "add", ".")
    git(repo, "commit", "-qm", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def trial_repo(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / "repo"
    sam_road = repo / "third_party" / "sam_road"
    sam = sam_road / "sam"
    sam.mkdir(parents=True)
    for path in (repo, sam_road, sam):
        git(path, "init", "-q")
    (sam / "encoder.py").write_text("encoder = 'pinned'\n")
    commit(sam, "encoder")
    (sam_road / "model.py").write_text("model = 'pinned'\n")
    commit(sam_road, "model and encoder")

    (repo / "sbatch").mkdir()
    shutil.copyfile(REPO / "sbatch/check_frozen.sh", repo / "sbatch/check_frozen.sh")
    (repo / "frozen.txt").write_text("frozen.txt\nevaluate.py\n")
    (repo / "evaluate.py").write_text("tolerance = 5\n")
    (repo / "train.py").write_text("variant = 'base'\n")
    base = commit(repo, "reference")
    (repo / "train.py").write_text("variant = 'candidate'\n")
    candidate = commit(repo, "candidate")
    return repo, base, candidate


def test_snapshot_uses_the_named_commit_and_pinned_submodules(
    trial_repo: tuple[Path, str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base, candidate = trial_repo
    config = tmp_path / "config.yaml"
    config.write_text("steps: 16\nseed: 42\n")
    config_bytes = config.read_bytes()
    (repo / "train.py").write_text("variant = 'later'\n")
    commit(repo, "branch moved")
    sam_road = repo / "third_party/sam_road"
    (sam_road / "sam/encoder.py").write_text("encoder = 'later'\n")
    commit(sam_road / "sam", "later encoder")
    (sam_road / "model.py").write_text("model = 'later'\n")
    commit(sam_road, "later model")
    (repo / "ignored-local.yaml").write_text("local: true\n")

    bundle = prepare(repo, base, candidate, config, tmp_path / "bundle")
    config.write_text("steps: 32\n")

    def reject_metadata(*_args: object, **_kwargs: object) -> None:
        raise PermissionError("store rejects file metadata updates")

    with monkeypatch.context() as store:
        for operation in ("chmod", "chown", "utime"):
            store.setattr(os, operation, reject_metadata)
        run = unpack(bundle, tmp_path / "run")
    source = run / "src"
    assert (source / "train.py").read_text() == "variant = 'candidate'\n"
    assert (source / "third_party/sam_road/model.py").read_text() == "model = 'pinned'\n"
    assert (source / "third_party/sam_road/sam/encoder.py").read_text() == "encoder = 'pinned'\n"
    assert not list(source.rglob(".git"))
    assert not (source / "ignored-local.yaml").exists()
    assert (run / "train.yaml").read_bytes() == config_bytes
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["commit"] == candidate
    assert manifest["base_commit"] == base
    assert manifest["config_sha256"] == hashlib.sha256(config_bytes).hexdigest()

    with pytest.raises(FileExistsError):
        unpack(bundle, run)
    assert (source / "train.py").read_text() == "variant = 'candidate'\n"


def test_snapshot_rejects_changes_to_frozen_evaluation(
    trial_repo: tuple[Path, str, str], tmp_path: Path
) -> None:
    repo, base, _ = trial_repo
    (repo / "evaluate.py").write_text("tolerance = 50\n")
    candidate = commit(repo, "change reference")
    config = tmp_path / "config.yaml"
    config.write_text("steps: 16\n")
    output = tmp_path / "bundle"
    with pytest.raises(subprocess.CalledProcessError, match="non-zero exit status 1"):
        prepare(repo, base, candidate, config, output)
    assert not output.exists()


@pytest.mark.parametrize("filename", ["train.yaml", "sam.tar"])
def test_snapshot_rejects_a_changed_bundle_without_partial_output(
    trial_repo: tuple[Path, str, str], tmp_path: Path, filename: str
) -> None:
    repo, base, candidate = trial_repo
    config = tmp_path / "config.yaml"
    config.write_text("steps: 16\n")
    bundle = prepare(repo, base, candidate, config, tmp_path / "bundle")
    with (bundle / filename).open("ab") as stream:
        stream.write(b"changed")
    run = tmp_path / "run"
    with pytest.raises(ValueError, match="snapshot checksum mismatch"):
        unpack(bundle, run)
    assert not run.exists()
    assert not list(tmp_path.glob(".run.*"))
