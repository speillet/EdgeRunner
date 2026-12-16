#!/usr/bin/env python3
"""Package a trial's committed source and config for later extraction on the Slurm store."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tarfile
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIG_NAME = "train.yaml"
MANIFEST_NAME = "manifest.json"
ARCHIVES = ("edgerunner.tar", "sam_road.tar", "sam.tar")


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _commit(repo: Path, revision: str) -> str:
    return _git(repo, "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}")


def _gitlink(repo: Path, revision: str, path: str) -> str:
    entry = _git(repo, "ls-tree", revision, "--", path)
    if not entry.startswith("160000 commit "):
        raise ValueError(f"{path} has no submodule commit in {revision}")
    return entry.split()[2]


def _archive(repo: Path, revision: str, output: Path, prefix: str = "") -> None:
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "archive",
            "--format=tar",
            f"--prefix={prefix}",
            f"--output={output}",
            revision,
        ],
        check=True,
    )


@contextmanager
def _publish(destination: Path) -> Iterator[Path]:
    """Write all files in a sibling temporary directory before publishing them together."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"snapshot destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}.", dir=destination.parent) as tmp:
        staging = Path(tmp) / "ready"
        staging.mkdir()
        yield staging
        staging.rename(destination)


def prepare(repo: Path, base: str, trial: str, config: Path, bundle: Path) -> Path:
    """Resolve the revisions, check the frozen files and archive the pinned Git trees."""
    base_commit, commit = _commit(repo, base), _commit(repo, trial)
    subprocess.run(["bash", str(repo / "sbatch/check_frozen.sh"), commit, base_commit], check=True)
    sam_road_path = "third_party/sam_road"
    sam_road_repo = repo / sam_road_path
    sam_road_commit = _gitlink(repo, commit, sam_road_path)
    sam_commit = _gitlink(sam_road_repo, sam_road_commit, "sam")
    config_bytes = config.read_bytes()

    with _publish(bundle) as staging:
        _archive(repo, commit, staging / ARCHIVES[0])
        _archive(sam_road_repo, sam_road_commit, staging / ARCHIVES[1], f"{sam_road_path}/")
        _archive(sam_road_repo / "sam", sam_commit, staging / ARCHIVES[2], f"{sam_road_path}/sam/")
        archives = {}
        for name in ARCHIVES:
            with (staging / name).open("rb") as stream:
                archives[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        (staging / CONFIG_NAME).write_bytes(config_bytes)
        manifest = {
            "base_commit": base_commit,
            "commit": commit,
            "submodules": {sam_road_path: sam_road_commit, f"{sam_road_path}/sam": sam_commit},
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "archives_sha256": archives,
        }
        (staging / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    return bundle


def unpack(bundle: Path, run: Path) -> Path:
    """Verify a prepared bundle and publish an extracted run with no Git checkout on the store."""
    manifest_bytes = (bundle / MANIFEST_NAME).read_bytes()
    manifest = json.loads(manifest_bytes)
    config_bytes = (bundle / CONFIG_NAME).read_bytes()
    if hashlib.sha256(config_bytes).hexdigest() != manifest["config_sha256"]:
        raise ValueError(f"snapshot checksum mismatch: {CONFIG_NAME}")

    with _publish(run) as staging:
        source = staging / "src"
        source.mkdir()
        for name in ARCHIVES:
            with (bundle / name).open("rb") as stream:
                if (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    != manifest["archives_sha256"][name]
                ):
                    raise ValueError(f"snapshot checksum mismatch: {name}")
                stream.seek(0)
                with tarfile.open(fileobj=stream, mode="r:") as archive:
                    for member in archive:
                        archive.extract(member, path=source, set_attrs=False, filter="data")
        (staging / CONFIG_NAME).write_bytes(config_bytes)
        (staging / MANIFEST_NAME).write_bytes(manifest_bytes)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    package = commands.add_parser("prepare", help="create an archive from a Git commit")
    package.add_argument("base", help="trusted reference revision")
    package.add_argument("commit", help="candidate revision")
    package.add_argument("config", type=Path)
    package.add_argument("bundle", type=Path)
    materialize = commands.add_parser("unpack", help="extract an archive to a new run directory")
    materialize.add_argument("bundle", type=Path)
    materialize.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            result = prepare(REPO, args.base, args.commit, args.config, args.bundle)
        else:
            result = unpack(args.bundle, args.run)
    except (
        OSError,
        ValueError,
        KeyError,
        subprocess.CalledProcessError,
        tarfile.TarError,
    ) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(result)


if __name__ == "__main__":
    main()
