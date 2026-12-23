#!/usr/bin/env python3
"""Slurm name and comment of a trial, read from its archive (sbatch/submit.sh trial).

    python sbatch/describe_trial.py $DS/trials/ar-002-planning/cosinus-seul-s42
    42-cosinus-seul
    ar-002-planning: optim.warmup_frac=0.0 (base 0.03)

The name is <seed>-<variant>: squeue shows only its first 8 characters by default, so the seed and
the start of the variant come first. The variant is the archive's folder name, without its wave
number (<NNN>-<k>-) or seed (-s<seed>). The comment lists what the config changes from the
configs/train.yaml of the base commit, then the commit's subject when the code changes too.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[1]
NAME_LENGTH = 24  # the width of the name in `just jobs`


def _flatten(node: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(node, dict):
        return {prefix: node}
    return {
        key: value
        for name, child in node.items()
        for key, value in _flatten(child, f"{prefix}.{name}" if prefix else str(name)).items()
    }


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def job_name(bundle: Path, seed: Any) -> str:
    """<seed>-<variant>, without the characters that a Slurm log or listing would mangle."""
    variant = re.sub(rf"-s{re.escape(str(seed))}$", "", bundle.name)
    variant = re.sub(r"^\d+-\d+-(?=.)", "", variant)
    return re.sub(r"[^\w.-]+", "-", f"{seed}-{variant}")[:NAME_LENGTH].rstrip("-")


def describe(repo: Path, bundle: Path) -> tuple[str, str]:
    """The job's name and comment."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    base_commit, commit = manifest["base_commit"], manifest["commit"]
    trial = _flatten(yaml.safe_load((bundle / "train.yaml").read_text()))
    base = _flatten(yaml.safe_load(_git(repo, "show", f"{base_commit}:configs/train.yaml")))
    changes = [
        f"{key}={trial.get(key, 'absent')} (base {base.get(key, 'absent')})"
        for key in sorted(base.keys() | trial.keys())
        if trial.get(key, "absent") != base.get(key, "absent")
    ]
    if commit != base_commit:
        changes.append(f"commit {commit[:7]} {_git(repo, 'log', '-1', '--format=%s', commit)}")
    wave = bundle.parent.name
    return job_name(bundle, trial.get("seed")), f"{wave}: {', '.join(changes) or 'base config'}"


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python sbatch/describe_trial.py <bundle>")
    print(*describe(REPO, Path(sys.argv[1]).resolve()), sep="\n")


if __name__ == "__main__":
    main()
