"""sbatch/claude.sh with fake claude, tmux and Slurm: checks, environment and tmux session."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RECORD = r"""#!/bin/bash
# records its arguments and the environment the skills read, one file per program
{ printf '%s\n' "$@"; echo "python=$(command -v python)"; echo "DS=$DS"
  echo "WAIT=$WAIT_WAVE_TIMEOUT_SECONDS"; echo "UNTIL=${AUTORESEARCH_UNTIL:-}"
} > "$CALLS/$(basename "$0")"
"""


@pytest.fixture
def cluster(tmp_path: Path) -> dict[str, str]:
    """A reference checkout, its conda env, the store and the login node's tools, all fake."""
    repo = tmp_path / "repo"
    (repo / "sbatch").mkdir(parents=True)
    for name in ("claude.sh", "requirements.txt", "check_rules.py"):
        shutil.copy(REPO / "sbatch" / name, repo / "sbatch" / name)
    (repo / ".claude" / "skills" / "demo").mkdir(parents=True)
    (repo / ".claude" / "skills" / "demo" / "SKILL.md").write_text("```bash\nscancel <id>\n```\n")
    rules = {"permissions": {"allow": ["Bash(scancel *)"]}}
    (repo / ".claude" / "settings.json").write_text(json.dumps(rules))
    (repo / "sbatch" / "autoresearch_loop.sh").write_text(RECORD)
    (repo / "third_party" / "sam_road" / "sam" / "segment_anything").mkdir(parents=True)
    (repo / "third_party" / "sam_road" / "model.py").touch()
    (repo / "program.md").write_text("# Programme\n")
    env_dir = tmp_path / "env"
    (env_dir / "bin").mkdir(parents=True)
    (env_dir / "bin" / "python").write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    shutil.copy(REPO / "sbatch" / "requirements.txt", env_dir / "edgerunner-requirements.txt")
    (tmp_path / "store" / "cog").mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("claude", "tmux"):
        (bin_dir / tool).write_text(RECORD)
    for tool in ("sbatch", "sacct", "squeue", "scancel", "curl"):
        (bin_dir / tool).write_text("#!/bin/bash\n")
    for path in [*bin_dir.iterdir(), env_dir / "bin" / "python"]:
        path.chmod(0o755)
    (tmp_path / "calls").mkdir()
    keep = ("HOME", "LANG", "TMPDIR")
    return {
        **{k: os.environ[k] for k in keep if k in os.environ},
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "CALLS": str(tmp_path / "calls"),
        "DS": str(tmp_path / "store"),
        "CONDA_ENV": str(env_dir),
    }


def launch(cluster: dict[str, str], *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    script = Path(cluster["DS"]).parent / "repo" / "sbatch" / "claude.sh"
    return subprocess.run(
        ["bash", str(script), *args],
        env={**cluster, **env},
        capture_output=True,
        text=True,
        input="",
        timeout=60,
    )


def calls(cluster: dict[str, str]) -> dict[str, list[str]]:
    """Lines each fake program recorded (printf of no argument writes an empty one)."""
    records = Path(cluster["CALLS"]).iterdir()
    return {p.name: [line for line in p.read_text().splitlines() if line] for p in records}


def test_inside_tmux_claude_starts_with_the_env_of_the_skills(cluster: dict[str, str]) -> None:
    result = launch(cluster, "--model", "opus", TMUX="/tmp/tmux-1/default,1,0")
    assert result.returncode == 0, result.stderr
    recorded = calls(cluster)
    assert list(recorded) == ["claude"]
    assert recorded["claude"] == [
        "--model",
        "opus",
        f"python={cluster['CONDA_ENV']}/bin/python",  # the python of the allow rules
        f"DS={cluster['DS']}",
        "WAIT=540",
        "UNTIL=",
    ]


def test_the_loop_opens_a_tmux_session_that_keeps_its_settings(cluster: dict[str, str]) -> None:
    result = launch(cluster, "loop", AUTORESEARCH_UNTIL="07:00")
    assert result.returncode == 0, result.stderr
    tmux = calls(cluster)["tmux"]
    assert tmux[:4] == ["new-session", "-A", "-s", "edgerunner-loop"]
    command = tmux[4]
    assert "AUTORESEARCH_UNTIL=07:00" in command and command.endswith("sbatch/claude.sh loop ")

    # what the tmux server runs, with its own environment: the loop gets the settings anyway
    inside = {"HOME": cluster["HOME"], "CALLS": cluster["CALLS"], "TMUX": "/tmp/tmux-1/default"}
    session = subprocess.run(
        ["bash", "-c", command], env=inside, capture_output=True, text=True, input="", timeout=60
    )
    assert session.returncode == 0, session.stderr
    assert calls(cluster)["autoresearch_loop.sh"] == [
        f"python={cluster['CONDA_ENV']}/bin/python",
        f"DS={cluster['DS']}",
        "WAIT=540",
        "UNTIL=07:00",
    ]


def test_a_stale_conda_env_is_refused(cluster: dict[str, str]) -> None:
    Path(cluster["CONDA_ENV"], "edgerunner-requirements.txt").write_text("torch==0.1\n")
    result = launch(cluster)
    assert result.returncode == 1 and "bash sbatch/setup_env.sh" in result.stderr
    assert calls(cluster) == {}


def test_the_loop_needs_program_md_before_tmux(cluster: dict[str, str]) -> None:
    (Path(cluster["DS"]).parent / "repo" / "program.md").unlink()
    result = launch(cluster, "loop")
    assert result.returncode == 1 and "program.md missing" in result.stderr
    assert calls(cluster) == {}


def test_the_loop_needs_a_rule_for_each_command_of_the_skills(cluster: dict[str, str]) -> None:
    repo = Path(cluster["DS"]).parent / "repo"
    (repo / ".claude" / "settings.json").write_text(json.dumps({"permissions": {"allow": []}}))
    result = launch(cluster, "loop")
    assert result.returncode == 1 and "Bash(scancel *)" in result.stderr
    assert "dontAsk would deny" in result.stderr and calls(cluster) == {}
    assert launch(cluster).returncode == 0  # interactive: Claude Code asks


def test_claude_must_be_installed(cluster: dict[str, str]) -> None:
    Path(cluster["PATH"].split(":")[0], "claude").unlink()
    result = launch(cluster)
    assert result.returncode == 1 and "install Claude Code" in result.stderr
