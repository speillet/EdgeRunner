"""sbatch/autoresearch_loop.sh with a fake claude: calls, prompts, stop file, deadline and caps."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HEADER = "job_id\tcommit\tconfig_sha256\tsteps\tstatus\texit_code\tgraph_f1\n"
SUBMITTED = f"4242\t{'c' * 40}\t{'d' * 64}\t2000\tsubmitted\tNA\tNA\n"
SKILL = "```bash\npython sbatch/trial_results.py pending\n```\n"  # a skill and its rule
RULES = {"permissions": {"allow": ["Bash(python sbatch/trial_results.py *)"]}}
FAKE_CLAUDE = r"""#!/bin/bash
# records its arguments and the wait timeout it inherits, then does what CLAUDE_DOES says
n=$(( $(ls "$CALLS" | wc -l) + 1 ))
{ printf '%s\n' "$@"; echo "WAIT_WAVE_TIMEOUT_SECONDS=$WAIT_WAVE_TIMEOUT_SECONDS"; } > "$CALLS/$n"
case "${CLAUDE_DOES:-}" in
  stop) touch logs/autoresearch.stop ;;
  deny)
    echo '{"type": "result", "subtype": "success", "total_cost_usd": 0.42,
      "permission_denials": [{"tool_name": "Bash", "tool_input": {"command": "scancel 4242"}}]}'
    touch logs/autoresearch.stop ;;
  collect) sed -i 's/\tsubmitted\t/\tCOMPLETED\t/' results.tsv ;;
  fail) exit 1 ;;
  untrusted)
    echo 'Warning: this workspace has not been trusted, project permission rules ignored' >&2
    echo '{"type": "result", "subtype": "success", "total_cost_usd": 0.01}' ;;
esac
"""


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A reference checkout reduced to the loop, trial_results.py, check_rules.py, a skill and its
    allow rule, program.md and results.tsv."""
    repo = tmp_path / "repo"
    (repo / "sbatch").mkdir(parents=True)
    for name in ("autoresearch_loop.sh", "trial_results.py", "check_rules.py"):
        shutil.copy(REPO / "sbatch" / name, repo / "sbatch" / name)
    (repo / ".claude" / "skills" / "demo").mkdir(parents=True)
    (repo / ".claude" / "skills" / "demo" / "SKILL.md").write_text(SKILL)
    (repo / ".claude" / "settings.json").write_text(json.dumps(RULES))
    (repo / "program.md").write_text("# Programme\n")
    (repo / "results.tsv").write_text(HEADER)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "claude").write_text(FAKE_CLAUDE)
    (bin_dir / "python").write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    for tool in bin_dir.iterdir():
        tool.chmod(0o755)
    (tmp_path / "calls").mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("CALLS", str(tmp_path / "calls"))
    monkeypatch.setenv("AUTORESEARCH_INTERVAL", "0")
    for name in (
        "AUTORESEARCH_UNTIL",
        "AUTORESEARCH_HOURS",
        "AUTORESEARCH_WAVE_HOURS",
        "AUTORESEARCH_MAX_CALLS",
        "AUTORESEARCH_PERMISSION_MODE",
        "WAIT_WAVE_TIMEOUT_SECONDS",
        "CLAUDE_DOES",
    ):
        monkeypatch.delenv(name, raising=False)
    return repo


def loop(repo: Path, **env: str) -> subprocess.CompletedProcess[str]:
    script = repo / "sbatch" / "autoresearch_loop.sh"
    return subprocess.run(
        ["bash", str(script)],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, **env},
    )


def calls(repo: Path) -> list[list[str]]:
    records = sorted((repo.parent / "calls").iterdir(), key=lambda p: int(p.name))
    return [p.read_text().splitlines() for p in records]


def test_one_call_per_wave_until_the_stop_file(checkout: Path) -> None:
    (checkout / "logs").mkdir()
    (checkout / "logs" / "autoresearch.stop").touch()  # left by an earlier run: removed at start
    result = loop(checkout, CLAUDE_DOES="stop")
    assert result.returncode == 0, result.stderr
    [args] = calls(checkout)
    assert args[0] == "-p" and "Lance ou reprends une vague autoresearch" in args[1]
    assert "ne pose aucune question" in args[1]
    assert args[2:] == [
        "--permission-mode",
        "dontAsk",
        "--max-budget-usd",
        "5",
        "--output-format",
        "json",
        "WAIT_WAVE_TIMEOUT_SECONDS=540",
    ]
    [log] = (checkout / "logs").glob("autoresearch_*.log")
    assert "stop file found" in log.read_text()
    assert (checkout / ".waves").is_dir()  # where the skill writes the states of a wave


def test_the_log_lists_the_denied_commands(checkout: Path) -> None:
    """dontAsk denies what no allow rule covers: the log names the missing rule's command."""
    result = loop(checkout, CLAUDE_DOES="deny")
    assert result.returncode == 0, result.stderr
    assert "result: success, 0.42 USD, 1 denied" in result.stdout
    assert 'denied Bash: {"command": "scancel 4242"}' in result.stdout


def test_an_untrusted_workspace_stops_the_loop_at_the_first_call(checkout: Path) -> None:
    """claude -p ignores the allow rules of an untrusted folder: dontAsk would deny everything."""
    result = loop(checkout, CLAUDE_DOES="untrusted")
    assert result.returncode == 1 and len(calls(checkout)) == 1
    assert "accept the trust dialog" in result.stderr
    [log] = (checkout / "logs").glob("autoresearch_*.log")
    assert "has not been trusted" in log.read_text()


def test_after_the_deadline_the_loop_only_collects_the_running_wave(checkout: Path) -> None:
    (checkout / "results.tsv").write_text(HEADER + SUBMITTED)
    result = loop(checkout, AUTORESEARCH_UNTIL="2000-01-01 00:00", CLAUDE_DOES="collect")
    assert result.returncode == 0, result.stderr
    [args] = calls(checkout)
    assert "sans en lancer de nouvelle" in args[1]
    assert "no time left for a wave before the deadline, no job pending" in result.stdout


def test_no_call_after_the_deadline_without_running_jobs(checkout: Path) -> None:
    result = loop(checkout, AUTORESEARCH_UNTIL="2000-01-01 00:00")
    assert result.returncode == 0 and calls(checkout) == []


def test_no_wave_starts_that_would_end_after_the_night(checkout: Path) -> None:
    """A 2 h night is shorter than a wave (5.5 h by default): nothing starts."""
    result = loop(checkout, AUTORESEARCH_HOURS="2")
    assert result.returncode == 0 and calls(checkout) == []
    assert "no time left for a wave" in result.stdout


def test_a_wave_starts_when_it_fits_in_the_night(checkout: Path) -> None:
    result = loop(checkout, AUTORESEARCH_HOURS="10", AUTORESEARCH_MAX_CALLS="1")
    assert result.returncode == 0, result.stderr
    [args] = calls(checkout)
    assert "Lance ou reprends une vague" in args[1]
    assert "night ends" in result.stdout and "last new wave at" in result.stdout


def test_late_in_the_night_the_loop_only_collects_the_running_wave(checkout: Path) -> None:
    """3 h left, a wave takes 5.5 h: the running wave is collected, no other one starts."""
    (checkout / "results.tsv").write_text(HEADER + SUBMITTED)
    result = loop(checkout, AUTORESEARCH_HOURS="3", CLAUDE_DOES="collect")
    assert result.returncode == 0, result.stderr
    [args] = calls(checkout)
    assert "sans en lancer de nouvelle" in args[1]


def test_the_wave_length_is_a_setting(checkout: Path) -> None:
    result = loop(
        checkout, AUTORESEARCH_HOURS="3", AUTORESEARCH_WAVE_HOURS="1.5", AUTORESEARCH_MAX_CALLS="1"
    )
    assert result.returncode == 0, result.stderr
    [args] = calls(checkout)
    assert "Lance ou reprends une vague" in args[1]


def test_the_earlier_of_until_and_hours_ends_the_night(checkout: Path) -> None:
    result = loop(checkout, AUTORESEARCH_HOURS="10", AUTORESEARCH_UNTIL="2000-01-01 00:00")
    assert result.returncode == 0 and calls(checkout) == []


def test_night_settings_must_be_hours(checkout: Path) -> None:
    for name in ("AUTORESEARCH_HOURS", "AUTORESEARCH_WAVE_HOURS"):
        refused = loop(checkout, **{name: "dix"})
        assert refused.returncode == 1 and f"{name}: not a number of hours" in refused.stderr
    assert calls(checkout) == []


def test_the_call_cap_ends_the_night(checkout: Path) -> None:
    result = loop(checkout, AUTORESEARCH_MAX_CALLS="2")
    assert result.returncode == 0 and len(calls(checkout)) == 2
    assert "AUTORESEARCH_MAX_CALLS=2" in result.stdout


def test_three_failed_calls_in_a_row_stop_the_loop(checkout: Path) -> None:
    result = loop(checkout, CLAUDE_DOES="fail")
    assert result.returncode == 1 and len(calls(checkout)) == 3
    assert "3 failed calls in a row" in result.stderr


def test_refuses_to_start_when_a_command_of_the_skills_has_no_rule(checkout: Path) -> None:
    skill = checkout / ".claude" / "skills" / "demo" / "SKILL.md"
    skill.write_text(SKILL.replace("```\n", "python sbatch/new.py run\n```\n"))
    refused = loop(checkout)
    assert refused.returncode == 1 and "missing allow rules" in refused.stderr
    assert "Bash(python sbatch/new.py *)" in refused.stderr
    assert calls(checkout) == []
    # outside dontAsk, a missing rule asks instead of denying: no check
    asked = loop(checkout, AUTORESEARCH_PERMISSION_MODE="acceptEdits", AUTORESEARCH_MAX_CALLS="1")
    assert asked.returncode == 0 and len(calls(checkout)) == 1


def test_refuses_to_start_without_program_or_with_bypass(checkout: Path) -> None:
    refused = loop(checkout, AUTORESEARCH_PERMISSION_MODE="bypassPermissions")
    assert refused.returncode == 1 and "bypassPermissions" in refused.stderr
    (checkout / "program.md").unlink()
    missing = loop(checkout)
    assert missing.returncode == 1 and "program.md missing" in missing.stderr
    assert calls(checkout) == []
