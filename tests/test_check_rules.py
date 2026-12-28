"""sbatch/check_rules.py: the commands of the skills against the allow rules of the project."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from sbatch.check_rules import Rules, gaps, load_rules, skill_commands

REPO = Path(__file__).resolve().parents[1]
ALLOW = [
    "Bash(git worktree *)",
    "Bash(git -C .worktrees/* commit *)",
    "Bash(sbatch/check_frozen.sh *)",
    "Bash(sbatch/wait_wave.sh *)",
    "Bash(python sbatch/trial_results.py *)",
    "Bash(git merge --ff-only *)",
    "Bash(scancel:*)",
    "Edit(/.waves/**)",
]
RULES = Rules(ALLOW, ["Bash(git push *)", "Edit(/frozen.txt)"])


def check(*commands: str, rules: Rules = RULES) -> list[tuple[str, str]]:
    return [(gap.rule, gap.command) for gap in gaps(rules, [("skill", c) for c in commands])]


def test_allowed_commands_pass() -> None:
    assert (
        check(
            "git worktree add .worktrees/ar-<NNN>-<k> -b ar/<NNN>-<k> <base>",
            'git -C .worktrees/ar-<NNN>-<k> commit -m "<hypothèse en une phrase>"',
            "python sbatch/trial_results.py pending",
            "sbatch/check_frozen.sh <commit> <base> && git merge --ff-only ar/<NNN>-<k>",
            "sbatch/wait_wave.sh <id> <id> ... > .waves/<NNN>.tsv",
            "scancel <id>",  # the older prefix form, Bash(scancel:*)
        )
        == []
    )


def test_a_command_without_rule_gets_one_in_the_style_of_the_project() -> None:
    assert check(
        "python sbatch/check_protocol.py config .worktrees/ar-<NNN>-<k>/configs/x.yaml"
    ) == [
        (
            "Bash(python sbatch/check_protocol.py *)",
            "python sbatch/check_protocol.py config .worktrees/ar-<NNN>-<k>/configs/x.yaml",
        )
    ]
    assert check("git status")[0][0] == "Bash(git status)"


def test_each_command_of_a_line_needs_its_rule() -> None:
    line = "sbatch/check_frozen.sh <commit> <base> && git merge --no-ff --no-edit ar/<PPP>-<j>"
    assert check(line) == [("Bash(git merge --no-ff --no-edit ar/*)", line)]
    assert [rule for rule, _ in check("git worktree list | git log -1")] == ["Bash(git log -1)"]


def test_a_redirection_needs_an_edit_rule_inside_the_checkout() -> None:
    assert check("sbatch/wait_wave.sh 1 > logs/wave.tsv") == [
        ("Edit(/logs/wave.tsv)", "sbatch/wait_wave.sh 1 > logs/wave.tsv")
    ]
    (gap,) = check("sbatch/wait_wave.sh 1 > $DS/waves/<NNN>.tsv")
    assert gap[0] == "redirection outside the checkout: $DS/waves/*.tsv"
    assert check(
        "sbatch/wait_wave.sh 1 > frozen.txt", rules=Rules([*ALLOW, "Edit(/**)"], RULES.deny)
    )


def test_a_deny_rule_wins() -> None:
    rules = Rules([*ALLOW, "Bash(git *)"], RULES.deny)
    assert check("git push origin research", rules=rules) == [
        ("denied by a deny rule", "git push origin research")
    ]


def test_an_unreadable_command_is_reported() -> None:
    (gap,) = check('git commit -m "vague')
    assert gap[0].startswith("unreadable command")


def test_commands_come_from_the_bash_blocks_only(tmp_path: Path) -> None:
    skill = tmp_path / "demo" / "SKILL.md"
    skill.parent.mkdir()
    skill.write_text(
        "Run `git push` never.\n\n```bash\n# a comment\ngit worktree list\n\n```\n\n"
        "```python\nprint('not a command')\n```\n"
    )
    assert list(skill_commands(tmp_path)) == [("demo", "git worktree list")]


def test_rules_come_from_the_project_settings(tmp_path: Path) -> None:
    shared, local = tmp_path / "settings.json", tmp_path / "settings.local.json"
    shared.write_text(json.dumps({"permissions": {"allow": ["Bash(a *)"], "deny": ["Edit(/x)"]}}))
    assert load_rules([shared, local]) == Rules(["Bash(a *)"], ["Edit(/x)"])
    local.write_text(json.dumps({"permissions": {"allow": ["Bash(b *)"]}}))
    assert load_rules([shared, local]).allow == ["Bash(a *)", "Bash(b *)"]


def test_every_command_of_the_skills_can_be_read() -> None:
    commands = list(skill_commands())
    assert len(commands) > 10
    unreadable = [gap for gap in gaps(load_rules(), commands) if "unreadable" in gap.rule]
    assert unreadable == []


@pytest.mark.parametrize("missing", [False, True])
def test_command_line(tmp_path: Path, missing: bool) -> None:
    repo = tmp_path / "repo"
    (repo / "sbatch").mkdir(parents=True)
    shutil.copy(REPO / "sbatch" / "check_rules.py", repo / "sbatch")
    (repo / ".claude" / "skills" / "demo").mkdir(parents=True)
    (repo / ".claude" / "skills" / "demo" / "SKILL.md").write_text(
        "```bash\ngit worktree list\npython sbatch/new.py run\n```\n"
    )
    allow = ["Bash(git worktree *)"] + ([] if missing else ["Bash(python sbatch/new.py *)"])
    (repo / ".claude" / "settings.json").write_text(json.dumps({"permissions": {"allow": allow}}))
    result = subprocess.run(
        [sys.executable, str(repo / "sbatch" / "check_rules.py")], capture_output=True, text=True
    )
    if missing:
        assert result.returncode == 1
        assert "  Bash(python sbatch/new.py *)    (demo: python sbatch/new.py run)" in result.stderr
    else:
        assert result.returncode == 0 and "every command of the skills is allowed" in result.stdout
