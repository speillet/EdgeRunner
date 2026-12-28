#!/usr/bin/env python3
"""Commands of the skills that the allow rules of the project settings do not cover.

    python sbatch/check_rules.py        exit 1 with the rules to add, when some are missing

In dontAsk mode, the one of sbatch/autoresearch_loop.sh, Claude Code denies without asking a
command that no allow rule covers: the skill notes the refusal and stops, and the night is lost.
This reads the commands of the ```bash blocks of .claude/skills/*/SKILL.md, splits them on &&,
||, ; and |, and checks each against the Bash rules of .claude/settings.json and
.claude/settings.local.json (a deny rule wins), and each output redirection against their Edit
rules. A rule's * matches any text, and so does a placeholder of the skills (<NNN>, $DS...).
sbatch/claude.sh loop and the loop run it before their first call.
"""

from __future__ import annotations

import json
import re
import shlex
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[1]
SETTINGS = (REPO / ".claude" / "settings.json", REPO / ".claude" / "settings.local.json")
SKILLS = REPO / ".claude" / "skills"
HOLE = "@@"  # stands for a placeholder of the skills once parsed
SEPARATORS = {"&&", "||", ";", "|"}
REDIRECTS = {">", ">>", "&>", "&>>"}


class Rules(NamedTuple):
    allow: list[str]
    deny: list[str]


class Gap(NamedTuple):
    rule: str  # the rule to add, or the reason the command cannot run
    skill: str
    command: str  # as the skill writes it


def load_rules(paths: Iterable[Path] = SETTINGS) -> Rules:
    allow: list[str] = []
    deny: list[str] = []
    for path in paths:
        if path.is_file():
            permissions = json.loads(path.read_text()).get("permissions", {})
            allow += permissions.get("allow", [])
            deny += permissions.get("deny", [])
    return Rules(allow, deny)


def skill_commands(skills: Path = SKILLS) -> Iterator[tuple[str, str]]:
    """(skill, command line) for each line of the ```bash blocks of the skills."""
    for path in sorted(skills.glob("*/SKILL.md")):
        for block in re.findall(r"```bash\n(.*?)```", path.read_text(), re.S):
            for line in block.splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    yield path.parent.name, line


def _pattern(text: str, any_char: str) -> re.Pattern[str]:
    return re.compile("".join(any_char if c == "*" else re.escape(c) for c in text))


def _bash(rule: str) -> re.Pattern[str] | None:
    """The command pattern of a Bash(...) rule; Bash(cmd:*) is the older prefix form."""
    found = re.fullmatch(r"Bash\((.*)\)", rule)
    if not found:
        return None
    text = found.group(1)
    if text.endswith(":*"):
        text = text[:-2] + " *"
    if text.endswith(" *"):  # `ls *` covers a bare `ls` too
        return re.compile(f"(?:{_pattern(text[:-2], '.*').pattern})(?: .*)?")
    return _pattern(text, ".*")


def _edit(rule: str) -> re.Pattern[str] | None:
    """The path pattern of an Edit(/...) rule, from the root of the checkout."""
    found = re.fullmatch(r"Edit\(/(.*)\)", rule)
    if not found:
        return None
    return re.compile(
        "".join(
            ".*" if part == "**" else "[^/]*" if part == "*" else re.escape(part)
            for part in re.split(r"(\*\*|\*)", found.group(1))
        )
    )


def _covered(text: str, rules: Iterable[str], parse) -> bool:  # noqa: ANN001
    return any((pattern := parse(rule)) and pattern.fullmatch(text) for rule in rules)


def _parts(command: str) -> tuple[list[list[str]], list[str]]:
    """The simple commands of a line, as tokens, and the files it redirects output to."""
    text = re.sub(r"<[^<>\s][^<>]*>", HOLE, command)
    lexer = shlex.shlex(text, posix=True, punctuation_chars="|&;<>")
    lexer.whitespace_split = True
    commands: list[list[str]] = [[]]
    targets: list[str] = []
    tokens = list(lexer)
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token in SEPARATORS:
            commands.append([])
        elif token in REDIRECTS and i + 1 < len(tokens):
            targets.append(tokens[i + 1])
            i += 1
        elif token == ">&":  # 2>&1: no file
            i += 1
        else:
            commands[-1].append(token)
        i += 1
    return [c for c in commands if c], targets


def _suggest(tokens: list[str]) -> str:
    """A rule in the style of the project's: the script, or the words before a placeholder."""
    if len(tokens) > 1 and tokens[0] in ("python", "bash") and tokens[1].endswith((".py", ".sh")):
        return f"Bash({tokens[0]} {tokens[1]} *)"
    words: list[str] = []
    for token in tokens:
        if HOLE in token or "$" in token:
            prefix = re.split(rf"{HOLE}|\$", token)[0]
            return f"Bash({' '.join([*words, prefix + '*'])})"
        words.append(token)
    return f"Bash({' '.join(words)})"


def gaps(rules: Rules, commands: Iterable[tuple[str, str]]) -> list[Gap]:
    found: list[Gap] = []
    for skill, line in commands:
        try:
            parts, targets = _parts(line)
        except ValueError as error:
            found.append(Gap(f"unreadable command ({error})", skill, line))
            continue
        for tokens in parts:
            text = " ".join(tokens)
            if _covered(text, rules.deny, _bash):
                found.append(Gap("denied by a deny rule", skill, line))
            elif not _covered(text, rules.allow, _bash):
                found.append(Gap(_suggest(tokens), skill, line))
        for target in targets:
            path = target.removeprefix("./")
            shown = target.replace(HOLE, "*")
            if path.startswith(("/", "$", "~")) or ".." in Path(path).parts:
                found.append(Gap(f"redirection outside the checkout: {shown}", skill, line))
            elif _covered(path, rules.deny, _edit) or not _covered(path, rules.allow, _edit):
                found.append(Gap(f"Edit(/{path.replace(HOLE, '*')})", skill, line))
    return found


def main() -> None:
    found = gaps(load_rules(), skill_commands())
    if not found:
        print("rules: every command of the skills is allowed")
        return
    print(
        "rules: dontAsk would deny these commands of the skills; add to the allow rules of"
        " .claude/settings.json:",
        file=sys.stderr,
    )
    for gap in found:
        print(f"  {gap.rule}    ({gap.skill}: {gap.command})", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
