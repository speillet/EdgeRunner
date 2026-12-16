"""Conventions du wiki OKF (.claude/skills/wiki-okf/scripts/check_wiki.py) : un wiki minimal valide,
puis une seule règle enfreinte à la fois, et le wiki du dépôt."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / ".claude/skills/wiki-okf/scripts/check_wiki.py"
AT = '"2026-12-16T14:05:00+01:00"'

TECHNIQUE = f"""---
type: Technique
title: Perte clDice
description: Terme clDice ajouté à la perte du masque route.
tags: [perte, topologie]
generated: {{by: anthropic/claude-code, at: {AT}}}
sources:
  - id: measurements
    title: metrics.json du job 12345
    resource: ../references/12345.json
x-ar-trials: 1
x-ar-best-delta-graph-f1: 0.006
x-ar-confidence: low
---

# Essais

- [Vague 1, essai 2](../experiments/001-2-cldice.md) [^measurements]

[^measurements]: [metrics.json du job 12345](../references/12345.json)
"""

EXPERIMENT = f"""---
type: Experiment
title: "Vague 1, essai 2 : perte clDice"
description: Perte clDice à 0,5 sur la base de la vague 1.
tags: [perte, vague-001]
generated: {{by: anthropic/claude-code, at: {AT}}}
sources:
  - id: measurements
    title: metrics.json du job 12345
    resource: ../references/12345.json
x-ar-trials: 1
---

# Résultat

Graph F1 de 0,5. [^measurements] [Perte clDice](../techniques/cldice.md)

[^measurements]: [metrics.json du job 12345](../references/12345.json)
"""

WIKI = {
    "index.md": '---\nokf_version: "0.3"\ntitle: Test\ndescription: Wiki de test.\n---\n\n'
    "- [Techniques](techniques/index.md)\n- [Expériences](experiments/index.md)\n"
    "- [Mesures](references/index.md)\n- [Journal](log.md)\n",
    "log.md": "# Journal\n\n## 2026-12-16\n\n- Vague 2.\n\n## 2026-12-15\n\n- Vague 1.\n",
    "techniques/index.md": "# Techniques\n\n- [Perte clDice](cldice.md)\n",
    "techniques/cldice.md": TECHNIQUE,
    "experiments/index.md": "# Expériences\n\n- [Vague 1, essai 2](001-2-cldice.md)\n",
    "experiments/001-2-cldice.md": EXPERIMENT,
    "references/index.md": "# Mesures\n\n- [Job 12345](12345.json)\n",
    "references/12345.json": '{"graph_f1": 0.5}\n',
}


def check(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(root)], capture_output=True, text=True, check=False
    )


def write(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


def test_minimal_wiki_passes(tmp_path: Path) -> None:
    result = check(write(tmp_path, WIKI))
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    ("name", "old", "new", "expected"),
    [
        ("techniques/index.md", "- [Perte clDice](cldice.md)\n", "", "absente de techniques/"),
        ("experiments/001-2-cldice.md", "../techniques/cldice.md", "../techniques/x.md", "cassé"),
        ("techniques/cldice.md", "md) [^measurements]", "md) [^mesures]", "note [^mesures]"),
        ("techniques/cldice.md", "type: Technique", "type: Finding", "va dans findings/"),
        ("techniques/cldice.md", "type: Technique", "type: Idea", "type 'Idea' inconnu"),
        ("techniques/cldice.md", "x-ar-confidence: low\n", "", "x-ar-confidence"),
        ("techniques/cldice.md", "x-ar-trials: 1\n", "x-ar-trials: 1\nx-ar-trials: 2\n", "double"),
        ("techniques/cldice.md", "0.006", "6", "x-ar-best-delta-graph-f1"),
        ("techniques/cldice.md", "+01:00", "", "generated.at"),
        ("techniques/cldice.md", "tags: [", "superseded_by: cldice.md\ntags: [", "deprecated"),
        ("techniques/cldice.md", "../experiments/001-2-cldice.md", "cldice.md", "expérience"),
        (
            "experiments/001-2-cldice.md",
            "../references/12345.json\nx",
            "https://x.org\nx",
            "references/",
        ),
        (
            "experiments/001-2-cldice.md",
            "(../techniques/cldice.md)",
            "(../../README.md)",
            "hors du",
        ),
        ("techniques/index.md", "# Techniques", "---\ntitle: T\n---\n# Techniques", "sans en-tête"),
        ("log.md", "## 2026-12-15", "## 2026-12-17", "plus récente"),
        ("log.md", "## 2026-12-15", "## Vague 1", "AAAA-MM-JJ"),
        ("references/index.md", "- [Job 12345](12345.json)\n", "", "absente de references/"),
        ("index.md", "- [Journal](log.md)\n", "", "absent de l'index racine"),
        ("index.md", '"0.3"', "0.3", "okf_version"),
        # French spacing before a colon breaks an unquoted YAML value
        (
            "experiments/001-2-cldice.md",
            '"Vague 1, essai 2 : perte clDice"',
            "Vague 1 : x",
            "guillemets",
        ),
    ],
)
def test_each_rule_is_enforced(
    tmp_path: Path, name: str, old: str, new: str, expected: str
) -> None:
    assert old in WIKI[name]
    result = check(write(tmp_path, {**WIKI, name: WIKI[name].replace(old, new, 1)}))
    assert result.returncode == 1 and expected in result.stdout, result.stdout


def test_a_page_at_the_root_or_in_an_unknown_folder_is_refused(tmp_path: Path) -> None:
    root = write(tmp_path, {**WIKI, "notes.md": TECHNIQUE, "brouillons/index.md": "# B\n"})
    result = check(root)
    assert "notes.md: page à la racine" in result.stdout
    assert "brouillons: dossier inconnu" in result.stdout


def fill(template: Path) -> str:
    """A skill template with sample values: job 12345, control 12340, wave 001, trial 2."""
    text = template.read_text(encoding="utf-8")
    for old, new in {
        "<date -Iseconds>": AT.strip('"'),
        "<job_id_témoin>": "12340",
        "<job_id>": "12345",
        "<NNN>": "001",
        "<k>": "2",
        "<slug>": "cldice",
        "<URL de la publication, avec sa version arXiv>": "https://arxiv.org/abs/2403.16051v1",
        "(<URL de la publication>)": "(https://arxiv.org/abs/2403.16051v1)",
    }.items():
        text = text.replace(old, new)
    text = re.sub(r"^x-ar-trials: <.*>$", "x-ar-trials: 2", text, flags=re.M)
    text = re.sub(
        r"^x-ar-best-delta-graph-f1: <.*>$", "x-ar-best-delta-graph-f1: 0.006", text, flags=re.M
    )
    text = re.sub(r"^x-ar-confidence: <.*>$", "x-ar-confidence: medium", text, flags=re.M)
    return re.sub(r"<[^<>\n]*>", "texte", text)


def test_filled_templates_follow_the_conventions(tmp_path: Path) -> None:
    """The skill templates and the checker describe the same pages."""
    templates = SCRIPT.parents[1] / "templates"
    root = write(
        tmp_path,
        {
            **WIKI,
            "index.md": WIKI["index.md"]
            + "- [Constats](findings/index.md)\n- [Sources](sources/index.md)\n",
            "techniques/cldice.md": fill(templates / "technique.md"),
            "experiments/001-2-cldice.md": fill(templates / "experiment.md"),
            "findings/index.md": "# Constats\n\n- [Constat](cldice.md)\n",
            "findings/cldice.md": fill(templates / "finding.md"),
            "sources/index.md": "# Sources\n\n- [SAM-Road](sam-road.md)\n",
            "sources/sam-road.md": fill(templates / "source.md"),
            "references/index.md": WIKI["references/index.md"] + "- [Job 12340](12340.json)\n",
            "references/12340.json": '{"graph_f1": 0.494}\n',
        },
    )
    result = check(root)
    assert result.returncode == 0, result.stdout


@pytest.mark.skipif(not (REPO / "wiki/index.md").is_file(), reason="pas de wiki dans ce checkout")
def test_repository_wiki_follows_the_conventions() -> None:
    result = check(REPO / "wiki")
    assert result.returncode == 0, result.stdout
