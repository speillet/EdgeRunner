#!/usr/bin/env python3
"""Conventions du wiki EdgeRunner (bundle OKF v0.3) que le validateur OKF ne vérifie pas.

Types et dossiers des pages, champs x-ar-*, mesures citées, notes, liens, index et journal :

    uv run python .claude/skills/wiki-okf/scripts/check_wiki.py wiki

Une erreur par ligne (`chemin: message`), code de sortie 1 s'il y en a, 2 si le dossier n'est
pas un wiki. Dépend seulement de PyYAML.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from datetime import date, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import yaml

FOLDERS = {
    "Technique": "techniques",
    "Experiment": "experiments",
    "Finding": "findings",
    "Source": "sources",
}
DATA = "references"  # copies des metrics.json citées par les pages
CONFIDENCE = ("low", "medium", "high")
STATUS = ("draft", "stable", "deprecated")
TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})")
DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
FRONTMATTER = re.compile(r"---\n(.*?)\n---[ \t]*(?:\n|$)", re.DOTALL)
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]*)[^)]*\)")
FOOTNOTE = re.compile(r"\[\^([^\]\s]+)\]")
CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)
SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")

Error = Callable[[Path, str], None]


class _Loader(yaml.SafeLoader):
    """SafeLoader qui refuse les clés en double (OKF : un producteur n'en écrit jamais)."""


def _mapping(loader: _Loader, node: yaml.MappingNode, deep: bool = False) -> Any:
    keys = [loader.construct_object(key, deep=deep) for key, _ in node.value]
    duplicates = sorted({str(k) for k in keys if keys.count(k) > 1})
    if duplicates:
        raise yaml.constructor.ConstructorError(
            None, None, f"clé en double : {', '.join(duplicates)}", node.start_mark
        )
    return loader.construct_mapping(node, deep=deep)


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _split(text: str) -> tuple[Any, str]:
    """(en-tête YAML ou None, corps) ; ValueError si l'en-tête est illisible."""
    text = text.replace("\r\n", "\n")
    if not text.startswith("---\n"):
        return None, text
    match = FRONTMATTER.match(text)
    if not match:
        raise ValueError("en-tête YAML non fermé")
    try:
        meta = yaml.load(match.group(1), Loader=_Loader)  # _Loader dérive de SafeLoader
    except yaml.YAMLError as error:
        hint = " (valeur à mettre entre guillemets ?)" if "mapping values" in str(error) else ""
        raise ValueError(f"en-tête YAML illisible{hint} : {error}") from error
    if not isinstance(meta, dict):
        raise ValueError("l'en-tête YAML doit être un dictionnaire")
    return meta, text[match.end() :]


def _prose(body: str) -> str:
    """Corps sans le code, dont les crochets ne sont ni des liens ni des notes."""
    return CODE.sub("", body)


def _timestamp(value: Any) -> bool:
    """Date-heure RFC 3339 avec fuseau, écrite comme une chaîne."""
    if not isinstance(value, str) or not TIMESTAMP.fullmatch(value):
        return False
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def _resolve(root: Path, page: Path, target: str) -> Path | None:
    """Fichier visé par un lien ou une ressource, None pour une URL ou une ancre seule."""
    target = unquote(target.split("#", 1)[0].split("?", 1)[0])
    if not target or SCHEME.match(target):
        return None
    return root / target.lstrip("/") if target.startswith("/") else page.parent / target


def _links(root: Path, page: Path, body: str, error: Error) -> set[Path]:
    """Cibles des liens du corps, chacune vérifiée."""
    found = set()
    for raw in LINK.findall(_prose(body)):
        target = _resolve(root, page, raw)
        if target is None:
            continue
        target = target.resolve()
        if not target.is_relative_to(root):
            error(page, f"lien hors du wiki {raw!r} : utiliser une URL")
        elif not target.exists():
            error(page, f"lien cassé {raw!r}")
        else:
            found.add(target)
    return found


def _sources(root: Path, page: Path, meta: dict[str, Any], error: Error) -> tuple[set[str], bool]:
    """(id des sources, au moins une source dans references/)."""
    sources = meta.get("sources", [])
    if not isinstance(sources, list):
        error(page, "sources : liste attendue")
        return set(), False
    ids: list[str] = []
    cites_data = False
    for source in sources:
        resource = source.get("resource") if isinstance(source, dict) else None
        if not isinstance(resource, str) or not resource:
            error(page, "sources : chaque entrée a une resource (URL ou chemin du wiki)")
            continue
        if "id" in source:
            ids.append(str(source["id"]))
        target = _resolve(root, page, resource)
        if target is None:
            continue
        if not target.is_file():
            error(page, f"sources : fichier introuvable {resource!r}")
        elif target.resolve().parent == root / DATA:
            cites_data = True
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        error(page, f"sources : id en double {', '.join(duplicates)}")
    return set(ids), cites_data


def _concept(root: Path, page: Path, meta: Any, body: str, links: set[Path], error: Error) -> None:
    if meta is None:
        error(page, "page sans en-tête YAML : chaque page du wiki est un concept OKF")
        return
    kind = meta.get("type")
    if kind not in FOLDERS:
        error(page, f"type {kind!r} inconnu, attendu : {', '.join(FOLDERS)}")
        return
    if page.parent != root / FOLDERS[kind]:
        error(page, f"une page {kind} va dans {FOLDERS[kind]}/")
    for key in ("title", "description"):
        if not isinstance(meta.get(key), str) or not meta[key].strip():
            error(page, f"{key} : texte non vide attendu")
    tags = meta.get("tags")
    if not isinstance(tags, list) or not tags or not all(isinstance(t, str) for t in tags):
        error(page, "tags : liste de mots attendue, par exemple [perte, topologie]")
    generated = meta.get("generated") if isinstance(meta.get("generated"), dict) else {}
    if not isinstance(generated.get("by"), str) or not generated["by"].strip():
        error(page, "generated.by : auteur attendu, par exemple anthropic/claude-code")
    if not _timestamp(generated.get("at")):
        error(page, "generated.at : date-heure RFC 3339 avec fuseau, entre guillemets")
    verified = meta.get("verified")
    if verified is not None:
        for event in verified if isinstance(verified, list) else [verified]:
            if not (isinstance(event, dict) and isinstance(event.get("by"), str)):
                error(page, "verified : événements {by, at} attendus")
            elif not _timestamp(event.get("at")):
                error(page, "verified.at : même format que generated.at")

    status = meta.get("status", "stable")
    if status not in STATUS:
        error(page, f"status {status!r} inconnu, attendu : {', '.join(STATUS)}")
    superseded = meta.get("superseded_by")
    if superseded is not None:
        if status != "deprecated":
            error(page, "superseded_by n'a de sens qu'avec status: deprecated")
        target = _resolve(root, page, superseded) if isinstance(superseded, str) else None
        if target is None or not target.is_file():
            error(page, f"superseded_by : page introuvable {superseded!r}")

    if kind != "Source":
        trials = meta.get("x-ar-trials")
        if not isinstance(trials, int) or isinstance(trials, bool) or trials < 1:
            error(page, "x-ar-trials : nombre d'essais, entier >= 1")
    if kind in ("Technique", "Finding") and meta.get("x-ar-confidence") not in CONFIDENCE:
        error(page, f"x-ar-confidence : {', '.join(CONFIDENCE)}")
    delta = meta.get("x-ar-best-delta-graph-f1")
    if delta is not None and (
        isinstance(delta, bool) or not isinstance(delta, (int, float)) or not -1 <= delta <= 1
    ):
        error(page, "x-ar-best-delta-graph-f1 : écart au témoin à l'échelle de graph_f1 (-1 à 1)")

    ids, cites_data = _sources(root, page, meta, error)
    if kind == "Experiment" and not cites_data:
        error(page, f"une expérience cite ses mesures : une source dans {DATA}/")
    for label in sorted(set(FOOTNOTE.findall(_prose(body))) - ids):
        error(page, f"note [^{label}] sans source de même id")
    if kind in ("Technique", "Finding") and not any(
        t.parent == root / FOLDERS["Experiment"] for t in links
    ):
        error(page, "une technique ou un constat renvoie à au moins une expérience")


def _log(page: Path, meta: Any, body: str, error: Error) -> None:
    if meta is not None:
        error(page, "log.md est sans en-tête YAML")
    days: list[date] = []
    for line in body.splitlines():
        if line.startswith("## "):
            title = line[3:].strip()
            if not DAY.fullmatch(title):
                error(page, f"titre {title!r} : une date AAAA-MM-JJ par titre de niveau 2")
                continue
            days.append(date.fromisoformat(title))
    if any(a <= b for a, b in pairwise(days)):
        error(page, "dates à classer de la plus récente à la plus ancienne, sans doublon")


def check(root: Path) -> list[str]:
    """Erreurs du wiki `root`, triées, sous la forme `chemin: message`."""
    root = root.resolve()
    errors: set[tuple[str, str]] = set()

    def error(path: Path, message: str) -> None:
        errors.add((path.relative_to(root).as_posix(), message))

    listed: dict[Path, set[Path]] = {}  # dossier → cibles des liens de son index.md
    pages, data = [], []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if path.is_dir():
            if len(rel.parts) > 1:
                error(path, "pas de sous-dossier dans un dossier du wiki")
            elif rel.name not in (*FOLDERS.values(), DATA):
                error(path, f"dossier inconnu, attendu : {', '.join((*FOLDERS.values(), DATA))}")
            elif not (path / "index.md").is_file():
                error(path, "dossier sans index.md")
            continue
        if path.suffix != ".md":
            if rel.parts[0] == DATA:
                data.append(path)
                if path.suffix == ".json":
                    try:
                        json.loads(path.read_text(encoding="utf-8"))
                    except ValueError as exc:
                        error(path, f"JSON illisible : {exc}")
            continue
        try:
            meta, body = _split(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            error(path, str(exc))
            continue
        links = _links(root, path, body, error)
        if path.name == "index.md":
            listed[path.parent] = links
            if path.parent != root and meta is not None:
                error(path, "l'index.md d'un dossier est sans en-tête YAML")
            if path.parent == root and (meta is None or meta.get("okf_version") != "0.3"):
                error(path, 'l\'index racine déclare okf_version: "0.3" (entre guillemets)')
        elif path.name == "log.md":
            if path.parent != root:
                error(path, "un seul journal, à la racine du wiki")
            _log(path, meta, body, error)
        elif path.parent == root:
            error(path, "page à la racine : la ranger dans le dossier de son type")
        else:
            pages.append(path)
            _concept(root, path, meta, body, links, error)

    for path in pages + data:
        if path.resolve() not in listed.get(path.parent, set()):
            error(path, f"absente de {path.parent.name}/index.md")
    for target in [root / f / "index.md" for f in (*FOLDERS.values(), DATA)] + [root / "log.md"]:
        if target.is_file() and target not in listed.get(root, set()):
            error(target, "absent de l'index racine")
    return [f"{path}: {message}" for path, message in sorted(errors)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Conventions du wiki OKF d'EdgeRunner.")
    parser.add_argument(
        "root", nargs="?", type=Path, default=Path(__file__).resolve().parents[4] / "wiki"
    )
    args = parser.parse_args()
    if not (args.root / "index.md").is_file():
        parser.exit(2, f"{args.root} : pas de index.md, ce n'est pas un wiki\n")
    errors = check(args.root)
    print("\n".join(errors) if errors else f"{args.root} : conventions respectées")
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
