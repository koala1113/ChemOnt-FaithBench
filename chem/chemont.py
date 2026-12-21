"""ChemOnt 2.1 ontology (OBO) -> node names, parents and the class-level ancestor of any node.

ChemOnt is a tree (one is_a per term). Levels: Chemical entities (0) > kingdom (1) >
superclass (2) > class (3) > subclass (4) > ...
"""

import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Final

import paths

DEFAULT_OBO: Final = paths.CHEMONT_OBO
CLASS_LEVEL: Final = 3


@dataclass(frozen=True, slots=True)
class Term:
    id: str
    name: str
    parent: str | None  # parent term id
    definition: str


def _field(block: str, pattern: str) -> str | None:
    m = re.search(pattern, block, re.M)
    return m[1].strip() if m else None


@cache
def load(path: Path = DEFAULT_OBO) -> dict[str, Term]:
    """Terms keyed by name."""
    terms: dict[str, Term] = {}
    for block in path.read_text(encoding="utf-8").split("[Term]")[1:]:
        tid, name = _field(block, r"^id: (\S+)"), _field(block, r"^name: (.+)$")
        if tid is None or name is None:
            continue
        terms[name] = Term(
            id=tid,
            name=name,
            parent=_field(block, r"^is_a: (\S+)"),
            definition=_field(block, r'^def: "(.*?)"') or "",
        )
    return terms


@cache
def _by_id(path: Path = DEFAULT_OBO) -> dict[str, Term]:
    return {t.id: t for t in load(path).values()}


def lineage(name: str, path: Path = DEFAULT_OBO) -> list[str]:
    """Names from the root down to `name` (empty if unknown)."""
    terms, by_id = load(path), _by_id(path)
    t = terms.get(name)
    out: list[str] = []
    while t is not None:
        out.append(t.name)
        t = by_id.get(t.parent) if t.parent else None
    return out[::-1]


def class_of(name: str, path: Path = DEFAULT_OBO) -> str | None:
    """Class-level ancestor of a node (itself if it is a class); None above class level."""
    lin = lineage(name, path)
    return lin[CLASS_LEVEL] if len(lin) > CLASS_LEVEL else None
