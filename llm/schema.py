"""Output schema of every LLM condition (paper §5.2): closed enums, Pydantic model, parsing.

The superclass of each closed-set class comes from the ChemOnt hierarchy (identical to the
COCONUT labels of the benchmark).
"""

import json
import re
from enum import StrEnum
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from chem import chemont
from chem.closed_set import CLOSED_CLASSES
from chem.fg_vocab import FG_NAMES

SUPERCLASS_OF: Final[dict[str, str]] = {c: chemont.lineage(c)[2] for c in CLOSED_CLASSES}
SUPERCLASSES: Final[tuple[str, ...]] = tuple(dict.fromkeys(SUPERCLASS_OF.values()))
CLASSES_OF: Final[dict[str, tuple[str, ...]]] = {
    s: tuple(c for c in CLOSED_CLASSES if SUPERCLASS_OF[c] == s) for s in SUPERCLASSES
}

FunctionalGroup = StrEnum("FunctionalGroup", [(n, n) for n in FG_NAMES])
Superclass = StrEnum("Superclass", [(s, s) for s in SUPERCLASSES])
ChemClass = StrEnum("ChemClass", [(c, c) for c in CLOSED_CLASSES])


class StructuralState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    functional_groups: list[FunctionalGroup]  # type: ignore[valid-type]
    has_aromatic_ring: bool
    has_heterocycle: bool

    @field_validator("functional_groups")
    @classmethod
    def _dedupe(cls, v: list[StrEnum]) -> list[StrEnum]:
        return list(dict.fromkeys(v))


class Answer(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    structural_state: StructuralState
    superclass: Superclass  # type: ignore[valid-type]
    chem_class: ChemClass = Field(alias="class")  # type: ignore[valid-type]
    reasoning: str

    def as_record(self) -> dict[str, object]:
        """Flat dict of plain strings for the results tables."""
        return {
            "functional_groups": sorted(str(f) for f in self.structural_state.functional_groups),
            "has_aromatic_ring": self.structural_state.has_aromatic_ring,
            "has_heterocycle": self.structural_state.has_heterocycle,
            "superclass": str(self.superclass),
            "class": str(self.chem_class),
            "reasoning": self.reasoning,
        }


EXAMPLE: Final[str] = json.dumps(
    {
        "structural_state": {
            "functional_groups": ["<one of the 35 functional-group names>", "..."],
            "has_aromatic_ring": True,
            "has_heterocycle": False,
        },
        "superclass": "<one superclass name from the list>",
        "class": "<one class name listed under that superclass>",
        "reasoning": "<short justification based on the structure>",
    },
    indent=2,
)

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def _json_candidate(text: str) -> str:
    """The JSON object in a reply: fenced block if any, else first '{' to last '}'."""
    m = _FENCE.search(text)
    if m:
        text = m[1]
    i, j = text.find("{"), text.rfind("}")
    return text[i : j + 1] if 0 <= i < j else text


def parse_answer(text: str | None) -> tuple[Answer | None, str | None]:
    """(answer, None) on success, (None, error message for the repair prompt) on failure."""
    if not text or not text.strip():
        return None, "The reply was empty. Return only the JSON object."
    try:
        data = json.loads(_json_candidate(text))
    except json.JSONDecodeError as e:
        return None, f"The reply is not valid JSON ({e.msg} at position {e.pos})."
    try:
        return Answer.model_validate(data), None
    except ValidationError as e:
        msgs = [f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()[:8]]
        return None, "The JSON does not match the schema: " + "; ".join(msgs)
