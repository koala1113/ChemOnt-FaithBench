"""Prompts for the six conditions of the 2x3 design (paper §5.2).

    input \\ paradigm   prompt-only   tool-informed (static report)   agent loop (tools)
    SMILES only         G1            G2                              G3
    SMILES + IUPAC      G4            G5                              G6

The system message (task, closed superclass->class tree, 35-term FG vocabulary, output
schema) is byte-identical in all six conditions; the conditions differ only in the user
message (input representation, static report) and in whether tools are offered. Keeping the
system message identical also lets the API's prefix cache serve it.
"""

from dataclasses import dataclass
from typing import Final, Literal

from chem import fg_vocab, tools
from llm import schema

PROMPT_VERSION: Final = "p2"

type Paradigm = Literal["prompt", "static", "agent"]


@dataclass(frozen=True, slots=True)
class Condition:
    name: str
    iupac: bool
    paradigm: Paradigm


CONDITIONS: Final[dict[str, Condition]] = {
    c.name: c
    for c in (
        Condition("G1", False, "prompt"),
        Condition("G2", False, "static"),
        Condition("G3", False, "agent"),
        Condition("G4", True, "prompt"),
        Condition("G5", True, "static"),
        Condition("G6", True, "agent"),
    )
}

MAX_TURNS: Final = 6  # agent: model turns that may call tools; then a forced stop


def _tree() -> str:
    lines = []
    for sup, classes in schema.CLASSES_OF.items():
        lines.append(f"- {sup}")
        lines.extend(f"    - {c}" for c in classes)
    return "\n".join(lines)


def _vocabulary() -> str:
    return "\n".join(f"- {f.name}: {f.definition}" for f in fg_vocab.VOCAB)


SYSTEM: Final[str] = f"""You are an expert organic chemist. Classify a small molecule in the \
ChemOnt chemical taxonomy (as used by ClassyFire) and describe its structure.

Tasks
1. Structural state of the molecule:
   - functional_groups: every functional group from the vocabulary below that is present \
in the molecule (names exactly as listed; an empty list if none applies).
   - has_aromatic_ring: true if the molecule contains at least one aromatic ring.
   - has_heterocycle: true if the molecule contains at least one ring with a non-carbon ring \
atom (aromatic or not).
2. Assign exactly one superclass and exactly one class from the closed list below; the class \
must be listed under the chosen superclass. Choose the class ClassyFire would assign as the \
molecule's class.

Closed list (superclass -> classes)
{_tree()}

Functional-group vocabulary (35 terms; each atom belongs to at most one group, the more \
specific group takes precedence)
{_vocabulary()}

Output
Reply with a single JSON object and nothing else, in this format:
{schema.EXAMPLE}
Keep "reasoning" short (at most 3 sentences) and base it on the molecular structure."""

_STATIC_INTRO: Final = "The following report was computed with RDKit for this molecule:"
_AGENT_INTRO: Final = (
    "You can call the RDKit tools provided to analyse the molecule. "
    f"You have at most {MAX_TURNS} rounds of tool calls; then reply with the JSON object."
)
FORCED_STOP: Final = (
    "The tool budget is used up. Do not call any more tools; reply now with the JSON object."
)


def user_message(cond: Condition, smiles: str, iupac: str) -> str:
    parts = [f"SMILES: {smiles}"]
    if cond.iupac:
        parts.append(f"IUPAC name: {iupac}")
    if cond.paradigm == "static":
        parts += ["", _STATIC_INTRO, tools.static_report(smiles)]
    elif cond.paradigm == "agent":
        parts += ["", _AGENT_INTRO]
    parts += ["", "Return the JSON object."]
    return "\n".join(parts)


def repair_message(error: str) -> str:
    return f"{error}\nReply again with only the corrected JSON object in the required format."


def messages(cond: Condition, smiles: str, iupac: str) -> list[dict[str, object]]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_message(cond, smiles, iupac)},
    ]
