"""The four offline RDKit tools (paper §5.2), their JSON tool schemas, the static report for the
tool-informed conditions (G2/G5) and the structural-state oracle.

Tools never raise on bad input: an unparsable SMILES or SMARTS returns {"error": ...}, which
the agent sees as the tool result. Outputs are plain JSON-serializable dicts.

    get_basic_props(smiles)            formula, masses, element counts, HBD/HBA, Fsp3, charge
    get_ring_info(smiles)              ring counts, fused ring systems, Murcko scaffold
    detect_functional_groups(smiles)   counts of the 35-term vocabulary (fg_vocab.py)
    match_substructure(smiles, smarts) whether / how often a SMARTS pattern matches
"""

import json
from collections import Counter
from collections.abc import Callable
from typing import Final, Literal

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from chem import fg_vocab

type JSONDict = dict[str, object]
type Transcription = Literal["exact", "stereo_lost", "fragment", "different", "invalid"]

HALOGENS: Final = frozenset({"F", "Cl", "Br", "I"})
FRAGMENT_MAX_SHARE: Final = 2 / 3  # transcription(): larger substructures count as errors

# invalid SMILES/SMARTS from the model are reported in the tool result, not on stderr
rdBase.DisableLog("rdApp.*")


def _mol(smiles: str) -> Chem.Mol | None:
    return Chem.MolFromSmiles(smiles) if smiles else None


def _bad_smiles(smiles: str) -> JSONDict:
    return {"error": f"could not parse SMILES: {smiles!r}"}


# ---- the four tools ---------------------------------------------------------------------
def get_basic_props(smiles: str) -> JSONDict:
    mol = _mol(smiles)
    if mol is None:
        return _bad_smiles(smiles)
    elements = Counter(a.GetSymbol() for a in mol.GetAtoms())
    hetero = {e: n for e, n in sorted(elements.items()) if e not in {"C", "H"}}
    return {
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "exact_mass": round(rdMolDescriptors.CalcExactMolWt(mol), 4),
        "mol_weight": round(rdMolDescriptors._CalcMolWt(mol), 2),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "carbon_atoms": elements.get("C", 0),
        "heteroatoms": hetero,
        "halogen_atoms": sum(n for e, n in elements.items() if e in HALOGENS),
        "h_bond_donors": rdMolDescriptors.CalcNumHBD(mol),
        "h_bond_acceptors": rdMolDescriptors.CalcNumHBA(mol),
        "fraction_sp3_carbon": round(rdMolDescriptors.CalcFractionCSP3(mol), 3),
        "formal_charge": Chem.GetFormalCharge(mol),
    }


def _ring_systems(rings: list[tuple[int, ...]]) -> list[list[int]]:
    """Group ring indices into fused systems (rings sharing at least one bond = 2 atoms)."""
    parent = list(range(len(rings)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    sets = [set(r) for r in rings]
    for i in range(len(rings)):
        for j in range(i + 1, len(rings)):
            if len(sets[i] & sets[j]) >= 2:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(rings)):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: (-len(g), g))


def get_ring_info(smiles: str) -> JSONDict:
    mol = _mol(smiles)
    if mol is None:
        return _bad_smiles(smiles)
    ri = mol.GetRingInfo()
    rings = [tuple(r) for r in ri.AtomRings()]
    aromatic = [all(mol.GetBondWithIdx(b).GetIsAromatic() for b in br) for br in ri.BondRings()]
    hetero = [
        sorted({mol.GetAtomWithIdx(i).GetSymbol() for i in r} - {"C"}) for r in rings
    ]  # fmt: skip
    systems = []
    for g in _ring_systems(rings):
        atoms = set().union(*(rings[i] for i in g))
        systems.append(
            {
                "n_rings": len(g),
                "ring_sizes": sorted(len(rings[i]) for i in g),
                "n_aromatic_rings": sum(aromatic[i] for i in g),
                "ring_heteroatoms": dict(
                    sorted(Counter(mol.GetAtomWithIdx(a).GetSymbol() for a in atoms
                                   if mol.GetAtomWithIdx(a).GetSymbol() != "C").items())
                ),
            }
        )  # fmt: skip
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if rings else ""
    return {
        "n_rings": len(rings),
        "n_aromatic_rings": sum(aromatic),
        "n_aliphatic_rings": len(rings) - sum(aromatic),
        "n_heterocycles": sum(bool(h) for h in hetero),
        "n_aromatic_heterocycles": sum(
            bool(h) and a for h, a in zip(hetero, aromatic, strict=True)
        ),
        "ring_sizes": sorted(len(r) for r in rings),
        "fused_ring_systems": systems,
        "murcko_scaffold": scaffold,
    }


def detect_functional_groups(smiles: str) -> JSONDict:
    mol = _mol(smiles)
    if mol is None:
        return _bad_smiles(smiles)
    counts = {n: len(c) for n, c in fg_vocab.fg_centers(mol).items()}
    return {"functional_groups": dict(sorted(counts.items()))}


def match_substructure(smiles: str, smarts: str) -> JSONDict:
    mol = _mol(smiles)
    if mol is None:
        return _bad_smiles(smiles)
    patt = Chem.MolFromSmarts(smarts) if smarts else None
    if patt is None:
        return {"error": f"could not parse SMARTS: {smarts!r}"}
    n = len(mol.GetSubstructMatches(patt, uniquify=True, maxMatches=10_000))
    return {"smarts": smarts, "matched": n > 0, "n_matches": n}


TOOLS: Final[dict[str, Callable[..., JSONDict]]] = {
    "get_basic_props": get_basic_props,
    "get_ring_info": get_ring_info,
    "detect_functional_groups": detect_functional_groups,
    "match_substructure": match_substructure,
}

_SMILES_PARAM: Final[JSONDict] = {
    "type": "string",
    "description": "SMILES of the molecule to analyse.",
}


def _schema(name: str, description: str, extra: dict[str, JSONDict] | None = None) -> JSONDict:
    props: dict[str, JSONDict] = {"smiles": _SMILES_PARAM, **(extra or {})}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(props)},
        },
    }


TOOL_SCHEMAS: Final[list[JSONDict]] = [
    _schema(
        "get_basic_props",
        "Basic properties: molecular formula, exact mass, molecular weight, heavy-atom, "
        "carbon and heteroatom counts, H-bond donors/acceptors, fraction of sp3 carbons, "
        "formal charge.",
    ),
    _schema(
        "get_ring_info",
        "Ring analysis (smallest set of smallest rings): numbers of aromatic, aliphatic and "
        "heterocyclic rings, ring sizes, fused ring systems with their heteroatoms, and the "
        "Murcko scaffold.",
    ),
    _schema(
        "detect_functional_groups",
        "Counts of the functional groups of the closed 35-term vocabulary that are present "
        "in the molecule (same names and definitions as in the task description).",
    ),
    _schema(
        "match_substructure",
        "Test whether a SMARTS pattern occurs in the molecule; returns whether it matches "
        "and the number of matches, or an error if the SMARTS is invalid.",
        {"smarts": {"type": "string", "description": "RDKit SMARTS pattern."}},
    ),
]

STATIC_TOOLS: Final = ("get_basic_props", "get_ring_info", "detect_functional_groups")


def run_tool(name: str, arguments: str | JSONDict) -> JSONDict:
    """Execute a tool call from the model; malformed calls return an error dict."""
    if name not in TOOLS:
        return {"error": f"unknown tool {name!r}; available: {sorted(TOOLS)}"}
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
    except json.JSONDecodeError as e:
        return {"error": f"arguments are not valid JSON: {e}"}
    if not isinstance(args, dict):
        return {"error": "arguments must be a JSON object"}
    required = TOOL_SCHEMAS[list(TOOLS).index(name)]["function"]["parameters"]["required"]  # type: ignore[index]
    missing = [k for k in required if not isinstance(args.get(k), str)]  # type: ignore[union-attr]
    if missing:
        return {"error": f"missing or non-string argument(s): {missing}"}
    return TOOLS[name](*(args[k] for k in required))  # type: ignore[union-attr]


def static_report(smiles: str) -> str:
    """Fixed-format report of the three static tools, appended to the G2/G5 prompts."""
    report = {name: TOOLS[name](smiles) for name in STATIC_TOOLS}
    return json.dumps(report, indent=1, ensure_ascii=False)


# ---- oracle and SMILES transcription check ------------------------------------------------
def structural_truth(smiles: str) -> JSONDict:
    """Ground truth for the structural_state output fields."""
    mol = _mol(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    ring = get_ring_info(smiles)
    return {
        "functional_groups": sorted(fg_vocab.fg_centers(mol)),
        "has_aromatic_ring": bool(ring["n_aromatic_rings"]),
        "has_heterocycle": bool(ring["n_heterocycles"]),
    }


def transcription(given: str, target: str) -> Transcription:
    """Compare a SMILES passed to a tool with the target molecule (paper §5.2).

    exact        same molecule
    stereo_lost  same molecule once stereochemistry is ignored
    fragment     a substructure of the target with at most FRAGMENT_MAX_SHARE of its heavy
                 atoms: a deliberate query on part of the molecule (a copying error drops a
                 few atoms and stays close to the target's size)
    different    anything else, including near-complete substructures (a transcription error)
    invalid      not parsable
    """
    g, t = _mol(given), _mol(target)
    if g is None:
        return "invalid"
    if t is None:
        raise ValueError(f"invalid target SMILES: {target}")
    if Chem.MolToSmiles(g) == Chem.MolToSmiles(t):
        return "exact"
    if Chem.MolToSmiles(g, isomericSmiles=False) == Chem.MolToSmiles(t, isomericSmiles=False):
        return "stereo_lost"
    small = g.GetNumHeavyAtoms() <= FRAGMENT_MAX_SHARE * t.GetNumHeavyAtoms()
    if small and t.HasSubstructMatch(g):
        return "fragment"
    return "different"
