"""Closed functional-group vocabulary (35 FGs) and RDKit oracle (paper §5.2, §5.3).

The same vocabulary is used for the prompt (name + one-sentence definition), the JSON
enum, the `detect_functional_groups` tool and the ground truth G_true.

Orthogonality. Every FG has a *center* atom: atom 0 of each of its SMARTS. A molecule
has the FG if at least one center survives. Overlapping definitions are resolved by
`excludes`: a center of FG A is dropped when it is one of the atoms *owned* by a match of
a more specific FG B listed in A.excludes (e.g. the ring O of a sugar is part of a
glycosidic bond, not an ether; the carbonyl C of a quinone is not a ketone). The atoms a
match owns are the atoms carrying an atom-map number in B's SMARTS (e.g. `[OX2:2]`);
unmapped context atoms (such as the R carbon in C(OH)-O-R) are never claimed. A SMARTS
without any map numbers owns all of its atoms. Exclusion is per atom, so the same FG
elsewhere in the molecule is unaffected. Everything else is kept
disjoint inside the SMARTS themselves (ester vs. lactone by acyclic/ring bond, amide vs.
lactam vs. urea by the carbonyl's neighbors, etc.).

Ring systems (aromatic rings, heteroaromatic rings) are NOT functional groups here; they
are covered by `has_aromatic_ring` / `has_heterocycle` in the output schema.

Frozen (vocabulary v1) after the 30-molecule manual audit (30/30 correct); any
later change needs a new vocabulary version.

Known gaps, left as they are because v1 is frozen, are marked "Known gap" at the entries. Most
are conventions of the SMARTS that the definition does not state; their effect on the scores is
measured in eval/fg_conventions.py. Definitions are part of the prompt, so changing one means
re-running the models; changing only a SMARTS means re-scoring.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache
from typing import Final

from rdkit import Chem


@dataclass(frozen=True, slots=True)
class FG:
    name: str  # enum value
    definition: str  # one sentence, shown in the prompt
    smarts: tuple[str, ...]  # alternatives; atom 0 of each is the center
    excludes: tuple[str, ...] = field(default=())


# Pyranose / furanose ring with an anomeric carbon bonded (acyclic bond) to O-R, N or an
# aromatic C (O-, N- and C-glycosides). Two (pyranose) or one (furanose) further ring
# carbons must carry O/N, which separates sugars from e.g. flavan or chromane rings.
GLYCOSIDE_SMARTS: Final[tuple[str, ...]] = (
    "[CX4;R1:1]1(!@[OX2H0,#7,c:2])[OX2;R1:3][CX4;R1][CX4;R1;$(C[OX2,NX3])]"
    "[CX4;R1;$(C[OX2,NX3])][CX4;R1]1",
    "[CX4;R1:1]1(!@[OX2H0,#7,c:2])[OX2;R1:3][CX4;R1][CX4;R1;$(C[OX2,NX3])][CX4;R1]1",
)
_GLYCOSIDE = GLYCOSIDE_SMARTS
_NOT_ACYL_N = "!$(N[#6]=[O,S,N]);!$(N[S,P]=O);!$(N[#7,#8])"

VOCAB: Final[tuple[FG, ...]] = (
    # ---- oxygen, single bonds ---------------------------------------------------------
    FG("alcohol", "Hydroxyl group on an sp3 carbon (not part of a hemiacetal).",
       ("[OX2H1][CX4;!$(C[OX2][#6])]",)),
    FG("phenol", "Hydroxyl group directly on an aromatic ring carbon.", ("[OX2H1]c",)),
    FG("enol", "Hydroxyl group on a non-aromatic C=C carbon.", ("[OX2H1][CX3]=[CX3]",)),
    # Known gap: the definition does not say that an aromatic ring O (furan, chromone) and the
    # ring O of a C- or N-glycoside do not count; the SMARTS leave them out.
    FG("ether", "C-O-C linkage that is not an ester, acetal, hemiacetal, glycosidic bond or "
       "epoxide (includes methoxy groups and saturated cyclic ethers).",
       ("[OX2;!r3;!$(O[CX3]=[O,S,N]);!$(O[CX4][OX2])]([#6])[#6]",),
       excludes=("glycosidic_bond",)),
    FG("epoxide", "Three-membered cyclic ether (oxirane).", ("[OX2r3]1[#6][#6]1",)),
    FG("hemiacetal", "sp3 carbon bearing both an OH and an O-C (hemiacetal or hemiketal, "
       "e.g. the anomeric carbon of a free sugar).",
       ("[CX4:1]([OX2H1:2])[OX2:3][#6]",)),
    FG("acetal", "sp3 carbon bearing two O-C groups (acetal or ketal, incl. the "
       "methylenedioxy O-CH2-O ring of benzodioxoles) that is not a glycosidic bond; a "
       "halogenated carbon (O-CF2-O) does not count.",
       ("[CX4;!$(C[F,Cl,Br,I])]([OX2][#6])[OX2][#6]",),
       excludes=("glycosidic_bond", "hemiacetal")),
    FG("glycosidic_bond", "Anomeric carbon of a sugar ring linked to an O, N or aromatic C "
       "of another unit (O-, N- or C-glycoside).", _GLYCOSIDE),
    # ---- carbonyl and acyl --------------------------------------------------------------
    FG("aldehyde", "Terminal carbonyl group H-C(=O)-C.", ("[CX3H1](=O)[#6]",)),
    FG("ketone", "Carbonyl carbon bonded to two carbons (incl. ring ketones such as the "
       "4-pyrone of chromones), excluding quinones.",
       ("[#6X3](=O)([#6])[#6]",), excludes=("quinone",)),
    FG("quinone", "Cyclic conjugated dione: para- or ortho-quinone (incl. naphtho- and "
       "anthraquinones).",
       ("[#6X3]1(=O)[#6]=,:[#6][#6X3](=O)[#6]=,:[#6]1",
        "[#6X3]1(=O)[#6X3](=O)[#6]=,:[#6][#6]=,:[#6]1")),
    FG("carboxylic_acid", "C(=O)OH or carboxylate C(=O)O-.",
       ("[CX3;$(C[#6]),$([CX3H1])](=O)[OX2H1,OX1-]",)),
    FG("ester", "Acyclic carboxylic ester C(=O)-O-C.",
       ("[CX3;$(C[#6]),$([CX3H1])](=O)!@[OX2][#6]",)),
    FG("lactone", "Cyclic ester: ring C(=O)-O (incl. coumarin-type 2-pyrones).",
       ("[#6X3;$([#6][#6])](=O)@[#8X2]@[#6]",)),
    FG("amide", "Acyclic carboxamide C-C(=O)-N.",
       ("[CX3;$(C[#6]),$([CX3H1])](=O)!@[#7]",)),
    FG("lactam", "Cyclic amide: ring C(=O)-N with a carbon on the other side (incl. "
       "pyridone- and pyrimidinone-type ring carbonyls).",
       ("[#6X3;$([#6][#6])](=O)@[#7]",)),
    FG("urea", "Carbonyl carbon bonded to two nitrogens, acyclic or cyclic (incl. the "
       "N-C(=O)-N carbonyl of uracil/xanthine rings).",
       ("[#6X3](=O)([#7])[#7]",)),
    FG("carbamate", "Carbonyl carbon bonded to one N and one O-C (carbamate / urethane, "
       "acyclic or cyclic).",
       ("[#6X3](=O)([#7])[#8X2][#6]",)),
    # ---- nitrogen -----------------------------------------------------------------------
    FG("primary_amine", "NH2 on a carbon (aliphatic or aromatic), not an amide.",
       (f"[NX3;H2;{_NOT_ACYL_N}][#6]", "[NX4+;H3][#6]")),
    # Known gap: the definition does not say that an aromatic ring NH (indole, pyrrole) does
    # not count; the SMARTS leave it out.
    FG("secondary_amine", "NH bonded to two carbons, not an amide (incl. ring NH such as "
       "piperidine).",
       (f"[NX3;H1;{_NOT_ACYL_N}]([#6])[#6]", "[NX4+;H2]([#6])[#6]")),
    FG("tertiary_amine", "Non-aromatic N bonded to three carbons, not an amide.",
       (f"[NX3;H0;{_NOT_ACYL_N}]([#6])([#6])[#6]", "[NX4+;H1]([#6])([#6])[#6]")),
    FG("quaternary_ammonium", "N+ bonded to four carbons (e.g. choline, betaines).",
       ("[NX4+;H0]([#6])([#6])([#6])[#6]",)),
    FG("n_oxide", "N-oxide N+-O- (amine or aromatic N-oxide), excluding nitro groups.",
       ("[#7+;!$([#7]=O)][OX1-]",)),
    FG("imine", "Non-aromatic C=N or iminium C=N+ whose carbon has no N/O/S substituent "
       "(not amidine, oxime or hydrazone).",
       ("[NX2,NX3+;!$(N[#7,#8]);!$(N=C[#7,#8,#16])]=[CX3]",)),
    FG("amidine_guanidine", "Non-aromatic C(=N)N: amidine or guanidine, neutral or "
       "protonated (amidinium / guanidinium).",
       ("[CX3](=[NX2,NX3+])[NX3]",)),
    FG("nitrile", "Cyano group C#N.", ("[NX1]#[CX2]",)),
    FG("nitro", "Nitro group N(=O)=O / N+(=O)O-.",
       ("[$([NX3](=O)=O),$([NX3+](=O)[O-])][#6]",)),
    # ---- sulfur, phosphorus ---------------------------------------------------------------
    FG("thiol", "SH on a carbon.", ("[SX2H1][#6]",)),
    # Known gap: the definition names only thioesters; the SMARTS also leave out dithioesters,
    # thiocarbamates and S-C=N (thiazolines, isothioureas).
    FG("sulfide", "Non-aromatic C-S-C (thioether) or C-S-S-C (disulfide), not a thioester.",
       ("[SX2;H0;!$(S[#6]=[O,S,N]);!$(SS)]([#6])[#6]", "[SX2]([#6])[SX2][#6]")),
    FG("sulfate", "Sulfate ester O-SO3 (sulfuric acid monoester, e.g. aryl sulfate).",
       ("[SX4:1](=[O:2])(=[O:3])([OX2:4][#6])[OX2H1,OX1-,OX2:5]",)),
    # Known gap: sulfoxides written charge-separated ([S+][O-]) are missed; matching them needs
    # "[SX3+][OX1-]" (2 benchmark molecules: BM0374, BM0451).
    FG("sulfonyl_sulfinyl", "Other S=O groups: sulfone, sulfoxide, sulfonamide, sulfonic acid.",
       ("[SX4](=O)=O", "[SX3]=O"), excludes=("sulfate",)),
    FG("phosphate", "Phosphoryl group P=O (phosphate mono-/di-/triester, phosphonate).",
       ("[PX4]=O",)),
    # ---- halogen ------------------------------------------------------------------------
    FG("halide", "F, Cl, Br or I bonded to carbon (aromatic or aliphatic).",
       ("[F,Cl,Br,I][#6]",)),
    # ---- carbon-carbon multiple bonds -------------------------------------------------------
    # Known gap: the definition does not say that C=C in a ring RDKit perceives as aromatic
    # (pyrones, pyridones, coumarins) does not count; the SMARTS leave it out.
    FG("alkene", "Non-aromatic C=C (not an enol or part of a quinone ring).",
       ("[CX3;!$(C[OX2H1])]=[CX3;!$(C[OX2H1])]",), excludes=("quinone",)),
    FG("alkyne", "C#C triple bond.", ("[CX2]#[CX2]",)),
)  # fmt: skip

FG_NAMES: Final[tuple[str, ...]] = tuple(f.name for f in VOCAB)
_BY_NAME: Final = {f.name: f for f in VOCAB}
assert len(_BY_NAME) == len(VOCAB) == 35, "expected 35 unique FG names"
assert all(e in _BY_NAME for f in VOCAB for e in f.excludes), "unknown excludes"


@cache
def _patterns(name: str) -> tuple[Chem.Mol, ...]:
    pats = tuple(Chem.MolFromSmarts(s) for s in _BY_NAME[name].smarts)
    if any(p is None for p in pats):
        raise ValueError(f"invalid SMARTS for {name}")
    return pats


@cache
def _owned_positions(name: str) -> tuple[tuple[int, ...], ...]:
    """Per SMARTS of `name`: query-atom positions a match owns (mapped atoms, else all)."""
    out = []
    for p in _patterns(name):
        mapped = tuple(a.GetIdx() for a in p.GetAtoms() if a.GetAtomMapNum())
        out.append(mapped or tuple(range(p.GetNumAtoms())))
    return tuple(out)


def _matches(mol: Chem.Mol, name: str) -> list[tuple[int, ...]]:
    return [
        m
        for p in _patterns(name)
        for m in mol.GetSubstructMatches(p, uniquify=False, maxMatches=10_000)
    ]


def _owned_atoms(mol: Chem.Mol, name: str) -> set[int]:
    """Molecule atom indices owned by any match of `name`."""
    owned: set[int] = set()
    for p, pos in zip(_patterns(name), _owned_positions(name), strict=True):
        for m in mol.GetSubstructMatches(p, uniquify=False, maxMatches=10_000):
            owned.update(m[i] for i in pos)
    return owned


def fg_centers(mol: Chem.Mol, names: Iterable[str] = FG_NAMES) -> dict[str, set[int]]:
    """Center atom indices per FG after resolving `excludes` (empty sets omitted)."""
    names = tuple(names)
    excluders = {e for n in names for e in _BY_NAME[n].excludes}
    owned = {e: _owned_atoms(mol, e) for e in excluders}
    out: dict[str, set[int]] = {}
    for n in names:
        centers = {m[0] for m in _matches(mol, n)}
        for e in _BY_NAME[n].excludes:
            centers -= owned[e]
        if centers:
            out[n] = centers
    return out


def detect(smiles: str) -> dict[str, int]:
    """Oracle: FG name -> number of distinct centers, for FGs present in the molecule."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    return {n: len(c) for n, c in fg_centers(mol).items()}


def fg_set(smiles: str) -> frozenset[str]:
    """G_true: the set of FG names present in the molecule."""
    return frozenset(detect(smiles))
