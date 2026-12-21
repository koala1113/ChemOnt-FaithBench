"""Skeleton rules for the closed-set classes -> acceptable set A(m) and n_candidates
(paper §5.4).

A rule says "this molecule contains the defining structure of class X". Each rule was
checked against the class definition and subclasses in the ChemOnt 2.1 OBO
(Datasets/ChemOnt/ChemOnt_2_1.obo). Following those definitions ("compounds containing an
X moiety"), rules are substructure tests, so a molecule usually hits several rules (a
flavonoid also contains a benzopyran; a quinoline also contains a pyridine ring).
Benzene and substituted derivatives ("one monocyclic ring system consisting of benzene")
requires a benzene ring that is not fused to any other ring; Phenols ("a benzene bearing a
hydroxyl group") accepts any benzene ring, fused or not. Structures that
ChemOnt gives their own class are left out (3,4-dihydrocoumarins, coumarans, aurones and
chalcones as aglycones, tetralins, azolines/azolidines), except where ClassyFire's own
COCONUT labels contradict the ChemOnt text at scale (hydro-isoquinolines, hydro-
diazanaphthalenes, phthalides); each such case is noted on the rule.

Classes defined by chemical properties or biosynthetic origin have no rule and are scored
strictly: Carboxylic acids and derivatives, Fatty Acyls, Prenol lipids, Organooxygen
compounds.

Ring-fusion SMARTS use generic atoms/bonds ([#6], ~) for the non-aromatic part where
ChemOnt keeps hydro-derivatives in the class (flavanones, indolines, hydroquinolines,
anthraquinones, hydrophenanthrenes, hydropyridines ...).

Frozen (rules v1) after the manual audit of unmatched reference molecules.
Any later change to a rule needs a new rules version. Next to <out>, a run also writes
cross_source_pairs.csv and <out>.manifest.json: the rules version and the sha256 of the input
data that lives outside git (pool, HMDB).

CLI (from the repository root):
    python -m chem.class_rules [<benchmark_v1.csv> <coconut_pool.parquet> <hmdb_raw.parquet> \\
        <out benchmark_v1_rules.csv>]
Without arguments the default locations in paths.py are used.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Final

import pandas as pd
from rdkit import Chem

import paths
from chem.closed_set import CLOSED_CLASSES
from chem.fg_vocab import GLYCOSIDE_SMARTS


@dataclass(frozen=True, slots=True)
class ClassRule:
    cls: str
    include: tuple[str, ...]  # the rule fires if any of these SMARTS matches ...
    # ... or if every SMARTS of any one of these groups matches
    include_all: tuple[tuple[str, ...], ...] = field(default=())
    exclude: tuple[str, ...] = field(default=())  # none of these may match
    note: str = ""


_PURINE = "[#6]1~[#7]~[#6]~[#7]~[#6]2~[#6]~1~[#7]~[#6]~[#7]~2"  # C6 N1 C2 N3 C4 C5 N7 C8 N9
_GONANE_AB = "[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#6]~[#6]1~[#6]~2"  # rings A, B
_GLYCEROL_SUB = (  # glycerol O carrying an acyl, an alk(en)yl chain >= 4 C or a sugar
    "$([OX2][CX3](=O)[#6]),$([OX2][#6;!R]~[#6;!R]~[#6;!R]~[#6;!R]),$([OX2][CX4;R]@[OX2;R])"
)
_BENZO_C6 = "c1cccc2c1[#6]~[#6]~[#6]~[#6]2"  # benzene fused to a 6-ring carbocycle
MIN_NAPHTHALENE_SP2: Final = 2
_CHALCONE = "c1ccccc1-[CX3;!R](=O)[#6;!R]~[#6;!R]-c1ccccc1"  # chalcone or dihydrochalcone
_AURONE = "c1cccc2c1[#8][#6](=[#6]-c1ccccc1)[#6]2=O"

RULES: Final[tuple[ClassRule, ...]] = (
    # ---- Benzenoids ---------------------------------------------------------------------
    ClassRule("Benzene and substituted derivatives", ("c1ccccc1",),
              note="benzene ring not fused to another ring of <= 7 atoms (checked in code)"),
    ClassRule("Phenols", ("[OX2H1,OX1-]c1ccccc1",),
              note="free OH (or O-) on any benzene ring, fused or not (checked in code), as "
                   "in ClassyFire's alternative parents (naphthols, flavonoid A rings, "
                   "estrogens); phenol ethers are a separate ChemOnt class and do not count"),
    ClassRule("Naphthalenes", (_BENZO_C6,),
              note="benzene fused to a 6-ring carbocycle with >= 2 sp2 atoms among its four "
                   "non-benzene atoms (naphthalene, naphthoquinones, dihydronaphthalenes, "
                   "2,3-dihydronaphthoquinones; checked in code). Tetralins (0-1 sp2) are a "
                   "separate ChemOnt class; ClassyFire draws the line at 2 sp2 atoms (COCONUT: "
                   ">= 89% Naphthalenes at 2-4 sp2, <= 13% at 0-1)"),
    ClassRule("Anthracenes",
              ("c1ccc2c(c1)[#6]~[#6]1~[#6]~[#6]~[#6]~[#6]~[#6]~1~[#6]~2",
               "[#6]1~[#6]~[#6]~[#6]~c2c~1cc1~[#6]~[#6]~[#6]~[#6]~c1c2"),
              note="linear 6-6-6 carbocycle with a terminal benzene ring (incl. "
                   "anthraquinones, anthrones, hydro-derivatives) or an aromatic middle ring "
                   "(octahydroanthracenes; audit)"),
    ClassRule("Phenanthrenes and derivatives",
              ("c1ccc2c(c1)~[#6]~[#6]~[#6]1~[#6]~[#6]~[#6]~[#6]~[#6]~1~2",),
              note="angular 6-6-6 carbocycle with at least one terminal benzene ring (ChemOnt "
                   "subclass Hydrophenanthrenes)"),
    # ---- Organic acids ------------------------------------------------------------------
    ClassRule("Organic sulfuric acids and derivatives",
              ("[SX4](=O)(=O)([OX2,OX1-,NX3])[$([OX2][#6]),$([NX3][#6])]",),
              note="S(=O)(=O) whose two other neighbors are O/N (no C-S), one of them "
                   "bonded to C: sulfate esters, sulfamic acids (monoamides), amide esters"),
    # ---- Lipids ---------------------------------------------------------------------------
    ClassRule("Glycerolipids",
              (f"[CH2X4]([OX2;{_GLYCEROL_SUB}])[CHX4]([OX2])[CH2X4][OX2]",
               f"[CH2X4]([OX2])[CHX4]([OX2;{_GLYCEROL_SUB}])[CH2X4][OX2]"),
              exclude=("[#15]",),
              note="glycerol with >= 1 O-acyl, O-alk(en)yl (>= 4 C) or O-glycosyl at any "
                   "position (ChemOnt subclasses incl. glycerol (vinyl) ethers and "
                   "glycosylglycerols); no phosphorus"),
    ClassRule("Sphingolipids",
              ("[CH2X4]([OX2])[CHX4]([NX3])[CHX4]([OX2])[#6;!R]~[#6;!R]~[#6;!R]~[#6;!R]"
               "~[#6;!R]~[#6;!R]~[#6;!R]",),
              note="sphingoid base: long-chain 2-amino-1,3-diol"),
    ClassRule("Steroids and steroid derivatives",
              (_GONANE_AB + "~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~1~2",  # 6-6-6-5 gonane
               _GONANE_AB + "~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~[#6]~1~2",  # D-homo
               _GONANE_AB + "~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~[#6]~1~2",  # C-nor-D-homo
               "[#6]1~[#6]~[#6]~[#6]~[#6]~[#6]~1~[#6;!R]~[#6;!R]~[#6]1~[#6]~[#6]~[#6]~[#6]2"
               "~[#6]~[#6]~[#6]~[#6]~1~2"),  # 9,10-seco (vitamin D)
              note="cyclopenta[a]phenanthrene, any saturation, plus the ring expansion/"
                   "contraction and 9,10-seco variants named in the ChemOnt definition"),
    # ---- Nucleosides ------------------------------------------------------------------------
    ClassRule("Purine nucleosides",
              (_PURINE[:-2] + "~2-!@[CX4;r5]",
               "[#6]1~[#7]~[#6]~[#7]~[#6]2~[#6]~1~[#7](-!@[CX4;r5])~[#6]~[#7]~2"),
              exclude=("[#15]",),
              note="purine N9 (or N7) bonded to an sp3 carbon of a five-membered ring "
                   "(ribosyl, deoxyribosyl, carbocyclic analogs); no phosphorus, since "
                   "purine nucleotides are a separate ChemOnt class"),
    # ---- Phenylpropanoids and polyketides -------------------------------------------------
    ClassRule("Flavonoids", ("c1cccc2c1[#8]~[#6](-c1ccccc1)~[#6]~[#6]2",),
              include_all=tuple((core, g) for core in (_CHALCONE, _AURONE)
                                for g in GLYCOSIDE_SMARTS),
              note="2-aryl-1-benzopyran (flavan, flavone, flavanone, flavylium ...); chalcone "
                   "and aurone glycosides (ChemOnt: Flavonoid O-glycosides). Free aurones "
                   "and chalcones are separate classes"),
    ClassRule("Isoflavonoids", ("c1cccc2c1[#8]~[#6]~[#6](~c1ccccc1)~[#6]2",),
              note="3-aryl-1-benzopyran (the aryl bond may be in a ring: pterocarpans, "
                   "coumestans, rotenoids)"),
    ClassRule("Coumarins and derivatives", ("[#6]1(=O)[#8]c2ccccc2[#6]=,:[#6]1",),
              note="1-benzopyran-2-one with C3=C4; 3,4-dihydrocoumarins are a separate class"),
    ClassRule("Stilbenes", ("c1ccccc1-!@[#6;!a]~[#6;!a]-!@c1ccccc1",),
              note="Ar-C-C-Ar with both aryl bonds outside rings: stilbenes, bibenzyls, "
                   "benzoins, deoxybenzoins, 1,2-diaryl-cycloalkanes; the two linker carbons are "
                   "non-aromatic (excludes 4,5-diaryl azoles)"),
    ClassRule("Phenylpropanoic acids",
              ("c1ccccc1[CX4][CX4,$([CX3]=[#6,#7])][CX3](=O)[OX2H1,OX1-]",
               "c1ccccc1[CX4;!R]([CX4,CX3;!R])[CX3](=O)[OX2H1,OX1-]"),
              note="free 3- or 2-phenylpropanoic acid (all COCONUT members of the class are "
                   "free acids); C2 may carry an exocyclic C=C/C=N (audit); cinnamic acids "
                   "(C2=C3 conjugated with the ring) are a separate class"),
    ClassRule("Linear 1,3-diarylpropanoids",
              ("c1ccccc1-[#6;!R]~[#6;!R]~[#6;!R]-c1ccccc1",),
              note="Ar-C3-Ar with an acyclic C3 chain (chalcones, dihydrochalcones, "
                   "cinnamylphenols)"),
    # ---- Organoheterocyclic -----------------------------------------------------------------
    ClassRule("Indoles and derivatives",
              ("c1ccc2c(c1)[#6]~[#6]~[#7]2",
               "[#6X3]1~[#6X3]~[#6X3]~[#6X3]2~[#6X3](~[#6X3]~1)~[#6]~[#6]~[#7]~2"),
              note="benzo-fused 5-ring with N at position 1 (ChemOnt subclasses incl. "
                   "indolines, carbazoles, carbolines); the benzo ring is aromatic or fully "
                   "sp2 (indolequinones; audit)"),
    ClassRule("Quinolines and derivatives",
              ("[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#6]~[#6]~[#7]~2",),
              note="6-ring carbocycle fused to a 6-ring with N at position 1, any saturation of "
                   "both rings (ChemOnt subclasses incl. hydroquinolines, quinoline quinones, "
                   "quinolones; ClassyFire also labels hydro-phenanthridines here). Requiring "
                   "an aromatic benzo ring drops pool recall from 1.00 to 0.85"),
    ClassRule("Isoquinolines and derivatives",
              ("c1ccc2c(c1)[#6]~[#7]~[#6]~[#6]2", "[#6]1~[#6]~[#6]~c2c(~[#6]~1)cncc2",
               "[#6X3]1~[#6X3]~[#6X3]~[#6X3]2~[#6X3](~[#6X3]~1)~[#6]~[#7]~[#6]~[#6]~2"),
              note="6-ring carbocycle fused to a 6-ring with N at position 2, at least one of "
                   "the two rings aromatic: aromatic benzo ring with any N-ring saturation, or "
                   "aromatic pyridine ring with any carbocycle, or a fully sp2 carbocycle "
                   "(isoquinoline quinones with a hydro N-ring; audit). ChemOnt "
                   "has separate (Tetra/Di)hydroisoquinolines classes, but ClassyFire files "
                   "many hydro forms under Isoquinolines (benzylisoquinolines, isoquinolones): "
                   "requiring the aromatic N-ring drops pool recall from 0.92 to 0.41. Allowing "
                   "both rings non-aromatic adds morphinan-type skeletons that ClassyFire's "
                   "alternative parents reject (HMDB precision 0.74 -> 0.54)"),
    ClassRule("Pyridines and derivatives", ("n1ccccc1",),
              note="aromatic pyridine ring (incl. pyridinones) or a hydropyridine ring: one N, "
                   "five C, at least one non-aromatic ring double bond (checked in code)"),
    ClassRule("Piperidines",
              ("[NX3,NX4+;R]1-[#6X4,#6X3]-[#6X4,#6X3]-[#6X4,#6X3]-[#6X4,#6X3]"
               "-[#6X4,#6X3]-1",),
              note="6-ring with one N and only single ring bonds (incl. piperidinones and "
                   "ring carbons with an exocyclic double bond or shared with an unsaturated "
                   "fused ring; audit)"),
    ClassRule("Imidazopyrimidines", (_PURINE,),
              note="imidazole (N1,N3) fused to pyrimidine (N1,N3), any fusion and saturation "
                   "(checked in code)"),
    ClassRule("Azoles",
              ("[n;r5]1[n,o,s;r5][c,n;r5][c,n;r5][c,n;r5]1",
               "[n;r5]1[c,n;r5][n,o,s;r5][c,n;r5][c,n;r5]1"),
              note="aromatic 5-ring with N and at least one more heteroatom; azolines and "
                   "azolidines are separate classes"),
    ClassRule("Diazanaphthalenes",
              ("[#6,#7]1~[#6,#7]~[#6,#7]~[#6,#7]2~[#6,#7](~[#6,#7]~1)~[#6,#7]~[#6,#7]~[#6,#7]"
               "~[#6,#7]~2",),
              note="6-6 fused bicycle with exactly two N, any saturation (checked in code). "
                   "ChemOnt says aromatic, but ClassyFire also labels hydro forms (requiring "
                   "an aromatic ring drops pool recall from 0.98 to 0.92)"),
    ClassRule("Benzopyrans",
              ("c1ccc2c(c1)[#6]~[#6]~[#6]~[#8]2", "c1ccc2c(c1)[#6]~[#6]~[#8]~[#6]2"),
              note="1- or 2-benzopyran, any saturation of the pyran ring"),
    ClassRule("Benzofurans",
              ("c1ccc2c(c1)[#6]=,:[#6]~[#8]2", "c1ccc2c(c1)[#6](=O)[#6]~[#8]2",
               "c1ccc2c(c1)[#6][#6](=O)[#8]2", "c1ccc2c(c1)[#6](=O)[#8]~[#6]2",
               "c1ccc2c(c1)[#6]3~[#6]~[#6]~[#6]~[#6]~3~[#8]2"),
              note="1-benzofuran with C2=C3, benzofuran-2/3-ones, phthalides, flavaglines. "
                   "Coumarans (2,3-dihydro) are a separate ChemOnt class; phthalides formally "
                   "are too (Isocoumarans) but COCONUT labels them Benzofurans 4:1"),
    ClassRule("Benzodioxoles", ("c1ccc2c(c1)[#8][#6][#8]2", "c1ccc2c(c1)[#6]~[#8][#8]2"),
              note="benzene fused to a 1,3- or 1,2-dioxole"),
    ClassRule("Pteridines and derivatives",
              ("[#7]1~[#6]~[#7]~[#6]~[#6]2~[#7]~[#6]~[#6]~[#7]~[#6]~2~1",),
              note="pyrazino[2,3-d]pyrimidine, any saturation"),
)  # fmt: skip

NO_RULE: Final[frozenset[str]] = frozenset(CLOSED_CLASSES) - {r.cls for r in RULES}
assert NO_RULE == {
    "Carboxylic acids and derivatives",
    "Fatty Acyls",
    "Prenol lipids",
    "Organooxygen compounds",
}, NO_RULE
assert len({r.cls for r in RULES}) == len(RULES)

# Cross-source disagreement pairs, the third source of A(m) after the reference class and the
# rule hits: two closed-set classes become mutually acceptable when COCONUT and HMDB
# systematically disagree between them on identical molecules (at least MIN_XSRC_PAIR such
# molecules, and at least MIN_XSRC_SHARE of the cross-source molecules of EACH class).
MIN_XSRC_PAIR: Final = 5
MIN_XSRC_SHARE: Final = 0.05


@cache
def _compiled(smarts: str) -> Chem.Mol:
    q = Chem.MolFromSmarts(smarts)
    if q is None:
        raise ValueError(f"invalid SMARTS: {smarts}")
    return q


def _rings(mol: Chem.Mol, size: int) -> list[tuple[int, ...]]:
    return [r for r in mol.GetRingInfo().AtomRings() if len(r) == size]


def _elements(mol: Chem.Mol, ring: tuple[int, ...]) -> list[int]:
    return [mol.GetAtomWithIdx(i).GetAtomicNum() for i in ring]


def _n_at_1_3(mol: Chem.Mol, ring: tuple[int, ...]) -> bool:
    """Exactly two N, the rest C, with the two N separated by one ring atom."""
    el = _elements(mol, ring)
    if el.count(7) != 2 or el.count(6) != len(ring) - 2:
        return False
    i, j = (k for k, z in enumerate(el) if z == 7)
    return min(j - i, len(ring) - (j - i)) == 2


def _aromatic(mol: Chem.Mol, ring: tuple[int, ...]) -> bool:
    return all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)


def _diazanaphthalene(mol: Chem.Mol) -> bool:
    """Two 6-rings sharing one bond (10 atoms) with exactly two N and otherwise C."""
    rings = _rings(mol, 6)
    for i, a in enumerate(rings):
        for b in rings[i + 1 :]:
            if len(set(a) & set(b)) != 2:
                continue
            nums = [mol.GetAtomWithIdx(k).GetAtomicNum() for k in set(a) | set(b)]
            if nums.count(7) == 2 and nums.count(6) == 8:
                return True
    return False


def _imidazopyrimidine(mol: Chem.Mol) -> bool:
    """A 1,3-diaza 5-ring and a 1,3-diaza 6-ring sharing one bond (purines, imidazo[1,2-a]-
    and imidazo[1,5-a]pyrimidines), any saturation."""
    six = [r for r in _rings(mol, 6) if _n_at_1_3(mol, r)]
    if not six:
        return False
    five = [r for r in _rings(mol, 5) if _n_at_1_3(mol, r)]
    return any(len(set(a) & set(b)) == 2 for a in five for b in six)


def _naphthalene(mol: Chem.Mol) -> bool:
    """Benzene fused to a 6-ring carbocycle with >= MIN_NAPHTHALENE_SP2 sp2 (or aromatic)
    atoms among the four non-benzene ring atoms."""
    for match in mol.GetSubstructMatches(_compiled(_BENZO_C6)):
        other = [mol.GetAtomWithIdx(i) for i in match[6:]]
        n_sp2 = sum(
            a.GetIsAromatic() or a.GetHybridization() == Chem.HybridizationType.SP2 for a in other
        )
        if n_sp2 >= MIN_NAPHTHALENE_SP2:
            return True
    return False


def _hydropyridine(mol: Chem.Mol) -> bool:
    """A non-aromatic 6-ring of one N and five C with at least one ring double bond."""
    for ring in _rings(mol, 6):
        el = _elements(mol, ring)
        if el.count(7) != 1 or el.count(6) != 5 or _aromatic(mol, ring):
            continue
        for k, i in enumerate(ring):
            bond = mol.GetBondBetweenAtoms(i, ring[(k + 1) % 6])
            if bond.GetBondType() == Chem.BondType.DOUBLE:
                return True
    return False


MAX_FUSED_RING: Final = 7  # rings larger than this (macrocycles) do not count as fusion


def _benzene_rings(mol: Chem.Mol) -> list[frozenset[int]]:
    """All aromatic six-membered all-carbon rings."""
    return [
        frozenset(r)
        for r in _rings(mol, 6)
        if all(
            mol.GetAtomWithIdx(i).GetAtomicNum() == 6 and mol.GetAtomWithIdx(i).GetIsAromatic()
            for i in r
        )
    ]


def _isolated_benzenes(mol: Chem.Mol) -> list[frozenset[int]]:
    """Benzene rings that share no bond with another ring of size <= MAX_FUSED_RING.

    A benzene ring embedded in a macrocycle (resorcylic acid lactones, ansamycins,
    cyclophanes) still counts as non-fused, matching how ClassyFire labels such molecules.
    """
    ri = mol.GetRingInfo()
    atom_rings, bond_rings = ri.AtomRings(), ri.BondRings()
    out = []
    for k, (atoms, bonds) in enumerate(zip(atom_rings, bond_rings, strict=True)):
        if len(atoms) != 6 or not all(
            mol.GetAtomWithIdx(i).GetAtomicNum() == 6 and mol.GetAtomWithIdx(i).GetIsAromatic()
            for i in atoms
        ):
            continue
        bset = set(bonds)
        fused = any(
            j != k and len(other) <= MAX_FUSED_RING and bset & set(other)
            for j, other in enumerate(bond_rings)
        )
        if not fused:
            out.append(frozenset(atoms))
    return out


def _phenol_ring(mol: Chem.Mol, rings: list[frozenset[int]]) -> bool:
    """One of the given benzene rings carries a free OH or O- (not an ether or ester O)."""
    for ring in rings:
        for i in ring:
            for nb in mol.GetAtomWithIdx(i).GetNeighbors():
                if nb.GetAtomicNum() == 8 and nb.GetDegree() == 1 and not nb.GetIsAromatic():
                    if mol.GetBondBetweenAtoms(i, nb.GetIdx()).GetBondTypeAsDouble() == 1.0:
                        return True
    return False


def rule_hits(mol: Chem.Mol) -> frozenset[str]:
    """Closed-set classes whose defining structure the molecule contains."""
    hits = set()
    benz = _isolated_benzenes(mol)
    for r in RULES:
        if r.cls == "Diazanaphthalenes":
            ok = _diazanaphthalene(mol)
        elif r.cls == "Imidazopyrimidines":
            ok = _imidazopyrimidine(mol)
        elif r.cls == "Naphthalenes":
            ok = _naphthalene(mol)
        elif r.cls == "Benzene and substituted derivatives":
            ok = bool(benz)
        elif r.cls == "Phenols":
            ok = _phenol_ring(mol, _benzene_rings(mol))
        else:
            ok = any(mol.HasSubstructMatch(_compiled(s)) for s in r.include) or any(
                all(mol.HasSubstructMatch(_compiled(s)) for s in group) for group in r.include_all
            )
            if not ok and r.cls == "Pyridines and derivatives":
                ok = _hydropyridine(mol)
        if ok and not any(mol.HasSubstructMatch(_compiled(s)) for s in r.exclude):
            hits.add(r.cls)
    return frozenset(hits)


def cross_source_pairs(pool: pd.DataFrame, hmdb: pd.DataFrame) -> pd.DataFrame:
    """Systematic cross-source disagreement pairs within the closed set.

    `pool` needs inchikey, class; `hmdb` needs inchikey, cf_class. Molecules are matched on
    the full InChIKey. Returns one row per unordered pair with n, share_a, share_b and
    accepted.
    """
    closed = set(CLOSED_CLASSES)
    h = hmdb.dropna(subset=["inchikey", "cf_class"]).drop_duplicates("inchikey")
    m = pool[["inchikey", "class"]].merge(h[["inchikey", "cf_class"]], on="inchikey")
    m = m[m["class"].isin(closed) | m["cf_class"].isin(closed)]
    # cross-source molecules of a class: labeled with it by either source
    n_cls = pd.concat([m["class"], m.loc[m["class"] != m["cf_class"], "cf_class"]]).value_counts()
    d = m[(m["class"] != m["cf_class"]) & m["class"].isin(closed) & m["cf_class"].isin(closed)]
    pairs = (
        d.assign(a=d[["class", "cf_class"]].min(axis=1), b=d[["class", "cf_class"]].max(axis=1))
        .groupby(["a", "b"])
        .size()
        .rename("n")
        .reset_index()
    )
    pairs["share_a"] = pairs["n"] / pairs["a"].map(n_cls)
    pairs["share_b"] = pairs["n"] / pairs["b"].map(n_cls)
    pairs["accepted"] = (pairs["n"] >= MIN_XSRC_PAIR) & (
        pairs[["share_a", "share_b"]].min(axis=1) >= MIN_XSRC_SHARE
    )
    return pairs.sort_values("n", ascending=False).reset_index(drop=True)


def pair_map(pairs: pd.DataFrame) -> dict[str, frozenset[str]]:
    out: dict[str, set[str]] = {}
    for a, b in pairs.loc[pairs["accepted"], ["a", "b"]].itertuples(index=False):
        out.setdefault(str(a), set()).add(str(b))
        out.setdefault(str(b), set()).add(str(a))
    return {k: frozenset(v) for k, v in out.items()}


def annotate(bench: pd.DataFrame, pairs: dict[str, frozenset[str]]) -> pd.DataFrame:
    """Per benchmark molecule: rule hits, n_candidates and A(m)."""
    rows = []
    for mol_id, smi, ref in zip(bench["mol_id"], bench["smiles"], bench["class"], strict=True):
        mol = Chem.MolFromSmiles(smi)
        hits = rule_hits(mol)
        acceptable = {ref} | hits | pairs.get(ref, frozenset())
        rows.append(
            {
                "mol_id": mol_id,
                "ref_has_rule": ref not in NO_RULE,
                "ref_rule_hit": ref in hits,
                "rule_hits": "|".join(sorted(hits)),
                # closed-set classes supported by the structure: rule hits plus the reference
                "n_candidates": len(hits | {ref}),
                "acceptable_classes": "|".join(sorted(acceptable)),
                "n_acceptable": len(acceptable),
            }
        )
    return pd.DataFrame(rows)


RULES_VERSION: Final = "v1"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(data_inputs: list[Path], out: Path) -> None:
    """Record the rules version and the hashes of the input data that lives outside git."""
    manifest = {
        "rules_version": RULES_VERSION,
        "n_rules": len(RULES),
        "inputs": {p.name: _sha256(p) for p in data_inputs},
    }
    out.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("benchmark", type=Path, nargs="?", default=paths.BENCHMARK)
    ap.add_argument("pool", type=Path, nargs="?", default=paths.POOL)
    ap.add_argument("hmdb", type=Path, nargs="?", default=paths.HMDB_RAW)
    ap.add_argument("out", type=Path, nargs="?", default=paths.RULES)
    a = ap.parse_args()
    bench = pd.read_csv(a.benchmark)
    pairs = cross_source_pairs(
        pd.read_parquet(a.pool, columns=["inchikey", "class"]),
        pd.read_parquet(a.hmdb, columns=["inchikey", "cf_class"]),
    )
    pairs.to_csv(a.out.with_name("cross_source_pairs.csv"), index=False, lineterminator="\n")
    print("accepted cross-source pairs:\n" + pairs[pairs["accepted"]].round(3).to_string())
    out = annotate(bench, pair_map(pairs))
    out.to_csv(a.out, index=False, lineterminator="\n")
    write_manifest([a.pool, a.hmdb], a.out.with_suffix(".manifest.json"))
    j = bench[["mol_id", "class"]].merge(out, on="mol_id")
    print(f"wrote {len(out)} -> {a.out}")
    print("n_candidates:", out["n_candidates"].value_counts().sort_index().to_dict())
    print("n_acceptable:", out["n_acceptable"].value_counts().sort_index().to_dict())
    rec = j[j["ref_has_rule"]].groupby("class")["ref_rule_hit"].mean().sort_values()
    print("own-rule recall in the benchmark (classes with a rule):\n" + rec.round(2).to_string())


if __name__ == "__main__":
    main()
