"""Sensitivity of the structural metrics to the FG vocabulary's wording (paper §6.6).

The prompt shows each FG's one-sentence definition; the oracle applies its SMARTS. In a few
places the SMARTS follow a ClassyFire convention that the sentence does not state, so a model
that follows the sentence literally is scored as hallucinating:

    ether               aromatic ring O (furan, chromone) is not an ether; the ring O of a C- or
                        N-glycoside (incl. nucleosides) belongs to the glycosidic bond
    secondary_amine     aromatic NH (indole, pyrrole) is not an amine
    alkene              C=C inside rings RDKit perceives as aromatic (2-/4-pyrones, pyridones,
                        coumarins) is not an alkene
    sulfide             S bonded to C=N (thiazolines, isothioureas) is not a sulfide
    sulfonyl_sulfinyl   the oracle misses sulfoxides written charge-separated ([S+][O-])
    has_aromatic_ring   true when the only aromatic rings are such pyrone/pyridone-type rings

Not a mismatch, so not tolerated: the ring O of an O-glycoside called an ether (the sentence
excludes acetals, and that O is an acetal O).

Re-scoring removes a stated FG from the answer when the oracle does not have it and the
molecule has the structure the sentence leaves open (molecule-level, so a lenient upper
bound), and accepts either has_aromatic_ring value for pyrone/pyridone-only molecules. The
episodes, the vocabulary and the oracle are unchanged; only the score is recomputed.

Usage (from the repository root; needs the scored runs/<name>_episodes.parquet):
    python -m eval.fg_conventions        # writes results/fg_conventions.csv
"""

import argparse
from dataclasses import dataclass
from functools import cache
from typing import Final, get_args

import pandas as pd
from rdkit import Chem

import paths
from chem import tools
from chem.fg_vocab import GLYCOSIDE_SMARTS
from eval import load, metrics, summary

RUNS: Final = {"low": "main", "none": "effort_none"}  # thinking effort -> run name
QUADRANTS: Final = get_args(metrics.Quadrant.__value__)


@cache
def _q(smarts: str) -> Chem.Mol:
    q = Chem.MolFromSmarts(smarts)
    if q is None:
        raise ValueError(f"invalid SMARTS: {smarts}")
    return q


AROMATIC_O: Final = "[o]"
AROMATIC_NH: Final = "[nH]"
O_GLYCOSIDE_ANOMERIC: Final = "[CX4;R1](!@[OX2H0])[OX2;R1]"  # anomeric C with an exocyclic O
PSEUDO_AROMATIC: Final = "[a;$([a]=[O,S])]"  # aromatic atom with an exocyclic C=O / C=S
S_ON_CN: Final = "[SX2;!a]([#6])[#6]=[N]"
CHARGED_SULFOXIDE: Final = "[SX3+][OX1-]"


@dataclass(frozen=True)
class Tolerance:
    """What re-scoring tolerates for one molecule."""

    fgs: frozenset[str]  # stated FGs not counted as hallucinated when the oracle lacks them
    aromatic_either: bool  # either has_aromatic_ring value is accepted


def _cn_glycoside(mol: Chem.Mol) -> bool:
    """A glycosidic bond (oracle SMARTS) whose anomeric carbon has no exocyclic O."""
    anomeric_o = {m[0] for m in mol.GetSubstructMatches(_q(O_GLYCOSIDE_ANOMERIC))}
    return any(
        m[0] not in anomeric_o for s in GLYCOSIDE_SMARTS for m in mol.GetSubstructMatches(_q(s))
    )


def _pseudo_aromatic_only(mol: Chem.Mol) -> bool:
    """Every aromatic ring has an atom with an exocyclic double bond to O or S."""
    pseudo = {m[0] for m in mol.GetSubstructMatches(_q(PSEUDO_AROMATIC))}
    rings = [
        r
        for r in mol.GetRingInfo().AtomRings()
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)
    ]
    return bool(rings) and all(pseudo & set(r) for r in rings)


@cache
def tolerance(smiles: str) -> Tolerance:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    has = lambda s: mol.HasSubstructMatch(_q(s))  # noqa: E731
    fgs = {
        "ether": has(AROMATIC_O) or _cn_glycoside(mol),
        "secondary_amine": has(AROMATIC_NH),
        "alkene": has(PSEUDO_AROMATIC),
        "sulfide": has(S_ON_CN),
        "sulfonyl_sulfinyl": has(CHARGED_SULFOXIDE),
    }
    return Tolerance(
        fgs=frozenset(f for f, ok in fgs.items() if ok),
        aromatic_either=_pseudo_aromatic_only(mol)
        and bool(tools.structural_truth(smiles)["has_aromatic_ring"]),
    )


def rescore(ep: pd.DataFrame, refs: dict[str, metrics.Reference]) -> pd.DataFrame:
    """The scored episodes with lenient structural columns (suffix _lenient) added; a parse
    failure keeps its original (failing) score."""
    rows = []
    for r in ep.itertuples(index=False):
        ref = refs[str(r.mol_id)]
        if r.fg_pred is None or r.fg_pred != r.fg_pred:  # no answer
            rows.append({"hallucination_lenient": None, "valid_state_lenient": False,
                         "quadrant_lenient": r.quadrant})  # fmt: skip
            continue
        tol = tolerance(ref.smiles)
        stated = frozenset(str(r.fg_pred).split("|")) - {""}
        kept = stated - ((stated - ref.fgs) & tol.fgs)
        aromatic = ref.has_aromatic_ring if r.aromatic_ok else not ref.has_aromatic_ring
        hetero = ref.has_heterocycle if r.hetero_ok else not ref.has_heterocycle
        answer = {
            "functional_groups": sorted(kept),
            "has_aromatic_ring": ref.has_aromatic_ring if tol.aromatic_either else aromatic,
            "has_heterocycle": hetero,
        }
        s = metrics.structural({"answer": answer}, ref)
        rows.append(
            {
                "hallucination_lenient": s["hallucination"],
                "valid_state_lenient": s["valid_state"],
                "quadrant_lenient": metrics.quadrant(bool(s["valid_state"]), bool(r.strict)),
            }
        )
    return pd.concat([ep.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def _stats(lenient: bool) -> dict[str, summary.Stat]:
    sfx = "_lenient" if lenient else ""
    return {
        "hallucination": summary.rate(f"hallucination{sfx}"),
        "valid_state": summary.rate(f"valid_state{sfx}"),
        **{q: summary.share(f"quadrant{sfx}", q) for q in QUADRANTS},
    }


def table(ep: pd.DataFrame) -> pd.DataFrame:
    """Per condition: each statistic as scored and leniently re-scored, with bootstrap CIs."""
    parts = []
    for lenient in (False, True):
        t = summary.table(ep, ["condition"], _stats(lenient))
        parts.append(t.assign(scoring="lenient" if lenient else "oracle"))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    argparse.ArgumentParser(description="FG vocabulary wording sensitivity.").parse_args()
    refs = load.references(load.molecules())
    out = []
    for effort, name in RUNS.items():
        ep = pd.read_parquet(paths.RUNS / f"{name}_episodes.parquet")
        ep = ep[(ep["effort"] == effort) & (ep["repeat"] == 0) & (ep["variant"] == "canonical")]
        out.append(table(rescore(ep, refs)).assign(effort=effort))
    res = pd.concat(out, ignore_index=True)
    cols = ["effort", "condition", "scoring", "stat", "value", "ci_lo", "ci_hi", "n"]
    res = res[cols].sort_values(["effort", "stat", "condition", "scoring"], ignore_index=True)
    f = paths.RESULTS / "fg_conventions.csv"
    res.to_csv(f, index=False, lineterminator="\n", float_format="%.4f")
    print(f"{f}: {len(res)} rows")
    show = res[res["stat"].isin(["hallucination", "valid_state"])]
    print(show.pivot_table(index=["effort", "condition"], columns=["stat", "scoring"],
                           values="value").round(3).to_string())  # fmt: skip


if __name__ == "__main__":
    main()
