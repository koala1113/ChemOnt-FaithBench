"""Case studies (paper §6.7, Appendix B): the molecules, and every answer given for them.

Usage (from the repository root; needs the scored runs/<name>_episodes.parquet):
    python -m eval.case_studies       # writes results/case_studies.csv

One row per (case, molecule, run, condition, repeat) over the main run, the G1/G3 re-run
and the thinking-off run (paper §5.5): predicted class, Strict, quadrant (as scored and
leniently re-scored, eval.fg_conventions) and the stated FGs the oracle does not have.
"""

import argparse
from dataclasses import dataclass
from typing import Final

import pandas as pd

import paths
from chem.fg_vocab import fg_set
from eval import fg_conventions, load


@dataclass(frozen=True)
class Case:
    key: str  # panel letter in the case_structures figure
    title: str
    mol_ids: tuple[str, ...]
    highlight: str = ""  # SMARTS of the substructure the text discusses ("" = none)
    rotate: float = 0  # degrees counterclockwise after straightening (30 keeps hexagons upright)


CASES: Final[tuple[Case, ...]] = (
    Case("a", "Correct class, valid structure: an unnamed natural product", ("BM0280",),
         "c1ccc2[nH]ccc2c1"),
    Case("b", "Right class, hallucinated group", ("BM0576",), "[#8;R]1[#6X4][#6X4]c:c1",
         30),
    Case("c", "Defensible answer outside A(m)", ("BM0831",), "[NX3H2][CX4][CX3](=O)[OX2H1]"),
    Case("d", "Doubtful reference label", ("BM0142",), "c1ccc2ncccc2c1"),
    Case("e", "Misread ring system, repeated", ("BM0436", "BM0575"),
         "[#7]1~[#6]~[#6]~[#7]2~[#6]~[#6]~[#7]~[#6]~[#6]~2~1"),
    Case("f", "Tool output leads away", ("BM0165",),
         "c1ccc2c(c1)~[#6]~[#6]~[#6]1~[#6]~[#6]~[#6]~[#6]~[#6]~1~2"),
    Case("g", "Tool output corrects a misreading", ("BM0824",), "O=c1c2ccccc2[nH]c2ccccc12"),
    Case("h", "The IUPAC name corrects a misreading", ("BM0059",), "O=c1ccoc2ccccc12"),
    Case("i", "Wrong class, invalid structure: a misused group", ("BM0888",),
         "[CX3]=[NX2][NX3H1][CX3]=O"),
)  # fmt: skip
RUNS: Final = (("main", "low"), ("rerun", "low"), ("effort_none", "none"))


def answers() -> pd.DataFrame:
    refs = load.references(load.molecules())
    want = {m for c in CASES for m in c.mol_ids}
    case_of = {m: c.key for c in CASES for m in c.mol_ids}
    parts = []
    for run, effort in RUNS:
        ep = pd.read_parquet(paths.RUNS / f"{run}_episodes.parquet")
        ep = ep[ep["mol_id"].isin(want) & (ep["effort"] == effort)]
        if run == "rerun":  # its repeat 0 and the noise repeats are copies of the main run
            ep = ep[ep["repeat"] == 1]
        parts.append(fg_conventions.rescore(ep, refs).assign(run=run))
    d = pd.concat(parts, ignore_index=True)
    # the rerun's repeat 1 duplicates the main run's noise repeat 1 for the 150 noise molecules
    d = d.drop_duplicates(["mol_id", "condition", "repeat", "effort", "variant"], keep="first")
    smiles = {m: refs[m].smiles for m in want}
    d["fg_extra"] = [
        "|".join(sorted(set(str(p).split("|")) - {""} - fg_set(smiles[m])))
        if isinstance(p, str)
        else ""
        for m, p in zip(d["mol_id"], d["fg_pred"], strict=True)
    ]
    d["case"] = d["mol_id"].map(case_of)
    cols = ["case", "mol_id", "run", "effort", "condition", "repeat", "ref_class", "pred_class",
            "strict", "acceptable", "quadrant", "quadrant_lenient", "fg_extra"]  # fmt: skip
    return d[cols].sort_values(["case", "mol_id", "effort", "condition", "repeat"],
                               ignore_index=True)  # fmt: skip


def main() -> None:
    argparse.ArgumentParser(description="Case-study answers (paper Appendix B).").parse_args()
    d = answers()
    f = paths.RESULTS / "case_studies.csv"
    d.to_csv(f, index=False, lineterminator="\n")
    print(f"{f}: {len(d)} rows")
    show = d.pivot_table(index=["case", "mol_id", "effort", "repeat"], columns="condition",
                         values="pred_class", aggfunc="first")  # fmt: skip
    print(show.to_string())


if __name__ == "__main__":
    main()
