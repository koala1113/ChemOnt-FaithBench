"""Human review of 50 wrong answers (paper §6.6): draw the sample and tabulate the verdicts.

Usage (from the repository root; needs runs/main.jsonl and the scored runs/main_episodes.parquet):
    python -m eval.error_review              # draw the sample, keep the verdicts
    python -m eval.error_review --summary    # verdict counts

Sample: wrong answers of G1 and G3 in the main run (thinking on, repeat 0), 25 per condition,
half inside and half outside the acceptable set A(m), 50 distinct molecules (G1 drawn first,
G3 from the molecules not yet drawn). Seeded, so the sheet is reproducible.

Writes benchmark/audit/error_review_50.csv. `verdict`, `reason` and `notes` are filled in by hand
and carried over when the sheet is redrawn; if the new sample is not the reviewed one, the file
is left unchanged.
Verdicts:
    fits             the molecule fits ChemOnt's definition of the predicted class; ClassyFire
                     chose another class by its own precedence (an ontology convention)
    does_not_fit     it does not; being the nearest class available is not enough
    label_doubtful   the reference label itself is doubtful; the predicted class fits at
                     least as well
The verdict is about the class, not about the wording of the model's reasoning. `reason` says
why (empty for label_doubtful):
    fits             skeleton / functional_group (the defining one is present), origin (the
                     class is defined by biosynthetic origin), analog (of the class)
    does_not_fit     misread_skeleton, nearest_class (the group's own class is not in the
                     closed set), origin_not_structure (origin used where skeleton defines)
"""

import argparse
from typing import Final

import numpy as np
import pandas as pd

import paths
from eval import load

CONDITIONS: Final = ("G1", "G3")
PER_CONDITION: Final = 25
SEED: Final = 42
KEY: Final = ["review_id", "mol_id", "condition", "pred_class"]
MANUAL: Final = ["verdict", "reason", "notes"]
COLUMNS: Final = (
    "review_id",
    "mol_id",
    "condition",
    "name",
    "tier",
    "smiles",
    "ref_superclass",
    "ref_class",
    "pred_superclass",
    "pred_class",
    "in_acceptable_set",
    "same_superclass",
    "n_candidates",
    "acceptable_classes",
    "label_flag",
    "same_answer_in",
    "model_reasoning",
    "verdict",
    "reason",
    "notes",
)


def wrong_answers() -> pd.DataFrame:
    """Every wrong answer of the main run, thinking on, repeat 0, all six conditions."""
    ep = pd.read_parquet(paths.RUNS / "main_episodes.parquet")
    ep = ep[(ep["effort"] == "low") & (ep["repeat"] == 0) & (ep["variant"] == "canonical")]
    return ep[~ep["strict"].astype(bool)]


def draw(wrong: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """25 per condition, split evenly inside / outside A(m) (the odd one alternating), distinct
    molecules across conditions."""
    rng = np.random.default_rng(seed)
    taken: set[str] = set()
    parts: list[pd.DataFrame] = []
    for i, cond in enumerate(CONDITIONS):
        pool = wrong[(wrong["condition"] == cond) & ~wrong["mol_id"].isin(taken)]
        inside = PER_CONDITION // 2 + (PER_CONDITION % 2 if i % 2 == 0 else 0)
        for acc, k in ((True, inside), (False, PER_CONDITION - inside)):
            sub = pool[pool["acceptable"].astype(bool) == acc].sort_values("mol_id")
            pick = sub.iloc[np.sort(rng.choice(len(sub), size=k, replace=False))]
            parts.append(pick)
        taken |= set(pd.concat(parts)["mol_id"])
    return pd.concat(parts, ignore_index=True)


def reasoning(conditions: tuple[str, ...]) -> dict[tuple[str, str], str]:
    """(condition, mol_id) -> the model's stated reasoning, main run, thinking on, repeat 0."""
    out: dict[tuple[str, str], str] = {}
    for r in load.read_records(paths.RUNS / "main.jsonl"):
        if (
            r["condition"] in conditions
            and r.get("effort") == "low"
            and r["repeat"] == 0
            and r.get("variant", "canonical") == "canonical"
        ):
            answer = r.get("answer")
            text = answer.get("reasoning", "") if isinstance(answer, dict) else ""
            out[(str(r["condition"]), str(r["mol_id"]))] = str(text)
    return out


def sheet(seed: int = SEED) -> pd.DataFrame:
    """The review sheet with empty verdict columns."""
    wrong = wrong_answers()
    s = draw(wrong, seed)
    mols = load.molecules().set_index("mol_id")
    why = reasoning(CONDITIONS)
    # the other conditions that gave the very same wrong class for this molecule
    same = wrong.groupby(["mol_id", "pred_class"])["condition"].agg(lambda c: "|".join(sorted(c)))
    s = s.assign(
        review_id=[f"R{i + 1:02d}" for i in range(len(s))],
        name=s["mol_id"].map(mols["name"]).fillna(""),
        smiles=s["mol_id"].map(mols["smiles"]),
        acceptable_classes=s["mol_id"].map(mols["acceptable_classes"]),
        label_flag=s["flag"].fillna(""),
        in_acceptable_set=s["acceptable"].astype(bool),
        same_superclass=s["pred_superclass"] == s["ref_superclass"],
        same_answer_in=[same[(m, p)] for m, p in zip(s["mol_id"], s["pred_class"], strict=True)],
        model_reasoning=[why[(c, m)] for c, m in zip(s["condition"], s["mol_id"], strict=True)],
        verdict="",
        reason="",
        notes="",
    )
    return s[list(COLUMNS)]


def keep_verdicts(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame | None:
    """`new` with the hand-filled columns of `old`; None if the two are not the same sample."""
    if not new[KEY].equals(old[KEY]):
        return None
    return new.assign(**{c: old[c] for c in MANUAL})


def summary() -> pd.DataFrame:
    """Verdict counts by condition and A(m) membership, with totals."""
    s = pd.read_csv(paths.ERROR_REVIEW, keep_default_na=False)
    return pd.crosstab(
        [s["condition"], s["in_acceptable_set"]], s["verdict"], margins=True, margins_name="All"
    )


def reasons() -> pd.DataFrame:
    """Counts by verdict and reason, within / outside A(m)."""
    s = pd.read_csv(paths.ERROR_REVIEW, keep_default_na=False)
    return pd.crosstab(
        [s["verdict"], s["reason"]], s["in_acceptable_set"], margins=True, margins_name="All"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Draw the error-review sample.")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--summary", action="store_true", help="tabulate the verdicts instead")
    args = p.parse_args()
    if args.summary:
        print(summary().to_string(), reasons().to_string(), sep="\n\n")
        return
    s = sheet(args.seed)
    if paths.ERROR_REVIEW.exists():
        kept = keep_verdicts(s, pd.read_csv(paths.ERROR_REVIEW, keep_default_na=False))
        if kept is None:
            print(f"{paths.ERROR_REVIEW}: reviewed on another sample, left unchanged")
            return
        s = kept
    s.to_csv(paths.ERROR_REVIEW, index=False, lineterminator="\n")
    print(f"{paths.ERROR_REVIEW}: {len(s)} rows, {s['mol_id'].nunique()} molecules")
    print(s.groupby(["condition", "in_acceptable_set"]).size().to_string())


if __name__ == "__main__":
    main()
