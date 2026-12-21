"""Cache records -> one scored row per episode, joined with the molecule's strata.

Later records for the same episode (condition, variant, mol, repeat, effort) supersede earlier
ones, e.g. a re-run under a newer prompt version; pass prompt_versions to keep only some.
"""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Final

import pandas as pd

import paths
from eval import metrics
from llm import prompts

EPISODE_ID: Final = ("condition", "variant", "mol_id", "repeat", "effort")
MOL_COLUMNS: Final = (
    "mol_id",
    "tier",
    "complexity_tier",
    "bertz_ct",
    "is_drug",
    "class",
    "superclass",
)


def read_records(runs: Path, prompt_versions: Iterable[str] | None = None) -> list[metrics.Row]:
    keep = set(prompt_versions) if prompt_versions else None
    latest: dict[tuple[object, ...], metrics.Row] = {}
    for line in runs.read_text("utf-8").splitlines():
        rec = json.loads(line)
        if keep is None or rec["prompt_version"] in keep:
            latest[tuple(rec.get(k) for k in EPISODE_ID)] = rec
    return list(latest.values())


def molecules() -> pd.DataFrame:
    """Benchmark strata + rule-based candidate data + label flags, one row per molecule."""
    bench = pd.read_csv(paths.BENCHMARK)
    rules = pd.read_csv(paths.RULES)[["mol_id", "n_candidates", "acceptable_classes"]]
    flags = pd.read_csv(paths.LABEL_FLAGS)[["mol_id", "flag"]]
    mols = bench.merge(rules, on="mol_id").merge(flags, on="mol_id", how="left")
    mols["label_flagged"] = mols["flag"].notna()
    mols["multi_candidate"] = mols["n_candidates"] >= 2
    return mols


def references(mols: pd.DataFrame) -> dict[str, metrics.Reference]:
    cols = ["mol_id", "smiles", "class", "superclass", "acceptable_classes"]
    return {
        str(m): metrics.Reference.build(str(m), str(s), str(c), str(sc), str(a))
        for m, s, c, sc, a in mols[cols].itertuples(index=False)
    }


def episodes(
    runs: Path,
    prompt_versions: Iterable[str] | None = None,
    core_fgs: frozenset[str] = metrics.CORE_FGS,
) -> pd.DataFrame:
    """One row per episode: metrics (eval/metrics.py) + molecule strata."""
    recs = read_records(runs, prompt_versions)
    mols = molecules()
    mols = mols[mols["mol_id"].isin({r["mol_id"] for r in recs})]
    refs = references(mols)
    rows = [
        metrics.episode_row(
            r, refs[str(r["mol_id"])], prompts.CONDITIONS[str(r["condition"])].paradigm, core_fgs
        )
        for r in recs
    ]
    ep = pd.DataFrame(rows)
    strata = mols[
        [*MOL_COLUMNS, "n_candidates", "multi_candidate", "label_flagged", "flag"]
    ].rename(columns={"class": "ref_class", "superclass": "ref_superclass"})
    ep = ep.merge(strata, on="mol_id", how="left")
    ep["paradigm"] = ep["condition"].map(lambda c: prompts.CONDITIONS[str(c)].paradigm)
    ep["iupac"] = ep["condition"].map(lambda c: prompts.CONDITIONS[str(c)].iupac)
    return ep.sort_values(["condition", "repeat", "mol_id"], ignore_index=True)


def missing_episodes(ep: pd.DataFrame) -> list[tuple[str, int, str]]:
    """(condition, repeat, mol_id) absent from the scored episodes, assuming a full matrix:
    every condition has repeat 0 for every molecule seen at repeat 0, and every condition run
    with repeats has each of its repeats >= 1 for every molecule seen at any repeat >= 1."""
    have = set(zip(ep["condition"], ep["repeat"], ep["mol_id"], strict=True))
    first_mols = set(ep.loc[ep["repeat"] == 0, "mol_id"])
    later = ep[ep["repeat"] >= 1]
    later_mols = set(later["mol_id"])
    expected = {(c, 0, m) for c in ep["condition"].unique() for m in first_mols}
    for c, top in later.groupby("condition")["repeat"].max().items():
        expected |= {(str(c), r, m) for r in range(1, int(top) + 1) for m in later_mols}
    return sorted(expected - have)
