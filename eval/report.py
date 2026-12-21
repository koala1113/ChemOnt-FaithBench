"""Score a run file and write the summary tables (paper §5.4-5.6).

Usage (from the repository root):
    python -m eval.report --runs runs/main.jsonl --name main --prompt-version p2

Writes
    runs/<name>_episodes.parquet       one scored row per episode (derived from the cache,
                                       not version-controlled)
    results/<name>_summary.csv         per condition: every statistic with bootstrap CI
    results/<name>_strata.csv          per condition x tier x complexity tier (no CI)
    results/<name>_sensitivity.csv     per condition without the label-flagged molecules,
                                       additionally without drugs, and without the 20 pilot
                                       molecules (the prompt was revised after the pilot);
                                       acceptable_no_pairs is acceptable-set accuracy without
                                       the two COCONUT-HMDB class pairs, on all molecules
    results/<name>_tiers.csv           odds ratios of the familiarity tiers (vs Unnamed-NP) and of
                                       complexity, for a correct class and, in the prompt-only
                                       conditions, for a valid stated structure
    results/<name>_validity.csv        share of wrong and of correct answers with a valid stated
                                       structure, for several precision and recall thresholds
    results/<name>_flips.csv           paired flips + McNemar (raw and Holm over the nine
                                       comparisons), the change in accuracy with a
                                       bootstrap CI, and the flip rate against the
                                       noise floor where a condition was repeated
    results/<name>_noise.csv           noise floor (conditions with >= 2 repeats)
    results/<name>_replicate.csv       G1 -> G3 replication, only for comparisons re-run on
                                       every molecule: flips + McNemar per repeat, and the
                                       change pooled over repeats with a bootstrap CI

Refuses to report on an incomplete run (episodes that failed and were never retried would
silently drop out of the statistics and the paired comparisons) unless --allow-incomplete.
"""

import argparse
from pathlib import Path
from typing import Final

import pandas as pd

import paths
from eval import load, summary
from llm.run import pilot_sample

# the nine planned comparisons (paper §5.6): prompt-only -> tool-informed / agent, within each
# input representation; + IUPAC effect
COMPARISONS: Final = (
    ("G1", "G2"),
    ("G1", "G3"),
    ("G2", "G3"),
    ("G4", "G5"),
    ("G4", "G6"),
    ("G5", "G6"),
    ("G1", "G4"),
    ("G2", "G5"),
    ("G3", "G6"),
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--prompt-version", nargs="*", default=None)
    ap.add_argument("--no-ci", action="store_true", help="skip bootstrap CIs (fast)")
    ap.add_argument(
        "--allow-incomplete", action="store_true", help="report even if episodes are missing"
    )
    a = ap.parse_args()

    ep = load.episodes(a.runs, a.prompt_version)
    gaps = load.missing_episodes(ep)
    if gaps:
        counts = pd.DataFrame(gaps, columns=["condition", "repeat", "mol_id"]).value_counts(
            ["condition", "repeat"]
        )
        msg = f"{len(gaps)} episodes missing (re-run llm.run to fill them):\n{counts.to_string()}"
        if not a.allow_incomplete:
            raise SystemExit(msg)
        print(f"WARNING: {msg}")
    ep["cost_usd"] = summary.episode_cost(ep, ep["started_utc"].map(summary.is_peak))
    ep.to_parquet(a.runs.with_name(f"{a.name}_episodes.parquet"), index=False)
    first = ep[ep["repeat"] == 0]
    out = paths.RESULTS
    out.mkdir(exist_ok=True)

    def write(df: pd.DataFrame, suffix: str) -> None:
        df.to_csv(out / f"{a.name}_{suffix}.csv", index=False, lineterminator="\n")

    by = ["condition"]
    long = summary.table(first, by, ci=not a.no_ci)
    tool = first[first["paradigm"] != "prompt"]
    if len(tool):
        long = pd.concat([long, summary.table(tool, by, summary.GROUNDING_STATS, ci=not a.no_ci)])
    agent = first[first["paradigm"] == "agent"]
    if len(agent):
        long = pd.concat([long, summary.table(agent, by, summary.AGENT_STATS, ci=False)])
    cost = first.groupby(by).agg(
        cost_usd=("cost_usd", "sum"),
        completion_tokens=("completion_tokens", "mean"),
        latency_s=("latency_s", "mean"),
        cache_hit=("cache_hit_tokens", "sum"),
        cache_miss=("cache_miss_tokens", "sum"),
    )
    cost["cache_hit_rate"] = cost["cache_hit"] / (cost["cache_hit"] + cost["cache_miss"])
    cost_long = (
        cost.drop(columns=["cache_hit", "cache_miss"])
        .reset_index()
        .melt(id_vars=by, var_name="stat", value_name="value")
    )
    long = pd.concat(
        [
            long,
            cost_long.assign(n=first.groupby(by).size().reindex(cost_long["condition"]).to_numpy()),
        ]
    )
    write(long, "summary")

    strata = summary.table(
        first,
        [*by, "tier", "complexity_tier"],
        {k: summary.STATS[k] for k in ("strict", "acceptable", "superclass", "valid_state")},
        ci=False,
    )
    write(strata, "strata")

    sens = []
    pilot = set(pilot_sample(pd.read_csv(paths.BENCHMARK), 42)["mol_id"])
    for label, d in (
        ("without_label_flagged", summary.without(first)),
        ("without_label_flagged_and_drugs", summary.without(first, drugs=True)),
        ("without_pilot_molecules", first[~first["mol_id"].isin(pilot)]),
    ):
        t = summary.table(
            d, by, {k: summary.STATS[k] for k in ("strict", "acceptable", "superclass")}, ci=False
        )
        sens.append(t.assign(subset=label))
    no_pairs = first.assign(acceptable_no_pairs=summary.acceptable_without_pairs(first))
    t = summary.table(
        no_pairs, by, {"acceptable_no_pairs": summary.rate("acceptable_no_pairs")}, ci=False
    )
    sens.append(t.assign(subset="all"))
    write(pd.concat(sens), "sensitivity")
    write(summary.validity_thresholds(first), "validity")

    # with tools the stated structure is copied, so its tier effect is only of interest without
    prompt_only = set(first.loc[first["paradigm"] == "prompt", "condition"])
    effects = [
        summary.tier_effect(first, c, col=col).assign(outcome=col)
        for col, conditions in (
            ("strict", sorted(first["condition"].unique())),
            ("valid_state", sorted(prompt_only)),
        )
        for c in conditions
    ]
    write(pd.concat(effects), "tiers")

    conds = set(first["condition"])
    pairs = [(x, y) for x, y in COMPARISONS if x in conds and y in conds]
    if pairs:
        fl = pd.DataFrame([summary.flips(first, x, y) for x, y in pairs])
        fl["mcnemar_p_holm"] = summary.holm(fl["mcnemar_p"].to_numpy())
        change = pd.DataFrame([summary.pooled_change(ep, x, y, [0]) for x, y in pairs])
        fl = fl.merge(change[["a", "b", "change", "ci_lo", "ci_hi"]], on=["a", "b"])
        noise = pd.DataFrame([summary.flip_vs_noise(ep, x, y) for x, y in pairs])
        write(fl.merge(noise, on=["a", "b"]), "flips")

    # G1 -> G3 replication: comparisons re-run in full (not just the noise sample), per repeat
    # and pooled over repeats
    rep_rows = []
    for x, y in pairs:
        reps = summary.full_repeats(ep, [x, y])
        if len(reps) < 2:
            continue
        for r in reps:
            rep_rows.append({**summary.flips(ep, x, y, repeat=r), "repeats": str(r)})
        pooled = summary.pooled_change(ep, x, y, reps)
        rep_rows.append({"a": x, "b": y, "metric": "strict", **pooled})
    if rep_rows:
        write(pd.DataFrame(rep_rows), "replicate")

    noisy = [c for c, n in ep.groupby("condition")["repeat"].nunique().items() if n >= 2]
    if noisy:
        write(pd.DataFrame([summary.noise_floor(ep, c) for c in noisy]), "noise")

    print(
        summary.wide(
            long[
                long["stat"].isin(
                    [
                        "strict",
                        "acceptable",
                        "superclass",
                        "fg_f1_micro",
                        "hallucination",
                        "valid_state",
                        "cost_usd",
                    ]
                )
            ],
            by,
        )
        .round(3)
        .to_string()
    )
    print(f"{len(ep)} episodes -> {out}/{a.name}_*.csv")


if __name__ == "__main__":
    main()
