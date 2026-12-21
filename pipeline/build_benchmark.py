"""Build the COCONUT-only benchmark (paper §4).

Sub-commands (run in order):

    clean       COCONUT raw -> RDKit-cleaned, deduplicated pool with tiers (excluded rows kept,
                tier = NA, with exclude_reason)
    candidates  pool + HMDB -> per-class statistics and admission flags (candidate_classes.csv)
    sample      pool + HMDB + closed set -> frozen benchmark_v1.csv (+ manifest json)

Usage (from the repository root):
    python -m pipeline.build_benchmark clean <coconut_raw.parquet> <hmdb_raw.parquet> \
        <chebi_compounds.parquet> <chebi_names.parquet> <out_pool.parquet>
    python -m pipeline.build_benchmark candidates <pool.parquet> <hmdb_raw.parquet> <out.csv>
    python -m pipeline.build_benchmark sample <pool.parquet> <hmdb_raw.parquet> \
        <candidate_classes.csv> <benchmark_v1.csv> [--force]
Every path argument is optional; omitted ones take the default locations in paths.py.

Tier definitions (paper §4.3). All properties are skeleton-level (InChIKey first block,
over ALL COCONUT entries of the skeleton, plus ChEBI release 258); see naming.py and
provenance.py:
    Known-human  skeleton in HMDB with status detected/quantified
    Named-NP     not in HMDB; NP evidence; trivial name in COCONUT or ChEBI, or a
                 3-star (CHECKED) ChEBI entry
    Unnamed-NP   not in HMDB; NP evidence; no trivial name anywhere; absent from ChEBI;
                 max COCONUT annotation_level <= 2
NP evidence = an organism or DOI on some entry AND at least one non-vendor collection.
Excluded (tier = NA, exclude_reason, first matching): hmdb_expected_only; no_np_evidence;
in_chebi_without_trivial_name; no_trivial_name_high_annotation.

Deduplication: one row per skeleton and per COCONUT parent id (CNPxxxxxxx). The kept row
prefers an entry with a trivial name, then the lowest identifier suffix.
"""

import argparse
import hashlib
import json
import os
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import GraphDescriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

import paths
from chem.closed_set import CLOSED_CLASSES
from pipeline import naming, provenance

MW_LO: Final = 150.0
MW_HI: Final = 800.0
HMDB_KNOWN_STATUS: Final = frozenset({"detected", "quantified"})
TIERS: Final = ("Known-human", "Named-NP", "Unnamed-NP")
UNNAMED_MAX_ANNOTATION: Final = 2

# Class admission thresholds (paper §4.4)
MIN_XSRC_AGREE: Final = 0.85  # cross-source class agreement
MIN_XSRC_N: Final = 10  # below this the agreement is "unverified"
MIN_PER_TIER: Final = 8  # candidate molecules needed in every tier

# Sampling (paper §4.4)
PER_CLASS: Final = 31
SEED: Final = 42
N_BINS: Final = 3  # class-local BertzCT tertiles used to spread complexity within each tier
COMPLEXITY_LABELS: Final = ("Low", "Medium", "High")
MAX_PER_DIRECT_PARENT: Final = 3  # soft cap per (class, tier)


# --------------------------------------------------------------------------------------
# clean
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Cleaned:
    smiles: str
    inchikey: str
    mw: float
    bertz_ct: float
    n_fragments_in: int


def clean_one(smiles: str) -> Cleaned | None:
    """Parse, keep the largest organic fragment, recompute identifiers and descriptors.
    Charges are kept as-is (ClassyFire classified the submitted structure)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n_frag = len(Chem.GetMolFrags(mol))
    if n_frag > 1:
        mol = rdMolStandardize.LargestFragmentChooser(preferOrganic=True).choose(mol)
    inchikey = Chem.MolToInchiKey(mol)
    if not inchikey:
        return None
    return Cleaned(
        smiles=Chem.MolToSmiles(mol),
        inchikey=inchikey,
        mw=rdMolDescriptors._CalcMolWt(mol),
        bertz_ct=GraphDescriptors.BertzCT(mol),
        n_fragments_in=n_frag,
    )


def _clean_many(smiles: Sequence[str]) -> list[Cleaned | None]:
    rdBase.DisableLog("rdApp.*")
    return [clean_one(s) for s in smiles]


def parallel_clean(smiles: Sequence[str], workers: int, chunk: int = 2000) -> list[Cleaned | None]:
    batches = [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    out: list[Cleaned | None] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(_clean_many, batches)):
            out.extend(res)
            if i % 20 == 0:
                print(f"  cleaned {len(out)}/{len(smiles)}", flush=True)
    return out


def hmdb_skeleton_status(hmdb: pd.DataFrame) -> tuple[set[str], set[str]]:
    """Return (all HMDB skeletons, skeletons with a detected/quantified entry)."""
    h = hmdb.dropna(subset=["inchikey"])
    ik14 = h["inchikey"].str[:14]
    known = set(ik14[h["status"].isin(HMDB_KNOWN_STATUS)])
    return set(ik14), known


CHEBI_STATUS_RANK: Final = {"CHECKED": 3, "OK": 2, "SUBMITTED": 1}
CHEBI_NAME_TYPES_EXCLUDED: Final = frozenset({"IUPAC NAME"})
# a skeleton with an INN or brand name in ChEBI is treated as a (marketed or candidate) drug
CHEBI_DRUG_NAME_TYPES: Final = frozenset({"INN", "BRAND NAME"})


def chebi_skeleton_status(
    compounds: pd.DataFrame, names: pd.DataFrame, stems: frozenset[str]
) -> pd.DataFrame:
    """Per ik14: best ChEBI status (CHECKED > OK > SUBMITTED), whether any non-IUPAC
    ChEBI name is trivial, and whether ChEBI lists an INN / brand name (drug)."""
    rank = compounds["status"].map(CHEBI_STATUS_RANK)
    best = (
        compounds.assign(_r=rank)
        .sort_values("_r", ascending=False)
        .drop_duplicates("ik14")
        .set_index("ik14")["status"]
    )
    n = names[~names["type"].isin(CHEBI_NAME_TYPES_EXCLUDED)]
    triv = naming.skeleton_has_trivial(n["ik14"], n["name"], stems)
    drug = names.loc[names["type"].isin(CHEBI_DRUG_NAME_TYPES), "ik14"].unique()
    out = pd.DataFrame({"chebi_status": best, "chebi_trivial": triv.reindex(best.index)})
    out["chebi_trivial"] = out["chebi_trivial"].fillna(False).astype(bool)
    out["is_drug"] = out.index.isin(drug)
    return out


def cmd_clean(
    coconut_path: Path,
    hmdb_path: Path,
    chebi_compounds_path: Path,
    chebi_names_path: Path,
    out_path: Path,
    workers: int,
) -> None:
    c = pd.read_parquet(coconut_path)
    n_raw = len(c)
    chebi_c = pd.read_parquet(chebi_compounds_path)
    chebi_n = pd.read_parquet(chebi_names_path)
    # skeleton-level naming over ALL entries (any stereo-variant, MW or label status);
    # the stem lexicon also learns from ChEBI names
    names = pd.concat([naming.all_names(c), chebi_n["name"]], ignore_index=True)
    stems = naming.trivial_stems(names)
    prov = provenance.skeleton_provenance(c)
    chebi = chebi_skeleton_status(chebi_c, chebi_n, stems)
    skel = naming.skeleton_naming(c, stems)
    c["entry_trivial"] = naming.entry_has_trivial_name(c, stems)
    c = c.dropna(
        subset=["canonical_smiles", "iupac_name", "chemical_super_class", "chemical_class"]
    )
    c = c[c["molecular_weight"].between(MW_LO, MW_HI)]
    # silylated (e.g. TMS) GC-MS derivatives are analytical artifacts, not natural structures;
    # Si is outside the SMILES organic subset, so it always appears as a bracket atom
    si = c["canonical_smiles"].str.contains(r"\[Si", regex=True)
    print(f"dropped {int(si.sum())} silicon-containing entries")
    c = c[~si]
    c["ik14_raw"] = c["standard_inchi_key"].str[:14]
    c["parent_id"] = c["identifier"].str.split(".").str[0]
    c["_suffix"] = pd.to_numeric(c["identifier"].str.split(".").str[1], errors="coerce")
    # representative preference: trivial-named entry first, then lowest suffix
    c = c.sort_values(["entry_trivial", "parent_id", "_suffix"], ascending=[False, True, True])
    # cheap pre-dedup on the provided InChIKey skeleton before the expensive RDKit pass
    c = c.drop_duplicates("ik14_raw")
    print(f"raw {n_raw} -> pre-filtered {len(c)}; running RDKit on {workers} workers")

    res = parallel_clean(c["canonical_smiles"].tolist(), workers)
    ok = [r is not None for r in res]
    c = c[ok].copy()
    good = [r for r in res if r is not None]
    c["smiles"] = [r.smiles for r in good]
    c["inchikey"] = [r.inchikey for r in good]
    c["mw"] = [r.mw for r in good]
    c["bertz_ct"] = [r.bertz_ct for r in good]
    c["n_fragments_in"] = [r.n_fragments_in for r in good]
    print(f"RDKit failures: {len(ok) - sum(ok)}; desalted: {int((c['n_fragments_in'] > 1).sum())}")

    c = c[c["mw"].between(MW_LO, MW_HI)]
    c["ik14"] = c["inchikey"].str[:14]
    c = c.drop_duplicates("ik14").drop_duplicates("parent_id")
    print(f"after MW re-check + skeleton/parent dedup: {len(c)}")

    # skeleton-level properties via the raw key (the cleaned key can differ after desalting)
    s = skel.reindex(c["ik14_raw"])
    c["any_name"] = s["any_name"].to_numpy()
    c["trivial_name"] = s["trivial_name"].to_numpy()
    c["max_annotation_level"] = s["max_annotation_level"].to_numpy()
    pv = prov.reindex(c["ik14_raw"])
    for col in ("has_organism", "has_doi", "vendor_only", "np_evidence"):
        c[col] = pv[col].fillna(False).astype(bool).to_numpy()
    ch = chebi.reindex(c["ik14"]).combine_first(chebi.reindex(c["ik14_raw"]).set_axis(c["ik14"]))
    c["chebi_status"] = ch["chebi_status"].astype("string").to_numpy()
    c["chebi_trivial"] = ch["chebi_trivial"].fillna(False).astype(bool).to_numpy()
    c["is_drug"] = ch["is_drug"].fillna(False).astype(bool).to_numpy()

    all_h, known_h = hmdb_skeleton_status(pd.read_parquet(hmdb_path))
    in_h = c["ik14"].isin(all_h) | c["ik14_raw"].isin(all_h)
    known = c["ik14"].isin(known_h) | c["ik14_raw"].isin(known_h)
    in_chebi = c["chebi_status"].notna()
    named = (
        c["trivial_name"].astype(bool) | c["chebi_trivial"] | c["chebi_status"].eq("CHECKED")
    ).fillna(False)
    low_ann = c["max_annotation_level"] <= UNNAMED_MAX_ANNOTATION
    np_ev = c["np_evidence"]

    tier = pd.Series(pd.NA, index=c.index, dtype="string")
    reason = pd.Series(pd.NA, index=c.index, dtype="string")
    tier[known] = "Known-human"
    tier[~in_h & np_ev & named] = "Named-NP"
    tier[~in_h & np_ev & ~named & ~in_chebi & low_ann] = "Unnamed-NP"
    # exclusion reasons, first matching wins (assigned in reverse priority)
    rest = ~in_h & ~named
    reason[rest & ~low_ann] = "no_trivial_name_high_annotation"
    reason[rest & in_chebi] = "in_chebi_without_trivial_name"
    reason[~in_h & ~np_ev] = "no_np_evidence"
    reason[in_h & ~known] = "hmdb_expected_only"
    reason[tier.notna()] = pd.NA
    c["tier"], c["exclude_reason"] = tier, reason
    print(c["tier"].value_counts(dropna=False).to_string())
    print(c["exclude_reason"].value_counts().to_string())

    pool = c.rename(
        columns={
            "identifier": "coconut_id",
            "iupac_name": "iupac",
            "chemical_super_class": "superclass",
            "chemical_class": "class",
            "chemical_sub_class": "subclass",
            "direct_parent_classification": "direct_parent",
        }
    )[
        [
            "coconut_id", "smiles", "inchikey", "ik14", "name", "iupac", "mw", "bertz_ct",
            "n_fragments_in", "superclass", "class", "subclass", "direct_parent", "ik14_raw",
            "parent_id", "any_name", "trivial_name", "max_annotation_level", "has_organism",
            "has_doi", "vendor_only", "np_evidence", "chebi_status", "chebi_trivial", "is_drug",
            "tier", "exclude_reason",
        ]
    ]  # fmt: skip
    pool = pool.reset_index(drop=True)
    pool.to_parquet(out_path, index=False)
    print(f"wrote {len(pool)} -> {out_path}")


# --------------------------------------------------------------------------------------
# candidates
# --------------------------------------------------------------------------------------
def hmdb_agreement(pool: pd.DataFrame, hmdb: pd.DataFrame) -> pd.DataFrame:
    """Per pool molecule with an identical (full InChIKey) HMDB entry: does HMDB agree on
    superclass and class? Returns columns inchikey, hmdb_id, hmdb_class, agree_class,
    agree_superclass (one row per pool molecule; first HMDB entry if several)."""
    h = (
        hmdb.dropna(subset=["inchikey", "cf_class"])
        .drop_duplicates("inchikey")
        .rename(
            columns={
                "accession": "hmdb_id",
                "cf_super_class": "hmdb_superclass",
                "cf_class": "hmdb_class",
            }
        )[["inchikey", "hmdb_id", "hmdb_superclass", "hmdb_class"]]
    )
    m = pool[["inchikey", "superclass", "class"]].merge(h, on="inchikey")
    m["agree_class"] = m["class"] == m["hmdb_class"]
    m["agree_superclass"] = m["superclass"] == m["hmdb_superclass"]
    return m


def cmd_candidates(pool_path: Path, hmdb_path: Path, out_path: Path) -> None:
    pool = pd.read_parquet(pool_path)
    pool = pool[pool["tier"].notna()]
    agr = hmdb_agreement(pool, pd.read_parquet(hmdb_path))
    print(
        f"pool molecules with identical HMDB entry: {len(agr)}; "
        f"class agree {agr['agree_class'].mean():.3f}, "
        f"superclass agree {agr['agree_superclass'].mean():.3f}"
    )

    # Known-human tier only keeps molecules whose HMDB label agrees (paper §4.3)
    kh_ok = set(agr.loc[agr["agree_class"], "inchikey"])
    usable = pool[(pool["tier"] != "Known-human") | pool["inchikey"].isin(kh_ok)]

    keys = ["superclass", "class"]
    tiers = usable.groupby([*keys, "tier"]).size().unstack(fill_value=0)
    tiers = tiers.reindex(columns=list(TIERS), fill_value=0)
    xs = agr.groupby(keys).agg(xsrc_n=("agree_class", "size"), xsrc_agree=("agree_class", "mean"))
    div = usable.groupby(keys).agg(
        n_direct_parents=("direct_parent", "nunique"),
        median_bertz=("bertz_ct", "median"),
    )
    t = tiers.join(xs).join(div)
    t["xsrc_n"] = t["xsrc_n"].fillna(0).astype(int)
    t["total"] = t[list(TIERS)].sum(axis=1)
    t["min_tier"] = t[list(TIERS)].min(axis=1)

    t["ok_tiers"] = t["min_tier"] >= MIN_PER_TIER
    t["xsrc_status"] = "unverified"
    verified = t["xsrc_n"] >= MIN_XSRC_N
    t.loc[verified & (t["xsrc_agree"] >= MIN_XSRC_AGREE), "xsrc_status"] = "pass"
    t.loc[verified & (t["xsrc_agree"] < MIN_XSRC_AGREE), "xsrc_status"] = "fail"
    t["eligible"] = t["ok_tiers"] & (t["xsrc_status"] == "pass")
    t["xsrc_agree"] = t["xsrc_agree"].round(3)
    t["median_bertz"] = t["median_bertz"].round(0)

    t = t.sort_values(["eligible", "min_tier"], ascending=False)
    t.to_csv(out_path, lineterminator="\n")
    print(
        f"classes: {len(t)}; tier-ok {int(t['ok_tiers'].sum())}; "
        f"eligible {int(t['eligible'].sum())}"
    )
    print(t[t["ok_tiers"]].to_string())


# --------------------------------------------------------------------------------------
# sample
# --------------------------------------------------------------------------------------
def normalize_iupac(s: pd.Series) -> pd.Series:
    """Strip CDK-style markup from COCONUT IUPAC names: ~{S} -> S, ^{2,7} -> 2,7."""
    return s.str.replace(r"~\{([^}]*)\}", r"\1", regex=True).str.replace(
        r"\^\{([^}]*)\}", r"\1", regex=True
    )


def tier_quotas(avail: dict[str, int], n: int, offset: int) -> dict[str, int]:
    """Split n molecules over the tiers as evenly as possible. The remainder goes to tiers
    in a rotating order (offset = class index) so the benchmark totals stay ~1/3 each; a
    tier with too few candidates is topped up from the currently smallest other tier."""
    base, extra = divmod(n, len(TIERS))
    q = {
        t: min(avail[t], base + int((i - offset) % len(TIERS) < extra)) for i, t in enumerate(TIERS)
    }
    while sum(q.values()) < n:
        spare = [t for t in TIERS if avail[t] > q[t]]
        if not spare:
            raise ValueError(f"only {sum(avail.values())} candidates for {n} slots")
        q[min(spare, key=lambda t: (q[t], TIERS.index(t)))] += 1
    return q


def diverse_pick(
    cand: pd.DataFrame, k: int, dp_count: Counter[str], rng: np.random.Generator
) -> list[int]:
    """Pick k row labels from `cand` (columns direct_parent, _bin).

    Cycles over the complexity bins (Low -> Medium -> High, skipping exhausted bins);
    within a bin takes the direct parent picked least so far in this class (`dp_count`,
    shared across tiers; ties broken at random), then a random molecule of it. This
    spreads complexity within each tier.

    A direct parent is capped at MAX_PER_DIRECT_PARENT picks within this tier (e.g. lipid
    chain-length variants such as DG(x/y)); the cap takes precedence over the complexity
    cycle and is only relaxed when no other direct parent is left at all.
    """
    cand = cand.sample(frac=1.0, random_state=rng)
    pools: dict[tuple[int, str], list[int]] = {
        cast(tuple[int, str], key): list(g.index)
        for key, g in cand.groupby(["_bin", "direct_parent"], sort=True)
    }
    tier_count: Counter[str] = Counter()
    chosen: list[int] = []
    b = int(rng.integers(N_BINS))

    def options_in(bin_: int, capped: bool) -> list[str]:
        return sorted(
            dp
            for (bb, dp), lst in pools.items()
            if bb == bin_ and lst and not (capped and tier_count[dp] >= MAX_PER_DIRECT_PARENT)
        )

    while len(chosen) < k:
        options: list[str] = []
        for capped in (True, False):
            for _ in range(N_BINS):
                if options := options_in(b, capped):
                    break
                b = (b + 1) % N_BINS
            if options:
                break
        if not options:
            raise ValueError("ran out of candidates")
        least = min(dp_count[dp] for dp in options)
        best = [dp for dp in options if dp_count[dp] == least]
        dp = best[int(rng.integers(len(best)))]
        chosen.append(pools[(b, dp)].pop())
        dp_count[dp] += 1
        tier_count[dp] += 1
        b = (b + 1) % N_BINS
    return chosen


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_sample(
    pool_path: Path, hmdb_path: Path, candidates_path: Path, out_path: Path, force: bool
) -> None:
    if out_path.exists() and not force:
        raise SystemExit(f"{out_path} exists and is frozen; pass --force to overwrite")
    rng = np.random.default_rng(SEED)

    cand_tab = pd.read_csv(candidates_path).set_index("class")
    missing = [c for c in CLOSED_CLASSES if not cand_tab["eligible"].get(c, False)]
    if missing:
        raise SystemExit(f"closed-set classes no longer eligible: {missing}")

    pool = pd.read_parquet(pool_path)
    pool = pool[pool["tier"].notna() & pool["class"].isin(CLOSED_CLASSES)].copy()
    pool["tier"] = pool["tier"].astype(str)
    agr = hmdb_agreement(pool, pd.read_parquet(hmdb_path))
    pool = pool.merge(agr[["inchikey", "hmdb_id", "agree_class"]], on="inchikey", how="left")
    # Known-human: only molecules whose HMDB class label agrees (paper §4.3)
    pool = pool[(pool["tier"] != "Known-human") | pool["agree_class"].eq(True)]
    pool = pool.reset_index(drop=True)

    picks: list[int] = []
    for i, cls in enumerate(CLOSED_CLASSES):
        c = pool[pool["class"] == cls].copy()
        c["_bin"] = pd.qcut(c["bertz_ct"].rank(method="first"), N_BINS, labels=False)
        counts = c["tier"].value_counts().reindex(list(TIERS), fill_value=0)
        avail = {str(t): int(n) for t, n in counts.items()}
        quotas = tier_quotas(avail, PER_CLASS, offset=i)
        dp_count: Counter[str] = Counter()
        for t in TIERS:
            picks += diverse_pick(c[c["tier"] == t], quotas[t], dp_count, rng)

    b = pool.loc[picks].copy()
    b["iupac"] = normalize_iupac(b["iupac"])
    assert not b["iupac"].str.contains(r"[~^]\{", regex=True).any()
    b["complexity_tier"] = pd.qcut(b["bertz_ct"], N_BINS, labels=list(COMPLEXITY_LABELS))
    b = b.sample(frac=1.0, random_state=rng).reset_index(drop=True)
    b.insert(0, "mol_id", [f"BM{k:04d}" for k in range(1, len(b) + 1)])
    b = b[
        [
            "mol_id", "coconut_id", "inchikey", "smiles", "iupac", "name", "superclass",
            "class", "subclass", "direct_parent", "tier", "is_drug", "bertz_ct",
            "complexity_tier", "mw", "hmdb_id",
        ]
    ]  # fmt: skip
    b.to_csv(out_path, index=False, lineterminator="\n")

    dist = pd.crosstab(b["class"], b["tier"]).reindex(columns=list(TIERS), fill_value=0)
    manifest = {
        "seed": SEED,
        "per_class": PER_CLASS,
        "n": len(b),
        # data outside git; the output and candidate_classes.csv are versioned by git
        "inputs": {p.name: _sha256(p) for p in (pool_path, hmdb_path)},
        "tier_counts": b["tier"].value_counts().to_dict(),
        "complexity_counts": b["complexity_tier"].value_counts().to_dict(),
        "class_tier": {cls: dist.loc[cls].to_dict() for cls in dist.index},
    }
    out_path.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    print(f"wrote {len(b)} -> {out_path}")
    print(pd.crosstab(b["tier"], b["complexity_tier"], margins=True).to_string())
    unbalanced = dist[dist.max(axis=1) - dist.min(axis=1) > 1]
    print("classes with a backfilled tier:\n" + unbalanced.to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("clean")
    p.add_argument("coconut", type=Path, nargs="?", default=paths.COCONUT_RAW)
    p.add_argument("hmdb", type=Path, nargs="?", default=paths.HMDB_RAW)
    p.add_argument("chebi_compounds", type=Path, nargs="?", default=paths.CHEBI_COMPOUNDS)
    p.add_argument("chebi_names", type=Path, nargs="?", default=paths.CHEBI_NAMES)
    p.add_argument("out", type=Path, nargs="?", default=paths.POOL)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p = sub.add_parser("candidates")
    p.add_argument("pool", type=Path, nargs="?", default=paths.POOL)
    p.add_argument("hmdb", type=Path, nargs="?", default=paths.HMDB_RAW)
    p.add_argument("out", type=Path, nargs="?", default=paths.CANDIDATES)
    p = sub.add_parser("sample")
    p.add_argument("pool", type=Path, nargs="?", default=paths.POOL)
    p.add_argument("hmdb", type=Path, nargs="?", default=paths.HMDB_RAW)
    p.add_argument("candidates", type=Path, nargs="?", default=paths.CANDIDATES)
    p.add_argument("out", type=Path, nargs="?", default=paths.BENCHMARK)
    p.add_argument("--force", action="store_true", help="overwrite a frozen benchmark")
    a = ap.parse_args()
    if a.cmd == "clean":
        cmd_clean(a.coconut, a.hmdb, a.chebi_compounds, a.chebi_names, a.out, a.workers)
    elif a.cmd == "candidates":
        cmd_candidates(a.pool, a.hmdb, a.out)
    elif a.cmd == "sample":
        cmd_sample(a.pool, a.hmdb, a.candidates, a.out, a.force)


if __name__ == "__main__":
    main()
