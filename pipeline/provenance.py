"""Evidence that a COCONUT skeleton is a real, documented natural product (paper §4.3).

COCONUT aggregates ~70 collections. Some are vendor catalogs or large "NP-like"
virtual/derivative libraries; a compound found ONLY there has no evidence of having been
isolated from an organism. Evidence of a real NP: a producing organism or a literature
DOI on any entry of the skeleton, and at least one non-vendor source collection.
"""

from typing import Final, cast

import pandas as pd

# Vendor catalogs and large NP-like / derivative libraries (no isolation evidence).
VENDOR_COLLECTIONS: Final = frozenset(
    {
        "Super Natural II",
        "Supernatural3",
        "ZINC NP",
        "InterBioScreen Ltd",
        "AnalytiCon Discovery NPs",
        "Specs Natural Products",
        "Indofine Chemical Company",
    }
)


def _split(s: pd.Series) -> pd.Series:
    parts = s.fillna("").str.split("|")
    return parts.map(lambda xs: [x.strip() for x in cast(list[str], xs) if x.strip()])


def skeleton_provenance(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate COCONUT entries to skeleton level (InChIKey first block).

    Expects columns standard_inchi_key, collections, dois, organisms.
    Returns index ik14 with bool columns has_organism, has_doi, vendor_only, np_evidence.
    """
    d = df.dropna(subset=["standard_inchi_key"])
    cols = _split(d["collections"])
    non_vendor = cols.map(lambda xs: any(x not in VENDOR_COLLECTIONS for x in cast(list[str], xs)))
    e = pd.DataFrame(
        {
            "ik14": d["standard_inchi_key"].str[:14],
            "has_organism": d["organisms"].notna(),
            "has_doi": d["dois"].notna(),
            "non_vendor": non_vendor,
        }
    )
    g = e.groupby("ik14").agg(
        has_organism=("has_organism", "any"),
        has_doi=("has_doi", "any"),
        non_vendor=("non_vendor", "any"),
    )
    g["vendor_only"] = ~g["non_vendor"]
    g["np_evidence"] = (g["has_organism"] | g["has_doi"]) & g["non_vendor"]
    return g.drop(columns="non_vendor")
