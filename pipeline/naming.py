"""Classify COCONUT name strings and derive skeleton-level "has a trivial name" flags.

COCONUT's `name` / `synonyms` fields mix real trivial names with IUPAC-style systematic
names, vendor / database identifiers, CAS numbers, lipid shorthand and placeholders.
Only trivial names indicate that a compound has been studied/named (paper §4.3).

Two-pass classification:
1. Pattern rules give empty / identifier / lipid_shorthand / iupac / trivial.
2. Names flagged iupac only by *weak* signals (e.g. "Ochnaflavone-7"-O-methyl ether",
   "Quercetin 3-rutinoside") whose first word is a known trivial stem become
   trivial_derivative. Stems are single-word trivial names found in the data itself
   (e.g. "Quercetin", "Ochnaflavone"), minus systematic words (methyl, indole, alpha ...).
Both trivial and trivial_derivative count as a trivial name.
"""

import re
from typing import Final, Literal

import pandas as pd

type NameKind = Literal[
    "empty", "identifier", "lipid_shorthand", "iupac", "trivial_derivative", "trivial"
]
TRIVIAL_KINDS: Final = frozenset({"trivial", "trivial_derivative"})

# Vendor / database identifiers, CAS numbers and placeholders (checked first).
IDENTIFIER_PAT: Final = (
    r"^(?:No Data|AKOS\d|SMR\d|ZINC\d|CHEMBL\d|MLS\d|NSC[- ]?\d|SCHEMBL\d|BDBM\d|DTXSID"
    r"|HY-\w|CS-\w|MFCD\d|STL\d|CID ?\d|SpecPlus|NCGC\d|KBio|BRD-|UNII-|\d+-\d+-\d$"
    r"|[A-Z]{14}-[A-Z]{8,10}(?:-[A-Z]?)?$"  # an InChIKey (possibly truncated) used as a name
    r"|(?=(?:[A-Z]*\d){2})(?=(?:\d*[A-Z]){2})[A-Z0-9]{10}$"  # FDA UNII code: DMC4X8X3QA
    r"|[A-Z]{2,5}\d{4,}$"  # short code + 4+ digits: NPD9892
    r"|.*\d{5,}(?:-\d+)?$"  # ends in 5+ digits: LMPK12090004, Oprea1_582790, SW219883-1
    r"|[^A-Za-z]*$)"  # no letters at all: "(1", "123"
)
# Lipid shorthand: TG(16:0/18:1/18:2), TG(i-17:0/...), PC(16:0/0:0), Cer(d18:1/...),
# "Ac2PIM1 14:0_18:0", "C18:1DH Sphingomyelin", "OPC-6:0", "(...10E-d19:3)sphingosine".
# A chain either follows start / ( / _ / whitespace (optional d,t,m,C, i-/a-, O-/P- prefix),
# or follows a hyphen and is itself followed by end / ) _ whitespace. Ring locants such as
# "1,4:3,6-dianhydro", "6,7:4',5'-bis..." or "lanosta-7:9(11)" therefore do not match.
LIPID_PAT: Final = (
    r"(?:(?:^|[(/_\s])(?:[dtmC]|[ia]-|[OP]-)?\d+:\d+"
    r"|-[dtmC]?\d+:\d+(?=$|[/)_\s]))"
)
# Systematic-name signals. STRONG: CDK-style ~{R}, ring superscripts ^{2,7}, locant lists
# 2,3, stereo descriptors (2R), bracketed locants [1. WEAK: locant-hyphen-word 3-hydroxy,
# or word-hyphen-locant-hyphen as in "friedelan-3-one", "cholest-5-ene" (a trailing number
# as in the code names "JBIR-100" / "Pectenotoxin-6" is not a systematic signal).
# Weak signals also occur in trivial derivatives ("Bacosterol-3-O-glucoside"), see stems.
IUPAC_STRONG_PAT: Final = r"~\{|\^\{|\d,\d|\(\d+[RSEZ]\)|\[\d"
IUPAC_WEAK_PAT: Final = r"\d+-[a-z]|[a-z]{3,}-\d+-"

# A single-word trivial name (optionally with a short label: "Shizukanolide F", "(+)-Catechin").
_STEM_NAME_RE: Final = r"^\(?[+-]?\)?-?([A-Za-z]{5,})(?:\s+[A-Z0-9IVX]{1,4}\d?)?$"
# First word of a name (>= 5 letters) - compared against the stem lexicon.
_FIRST_WORD_RE: Final = r"^([A-Za-z]{5,})"
# Systematic words that also occur as stand-alone "names" in COCONUT and must not act as
# trivial stems: substituent prefixes (any *yl), descriptors, simple parent hydrides.
_STEM_STOP_SUFFIX: Final = re.compile(r"(?:yl|oic)$")  # methyl, benzyl; pentadecanoic
STEM_STOPWORDS: Final = frozenset(
    {
        # descriptors / placeholders
        "alpha", "gamma", "delta", "threo", "erythro", "trans", "tetrahydro", "compound",
        "sodium", "potassium", "calcium",
        # simple parent hydrides / heterocycles / functional parents (systematic stems)
        "propan", "butan", "pentan", "olean", "ursan", "lupan", "hopane", "androstane",
        "spirostan", "stigmastan", "caryolan", "phenanthren", "cholestan", "pregnan",
        "benzene", "phenol", "furan", "pyrrole", "pyrrolidine", "pyridine", "pyrazine",
        "thiophene", "thiazole", "indole", "quinoline", "benzofuran", "xanthene", "phenazin",
        "cyclohexane", "cyclohexene", "heptane", "pentadecane", "eicosane", "ethanone",
        "acetic", "nonanoic", "sulfurous", "acetamide", "benzeneacetamide",
    }
)  # fmt: skip


def _pattern_kind(s: pd.Series) -> pd.Series:
    # ALL-CAPS names ("2-{[(7-HYDROXY-2-OXO...") are lower-cased so the IUPAC signals,
    # written for lower-case morphemes, still apply; identifiers are matched case-insensitively.
    s = s.where(~s.str.isupper(), s.str.lower())
    kind = pd.Series("trivial", index=s.index, dtype="string")
    kind[s.str.contains(IUPAC_WEAK_PAT, regex=True)] = "iupac_weak"
    kind[s.str.contains(IUPAC_STRONG_PAT, regex=True)] = "iupac"
    kind[s.str.contains(LIPID_PAT, regex=True)] = "lipid_shorthand"
    kind[s.str.contains(IDENTIFIER_PAT, regex=True, case=False)] = "identifier"
    kind[s == ""] = "empty"
    return kind


def _clean(names: pd.Series) -> pd.Series:
    return names.fillna("").astype(str).str.strip()


def trivial_stems(names: pd.Series) -> frozenset[str]:
    """Lower-cased single-word trivial names found in `names` (minus systematic words)."""
    s = _clean(names)
    triv = s[_pattern_kind(s) == "trivial"]
    words = triv.str.extract(_STEM_NAME_RE, expand=False).dropna().str.lower()
    return frozenset(
        w for w in words.unique() if w not in STEM_STOPWORDS and not _STEM_STOP_SUFFIX.search(w)
    )


def name_kind(names: pd.Series, stems: frozenset[str] = frozenset()) -> pd.Series:
    """Vectorized classification of name strings into NameKind categories.
    Without `stems`, weakly systematic names are all classified as iupac."""
    s = _clean(names)
    kind = _pattern_kind(s)
    weak = kind == "iupac_weak"
    first = s.str.extract(_FIRST_WORD_RE, expand=False).str.lower()
    kind[weak & first.isin(stems)] = "trivial_derivative"
    kind[kind == "iupac_weak"] = "iupac"
    return kind


def all_names(df: pd.DataFrame) -> pd.Series:
    """All `name` values and `|`-separated synonyms of a COCONUT frame, non-empty."""
    syn = df["synonyms"].dropna().str.split("|").explode().str.strip()
    out = pd.concat([df["name"].dropna(), syn])
    return out[out != ""]


def entry_has_trivial_name(df: pd.DataFrame, stems: frozenset[str]) -> pd.Series:
    """Per COCONUT entry: True if `name` or any `|`-separated synonym is a trivial name
    (incl. trivial derivatives). A name identical to the entry's `iupac_name` never is."""
    name_ok = name_kind(df["name"], stems).isin(TRIVIAL_KINDS) & (df["name"] != df["iupac_name"])
    syn = df["synonyms"].fillna("").str.split("|").explode().str.strip()
    syn_ok = name_kind(syn, stems).isin(TRIVIAL_KINDS).groupby(level=0).any()
    return name_ok.fillna(False) | syn_ok.reindex(df.index, fill_value=False)


def skeleton_naming(df: pd.DataFrame, stems: frozenset[str]) -> pd.DataFrame:
    """Aggregate COCONUT entries to skeleton level (InChIKey first block).

    Expects columns standard_inchi_key, name, synonyms, iupac_name, annotation_level.
    Returns index ik14 with columns any_name, trivial_name, max_annotation_level.
    """
    d = df.dropna(subset=["standard_inchi_key"])
    out = pd.DataFrame(
        {
            "ik14": d["standard_inchi_key"].str[:14],
            "any_name": d["name"].notna() | d["synonyms"].notna(),
            "trivial_name": entry_has_trivial_name(d, stems),
            "annotation_level": d["annotation_level"],
        }
    )
    return out.groupby("ik14").agg(
        any_name=("any_name", "any"),
        trivial_name=("trivial_name", "any"),
        max_annotation_level=("annotation_level", "max"),
    )


def skeleton_has_trivial(ik14: pd.Series, names: pd.Series, stems: frozenset[str]) -> pd.Series:
    """For an external name table (e.g. ChEBI names): per skeleton key, does any of its
    names classify as a trivial name? `ik14` and `names` are aligned Series."""
    is_triv = name_kind(names.reset_index(drop=True), stems).isin(TRIVIAL_KINDS)
    return is_triv.groupby(ik14.reset_index(drop=True)).any()
