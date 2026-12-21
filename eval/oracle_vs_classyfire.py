"""External check of the FG oracle against ClassyFire's substituent annotations (paper §5.3).

HMDB ships, for each metabolite, the ClassyFire "substituents" (the chemical entities
ClassyFire detected). For the benchmark molecules that have an HMDB entry (the Known-human
tier), each oracle FG is compared with the ClassyFire substituents that name the same group.
FGs that ClassyFire does not annotate systematically (e.g. it almost never lists "Olefin" or
"Enol") have few ClassyFire positives; the table shows the counts, so this is visible.

Usage (from the repository root):
    python -m eval.oracle_vs_classyfire            # compare (extracts if the file is missing)
    python -m eval.oracle_vs_classyfire --extract  # re-extract from the HMDB zips

Writes
    benchmark/hmdb_substituents.csv         mol_id, hmdb_id, substituents (|-joined); small
                                            and frozen, so the comparison runs without the
                                            HMDB downloads
    results/oracle_vs_classyfire.csv        per FG: both / oracle only / ClassyFire only /
                                            neither, agreement and Cohen's kappa
"""

import argparse
import zipfile
from collections.abc import Iterator
from typing import Final

import pandas as pd
from lxml import etree

import paths
from chem.fg_vocab import FG_NAMES, fg_set

NS: Final = "{http://www.hmdb.ca}"

# oracle FG -> ClassyFire substituents that name it (any one of them counts)
CLASSYFIRE: Final[dict[str, frozenset[str]]] = {
    k: frozenset(v)
    for k, v in {
        "alcohol": ("Primary alcohol", "Secondary alcohol", "Tertiary alcohol"),
        "phenol": ("Phenol", "1-hydroxy-2-unsubstituted benzenoid",
                   "1-hydroxy-4-unsubstituted benzenoid"),
        "enol": ("Enol",),
        "ether": ("Ether", "Dialkyl ether", "Alkyl aryl ether", "Diaryl ether"),
        "epoxide": ("Oxirane", "Epoxide"),
        "hemiacetal": ("Hemiacetal",),
        "acetal": ("Acetal",),
        "glycosidic_bond": ("Glycosyl compound", "O-glycosyl compound", "N-glycosyl compound",
                            "C-glycosyl compound"),
        "aldehyde": ("Aldehyde",),
        "ketone": ("Ketone",),
        # ClassyFire names quinones by ring system (no "Hydroquinone": that is a diol)
        "quinone": ("Quinone", "O-quinone", "P-benzoquinone", "Naphthoquinone",
                    "Anthraquinone", "9,10-anthraquinone", "Hydroxyanthraquinone",
                    "Phenanthraquinone", "Isoquinoline quinone", "Indolequinone",
                    "Prenylbenzoquinone"),
        "carboxylic_acid": ("Carboxylic acid",),
        "ester": ("Carboxylic acid ester",),
        "lactone": ("Lactone",),
        "amide": ("Carboxamide group", "Primary carboxylic acid amide",
                  "Secondary carboxylic acid amide", "Tertiary carboxylic acid amide"),
        "lactam": ("Lactam",),
        "urea": ("Urea",),
        "carbamate": ("Carbamic acid ester",),
        "primary_amine": ("Primary amine",),
        "secondary_amine": ("Secondary amine",),
        "tertiary_amine": ("Tertiary amine",),
        "quaternary_ammonium": ("Quaternary ammonium salt", "Tetraalkylammonium salt"),
        "n_oxide": ("N-oxide", "Amine oxide"),
        "imine": ("Imine", "Ketimine", "Aldimine"),
        "amidine_guanidine": ("Guanidine", "Amidine", "Carboxylic acid amidine"),
        "nitrile": ("Nitrile",),
        "nitro": ("Organic nitro compound",),
        "thiol": ("Thiol", "Alkylthiol", "Arylthiol"),
        "sulfide": ("Thioether", "Dialkylthioether", "Organic disulfide"),
        "sulfate": ("Sulfuric acid ester", "Sulfuric acid monoester", "Sulfuric acid diester"),
        "sulfonyl_sulfinyl": ("Sulfonyl", "Sulfoxide", "Sulfinyl compound",
                              "Organosulfonic acid", "Organosulfonic acid amide"),
        "phosphate": ("Organic phosphoric acid derivative", "Phosphoric acid ester"),
        "halide": ("Organohalogen compound",),
        "alkene": ("Olefin", "Cyclic olefin", "Cycloalkene"),
        "alkyne": ("Alkyne", "Acetylide"),
    }.items()
}  # fmt: skip
assert set(CLASSYFIRE) == set(FG_NAMES), set(FG_NAMES) ^ set(CLASSYFIRE)


def _substituents(zip_path: str, wanted: set[str]) -> Iterator[tuple[str, list[str]]]:
    """(accession, substituents) for the wanted HMDB ids (primary or secondary accession)."""
    with zipfile.ZipFile(zip_path) as zf:
        xml = next(n for n in zf.namelist() if n.endswith(".xml"))
        with zf.open(xml) as fh:
            for _, el in etree.iterparse(fh, events=("end",), tag=NS + "metabolite",
                                         huge_tree=True):  # fmt: skip
                ids = {el.findtext(NS + "accession")} | {
                    e.text for e in el.iterfind(f"{NS}secondary_accessions/{NS}accession")
                }
                tax = el.find(NS + "taxonomy")
                subs = (
                    [str(e.text) for e in tax.iterfind(f"{NS}substituents/{NS}substituent")]
                    if tax is not None
                    else []
                )
                for i in ids & wanted:
                    yield str(i), subs
                el.clear()
                while el.getprevious() is not None:
                    del el.getparent()[0]


def extract() -> pd.DataFrame:
    """ClassyFire substituents of every benchmark molecule that has an HMDB id."""
    bench = pd.read_csv(paths.BENCHMARK).dropna(subset=["hmdb_id"])
    wanted = set(bench["hmdb_id"])
    found: dict[str, list[str]] = {}
    for z in paths.HMDB_ZIPS:
        for acc, subs in _substituents(str(z), wanted):
            found.setdefault(acc, subs)
    missing = wanted - set(found)
    if missing:
        raise SystemExit(f"{len(missing)} HMDB ids not found, e.g. {sorted(missing)[:3]}")
    return pd.DataFrame(
        {
            "mol_id": bench["mol_id"],
            "hmdb_id": bench["hmdb_id"],
            "substituents": ["|".join(sorted(found[h])) for h in bench["hmdb_id"]],
        }
    ).sort_values("mol_id", ignore_index=True)


def compare(subs: pd.DataFrame) -> pd.DataFrame:
    """Per FG: 2x2 counts of oracle vs ClassyFire over the molecules, agreement and kappa."""
    smiles = pd.read_csv(paths.BENCHMARK).set_index("mol_id")["smiles"]
    oracle = {m: fg_set(str(smiles[m])) for m in subs["mol_id"]}
    cf = {m: set(str(s).split("|")) for m, s in zip(subs["mol_id"], subs["substituents"],
                                                     strict=True)}  # fmt: skip
    rows = []
    for fg in FG_NAMES:
        o = pd.Series([fg in oracle[m] for m in subs["mol_id"]])
        c = pd.Series([bool(cf[m] & CLASSYFIRE[fg]) for m in subs["mol_id"]])
        n = len(o)
        both, o_only, c_only = int((o & c).sum()), int((o & ~c).sum()), int((~o & c).sum())
        agree = (n - o_only - c_only) / n
        expected = (o.mean() * c.mean()) + ((1 - o.mean()) * (1 - c.mean()))
        kappa = (agree - expected) / (1 - expected) if expected < 1 else float("nan")
        rows.append({"fg": fg, "both": both, "oracle_only": o_only, "classyfire_only": c_only,
                     "neither": n - both - o_only - c_only, "agreement": agree,
                     "kappa": kappa})  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="FG oracle vs ClassyFire substituents.")
    p.add_argument("--extract", action="store_true", help="re-extract from the HMDB zips")
    args = p.parse_args()
    if args.extract or not paths.HMDB_SUBSTITUENTS.exists():
        s = extract()
        s.to_csv(paths.HMDB_SUBSTITUENTS, index=False, lineterminator="\n")
        print(f"{paths.HMDB_SUBSTITUENTS}: {len(s)} molecules")
    t = compare(pd.read_csv(paths.HMDB_SUBSTITUENTS, keep_default_na=False))
    f = paths.RESULTS / "oracle_vs_classyfire.csv"
    t.to_csv(f, index=False, lineterminator="\n", float_format="%.4f")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
