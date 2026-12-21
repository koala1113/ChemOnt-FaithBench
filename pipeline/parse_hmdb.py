"""Stream-parse HMDB metabolite XML(s) inside zip archives -> hmdb_raw.parquet.

Usage:
    python -m pipeline.parse_hmdb [<out.parquet> <zip1> [<zip2> ...]]
Without arguments the default locations in paths.py are used.

Each zip is expected to contain a single HMDB XML (e.g. serum_metabolites.xml).
Records are deduplicated by primary accession; the `specimens` column lists every
source file the metabolite appeared in.
"""

import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
from lxml import etree

import paths

NS = "{http://www.hmdb.ca}"
type Record = dict[str, str | None]

TOP_FIELDS = [
    "accession",
    "status",
    "name",
    "chemical_formula",
    "average_molecular_weight",
    "monisotopic_molecular_weight",
    "iupac_name",
    "traditional_iupac",
    "smiles",
    "inchikey",
]
TAX_FIELDS = [
    "kingdom",
    "super_class",
    "class",
    "sub_class",
    "direct_parent",
    "molecular_framework",
]


def _text(elem: etree._Element, tag: str) -> str | None:
    child = elem.find(NS + tag)  # direct child only
    if child is None or child.text is None:
        return None
    t = child.text.strip()
    return t or None


def _alternative_parents(tax: etree._Element | None) -> str | None:
    """ClassyFire alternative parents (ChemOnt node names), joined by '|'. None if absent."""
    if tax is None:
        return None
    names = sorted(
        {
            e.text.strip()
            for e in tax.iterfind(f"{NS}alternative_parents/{NS}alternative_parent")
            if e.text and e.text.strip()
        }
    )
    return "|".join(names) or None


def _origin_terms(elem: etree._Element) -> str | None:
    """All terms under ontology Disposition > Source (e.g. Endogenous, Food, Drug),
    joined by '|'. None if absent."""
    terms: set[str] = set()
    for d in elem.iterfind(f"{NS}ontology//{NS}descendant"):
        if _text(d, "term") == "Source":
            for sub in d.iterfind(f".//{NS}descendant/{NS}term"):
                if sub.text and sub.text.strip():
                    terms.add(sub.text.strip())
    return "|".join(sorted(terms)) or None


def iter_metabolites(zip_path: Path) -> Iterator[Record]:
    with zipfile.ZipFile(zip_path) as zf:
        xml_names = [n for n in zf.namelist() if n.endswith(".xml")]
        assert len(xml_names) == 1, f"{zip_path}: expected one XML, got {xml_names}"
        with zf.open(xml_names[0]) as fh:
            ctx = etree.iterparse(fh, events=("end",), tag=NS + "metabolite", huge_tree=True)
            for _, elem in ctx:
                rec: Record = {f: _text(elem, f) for f in TOP_FIELDS}
                tax = elem.find(NS + "taxonomy")
                for f in TAX_FIELDS:
                    rec[f"cf_{f}"] = _text(tax, f) if tax is not None else None
                rec["cf_alternative_parents"] = _alternative_parents(tax)
                rec["origin"] = _origin_terms(elem)
                yield rec
                elem.clear()
                parent = elem.getparent()
                while elem.getprevious() is not None:
                    del parent[0]


def main(out_path: str, zip_paths: list[str]) -> None:
    records: dict[str, Record] = {}
    specimens: dict[str, set[str]] = {}
    for zp in map(Path, zip_paths):
        specimen = zp.stem.replace("_metabolites", "")
        n = 0
        for rec in iter_metabolites(zp):
            n += 1
            acc = rec["accession"]
            assert acc is not None, "metabolite without accession"
            records.setdefault(acc, rec)
            specimens.setdefault(acc, set()).add(specimen)
        print(f"{zp.name}: {n} metabolites parsed", flush=True)

    df = pd.DataFrame(list(records.values()))
    df["specimens"] = ["|".join(sorted(specimens[a])) for a in records]
    for c in ["average_molecular_weight", "monisotopic_molecular_weight"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"wrote {len(df)} unique metabolites -> {out_path}")


if __name__ == "__main__":
    args = sys.argv[1:] or [str(paths.HMDB_RAW), *map(str, paths.HMDB_ZIPS)]
    if len(args) < 2:
        sys.exit(__doc__)
    main(args[0], args[1:])
