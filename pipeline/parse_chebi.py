"""Parse ChEBI flat files (2.0 TSV format) -> structures with names, stars and status.

Usage:
    python -m pipeline.parse_chebi [<chebi_dir> <out_compounds.parquet> <out_names.parquet>]
Without arguments the default locations in paths.py are used.

<chebi_dir> must contain compounds.tsv.gz, structures.tsv.gz and names.tsv.gz from
https://ftp.ebi.ac.uk/pub/databases/chebi/flat_files/ (CC BY 4.0; cite ChEBI + release).

Outputs
    compounds  one row per ChEBI compound with a standard InChIKey: chebi_accession, status
               (CHECKED / OK / SUBMITTED), stars, ascii_name, inchikey, ik14
    names      one row per (compound, name): the compound's ascii_name plus every entry of
               names.tsv (synonyms, IUPAC names, INN, brand names ...), with ik14
"""

import sys
from pathlib import Path
from typing import Final

import pandas as pd

import paths

STATUS: Final = {"1": "CHECKED", "3": "OK", "7": "DEPRECATED", "9": "SUBMITTED"}


def main(chebi_dir: str, out_compounds: str, out_names: str) -> None:
    d = Path(chebi_dir)
    comp = pd.read_csv(
        d / "compounds.tsv.gz",
        sep="\t",
        dtype=str,
        usecols=["id", "chebi_accession", "status_id", "stars", "ascii_name"],
    )
    struct = pd.read_csv(
        d / "structures.tsv.gz",
        sep="\t",
        dtype=str,
        usecols=["compound_id", "standard_inchi_key", "default_structure"],
    )
    struct = struct[(struct["default_structure"] == "true") & struct["standard_inchi_key"].notna()]
    c = comp.merge(struct, left_on="id", right_on="compound_id")
    c = c[c["status_id"] != "7"]  # drop deprecated entries if any
    c = pd.DataFrame(
        {
            "compound_id": c["id"],
            "chebi_accession": c["chebi_accession"],
            "status": c["status_id"].map(STATUS),
            "stars": pd.to_numeric(c["stars"]),
            "ascii_name": c["ascii_name"],
            "inchikey": c["standard_inchi_key"],
            "ik14": c["standard_inchi_key"].str[:14],
        }
    )
    print(f"ChEBI compounds with InChIKey: {len(c)}")
    print(c["status"].value_counts().to_string())

    names = pd.read_csv(
        d / "names.tsv.gz", sep="\t", dtype=str, usecols=["compound_id", "ascii_name", "type"]
    )
    names = names.rename(columns={"ascii_name": "name"})
    main_names = c[["compound_id", "ascii_name"]].rename(columns={"ascii_name": "name"})
    main_names["type"] = "CHEBI NAME"
    allnames = pd.concat([main_names, names], ignore_index=True).dropna(subset=["name"])
    allnames = allnames.merge(c[["compound_id", "ik14"]], on="compound_id")
    allnames = allnames.drop_duplicates(["compound_id", "name"])
    print(f"ChEBI names (compounds with structure): {len(allnames)}")
    print(allnames["type"].value_counts().to_string())

    c.to_parquet(out_compounds, index=False)
    allnames.to_parquet(out_names, index=False)
    print(f"wrote {out_compounds}, {out_names}")


if __name__ == "__main__":
    args = sys.argv[1:] or [
        str(paths.CHEBI_DIR),
        str(paths.CHEBI_COMPOUNDS),
        str(paths.CHEBI_NAMES),
    ]
    if len(args) != 3:
        sys.exit(__doc__)
    main(*args)
