"""Read the COCONUT 2.0 full CSV (inside a zip) -> coconut_raw.parquet with the
columns needed for benchmark construction.

Usage:
    python -m pipeline.parse_coconut [<out.parquet> <coconut_csv.zip>]
Without arguments the default locations in paths.py are used.
"""

import sys
import zipfile
from pathlib import Path

import pandas as pd

import paths

USECOLS = [
    "identifier",
    "canonical_smiles",
    "standard_inchi_key",
    "name",
    "iupac_name",
    "annotation_level",
    "molecular_weight",
    "molecular_formula",
    "synonyms",
    "chemical_super_class",
    "chemical_class",
    "chemical_sub_class",
    "direct_parent_classification",
    "np_classifier_pathway",
    "np_classifier_superclass",
    "np_classifier_class",
    # provenance: source collections, literature and producing organisms ("|"-separated)
    "collections",
    "dois",
    "organisms",
]


def main(out_path: str, zip_path: str) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        assert len(csv_names) == 1, csv_names
        with zf.open(csv_names[0]) as fh:
            chunks = []
            for i, chunk in enumerate(
                pd.read_csv(fh, usecols=USECOLS, dtype=str, chunksize=100_000)
            ):
                chunks.append(chunk)
                print(f"chunk {i}: {sum(len(c) for c in chunks)} rows", flush=True)
    df = pd.concat(chunks, ignore_index=True)
    for c in USECOLS:
        df[c] = df[c].str.strip().replace("", pd.NA)
    df["molecular_weight"] = pd.to_numeric(df["molecular_weight"], errors="coerce")
    df["annotation_level"] = pd.to_numeric(df["annotation_level"], errors="coerce")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"wrote {len(df)} rows -> {out_path}")


if __name__ == "__main__":
    args = sys.argv[1:] or [str(paths.COCONUT_RAW), str(paths.COCONUT_ZIP)]
    if len(args) != 2:
        sys.exit(__doc__)
    main(args[0], args[1])
