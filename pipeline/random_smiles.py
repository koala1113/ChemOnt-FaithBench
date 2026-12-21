"""Randomized (non-canonical) SMILES for the memorization probe (paper §5.5).

One random SMILES per benchmark molecule: the same molecule (same canonical SMILES with
stereochemistry, hence the same InChIKey) written in a different atom order. RDKit's random
SMILES depend on its version, so the output is frozen and version-controlled; a manifest
records the seed and the RDKit version.

A molecule whose random SMILES equals its canonical one is retried with the next seed (up to
MAX_TRIES); molecules too small to have another spelling keep the canonical string and are
flagged (same_as_canonical).

Usage (from the repository root):
    python -m pipeline.random_smiles [--seed 42] [--force]
"""

import argparse
import json
from pathlib import Path
from typing import Final

import pandas as pd
from rdkit import Chem, rdBase

import paths

SEED: Final = 42
MAX_TRIES: Final = 100


def random_smiles(smiles: str, seed: int) -> tuple[str, int]:
    """A random SMILES of the molecule that differs from `smiles` if possible, and the seed
    that produced it."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    canonical = Chem.MolToSmiles(mol)
    for k in range(MAX_TRIES):
        out = Chem.MolToRandomSmilesVect(mol, 1, randomSeed=seed + k)[0]
        back = Chem.MolFromSmiles(out)
        if back is None or Chem.MolToSmiles(back) != canonical:
            raise ValueError(f"random SMILES does not round-trip: {smiles} -> {out}")
        if out != smiles:
            return out, seed + k
    return smiles, seed


def build(bench: pd.DataFrame, seed: int) -> pd.DataFrame:
    rows = []
    for mol_id, smiles in zip(bench["mol_id"], bench["smiles"], strict=True):
        out, used = random_smiles(str(smiles), seed)
        rows.append(
            {
                "mol_id": mol_id,
                "smiles_random": out,
                "seed": used,
                "same_as_canonical": out == smiles,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, default=paths.RANDOM_SMILES)
    ap.add_argument("--force", action="store_true", help="overwrite the frozen file")
    a = ap.parse_args()
    if a.out.exists() and not a.force:
        raise SystemExit(f"{a.out} exists and is frozen; pass --force to overwrite")
    bench = pd.read_csv(paths.BENCHMARK)
    out = build(bench, a.seed)
    out.to_csv(a.out, index=False, lineterminator="\n")
    manifest = {
        "seed": a.seed,
        "max_tries": MAX_TRIES,
        "rdkit": rdBase.rdkitVersion,
        "n": len(out),
        "same_as_canonical": int(out["same_as_canonical"].sum()),
    }
    a.out.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"{len(out)} molecules -> {a.out}; same as canonical: {manifest['same_as_canonical']}")


if __name__ == "__main__":
    main()
