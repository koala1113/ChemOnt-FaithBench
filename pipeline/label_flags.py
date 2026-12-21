"""Collect benchmark molecules whose reference class was judged doubtful in the manual audits.

Sources (filled in by hand; paper §4.4):
  * class_rules_audit.csv - molecules whose reference class has a skeleton rule that
    does not hit them; verdict in {rule_narrow_fix, rule_narrow_keep, label_suspect,
    label_error}.
  * fg_audit_30.csv - the 30-molecule FG audit; a free-text note may flag the class
    label (listed explicitly in FG_AUDIT_FLAGS below).

Flagged molecules are NOT removed from the benchmark. Every headline metric is reported on
all 992 molecules and, as a sensitivity analysis, on the benchmark minus the flagged ones.

Usage:
  python -m pipeline.label_flags [<class_audit.csv> <fg_audit.csv> \
      <benchmark.csv> <out.csv>]
Without arguments the default locations in paths.py are used.
"""

import argparse
from pathlib import Path
from typing import Final

import pandas as pd

import paths

LABEL_VERDICTS: Final[tuple[str, ...]] = ("label_error", "label_suspect")
FG_AUDIT_FLAGS: Final[dict[str, str]] = {"BM0808": "label_suspect"}


def build(class_audit: pd.DataFrame, fg_audit: pd.DataFrame, bench: pd.DataFrame) -> pd.DataFrame:
    a = class_audit[class_audit["verdict"].isin(LABEL_VERDICTS)]
    rows = pd.DataFrame(
        {
            "mol_id": a["mol_id"],
            "flag": a["verdict"],
            "source": "class_rules_audit",
            "note": a["notes"],
        }
    )
    f = fg_audit[fg_audit["mol_id"].isin(list(FG_AUDIT_FLAGS))]
    rows_fg = pd.DataFrame(
        {
            "mol_id": f["mol_id"],
            "flag": f["mol_id"].map(FG_AUDIT_FLAGS),
            "source": "fg_audit",
            "note": f["notes"],
        }
    )
    out = pd.concat([rows, rows_fg], ignore_index=True).drop_duplicates("mol_id")
    unknown = set(out["mol_id"]) - set(bench["mol_id"])
    if unknown:
        raise ValueError(f"mol_ids not in the benchmark: {sorted(unknown)}")
    out = bench[["mol_id", "tier", "class"]].merge(out, on="mol_id")
    return out.sort_values("mol_id").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("class_audit", type=Path, nargs="?", default=paths.CLASS_AUDIT)
    ap.add_argument("fg_audit", type=Path, nargs="?", default=paths.FG_AUDIT)
    ap.add_argument("benchmark", type=Path, nargs="?", default=paths.BENCHMARK)
    ap.add_argument("out", type=Path, nargs="?", default=paths.LABEL_FLAGS)
    a = ap.parse_args()
    out = build(pd.read_csv(a.class_audit), pd.read_csv(a.fg_audit), pd.read_csv(a.benchmark))
    out.to_csv(a.out, index=False, lineterminator="\n")
    print(f"wrote {len(out)} -> {a.out}")
    print(out.groupby(["flag", "tier"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
