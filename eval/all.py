"""Regenerate every result table and figure from the cached runs (paper §8).

Usage (from the repository root; needs runs/*.jsonl, which are not version-controlled):
    python -m eval.all                  # every step below
    python -m eval.all --baselines      # also retrain the baselines (needs the COCONUT pool)
    python -m eval.all --no-figures     # tables only

Steps, in order (each is its own module and can be run alone):
    1. eval.report for every run (in parallel) -> runs/<name>_episodes.parquet and
       results/<name>_*.csv
    2. eval.fg_conventions        -> results/fg_conventions.csv
       eval.oracle_vs_classyfire  -> results/oracle_vs_classyfire.csv (from the extracted
                                     benchmark/hmdb_substituents.csv)
       eval.case_studies          -> results/case_studies.csv
       eval.error_review          -> benchmark/audit/error_review_50.csv (verdicts are kept)
    3. eval.figures               -> figures/*.pdf, *.png
Every step is deterministic (seeded bootstrap, no timestamps in the files), so on unchanged
inputs `git status` shows nothing after a run on the same system.
"""

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Final

import paths

# run name -> --prompt-version filter
REPORTS: Final[dict[str, list[str]]] = {
    "main": ["p2"],
    "rerun": ["p2"],
    "effort_none": ["p2"],
    "random_smiles": ["p2"],
}
TABLES: Final[tuple[str, ...]] = (
    "eval.fg_conventions",
    "eval.oracle_vs_classyfire",
    "eval.case_studies",
    "eval.error_review",
)


def step(module: str, *args: str) -> str:
    """Run `python -m module args` from the repository root; raise with its output if it fails.
    Its WARNING lines are passed on."""
    t = time.perf_counter()
    cmd = [sys.executable, "-m", module, *args]
    r = subprocess.run(cmd, cwd=paths.ROOT, capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        raise SystemExit(f"{' '.join(cmd[1:])} failed:\n{r.stdout}{r.stderr}")
    warnings = [line for line in r.stderr.splitlines() if line.startswith("WARNING")]
    return "\n".join([f"{' '.join(cmd[2:])}  ({time.perf_counter() - t:.0f} s)", *warnings])


def report(name: str) -> str:
    versions = REPORTS[name]
    args = [
        "--runs",
        (paths.RUNS / f"{name}.jsonl").relative_to(paths.ROOT).as_posix(),
        "--name",
        name,
    ]
    return step("eval.report", *args, "--prompt-version", *versions)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--baselines", action="store_true", help="also run baselines.run_baselines")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    missing = [n for n in REPORTS if not (paths.RUNS / f"{n}.jsonl").exists()]
    if missing:
        raise SystemExit(f"missing run caches in {paths.RUNS}: {', '.join(missing)}")
    if a.baselines:
        print(step("baselines.run_baselines"))
    with ThreadPoolExecutor(len(REPORTS)) as pool:  # one process per run
        for line in pool.map(report, REPORTS):
            print(line)
    for module in TABLES:
        print(step(module))
    if not a.no_figures:
        print(step("eval.figures"))


if __name__ == "__main__":
    main()
