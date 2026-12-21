"""All file locations of the project, in one place.

Two kinds of data:
  * BENCH (benchmark/, version-controlled): frozen, small or hand-made artifacts that
    define the benchmark - the molecule list, rule output, manifests, audits, label flags.
  * DATA (not version-controlled): raw downloads and the large intermediate tables that the
    scripts in pipeline/ regenerate from them. The environment variable
    CHEMONT_FAITHBENCH_DATA if set, else Datasets/ in the repository, else an existing
    Datasets/ next to it.

Scripts and notebooks import the names below instead of building paths themselves.
"""

import os
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parent
BENCH: Final = ROOT / "benchmark"


def _data_dir() -> Path:
    if env := os.environ.get("CHEMONT_FAITHBENCH_DATA"):
        return Path(env)
    inside, beside = ROOT / "Datasets", ROOT.parent / "Datasets"
    return beside if beside.is_dir() and not inside.is_dir() else inside


DATA: Final = _data_dir()
PROC: Final = DATA / "processed"

# ---- raw downloads (DATA) --------------------------------------------------------------
COCONUT_ZIP: Final = DATA / "COCONUT" / "coconut_csv-12-2026.zip"
HMDB_ZIPS: Final = (
    DATA / "HMDB" / "serum_metabolites.zip",
    DATA / "HMDB" / "urine_metabolites.zip",
)
CHEBI_DIR: Final = DATA / "ChEBI"
CHEMONT_OBO: Final = DATA / "ChemOnt" / "ChemOnt_2_1.obo"

# ---- regenerable intermediates (DATA/processed) ----------------------------------------
COCONUT_RAW: Final = PROC / "coconut_raw.parquet"
HMDB_RAW: Final = PROC / "hmdb_raw.parquet"
CHEBI_COMPOUNDS: Final = PROC / "chebi_compounds.parquet"
CHEBI_NAMES: Final = PROC / "chebi_names.parquet"
POOL: Final = PROC / "coconut_pool.parquet"
LGBM_MODEL: Final = PROC / "lgbm_pool.txt"  # baseline model (LightGBM text format)
LGBM_META: Final = PROC / "lgbm_pool.json"  # its class order, training-set counts, parameters

# ---- frozen benchmark artifacts (BENCH) ------------------------------------------------
CANDIDATES: Final = BENCH / "candidate_classes.csv"
BENCHMARK: Final = BENCH / "benchmark_v1.csv"
BENCHMARK_MANIFEST: Final = BENCH / "benchmark_v1.manifest.json"
RULES: Final = BENCH / "benchmark_v1_rules.csv"
CROSS_SOURCE_PAIRS: Final = BENCH / "cross_source_pairs.csv"
LABEL_FLAGS: Final = BENCH / "label_flags.csv"
# ClassyFire substituents of the benchmark's HMDB molecules (eval.oracle_vs_classyfire)
HMDB_SUBSTITUENTS: Final = BENCH / "hmdb_substituents.csv"
RANDOM_SMILES: Final = BENCH / "benchmark_v1_random_smiles.csv"  # paper §5.5

# ---- results (version-controlled, small) -------------------------------------------------
RESULTS: Final = ROOT / "results"
BASELINES: Final = RESULTS / "baselines.csv"
FIGURES: Final = ROOT / "figures"  # paper figures (eval/figures.py)
RUNS: Final = ROOT / "runs"  # LLM response caches and scored episodes (not version-controlled)

AUDIT: Final = BENCH / "audit"
# manual audits: the verdict and note columns are filled in by hand
FG_AUDIT: Final = AUDIT / "fg_audit_30.csv"
CLASS_AUDIT: Final = AUDIT / "class_rules_audit.csv"
ERROR_REVIEW: Final = AUDIT / "error_review_50.csv"  # sample drawn by eval.error_review
