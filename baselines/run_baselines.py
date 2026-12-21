"""The non-LLM baselines on the frozen benchmark (paper §5.1) -> results/baselines.csv.

    majority  the most frequent closed-set class in the COCONUT pool, for every molecule
    iupac     IUPAC keyword rules (iupac_rules.py); molecules no rule matches get the
              majority class
    lgbm      Morgan fingerprint (r=2, 2048 bits) + LightGBM trained on the COCONUT pool and
              evaluated once on the benchmark (the supervised reference). Training excludes
              every pool molecule that shares an InChIKey skeleton (first 14 characters) with
              a benchmark molecule, or the Murcko scaffold of a ring-containing one (acyclic
              benchmark molecules have an empty scaffold, so only the skeleton rule applies);
              at most CAP_PER_CLASS molecules per class, balanced class weights. The model is
              saved to paths.LGBM_MODEL (text format) with paths.LGBM_META.
    lgbm_cv   the same features, 5-fold stratified CV inside the benchmark (~25 training
              molecules per class); supplementary

Usage (from the repository root):  python -m baselines.run_baselines
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Final

import lightgbm as lgb
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import StratifiedKFold

import paths
from baselines import iupac_rules
from chem.closed_set import CLOSED_CLASSES
from llm.schema import SUPERCLASS_OF

SEED: Final = 42
N_FOLDS: Final = 5
CAP_PER_CLASS: Final = 2000
# LightGBM is fastest with one thread per physical core; os.cpu_count() counts logical ones
N_JOBS: Final = max(1, (os.cpu_count() or 2) // 2)
_COMMON: Final[dict[str, Any]] = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "colsample_bytree": 0.5,
    "random_state": SEED,
    "deterministic": True,
    "verbose": -1,
}
POOL_PARAMS: Final[dict[str, Any]] = {
    **_COMMON,
    "num_leaves": 31,
    "min_child_samples": 10,
    "n_jobs": N_JOBS,
}
CV_PARAMS: Final[dict[str, Any]] = {
    **_COMMON,
    "num_leaves": 15,
    "min_child_samples": 5,
    "n_jobs": 4,  # small folds: more threads only add overhead
}

rdBase.DisableLog("rdApp.*")


def majority_class() -> str:
    pool = pd.read_parquet(paths.POOL, columns=["class", "tier"])
    pool = pool[pool["tier"].notna() & pool["class"].isin(CLOSED_CLASSES)]
    return str(pool["class"].value_counts().idxmax())


def morgan(smiles: pd.Series) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles])


def scaffold(smiles: str) -> str:
    """Murcko scaffold SMILES; empty for acyclic molecules."""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(smiles))


def _scaffolds(smiles: list[str]) -> list[str]:
    return [scaffold(s) for s in smiles]


def parallel_scaffolds(smiles: pd.Series, chunk: int = 5000) -> pd.Series:
    """scaffold() over many molecules, one process per logical core."""
    items = smiles.tolist()
    batches = [items[i : i + chunk] for i in range(0, len(items), chunk)]
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        out = [s for batch in ex.map(_scaffolds, batches) for s in batch]
    return pd.Series(out, index=smiles.index)


def training_set(bench: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Closed-class pool molecules unrelated to the benchmark, capped per class."""
    pool = pd.read_parquet(paths.POOL, columns=["coconut_id", "smiles", "ik14", "class"])
    pool = pool[pool["class"].isin(CLOSED_CLASSES)]
    counts = {"closed_class_pool": len(pool)}
    bench_ik14 = set(bench["coconut_id"].map(pool.set_index("coconut_id")["ik14"]))
    pool = pool[~pool["ik14"].isin(bench_ik14)]
    counts["after_skeleton_exclusion"] = len(pool)
    bench_scaffolds = {s for s in bench["smiles"].map(scaffold) if s}
    pool = pool[~parallel_scaffolds(pool["smiles"]).isin(bench_scaffolds)]
    counts["after_scaffold_exclusion"] = len(pool)
    train = pd.concat(
        g.sample(min(len(g), CAP_PER_CLASS), random_state=SEED) for _, g in pool.groupby("class")
    )
    counts["train"] = len(train)
    return train, counts


def lgbm_pool(bench: pd.DataFrame) -> np.ndarray:
    """Train on the pool, save the model, predict the benchmark once."""
    train, counts = training_set(bench)
    model = lgb.LGBMClassifier(**POOL_PARAMS, class_weight="balanced")
    model.fit(morgan(train["smiles"]), train["class"].to_numpy())
    model.booster_.save_model(paths.LGBM_MODEL)
    meta = {
        "classes": [str(c) for c in model.classes_],  # column order of predict_proba
        "features": "Morgan r=2, 2048 bits (rdFingerprintGenerator)",
        "cap_per_class": CAP_PER_CLASS,
        "counts": counts,
        "train_per_class": train["class"].value_counts().sort_index().to_dict(),
        "params": {**POOL_PARAMS, "class_weight": "balanced"},
    }
    paths.LGBM_META.write_text(json.dumps(meta, indent=2) + "\n", "utf-8", newline="\n")
    print(f"lgbm training set: {counts}")
    return np.asarray(model.predict(morgan(bench["smiles"])))


def lgbm_cv(bench: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold class predictions and fold index for every molecule."""
    x = morgan(bench["smiles"])
    y = bench["class"].to_numpy()
    pred = np.empty(len(bench), dtype=object)
    fold = np.empty(len(bench), dtype=int)
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (tr, te) in enumerate(cv.split(x, y)):
        model = lgb.LGBMClassifier(**CV_PARAMS)
        model.fit(x[tr], y[tr])
        pred[te] = model.predict(x[te])
        fold[te] = k
    return pred, fold


def main() -> None:
    bench = pd.read_csv(paths.BENCHMARK).merge(
        pd.read_csv(paths.RULES)[["mol_id", "acceptable_classes"]], on="mol_id"
    )
    maj = majority_class()
    iupac = bench["iupac"].map(iupac_rules.predict)
    pool_pred = lgbm_pool(bench)
    cv_pred, fold = lgbm_cv(bench)
    frames = []
    for name, pred, extra in (
        ("majority", pd.Series(maj, index=bench.index), {}),
        ("iupac", iupac.fillna(maj), {"rule_matched": iupac.notna()}),
        ("lgbm", pd.Series(pool_pred, index=bench.index), {}),
        ("lgbm_cv", pd.Series(cv_pred, index=bench.index), {"fold": fold}),
    ):
        frames.append(
            pd.DataFrame(
                {
                    "mol_id": bench["mol_id"],
                    "baseline": name,
                    "pred_superclass": pred.map(SUPERCLASS_OF),
                    "pred_class": pred,
                    **extra,
                }
            )
        )
    out = pd.concat(frames, ignore_index=True)
    paths.RESULTS.mkdir(exist_ok=True)
    out.to_csv(paths.BASELINES, index=False, lineterminator="\n")

    j = out.merge(bench[["mol_id", "class", "superclass", "acceptable_classes"]], on="mol_id")
    acceptable = [
        p in a.split("|") for p, a in zip(j["pred_class"], j["acceptable_classes"], strict=True)
    ]
    j["strict"] = j["pred_class"] == j["class"]
    j["acceptable"] = acceptable
    j["superclass_ok"] = j["pred_superclass"] == j["superclass"]
    summary = j.groupby("baseline")[["strict", "acceptable", "superclass_ok"]].mean().round(3)
    print(f"majority class: {maj}")
    print(f"IUPAC rules matched {iupac.notna().mean():.1%} of the benchmark")
    print(summary.to_string())
    print(f"wrote {len(out)} rows -> {paths.BASELINES}; model -> {paths.LGBM_MODEL}")


if __name__ == "__main__":
    main()
