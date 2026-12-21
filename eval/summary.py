"""Aggregation over episode rows (eval/load.py): rates with bootstrap CIs, paired flips with
Holm correction and against the noise floor, the IUPAC-shortcut chain, the tier effect
controlled for complexity and class, cost (paper §5.4-5.6).

All CIs resample molecules (rows of one condition and repeat), percentile method.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score
from statsmodels.discrete.conditional_models import ConditionalLogit

import paths
from eval import metrics
from llm.schema import SUPERCLASS_OF

N_BOOT: Final = 2000
SEED: Final = 42
CI: Final = 0.95
# reference line: agreement of COCONUT and HMDB labels on the same molecule (6,201
# molecules in both). A cross-source agreement, not an upper bound on reproducing COCONUT
CROSS_SOURCE_AGREEMENT: Final = {"class": 0.898, "superclass": 0.931}
# DeepSeek list prices, USD per 1M tokens (checked 2026-12-16); peak = weekdays 01-04, 06-10 UTC
PRICE: Final = {
    "off_peak": {"hit": 0.003, "miss": 0.15, "out": 0.6},
    "peak": {"hit": 0.006, "miss": 0.3, "out": 1.2},
}

type Frame = Callable[[pd.DataFrame], float]
type Sums = Callable[[pd.DataFrame], tuple[np.ndarray, np.ndarray]]
type Boot = Callable[[pd.DataFrame, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Stat:
    """A statistic over episode rows.

    `sums` stats are a ratio of per-row sums (numerator, denominator; a mean is the ratio with
    denominator 1 where the value is defined) and bootstrap in one vectorized step. `frame`
    stats are computed on a resampled DataFrame, one resample at a time (slower), unless
    `boot_all` gives every resample at once (frame, row-index matrix -> one value per row).
    """

    sums: Sums | None = None
    frame: Frame | None = None
    boot_all: Boot | None = None

    def __call__(self, d: pd.DataFrame) -> float:
        if self.frame is not None:
            return self.frame(d)
        assert self.sums is not None
        num, den = self.sums(d)
        return float(num.sum() / den.sum()) if den.sum() else np.nan

    def n(self, d: pd.DataFrame) -> float:
        """The denominator actually used: rows where the statistic is defined, or the summed
        denominator of a ratio (e.g. tool calls); all rows for frame statistics."""
        if self.sums is None:
            return float(len(d))
        return float(self.sums(d)[1].sum())

    def boot(self, d: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
        if self.boot_all is not None:
            return self.boot_all(d, idx)
        if self.frame is not None:
            return np.array([self.frame(d.iloc[i]) for i in idx], dtype=float)
        assert self.sums is not None
        num, den = self.sums(d)
        with np.errstate(invalid="ignore", divide="ignore"):
            return num[idx].sum(axis=1) / den[idx].sum(axis=1)


def _values(s: pd.Series) -> np.ndarray:
    """Booleans / numbers as float, None and NaN as NaN."""
    return np.array([np.nan if v is None or v is pd.NA or v != v else float(v) for v in s])


def _mean_sums(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    defined = ~np.isnan(v)
    return np.where(defined, v, 0.0), defined.astype(float)


def rate(col: str) -> Stat:
    """Mean of a boolean / numeric column over rows where it is defined."""
    return Stat(sums=lambda d: _mean_sums(_values(d[col])))


def share(col: str, value: str) -> Stat:
    """Share of rows where `col` equals `value` (all rows in the denominator)."""
    return Stat(sums=lambda d: _mean_sums((d[col] == value).to_numpy(dtype=float)))


def conditional_rate(col: str, given: str) -> Stat:
    """Mean of `col` over rows where `given` is True (e.g. overrides when the tool was right)."""

    def sums(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        g = np.nan_to_num(_values(d[given])) == 1
        return np.where(g, np.nan_to_num(_values(d[col])), 0.0), g.astype(float)

    return Stat(sums=sums)


def ratio(num: str, den: str) -> Stat:
    """sum(num) / sum(den), e.g. tool errors per tool call."""
    return Stat(sums=lambda d: (np.nan_to_num(_values(d[num])), np.nan_to_num(_values(d[den]))))


def _micro(which: int) -> Stat:
    """Micro-averaged FG precision (0), recall (1) or F1 (2) over answered episodes."""

    def sums(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        tp, fp, fn = (np.nan_to_num(_values(d[c])) for c in ("fg_tp", "fg_fp", "fg_fn"))
        if which == 0:
            return tp, tp + fp
        if which == 1:
            return tp, tp + fn
        return 2 * tp, 2 * tp + fp + fn  # F1 = 2TP / (2TP + FP + FN)

    return Stat(sums=sums)


def macro_f1(d: pd.DataFrame) -> float:
    """Class macro-F1; a parse failure counts as a wrong prediction."""
    pred = d["pred_class"].fillna("<parse_failure>")
    labels = sorted(d["ref_class"].unique())
    # sklearn ships no stubs; pyright infers zero_division's type from its default "warn"
    f1 = f1_score(d["ref_class"], pred, labels=labels, average="macro", zero_division=0)  # pyright: ignore[reportArgumentType]
    return float(f1)


def superclass_balanced(d: pd.DataFrame) -> float:
    """Strict accuracy averaged over superclasses with equal weight."""
    return float(d.groupby("ref_superclass")["strict"].mean().mean())


def _counts(codes: np.ndarray, idx: np.ndarray, k: int, weights: np.ndarray | None = None
            ) -> np.ndarray:  # fmt: skip
    """Per resample (row of idx), the count (or summed weight) of each code 0..k-1."""
    n = len(idx)
    flat = (codes[idx] + (np.arange(n) * k)[:, None]).ravel()
    w = None if weights is None else weights[idx].ravel()
    return np.bincount(flat, weights=w, minlength=n * k).reshape(n, k)


def _row_means(values: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Mean over the present entries of each row, summed in label order as numpy does for the
    compacted row, so the result is bit-identical to the one-resample-at-a-time computation."""
    return np.array([v[m].sum() / m.sum() for v, m in zip(values, present, strict=True)])


def macro_f1_boot(d: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    """macro_f1 of every resample at once. As in f1_score(labels=the resample's reference
    classes, zero_division=0): F1 = 2 TP / (n_true + n_pred) per reference class present in
    the resample, averaged over those classes in sorted order; predictions of any other class
    (and parse failures) only lower recall."""
    ref = d["ref_class"].to_numpy(dtype=object)
    pred = d["pred_class"].fillna("<parse_failure>").to_numpy(dtype=object)
    labels = np.array(sorted(set(ref)), dtype=object)
    k = len(labels)
    r = np.searchsorted(labels, ref)
    pos = np.minimum(np.searchsorted(labels, pred), k - 1)
    p = np.where(labels[pos] == pred, pos, k)  # k: not a reference class
    n_true = _counts(r, idx, k + 1)[:, :k].astype(float)
    n_pred = _counts(p, idx, k + 1)[:, :k].astype(float)
    tp = _counts(r, idx, k + 1, (r == p).astype(float))[:, :k]
    present = n_true > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = 2.0 * tp / (1.0 * n_true + n_pred)
    return _row_means(f1, present)


def superclass_balanced_boot(d: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    """superclass_balanced of every resample at once (superclasses in sorted order, as groupby
    gives them)."""
    sup = d["ref_superclass"].to_numpy(dtype=object)
    labels = np.array(sorted(set(sup)), dtype=object)
    g = np.searchsorted(labels, sup)
    n = _counts(g, idx, len(labels)).astype(float)
    hit = _counts(g, idx, len(labels), d["strict"].to_numpy(dtype=float))
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = hit / n
    return _row_means(acc, n > 0)


STATS: Final[dict[str, Stat]] = {
    # classification
    "strict": rate("strict"),
    "acceptable": rate("acceptable"),
    "superclass": rate("superclass_ok"),
    "macro_f1": Stat(frame=macro_f1, boot_all=macro_f1_boot),
    "superclass_balanced": Stat(frame=superclass_balanced, boot_all=superclass_balanced_boot),
    "class_given_superclass": conditional_rate("strict", "superclass_ok_multi"),
    "hier_consistent": rate("hier_consistent"),
    "parse_failure": share("status", "parse_failure"),
    "repaired": share("status", "repaired"),
    "err_within": share("error_type", "within"),
    "err_outside": share("error_type", "outside"),
    # structural perception (answered episodes)
    "fg_precision_micro": _micro(0),
    "fg_recall_micro": _micro(1),
    "fg_f1_micro": _micro(2),
    "fg_f1_sample": rate("fg_f1"),
    "fg_exact": rate("fg_exact"),
    "hallucination": rate("hallucination"),
    "omission": rate("omission"),
    "aromatic_ok": rate("aromatic_ok"),
    "hetero_ok": rate("hetero_ok"),
    "ring_ok": rate("ring_ok"),
    # quadrants (N includes parse failures)
    "valid_state": rate("valid_state"),
    **{
        q: share("quadrant", q)
        for q in (
            "faithful_success",
            "right_for_wrong_reasons",
            "ontology_boundary_error",
            "total_failure",
        )
    },
}
GROUNDING_STATS: Final[dict[str, Stat]] = {
    "fg_tool_seen": rate("fg_tool_seen"),
    "fg_grounded": conditional_rate("fg_grounded", "fg_tool_seen"),
    "fg_tool_recall": rate("fg_tool_recall"),
    "fg_tool_precision": rate("fg_tool_precision"),
    "fg_override": conditional_rate("fg_override", "fg_tool_correct"),
    "fg_item_override": ratio("fg_items_overridden", "fg_items_tool_correct"),
    **{
        f"{f}_{s}": conditional_rate(
            f"{f}_{s}", f"{f}_tool_seen" if s == "grounded" else f"{f}_tool_correct"
        )
        for f in ("aromatic_ring", "heterocycle")
        for s in ("grounded", "override")
    },
}
AGENT_STATS: Final[dict[str, Stat]] = {
    "mean_rounds": rate("n_tool_rounds"),
    "mean_tool_calls": rate("n_tool_calls"),
    "forced_stop": rate("forced_stop"),
    "tool_error_rate": ratio("n_tool_errors", "n_tool_calls"),
    "transcription_error_rate": ratio("n_transcription_different", "n_tool_calls"),
    "fragment_query_rate": ratio("n_fragment_queries", "n_tool_calls"),
    "self_correction": ratio("n_self_corrected", "n_tool_errors"),
}


def bootstrap(
    d: pd.DataFrame, stat: Stat, n: int = N_BOOT, seed: int = SEED
) -> tuple[float, float]:
    """Percentile CI of `stat` over molecule resamples."""
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n, len(d)))
    vals = stat.boot(d, idx)
    if np.isnan(vals).all():
        return np.nan, np.nan
    lo, hi = np.nanpercentile(vals, [50 * (1 - CI), 50 * (1 + CI)])
    return float(lo), float(hi)


def table(
    ep: pd.DataFrame,
    by: list[str],
    stats: dict[str, Stat] = STATS,
    ci: bool = True,
) -> pd.DataFrame:
    """Long table: one row per (group, statistic) with value, CI and n (the statistic's own
    denominator, see Stat.n)."""
    ep = ep.assign(
        superclass_ok_multi=ep["superclass_ok"].astype(bool)
        & ep["ref_superclass"].map(metrics.has_sibling_classes)
    )
    rows = []
    for key, d in ep.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        for name, stat in stats.items():
            lo, hi = bootstrap(d, stat) if ci and len(d) > 1 else (np.nan, np.nan)
            rows.append(
                {
                    **dict(zip(by, key, strict=True)),
                    "stat": name,
                    "value": stat(d),
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "n": stat.n(d),
                }
            )
    return pd.DataFrame(rows)


def wide(long: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Point estimates, statistics as columns."""
    return long.pivot_table(index=by, columns="stat", values="value", sort=False)


# ---- paired comparisons -----------------------------------------------------------------------
def paired(ep: pd.DataFrame, a: str, b: str, col: str = "strict", repeat: int = 0) -> pd.DataFrame:
    """Per-molecule outcomes of condition a vs b (same repeat)."""
    d = ep[ep["repeat"] == repeat]
    x = d[d["condition"] == a].set_index("mol_id")[col].astype(bool)
    y = d[d["condition"] == b].set_index("mol_id")[col].astype(bool)
    return pd.concat({a: x, b: y}, axis=1, join="inner")


def flips(
    ep: pd.DataFrame, a: str, b: str, col: str = "strict", repeat: int = 0
) -> dict[str, object]:
    """a -> b: rescue (wrong -> right), distraction (right -> wrong), exact McNemar p."""
    p = paired(ep, a, b, col, repeat)
    rescue = int((~p[a] & p[b]).sum())
    distraction = int((p[a] & ~p[b]).sum())
    disc = rescue + distraction
    return {
        "a": a,
        "b": b,
        "metric": col,
        "n": len(p),
        "acc_a": float(p[a].mean()),
        "acc_b": float(p[b].mean()),
        "rescue": rescue,
        "distraction": distraction,
        "flip_rate": disc / len(p) if len(p) else np.nan,
        "mcnemar_p": binomtest(rescue, disc, 0.5).pvalue if disc else 1.0,
    }


def noise_floor(ep: pd.DataFrame, condition: str, col: str = "strict") -> dict[str, object]:
    """Noise floor: flip rate between repeats of one condition, per-molecule agreement and SD of
    accuracy."""
    d = ep[ep["condition"] == condition]
    wide_ = d.pivot_table(index="mol_id", columns="repeat", values=col, aggfunc="first").dropna()
    reps = list(wide_.columns)
    pair_flips = [
        float((wide_[i].astype(bool) != wide_[j].astype(bool)).mean())
        for k, i in enumerate(reps)
        for j in reps[k + 1 :]
    ]
    # a parse failure is an answer state of its own; fill before pivoting so it is not dropped
    pred = d.assign(pred_class=d["pred_class"].fillna("<parse_failure>")).pivot_table(
        index="mol_id", columns="repeat", values="pred_class", aggfunc="first"
    )
    pred = pred.loc[wide_.index]
    return {
        "condition": condition,
        "n_mols": len(wide_),
        "n_repeats": len(reps),
        "flip_rate": float(np.mean(pair_flips)) if pair_flips else np.nan,
        "answer_agreement": float((pred.nunique(axis=1) == 1).mean()),
        "acc_sd": float(wide_.astype(float).mean().std(ddof=1)) if len(reps) > 1 else np.nan,
    }


def full_repeats(ep: pd.DataFrame, conditions: Sequence[str]) -> list[int]:
    """Repeats run on every repeat-0 molecule in all of `conditions` (not just a noise sample)."""
    d = ep[ep["condition"].isin(conditions)]
    n0 = d[d["repeat"] == 0].groupby("condition")["mol_id"].nunique()
    per = d.groupby(["repeat", "condition"])["mol_id"].nunique().unstack()
    full = per.reindex(columns=n0.index).eq(n0).all(axis=1)
    return [int(r) for r in per.index[full.to_numpy()].to_numpy()]


def pooled_change(
    ep: pd.DataFrame,
    a: str,
    b: str,
    repeats: Sequence[int],
    col: str = "strict",
    n: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, object]:
    """G1 -> G3 replication: per molecule, b - a averaged over `repeats` (paired within a
    repeat); mean with a percentile CI over molecule resamples."""
    d = ep[ep["repeat"].isin(repeats) & ep["condition"].isin([a, b])]
    w = d.pivot_table(index="mol_id", columns=["condition", "repeat"], values=col).astype(float)
    w = w.dropna()
    diff = np.mean([w[(b, r)].to_numpy() - w[(a, r)].to_numpy() for r in repeats], axis=0)
    idx = np.random.default_rng(seed).integers(0, len(diff), size=(n, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(axis=1), [50 * (1 - CI), 50 * (1 + CI)])
    return {
        "a": a,
        "b": b,
        "repeats": " ".join(map(str, repeats)),
        "n": len(diff),
        "change": float(diff.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
    }


def holm(p: list[float] | np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (family = the values passed)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.minimum(1.0, (len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(adj)
    out[order] = np.maximum.accumulate(adj)
    return out


def flip_vs_noise(
    ep: pd.DataFrame, a: str, b: str, col: str = "strict", n: int = N_BOOT, seed: int = SEED
) -> dict[str, object]:
    """Is the a-vs-b flip rate above the repeat-to-repeat flip rate?

    On the molecules repeated in at least one of a, b: per molecule, `between` = share of
    (repeat of a, repeat of b) pairs that disagree on `col`, `within` = share of disagreeing
    repeat pairs inside a and inside b (pooled; a condition without repeats contributes
    none). Excess = mean(between - within), with a percentile CI over molecule resamples.
    NaN if neither condition was repeated."""
    d = ep[ep["condition"].isin([a, b])]
    wide_ = d.pivot_table(index="mol_id", columns=["condition", "repeat"], values=col)
    repeated = [
        c for c in (a, b) if c in wide_.columns.get_level_values(0) and wide_[c].shape[1] >= 2
    ]
    nan: dict[str, object] = {
        "a": a,
        "b": b,
        "noise_mols": 0,
        "between": np.nan,
        "within": np.nan,
        "excess": np.nan,
        "excess_lo": np.nan,
        "excess_hi": np.nan,
    }
    if not repeated:
        return nan
    wide_ = wide_.dropna(subset=[c for c in wide_.columns if c[0] in repeated]).dropna(axis=1)
    if wide_.empty:
        return nan
    # molecules x repeats (wide_[a] is a DataFrame: the columns are (condition, repeat))
    xa, xb = np.asarray(wide_[a], dtype=bool), np.asarray(wide_[b], dtype=bool)
    between = (xa[:, :, None] != xb[:, None, :]).mean(axis=(1, 2))
    within_pairs = [
        (x[:, i] != x[:, j])
        for c, x in ((a, xa), (b, xb))
        if c in repeated
        for i in range(x.shape[1])
        for j in range(i + 1, x.shape[1])
    ]
    within = np.mean(within_pairs, axis=0)
    diff = between - within
    idx = np.random.default_rng(seed).integers(0, len(diff), size=(n, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(axis=1), [50 * (1 - CI), 50 * (1 + CI)])
    return {
        "a": a,
        "b": b,
        "noise_mols": len(diff),
        "between": float(between.mean()),
        "within": float(within.mean()),
        "excess": float(diff.mean()),
        "excess_lo": float(lo),
        "excess_hi": float(hi),
    }


def tier_effect(
    ep: pd.DataFrame,
    condition: str,
    col: str = "strict",
    reference: str = "Unnamed-NP",
    repeat: int = 0,
) -> pd.DataFrame:
    """Odds ratios of `col` for each tier vs `reference`, controlling for complexity
    (standardized log BertzCT) and class. Class enters as strata of a conditional logistic
    regression, so the tier effect is estimated within classes; classes where every molecule
    is right (or every one wrong) carry no information and are left out (n, n_classes)."""
    d = ep[(ep["condition"] == condition) & (ep["repeat"] == repeat)]
    tiers = [t for t in sorted(d["tier"].unique()) if t != reference]
    x = pd.DataFrame({f"tier[{t}]": (d["tier"] == t).astype(float) for t in tiers})
    lb = np.log(d["bertz_ct"].astype(float))
    x["log_bertz_z"] = (lb - lb.mean()) / lb.std()
    y = d[col].astype(float)
    informative = y.groupby(d["ref_class"]).transform("nunique") > 1
    model = ConditionalLogit(y[informative], x[informative], groups=d["ref_class"][informative])
    fit = model.fit(disp=False)
    ci = fit.conf_int()
    return pd.DataFrame(
        {
            "condition": condition,
            "term": x.columns,
            "odds_ratio": np.exp(fit.params.to_numpy()),
            "or_lo": np.exp(ci.iloc[:, 0].to_numpy()),
            "or_hi": np.exp(ci.iloc[:, 1].to_numpy()),
            "p": fit.pvalues.to_numpy(),
            "n": int(informative.sum()),
            "n_classes": int(d.loc[informative, "ref_class"].nunique()),
        }
    )


# ---- two runs of the same design (e.g. thinking off vs on) ----------------------------------
def between_runs(
    a: pd.DataFrame, b: pd.DataFrame, condition: str, col: str = "strict", repeat: int = 0
) -> dict[str, object]:
    """Paired flips of one condition from run a to run b (same molecules), exact McNemar."""
    both = pd.concat(
        [
            a[a["condition"] == condition].assign(condition="a"),
            b[b["condition"] == condition].assign(condition="b"),
        ]
    )
    return {"condition": condition, **flips(both, "a", "b", col, repeat)}


def change_difference(
    a: pd.DataFrame,
    b: pd.DataFrame,
    x: str,
    y: str,
    col: str = "strict",
    repeat: int = 0,
    n: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, object]:
    """Does the x -> y change differ between run a and run b? Per molecule,
    (y - x in a) - (y - x in b); mean with a percentile CI over molecule resamples."""

    def wide_(e: pd.DataFrame) -> pd.DataFrame:
        d = e[(e["repeat"] == repeat) & e["condition"].isin([x, y])]
        return d.pivot_table(index="mol_id", columns="condition", values=col).astype(float)

    wa, wb = wide_(a), wide_(b)
    common = wa.dropna().index.intersection(wb.dropna().index)
    da = (wa.loc[common, y] - wa.loc[common, x]).to_numpy()
    db = (wb.loc[common, y] - wb.loc[common, x]).to_numpy()
    diff = da - db
    idx = np.random.default_rng(seed).integers(0, len(diff), size=(n, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(axis=1), [50 * (1 - CI), 50 * (1 + CI)])
    return {
        "x": x,
        "y": y,
        "n": len(diff),
        "change_a": float(da.mean()),
        "change_b": float(db.mean()),
        "difference": float(diff.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
    }


def _run_change(
    a: pd.DataFrame, b: pd.DataFrame, condition: str, col: str, repeat: int
) -> pd.DataFrame:
    """Per molecule: `col` in run b minus run a (same condition and repeat), with the tier."""

    def one(e: pd.DataFrame) -> pd.Series:
        d = e[(e["condition"] == condition) & (e["repeat"] == repeat)]
        return d.set_index("mol_id")[col].astype(float)

    change = (one(b) - one(a)).dropna().rename("change")
    tier = a.drop_duplicates("mol_id").set_index("mol_id")["tier"]
    return change.to_frame().join(tier)


def change_by_tier(
    a: pd.DataFrame,
    b: pd.DataFrame,
    condition: str,
    col: str = "strict",
    repeat: int = 0,
    n: int = N_BOOT,
    seed: int = SEED,
) -> pd.DataFrame:
    """Per tier, the mean change of `col` from run a to run b on the same molecules
    (e.g. canonical -> random SMILES), with a percentile CI over molecule resamples."""
    d = _run_change(a, b, condition, col, repeat)
    rng = np.random.default_rng(seed)
    rows = []
    for tier, g in d.groupby("tier", sort=True):
        v = g["change"].to_numpy()
        boot = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
        lo, hi = np.percentile(boot, [50 * (1 - CI), 50 * (1 + CI)])
        rows.append(
            {
                "condition": condition,
                "tier": tier,
                "n": len(v),
                "change": float(v.mean()),
                "ci_lo": float(lo),
                "ci_hi": float(hi),
            }
        )
    return pd.DataFrame(rows)


def tier_change_contrast(
    a: pd.DataFrame,
    b: pd.DataFrame,
    condition: str,
    focal: str = "Known-human",
    col: str = "strict",
    repeat: int = 0,
    n: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, object]:
    """Main comparison: change from run a to run b in the `focal` tier minus the change in
    the other tiers pooled; CI resamples molecules within the two groups."""
    d = _run_change(a, b, condition, col, repeat)
    f = d.loc[d["tier"] == focal, "change"].to_numpy()
    o = d.loc[d["tier"] != focal, "change"].to_numpy()
    rng = np.random.default_rng(seed)
    boot = f[rng.integers(0, len(f), size=(n, len(f)))].mean(axis=1) - o[
        rng.integers(0, len(o), size=(n, len(o)))
    ].mean(axis=1)
    lo, hi = np.percentile(boot, [50 * (1 - CI), 50 * (1 + CI)])
    return {
        "condition": condition,
        "focal": focal,
        "n_focal": len(f),
        "n_other": len(o),
        "change_focal": float(f.mean()),
        "change_other": float(o.mean()),
        "difference": float(f.mean() - o.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
    }


def iupac_shortcut(ep: pd.DataFrame, baselines: pd.DataFrame, repeat: int = 0) -> dict[str, object]:
    """RQ1 chain: G1 -> G4 rescues whose FG state did not improve, and how many of those
    the IUPAC keyword baseline also gets right."""
    d = ep[ep["repeat"] == repeat].set_index(["condition", "mol_id"])
    g1, g4 = d.loc["G1"], d.loc["G4"]
    common = g1.index.intersection(g4.index)
    g1, g4 = g1.loc[common], g4.loc[common]
    rescued = ~g1["strict"].astype(bool) & g4["strict"].astype(bool)
    no_fg_gain = g4["fg_f1"].fillna(0) <= g1["fg_f1"].fillna(0)
    shortcut = rescued & no_fg_gain
    iupac = baselines[baselines["baseline"] == "iupac"].set_index("mol_id")["pred_class"]
    iupac_right = iupac.reindex(common) == g4["ref_class"]
    return {
        "n": len(common),
        "rescued": int(rescued.sum()),
        "rescued_without_fg_gain": int(shortcut.sum()),
        "share_of_rescues": float(shortcut.sum() / rescued.sum()) if rescued.sum() else np.nan,
        "iupac_baseline_right_on_those": float(iupac_right[shortcut].mean())
        if shortcut.sum()
        else np.nan,
        "iupac_baseline_strict_overall": float((iupac.reindex(common) == g4["ref_class"]).mean()),
    }


def acceptable_without_pairs(ep: pd.DataFrame) -> pd.Series:
    """Is the answer the reference class or a class whose skeleton rule hits the molecule? This is
    A(m) without its third source, the class pairs on which COCONUT and HMDB disagree."""
    rules = pd.read_csv(paths.RULES).set_index("mol_id")["rule_hits"].fillna("")
    hits = {str(m): set(str(h).split("|")) for m, h in rules.items()}
    by_rule = [str(p) in hits[str(m)] for m, p in zip(ep["mol_id"], ep["pred_class"], strict=True)]
    return ep["strict"].astype(bool) | pd.Series(by_rule, index=ep.index)


def validity_thresholds(ep: pd.DataFrame) -> pd.DataFrame:
    """Share of wrong and of correct answers with a valid stated structure, when the thresholds on
    FG precision and recall change (core FGs and ring states as in the main definition).
    Precision and recall 1 mean that the stated FGs match the oracle exactly."""
    fixed = ~ep["core_hallucination"].astype(bool) & ep["ring_ok"].astype(bool)
    strict = ep["strict"].astype(bool)
    rows = []
    for p in (0.5, metrics.VALID_MIN_PRECISION, 0.9, 1.0):
        for r in (metrics.VALID_MIN_RECALL, 0.8, 1.0):
            valid = fixed & (ep["fg_precision"] >= p) & (ep["fg_recall"] >= r)
            for c in ["all", *sorted(ep["condition"].unique())]:
                d = (ep["condition"] == c) if c != "all" else pd.Series(True, index=ep.index)
                rows.append(
                    {
                        "condition": c,
                        "min_precision": p,
                        "min_recall": r,
                        "valid_among_wrong": float(valid[d & ~strict].mean()),
                        "valid_among_correct": float(valid[d & strict].mean()),
                    }
                )
    return pd.DataFrame(rows)


def confusion(ep: pd.DataFrame, condition: str, repeat: int = 0) -> pd.DataFrame:
    """Class confusion matrix, rows = reference, columns = prediction, blocked by superclass."""
    d = ep[(ep["condition"] == condition) & (ep["repeat"] == repeat)]
    order = sorted(SUPERCLASS_OF, key=lambda c: (SUPERCLASS_OF[c], c))
    cm = pd.crosstab(d["ref_class"], d["pred_class"].fillna("<parse_failure>"))
    cols = [c for c in order if c in cm.columns] + [c for c in cm.columns if c not in order]
    return cm.reindex(index=[c for c in order if c in cm.index], columns=cols, fill_value=0)


# ---- subsets for sensitivity analyses --------------------------------------------------------
def without(ep: pd.DataFrame, label_flagged: bool = True, drugs: bool = False) -> pd.DataFrame:
    keep = pd.Series(True, index=ep.index)
    if label_flagged:
        keep &= ~ep["label_flagged"].astype(bool)
    if drugs:
        keep &= ~ep["is_drug"].astype(bool)
    return ep[keep]


# ---- cost ------------------------------------------------------------------------------------
def is_peak(utc: str) -> bool:
    t = datetime.fromisoformat(utc)
    return t.weekday() < 5 and (1 <= t.hour < 4 or 6 <= t.hour < 10)


def episode_cost(ep: pd.DataFrame, peak: pd.Series | None = None) -> pd.Series:
    """USD per episode; off-peak prices unless `peak` says otherwise."""
    peak = pd.Series(False, index=ep.index) if peak is None else peak.astype(bool)
    out = pd.Series(0.0, index=ep.index)
    for name, price in PRICE.items():
        m = peak if name == "peak" else ~peak
        out[m] = (
            ep.loc[m, "cache_hit_tokens"] * price["hit"]
            + ep.loc[m, "cache_miss_tokens"] * price["miss"]
            + ep.loc[m, "completion_tokens"] * price["out"]
        ) / 1e6
    return out
