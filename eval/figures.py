"""Paper figures (paper §5, §6, Appendix A). One function per figure.

Usage (from the repository root; needs the scored episodes that eval.report writes to runs/):
    python -m eval.figures                         # every figure -> figures/<name>.pdf and .png
    python -m eval.figures --only accuracy         # a subset

Inputs: runs/{main,effort_none,random_smiles}_episodes.parquet, results/{main,effort_none}_
{summary,flips}.csv, results/baselines.csv. Statistics come from eval/summary.py (or the result
tables eval.report wrote with it); this module only arranges and draws them.

Colors: blue, orange and aqua for categories, green and purple for wrong answers within and
outside the acceptable set, a blue ramp for the tiers, blue vs red for rescue vs distraction.
"""

import argparse
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import marsilea as ma
import marsilea.plotter as mp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adjustText import adjust_text
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, AnchoredText
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Patch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.textpath import TextPath, TextToPath
from matplotlib.ticker import FuncFormatter, NullFormatter
from matplotlib.transforms import offset_copy
from numpy.typing import ArrayLike
from pycirclize import Circos
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D  # type: ignore[import-not-found]  # no stub in rdkit-stubs
from rdkit.Geometry import Point3D

import paths
from chem.fg_vocab import FG_NAMES
from eval import case_studies, load, summary
from llm.schema import SUPERCLASS_OF

# ---- palette and layout ----------------------------------------------------------------------
INK: Final = "#191919"
INK2: Final = "#666666"
GRID: Final = "#e7e7e7"
AXIS: Final = "#c2c2c2"
BLUE: Final = "#257de0"
ORANGE: Final = "#f47230"
# wrong answers within / outside the acceptable set (structure, panel c, and error_flows); not
# blue / orange, which mean thinking on / off and correct / wrong elsewhere
WITHIN: Final = "#1a9e8f"
OUTSIDE: Final = "#6a3d9a"
AQUA: Final = "#00b894"
RED: Final = "#ec4647"
BLUE_RAMP: Final = (
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
    "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e",
)  # fmt: skip
TIERS: Final = ("Known-human", "Named-NP", "Unnamed-NP")
TIER_COLOR: Final = {"Known-human": "#0f4a96", "Named-NP": "#257de0", "Unnamed-NP": "#84b9f3"}
EFFORTS: Final = ("low", "none")
EFFORT_COLOR: Final = {"low": BLUE, "none": ORANGE}
EFFORT_LABEL: Final = {"low": "Thinking on", "none": "Thinking off"}
CONDS: Final = ("G1", "G2", "G3", "G4", "G5", "G6")
PARADIGM: Final = {"G1": "Prompt", "G2": "Report", "G3": "Agent"} | {
    "G4": "Prompt",
    "G5": "Report",
    "G6": "Agent",
}
# conditions are named G1-G6 on the axes (the captions spell them out). On condition axes they
# are grouped by paradigm, SMILES next to +IUPAC: G1 G4 | G2 G5 | G3 G6; SMILES markers filled,
# +IUPAC markers open
COND_LABEL: Final = {c: c for c in CONDS}
POS: Final = {"G1": -0.2, "G4": 0.2, "G2": 0.8, "G5": 1.2, "G3": 1.8, "G6": 2.2}
IUPAC: Final = frozenset({"G4", "G5", "G6"})
COMPLEXITY: Final = ("Low", "Medium", "High")
# comparison family (paper §5.6), in reading order: tools on SMILES, tools with IUPAC, the name
COMPARISONS: Final = (
    ("G1", "G2"), ("G1", "G3"), ("G2", "G3"),
    ("G4", "G5"), ("G4", "G6"), ("G5", "G6"),
    ("G1", "G4"), ("G2", "G5"), ("G3", "G6"),
)  # fmt: skip
# superclass names for annotations, longest first: where a name does not fit its block or arc,
# the next one is used (the captions spell the short codes out)
SUPERCLASS_NAMES: Final = {
    "Benzenoids": ("Benzenoids", "Benz."),
    "Lipids and lipid-like molecules": ("Lipids and lipid-like molecules", "Lipids", "Lip."),
    "Nucleosides, nucleotides, and analogues": ("Nucleosides", "Nucl."),
    "Organic acids and derivatives": ("Organic acids", "Acids"),
    "Organic oxygen compounds": ("Organic oxygen compounds", "Organic oxygen", "Org. O"),
    "Organoheterocyclic compounds": ("Organoheterocyclic compounds", "Organoheterocycles", "Het."),
    "Phenylpropanoids and polyketides": (
        "Phenylpropanoids and polyketides",
        "Phenylpropanoids",
        "PP",
    ),
}
FULL_WIDTH: Final = 7.0  # inches, two-column page width
ALPHA: Final = 0.05


def style() -> None:
    """Publication defaults: Arial 7 pt, hairline recessive axes, embedded TrueType in PDF."""
    # pycirclize and marsilea change rcParams when imported (legend padding, savefig); start
    # from matplotlib's defaults so every figure is drawn under the same settings
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            # Liberation Sans has the widths of Arial and is common on Linux
            "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.titlesize": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.titlelocation": "left",
            "axes.titlepad": 4,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.frameon": False,
            "legend.handlelength": 1.2,
            "legend.handletextpad": 0.4,
            "legend.columnspacing": 1.0,
            "legend.borderaxespad": 0.2,
            "lines.linewidth": 1.0,
            "lines.solid_capstyle": "round",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "chemont-faithbench",  # stable element ids across runs
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def text_width(s: str, size: float, weight: str = "normal") -> float:
    """Width of a text in points, in the rcParams family (Arial)."""
    font = FontProperties(size=size, weight=weight)
    return TextToPath().get_text_width_height_descent(s, font, ismath=False)[0]


def fit_name(superclass: str, room_pt: float, size: float) -> str | None:
    """The longest of the superclass's names that is at most room_pt long at this font size."""
    for name in SUPERCLASS_NAMES[superclass]:
        if text_width(name, size) <= room_pt:
            return name
    return None


def ring_text(ax: Axes, deg: float, r: float, text: str, size: float, color: str) -> None:
    """Text bent along a circle in a pyCirclize polar axes (0 deg at the top, clockwise), centered
    on angle deg and radius r. The glyph outlines are mapped from flat (x along, y up) to (angle,
    radius); on the lower half the text runs the other way so that it never reads upside down."""
    font = FontProperties(size=size)
    glyphs = TextPath((0, 0), text, prop=font)
    cap = TextPath((0, 0), "H", prop=font).get_extents().height
    x, y = glyphs.vertices.T
    x = x - glyphs.get_extents().width / 2
    y = y - cap / 2  # center the capitals on r
    to_pt = 72 / ax.figure.dpi
    lo, hi = ax.transData.transform([(0.0, r - 1), (0.0, r + 1)])
    per_pt = 2 / (float(np.hypot(*(hi - lo))) * to_pt)  # data units per point
    center = ax.transAxes.transform((0.5, 0.5))
    r_pt = float(np.hypot(*((lo + hi) / 2 - center))) * to_pt  # radius r, in points
    flip = 90 < deg % 360 < 270
    sign = -1 if flip else 1
    theta = np.radians(deg) + sign * x / r_pt
    radius = r + sign * y * per_pt
    path = MplPath(np.column_stack([theta, radius]), glyphs.codes)
    # not clipped: the polar axes would cut everything beyond its outer radius
    ax.add_patch(PathPatch(path, facecolor=color, lw=0, transform=ax.transData, clip_on=False))


def class_order() -> list[str]:
    """The 32 classes grouped by superclass, alphabetical within each (confusion, error_flows)."""
    return sorted(SUPERCLASS_OF, key=lambda c: (SUPERCLASS_OF[c], c))


# ---- data ------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Data:
    """Everything the figures draw from."""

    episodes: dict[str, pd.DataFrame]  # effort -> scored episodes (all repeats), canonical SMILES
    random: pd.DataFrame  # random SMILES, thinking on
    results: dict[str, pd.DataFrame]  # effort -> results/<run>_summary.csv
    flips: dict[str, pd.DataFrame]  # effort -> results/<run>_flips.csv
    baselines: pd.Series  # baseline -> Strict accuracy on the benchmark


RUN_NAME: Final = {"low": "main", "none": "effort_none"}


def _episodes(name: str) -> pd.DataFrame:
    f = paths.RUNS / f"{name}_episodes.parquet"
    if not f.exists():
        raise SystemExit(f"{f} not found: run `python -m eval.report` for runs/{name}.jsonl first")
    ep = pd.read_parquet(f)
    # one price for every run (off-peak list price), so costs compare across runs
    return ep.assign(cost_offpeak=summary.episode_cost(ep))


def load_data() -> Data:
    """Read the scored runs and result tables."""
    mols = load.molecules().set_index("mol_id")["class"]
    base = pd.read_csv(paths.BASELINES)
    strict = (base["pred_class"] == base["mol_id"].map(mols)).groupby(base["baseline"]).mean()
    return Data(
        episodes={e: _episodes(RUN_NAME[e]) for e in EFFORTS},
        random=_episodes("random_smiles"),
        results={e: pd.read_csv(paths.RESULTS / f"{RUN_NAME[e]}_summary.csv") for e in EFFORTS},
        flips={e: pd.read_csv(paths.RESULTS / f"{RUN_NAME[e]}_flips.csv") for e in EFFORTS},
        baselines=strict,
    )


def stat(results: pd.DataFrame, name: str) -> pd.DataFrame:
    """One statistic per condition (value, ci_lo, ci_hi), in condition order."""
    return results[results["stat"] == name].set_index("condition").reindex(list(CONDS))


# ---- drawing helpers -------------------------------------------------------------------------
def panel(ax: Axes, letter: str) -> None:
    """Mark `ax` as panel `letter` (drawn by place_letters). Panel descriptions go in the
    captions (figures/captions.md), not in the figure."""
    ax.set_gid(letter)


def place_letters(fig: Figure) -> Figure:
    """Bold lower-case panel letters, aligned with the left edge of each panel (tick labels
    included), just above the plot area."""
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
    inv = fig.transFigure.inverted()
    for ax in fig.axes:
        letter = ax.get_gid()
        if not letter:
            continue
        bbox = ax.get_tightbbox(renderer, bbox_extra_artists=[])  # axes and ticks, no legends
        assert bbox is not None
        left = inv.transform(bbox.p0)[0]
        top = inv.transform(ax.get_window_extent(renderer).p1)[1]
        fig.text(
            left,
            top,
            letter,
            transform=offset_copy(fig.transFigure, fig=fig, y=4, units="points"),
            fontsize=9,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
    return fig


def percent_axis(ax: Axes, axis: str = "y", decimals: int = 0) -> None:
    fmt = FuncFormatter(lambda v, _: f"{v:.{decimals}%}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def cpos(conds: Sequence[str] = CONDS, horizontal: bool = False) -> np.ndarray:
    """Axis positions of conditions (grouped by paradigm); negated when they run down y."""
    p = np.array([POS[c] for c in conds], dtype=float)
    return -p if horizontal else p


def condition_xaxis(ax: Axes) -> None:
    """Six conditions on x, paired by paradigm."""
    order = sorted(CONDS, key=POS.__getitem__)
    ax.set_xticks(cpos(order), [COND_LABEL[c] for c in order])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.5, 2.5)
    ax.grid(axis="x", visible=False)


def condition_yaxis(ax: Axes) -> None:
    """Six conditions down y, paired by paradigm."""
    order = sorted(CONDS, key=POS.__getitem__)
    ax.set_yticks(cpos(order, horizontal=True), [COND_LABEL[c] for c in order])
    ax.set_ylim(-2.5, 0.5)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)


def marker_style(color: str, filled: bool = True, size: float = 4.4) -> dict[str, object]:
    """Filled marker with a surface ring, or an open marker of the same visible size (the
    open ring is drawn on the outline, so it gets a smaller nominal size)."""
    if filled:
        return {"ms": size, "mfc": color, "mec": "white", "mew": 0.6}
    return {"ms": size - 1.1, "mfc": "white", "mec": color, "mew": 0.85}


def input_handles() -> list[Line2D]:
    """Legend entries for the input encoding: filled = SMILES only, open = +IUPAC name."""
    return [
        legend_handle(INK2, "o", True, "SMILES"),
        legend_handle(INK2, "o", False, "+IUPAC"),
    ]


def legend_rows(target: Axes | Figure, rows: Sequence[Sequence[Artist]], **kw: object) -> None:
    """Legend laid out by rows (matplotlib fills columns first): each row one group of
    entries, short rows padded with invisible entries."""
    ncol = max(len(r) for r in rows)
    blank = Line2D([], [], ls="none")
    grid = [[*r, *[blank] * (ncol - len(r))] for r in rows]
    handles = [grid[i][j] for j in range(ncol) for i in range(len(grid))]
    labels = ["" if h is blank else str(h.get_label()) for h in handles]
    target.legend(handles, labels, ncol=ncol, **kw)  # type: ignore[arg-type]


def dots(
    ax: Axes,
    x: np.ndarray,
    y: pd.Series,
    lo: pd.Series,
    hi: pd.Series,
    color: str,
    label: str,
    marker: str = "o",
    horizontal: bool = False,
    filled: bool = True,
) -> None:
    """Point estimate with a 95% CI whisker; surface-colored ring around the marker."""
    if horizontal:
        ax.hlines(x, lo, hi, color=color, lw=0.75, alpha=0.7, zorder=2)
        xs, ys = y, x
    else:
        ax.vlines(x, lo, hi, color=color, lw=0.75, alpha=0.7, zorder=2)
        xs, ys = x, y
    ax.plot(
        xs,
        ys,
        ls="none",
        marker=marker,
        color=color,
        label=label,
        zorder=3,
        **marker_style(color, filled),  # type: ignore[arg-type]
    )


def condition_dots(
    ax: Axes,
    frame: pd.DataFrame,
    offset: float,
    color: str,
    label: str,
    horizontal: bool = False,
    cols: tuple[str, str, str] = ("value", "ci_lo", "ci_hi"),
) -> None:
    """One series over the six conditions (frame indexed by condition): SMILES conditions
    filled, +IUPAC open; `offset` dodges the series within a condition."""
    for iupac in (False, True):
        cs = [c for c in CONDS if (c in IUPAC) == iupac]
        d = frame.loc[cs]
        pos = cpos(cs, horizontal) + offset
        v, lo, hi = (d[k] for k in cols)
        dots(ax, pos, v, lo, hi, color, "" if iupac else label, horizontal=horizontal,
             filled=not iupac)  # fmt: skip


def ci_gap(p: pd.DataFrame, q: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Ends of the gap between two CIs, row by row: from the top of the lower series' CI to the
    bottom of the higher one's, whichever series that is."""
    p_low = (p["value"] <= q["value"]).to_numpy(dtype=bool)
    lo = np.where(p_low, p["ci_hi"], q["ci_hi"])
    return lo, np.where(p_low, q["ci_lo"], p["ci_lo"])


def signed(points: float) -> str:
    """A change in points with its sign, minus set as a true minus."""
    return f"{points:+.0f}".replace("-", "\N{MINUS SIGN}")


def reference_line(ax: Axes, value: float, horizontal: bool = True) -> None:
    """Dashed gray reference line across the plot (named in the caption)."""
    draw = ax.axhline if horizontal else ax.axvline
    draw(value, color="#a8a8a8", lw=0.7, ls=(0, (4, 3)), zorder=1)


def legend_handle(color: str, marker: str = "o", filled: bool = True, label: str = "") -> Line2D:
    return Line2D(
        [],
        [],
        ls="none",
        marker=marker,
        label=label,
        **marker_style(color, filled),  # type: ignore[arg-type]
    )


# ---- figures ---------------------------------------------------------------------------------
POOL_SIZE: Final = 362_226  # molecules after cleaning (paper §4.2; the pool is not in git)


# width of each overview icon, inches
ICONS: Final = {"database": 0.17, "molecule": 0.23, "gear": 0.16, "speech": 0.17, "check": 0.075,
                "cross": 0.06}  # fmt: skip


def draw_icon(ax: Axes, kind: str, x: float, y: float, color: str) -> None:
    """A line icon centered on (x, y), in an axes measured in inches."""
    lw = 1.3 if kind in ("check", "cross") else 0.8

    def line(xs: ArrayLike, ys: ArrayLike) -> None:
        ax.plot(x + np.asarray(xs), y + np.asarray(ys), color=color, lw=lw, zorder=6,
                solid_capstyle="round", solid_joinstyle="round")  # fmt: skip

    def patch(p: Patch) -> None:
        p.set(edgecolor=color, linewidth=lw, zorder=6)
        ax.add_patch(p)

    if kind == "database":
        w, h, t = 0.085, 0.075, np.linspace(np.pi, 2 * np.pi, 40)
        patch(Ellipse((x, y + h), 2 * w, 0.052, fc="none"))
        for level in (-h, 0):
            line(w * np.cos(t), level + 0.026 * np.sin(t))
        for side in (-w, w):
            line([side, side], [-h, h])
    elif kind == "molecule":  # chroman, a benzopyran; the small circle is the oxygen
        r = 0.066
        d = r * np.sqrt(3) / 2
        t = np.deg2rad(np.arange(30, 391, 60))
        hx, hy = r * np.cos(t), r * np.sin(t)
        line(hx - d, hy)
        for i in (1, 3, 5):
            line(0.7 * hx[i : i + 2] - d, 0.7 * hy[i : i + 2])
        ring = [3, 2, 1, 0, 5]
        line(hx[ring] + d, hy[ring])
        for i in (3, 5):  # the two C-O bonds, cut short of the oxygen
            line([0.64 * hx[4] + 0.36 * hx[i] + d, hx[i] + d], [0.64 * hy[4] + 0.36 * hy[i], hy[i]])
        patch(Circle((x + d, y - r), 0.015, fc="none"))
    elif kind == "gear":
        teeth = 2 * np.pi * np.arange(8)[:, None] / 8 + np.array([-0.27, -0.17, 0.17, 0.27])
        r = np.array([0.057, 0.078, 0.078, 0.057])
        xy = np.column_stack([(r * np.cos(teeth)).ravel(), (r * np.sin(teeth)).ravel()])
        patch(Polygon(xy + (x, y), fc="none", joinstyle="round"))
        patch(Circle((x, y), 0.024, fc="none"))
    elif kind == "speech":
        style = "round,pad=0,rounding_size=0.025"
        patch(FancyBboxPatch((x - 0.085, y - 0.035), 0.17, 0.105, boxstyle=style, fc="none"))
        line([-0.045, -0.05, -0.005], [-0.035, -0.075, -0.035])
        for dx in (-0.04, 0, 0.04):
            ax.add_patch(Circle((x + dx, y + 0.018), 0.009, fc=color, ec="none", zorder=6))
    elif kind == "check":
        line([-0.0375, -0.0125, 0.0375], [0, -0.03, 0.035])
    else:
        for s in (-1, 1):
            line([-0.028, 0.028], [-0.03 * s, 0.03 * s])


def plot_overview(data: Data) -> Figure:
    """Study overview (paper §5): (a) benchmark, (b) the six conditions, (c) scoring, with BM0576
    under G1 as the example. A drawing in inches; the pool size and the tiers are
    fixed, the other counts come from the data and the vocabulary."""
    w_fig, h_fig = FULL_WIDTH, 3.3
    note = "#404040"  # secondary text: darker than INK2, which is faint at this size on gray
    fig = plt.figure(figsize=(w_fig, h_fig))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w_fig)
    ax.set_ylim(0, h_fig)
    ax.set_axis_off()

    def box(x: float, y: float, w: float, h: float, fc: str = "white", ec: str = AXIS,
            zorder: float = 2) -> None:  # fmt: skip
        style = "round,pad=0,rounding_size=0.03"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=0.7,
                                    zorder=zorder))  # fmt: skip

    def text(x: float, y: float, s: str, size: float = 6.5, color: str = INK, ha: str = "center",
             **kw: object) -> None:  # fmt: skip
        ax.text(x, y, s, fontsize=size, color=color, ha=ha, va="center", zorder=5, **kw)  # type: ignore[arg-type]

    def labeled_icon(kind: str, mid: float, y: float, s: str, size: float = 6.5, color: str = INK,
                     icon_color: str = INK2, weight: str = "normal") -> None:  # fmt: skip
        """An icon and its text, centered together on `mid`."""
        gap, wide = (0.03 if kind in ("check", "cross") else 0.07), text_width(s, size, weight) / 72
        left = mid - (ICONS[kind] + gap + wide) / 2
        draw_icon(ax, kind, left + ICONS[kind] / 2, y, icon_color)
        text(left + ICONS[kind] + gap, y, s, size, color, ha="left", fontweight=weight)

    def arrow(x0: float, y0: float, x1: float, y1: float) -> None:
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                     lw=0.8, color=INK2, shrinkA=0, shrinkB=0,
                                     zorder=4))  # fmt: skip

    for x, w, letter, title in (
        (0.05, 1.72, "a", "Benchmark"),
        (2.02, 2.52, "b", "Six conditions"),
        (4.79, 2.16, "c", "Scoring"),
    ):
        box(x, 0.06, w, h_fig - 0.12, fc="#f5f5f5", ec="none", zorder=0)
        text(x + 0.09, h_fig - 0.2, letter, 9, ha="left", fontweight="bold")
        text(x + 0.26, h_fig - 0.2, title, 7.5, ha="left", fontweight="bold")
    arrow(1.79, 1.72, 2.0, 1.72)
    arrow(4.56, 1.72, 4.77, 1.72)

    # (a) sources -> pool -> benchmark
    n_mol = data.episodes["low"]["mol_id"].nunique()
    n_class = len(class_order())
    x, w = 0.17, 1.48
    mid = x + w / 2
    box(x, 2.38, w, 0.5)
    labeled_icon("database", mid, 2.72, "COCONUT")
    text(mid, 2.52, "HMDB and ChEBI for tier assignment", 5.8, note)
    arrow(mid, 2.38, mid, 2.03)
    text(mid + 0.07, 2.205, "clean, deduplicate", 5.8, note, ha="left")
    box(x, 1.69, w, 0.34)
    labeled_icon("molecule", mid, 1.86, f"{POOL_SIZE:,} molecules")
    arrow(mid, 1.69, mid, 1.34)
    text(mid + 0.07, 1.515, "stratified sample", 5.8, note, ha="left")
    box(x, 0.18, w, 1.16)
    text(mid, 1.2, f"{n_mol} molecules", fontweight="bold")
    text(mid, 1.03, f"{n_class} classes × {len(TIERS)} tiers", 6)
    for i, t in enumerate(TIERS):
        y = 0.72 - i * 0.2
        ax.add_patch(Rectangle((x + 0.24, y), 0.13, 0.13, fc=TIER_COLOR[t], lw=0, zorder=4))
        text(x + 0.45, y + 0.06, t, 6, ha="left")

    # (b) the 2x3 design, the tools and the model
    gx, gy, cw, ch = 2.62, 2.02, 0.6, 0.32  # grid origin and cell size
    for j, name in enumerate(("Prompt", "Report", "Agent")):
        # one column per paradigm: its two inputs belong together, and tools reach both
        box(gx + j * cw + 0.03, gy - 0.03, cw - 0.06, 2 * ch + 0.32, fc="#e4e4e4", ec="none",
            zorder=1)  # fmt: skip
        text(gx + (j + 0.5) * cw, gy + 2 * ch + 0.14, name, fontweight="bold")
    for i, name in enumerate(("SMILES", "+IUPAC")):
        y = gy + (1 - i) * ch
        text(gx - 0.05, y + ch / 2, name, 6.2, ha="right")
        for j in range(3):
            box(gx + j * cw + 0.08, y + 0.03, cw - 0.16, ch - 0.06)
            text(gx + (j + 0.5) * cw, y + ch / 2, CONDS[3 * i + j])
    box(gx + cw + 0.03, 1.2, 2 * cw - 0.06, 0.42, fc="#e3effc", ec=BLUE)
    labeled_icon("gear", gx + 2 * cw, 1.49, "RDKit tools", icon_color=BLUE)
    text(gx + 2 * cw, 1.32, "properties, rings, FGs, SMARTS", 4.9, note)
    report, out, back = gx + 1.5 * cw, gx + 2.42 * cw, gx + 2.6 * cw
    arrow(report, 1.62, report, gy - 0.03)
    arrow(out, gy - 0.03, out, 1.62)
    arrow(back, 1.62, back, gy - 0.03)
    text(report - 0.05, 1.82, "once", 5.6, note, ha="right")
    text(back + 0.05, 1.82, "loop", 5.6, note, ha="left")
    x, w = 2.12, 2.32
    mid = x + w / 2
    box(x, 0.18, w, 0.68)
    labeled_icon("speech", mid, 0.7, "DeepSeek-V4.1-Flash", weight="bold")
    text(mid, 0.52, f"same system prompt: {n_class} classes, {len(FG_NAMES)} FGs", 5.8, note)
    for e, dx in zip(EFFORTS, (-0.81, 0.17), strict=True):
        ax.plot(mid + dx, 0.31, "o", ms=4, color=EFFORT_COLOR[e], zorder=5)
        text(mid + dx + 0.08, 0.31, EFFORT_LABEL[e], 6, ha="left")

    # (c) one answer, judged twice, and the quadrants it can fall into
    x, w = 4.89, 1.96
    box(x, 2.28, w, 0.62)
    text(x + 0.08, 2.79, "Example answer (BM0576, G1)", 5.8, note, ha="left")
    text(x + 0.08, 2.6, "class: Benzopyrans", 6, ha="left")
    true = "groups: ether, ketone, "
    text(x + 0.08, 2.42, true, 6, ha="left")
    text(x + 0.08 + text_width(true, 6) / 72, 2.42, "epoxide", 6, RED, ha="left", fontweight="bold")
    half = 0.47
    for mid, name, against, icon, verdict, color in (
        (x + 0.47, "Class", "vs ClassyFire label", "check", "correct", BLUE),
        (x + 1.49, "Structure", "vs RDKit oracle", "cross", "invalid", RED),
    ):
        arrow(mid, 2.28, mid, 2.05)
        box(mid - half, 1.52, 2 * half, 0.53)
        text(mid, 1.94, name, fontweight="bold")
        text(mid, 1.79, against, 5.4, note)
        labeled_icon(icon, mid, 1.63, verdict, 6, color, color, "bold")
    # the two verdicts together pick the quadrant
    left, mid, right = x + 0.47, x + w / 2, x + 1.49
    ax.plot((left, left, right, right), (1.52, 1.4, 1.4, 1.52), color=INK2, lw=0.8, zorder=4)
    arrow(mid, 1.4, mid, 1.24)
    qx, qy, qw, qh = x, 0.18, w / 2, 0.52  # quadrant grid origin and cell size
    for k, (_, label, fill, ink) in enumerate(QUADRANTS):
        cx, cy = qx + (k % 2) * qw, qy + (1 - k // 2) * qh
        ax.add_patch(Rectangle((cx, cy), qw, qh, fc=fill, ec="white", lw=1.2, zorder=3))
        verdict, structure = label.split(", ")
        text(cx + qw / 2, cy + qh / 2 + 0.08, verdict, 6.5, ink, fontweight="bold")
        text(cx + qw / 2, cy + qh / 2 - 0.08, structure.capitalize(), 6, ink)
    # the example's quadrant
    ax.add_patch(Rectangle((qx + qw, qy + qh), qw, qh, fc="none", ec=INK, lw=1.1, zorder=6))
    return fig


def plot_accuracy(data: Data) -> Figure:
    """Accuracy by condition: (a) three metrics with thinking on, baselines and the cross-source
    agreement as references; (b) Strict with thinking on vs off."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.4), gridspec_kw={"wspace": 0.28})
    res = data.results["low"]
    for (name, label, color), dx in zip(
        (("strict", "Strict", BLUE), ("acceptable", "Acceptable set", ORANGE),
         ("superclass", "Superclass", AQUA)),
        (-0.1, 0, 0.1),
        strict=True,
    ):  # fmt: skip
        condition_dots(a, stat(res, name), dx, color, label)
    agree = summary.CROSS_SOURCE_AGREEMENT["class"]
    reference_line(a, agree)
    reference_line(a, data.baselines["lgbm"])
    reference_line(a, data.baselines["iupac"])
    a.set_ylim(0.5, 1.0)
    a.set_ylabel("Accuracy")
    percent_axis(a)
    condition_xaxis(a)
    h, _ = a.get_legend_handles_labels()
    legend_rows(a, [list(h), list(input_handles())], loc="upper left")
    panel(a, "a")

    on, off = stat(data.results["low"], "strict"), stat(data.results["none"], "strict")
    xs = cpos()
    # the connector fills the gap between the two CIs, so whiskers and connector form one line
    b.vlines(xs, *ci_gap(off, on), color=AXIS, lw=0.75, zorder=1)
    for e in EFFORTS:
        condition_dots(b, stat(data.results[e], "strict"), 0, EFFORT_COLOR[e], EFFORT_LABEL[e])
    gain = (on["value"] - off["value"]).to_numpy(dtype=float) * 100
    mid = ((on["value"] + off["value"]) / 2).to_numpy(dtype=float)
    for xi, g, m in zip(xs, gain, mid, strict=True):
        b.annotate(
            signed(g),
            xy=(xi, m),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=6,
            color=INK2,
        )
    b.set_ylim(0.4, 0.85)
    b.set_ylabel("Strict accuracy")
    percent_axis(b)
    condition_xaxis(b)
    h, _ = b.get_legend_handles_labels()
    legend_rows(b, [list(h), list(input_handles())], loc="lower left")
    panel(b, "b")
    return place_letters(fig)


def _flip_rows() -> np.ndarray:
    """y positions of the nine comparisons, top to bottom, a gap between the three families."""
    return -np.array([0, 1, 2, 3.6, 4.6, 5.6, 7.2, 8.2, 9.2])


def plot_flips(data: Data) -> Figure:
    """Paired flips (paper §6.2, §6.3): rescues and distractions per comparison, thinking on (a)
    and off (b); (c) the between-condition flip rate in excess of the within-condition (repeat)
    rate."""
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(FULL_WIDTH, 2.6),
        sharey=True,
        gridspec_kw={"wspace": 0.42},
    )
    y = _flip_rows()
    labels = [f"{x} → {z}" for x, z in COMPARISONS]
    for ax, e, letter in zip(axes[:2], EFFORTS, "ab", strict=True):
        f = data.flips[e].set_index(["a", "b"]).loc[list(COMPARISONS)]
        ax.barh(y, f["rescue"], height=0.62, color=BLUE, lw=0, label="Rescue (wrong → right)")
        ax.barh(
            y, -f["distraction"], height=0.62, color=RED, lw=0, label="Distraction (right → wrong)"
        )
        ax.axvline(0, color=INK2, lw=0.6)
        for yi, net, p in zip(y, f["rescue"] - f["distraction"], f["mcnemar_p_holm"], strict=True):
            star = "*" if p < ALPHA else ""
            ax.annotate(
                f"{net:+d}{star}",
                xy=(1, yi),
                xycoords=("axes fraction", "data"),
                xytext=(2, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=6.5,
                fontweight="bold" if star else "normal",
                color=INK,
            )
        ax.set_xlim(-120, 160)
        ax.set_xticks([-100, -50, 0, 50, 100, 150], ["100", "50", "0", "50", "100", "150"])
        ax.set_xlabel("Molecules")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        panel(ax, letter)
    axes[0].set_yticks(y, labels)
    axes[0].set_ylim(y.min() - 0.8, 0.8)

    c = axes[2]
    for e, dy in zip(EFFORTS, (0.14, -0.14), strict=True):
        f = data.flips[e].set_index(["a", "b"]).loc[list(COMPARISONS)]
        dots(
            c,
            y + dy,
            f["excess"],
            f["excess_lo"],
            f["excess_hi"],
            EFFORT_COLOR[e],
            EFFORT_LABEL[e],
            horizontal=True,
        )
    reference_line(c, 0, horizontal=False)
    c.set_xlabel("Excess flip rate")
    c.set_xlim(-0.08, 0.2)
    c.set_xticks([-0.05, 0, 0.05, 0.1, 0.15])
    percent_axis(c, "x")
    c.grid(axis="y", visible=False)
    c.tick_params(axis="y", length=0)
    panel(c, "c")
    handles, names = axes[0].get_legend_handles_labels()
    more, more_names = c.get_legend_handles_labels()
    fig.legend(
        handles + more,
        names + more_names,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.02),
    )
    return place_letters(fig)


def plot_tiers(data: Data) -> Figure:
    """Familiarity tiers (paper §6.5): (a) Strict by tier and complexity, G1 thinking on;
    (b) tier odds ratios vs Unnamed-NP controlling for complexity and class; (c) change in
    Strict from canonical to random SMILES by tier."""
    fig, (a, b, c) = plt.subplots(
        1,
        3,
        figsize=(FULL_WIDTH, 2.35),
        gridspec_kw={"wspace": 0.45},
    )
    low = data.episodes["low"]
    g1 = low[(low["condition"] == "G1") & (low["repeat"] == 0)]
    cells = summary.table(g1, ["tier", "complexity_tier"], {"strict": summary.STATS["strict"]})
    x = np.arange(len(COMPLEXITY))
    for t, dx in zip(TIERS, (-0.12, 0, 0.12), strict=True):
        s = cells[cells["tier"] == t].set_index("complexity_tier").reindex(list(COMPLEXITY))
        a.plot(x + dx, s["value"], color=TIER_COLOR[t], lw=1.2, zorder=2)
        dots(a, x + dx, s["value"], s["ci_lo"], s["ci_hi"], TIER_COLOR[t], t)
    a.set_xticks(x, COMPLEXITY)
    a.set_xlim(-0.4, 2.4)
    a.set_xlabel("Complexity (BertzCT tertile)")
    a.set_ylabel("Strict accuracy")
    a.set_ylim(0.4, 1.0)
    percent_axis(a)
    a.grid(axis="x", visible=False)
    a.legend(loc="lower left")
    panel(a, "a")

    ors = pd.concat([summary.tier_effect(low, cnd) for cnd in CONDS])
    for t, dy in zip(TIERS[:2], (0.07, -0.07), strict=True):
        d = ors[ors["term"] == f"tier[{t}]"].set_index("condition").reindex(list(CONDS))
        condition_dots(b, d, dy, TIER_COLOR[t], t, horizontal=True,
                       cols=("odds_ratio", "or_lo", "or_hi"))  # fmt: skip
    reference_line(b, 1, horizontal=False)
    b.set_xscale("log")
    b.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    b.xaxis.set_minor_formatter(NullFormatter())
    b.set_xlim(0.4, 5)
    condition_yaxis(b)
    b.set_xlabel("OR vs Unnamed-NP")
    panel(b, "b")

    for cnd, dx, marker in (("G1", -0.12, "o"), ("G3", 0.12, "s")):
        ch = summary.change_by_tier(low, data.random, cnd).set_index("tier").reindex(list(TIERS))
        for i, t in enumerate(TIERS):
            dots(
                c,
                np.array([i + dx]),
                ch.loc[[t], "change"],
                ch.loc[[t], "ci_lo"],
                ch.loc[[t], "ci_hi"],
                TIER_COLOR[t],
                "",
                marker=marker,
            )
    reference_line(c, 0)
    c.set_xticks(range(len(TIERS)), ["Known-\nhuman", "Named\nNP", "Unnamed\nNP"])
    c.set_xlim(-0.5, len(TIERS) - 0.5)
    c.set_ylim(-0.12, 0.14)
    c.set_ylabel("Δ Strict, random − canonical")
    c.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:+.0f} pp" if v else "0"))
    c.grid(axis="x", visible=False)
    c.tick_params(axis="x", length=0)
    c.legend(
        handles=[
            legend_handle(INK2, "o", label="G1"),
            legend_handle(INK2, "s", label="G3"),
        ],
        loc="upper left",
    )
    panel(c, "c")
    # key to (b), filled column by column: tiers in the first row, inputs in the second
    tiers = [legend_handle(TIER_COLOR[t], label=t) for t in TIERS[:2]]
    key = [h for pair in zip(tiers, input_handles(), strict=True) for h in pair]
    fig.legend(handles=key, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    return place_letters(fig)


# the 2x2 is two factors crossed: hue = classification (blue right, orange wrong), lightness =
# stated structure (dark valid, light invalid); the blue part of a bar is Strict accuracy
QUADRANTS: Final = (
    ("faithful_success", "Correct, valid structure", "#1757ac", "white"),
    ("right_for_wrong_reasons", "Correct, invalid structure", "#9dc8f7", "#0b0b0b"),
    ("ontology_boundary_error", "Wrong, valid structure", "#c4501b", "white"),
    ("total_failure", "Wrong, invalid structure", "#f9b994", "#0b0b0b"),
)
ERRORS: Final = (
    ("within", "Within acceptable set", WITHIN, "#0b0b0b"),
    ("outside", "Outside acceptable set", OUTSIDE, "white"),
)


def _stacked(
    ax: Axes,
    shares: pd.DataFrame,
    parts: tuple[tuple[str, str, str, str], ...],
    min_label: float = 0.07,
) -> None:
    """Horizontal stacked bars (one per condition, top to bottom), 1 pt surface gaps between
    segments, the share printed inside a segment wide enough to hold it."""
    y = cpos(list(shares.index), horizontal=True)
    left = np.zeros(len(shares))
    for key, label, color, text in parts:
        v = shares[key].to_numpy()
        ax.barh(y, v, left=left, height=0.3, color=color, edgecolor="white", lw=1.0, label=label)
        for yi, x0, vi in zip(y, left, v, strict=True):
            if vi >= min_label:
                ax.text(
                    x0 + vi / 2, yi, f"{vi:.0%}", ha="center", va="center", fontsize=6, color=text
                )
        left += v
    condition_yaxis(ax)


def plot_structure(data: Data) -> Figure:
    """Stated structure (paper §6.3, §6.6): (a) FG hallucination rate, thinking on vs off; (b) the
    2x2 stated-structure x classification quadrants and (c) error types, thinking on."""
    fig, (a, b, c) = plt.subplots(
        1,
        3,
        figsize=(FULL_WIDTH, 2.45),
        sharey=True,
        gridspec_kw={"wspace": 0.12},
    )
    # dumbbells as in panel b of accuracy, on their side; right of each, the change (on - off)
    on, off = (stat(data.results[e], "hallucination").loc[list(CONDS)] for e in ("low", "none"))
    ys = cpos(horizontal=True)
    a.hlines(ys, *ci_gap(on, off), color=AXIS, lw=0.75, zorder=1)
    for e in EFFORTS:
        condition_dots(a, stat(data.results[e], "hallucination"), 0, EFFORT_COLOR[e],
                       EFFORT_LABEL[e], horizontal=True)  # fmt: skip
    change = (on["value"] - off["value"]).to_numpy(dtype=float) * 100
    right = np.maximum(on["ci_hi"].to_numpy(dtype=float), off["ci_hi"].to_numpy(dtype=float))
    for yi, d, x in zip(ys, change, right, strict=True):
        a.annotate(
            signed(d),
            xy=(x, yi),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=6,
            color=INK2,
        )
    a.set_xlim(-0.015, 0.4)  # room for markers at ~0%
    a.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    a.set_xlabel("FG hallucination rate")
    percent_axis(a, "x")
    condition_yaxis(a)
    panel(a, "a")

    low = data.episodes["low"]
    first = low[low["repeat"] == 0]
    q = pd.crosstab(first["condition"], first["quadrant"], normalize="index").reindex(list(CONDS))
    _stacked(b, q, QUADRANTS)
    b.set_xlim(0, 1)
    b.set_xticks([0, 0.25, 0.5, 0.75, 1])
    percent_axis(b, "x")
    b.set_xlabel("Share of episodes")
    panel(b, "b")
    b.tick_params(axis="y", labelleft=False)

    err = pd.crosstab(first["condition"], first["error_type"], normalize="index").reindex(
        list(CONDS)
    )
    _stacked(c, err, ERRORS, min_label=0.06)
    c.set_xlim(0, 0.32)
    c.set_xticks([0, 0.1, 0.2, 0.3])
    percent_axis(c, "x")
    c.set_xlabel("Share of episodes")
    panel(c, "c")
    # one legend under each panel (b's four names are too long to sit two abreast)
    below = {"loc": "upper center", "bbox_to_anchor": (0.5, -0.24)}
    ha, hb, hc = (list(ax.get_legend_handles_labels()[0]) for ax in (a, b, c))
    legend_rows(a, [ha, input_handles()], **below)
    legend_rows(b, [[h] for h in hb], **below)
    legend_rows(c, [[h] for h in hc], **below)
    return place_letters(fig)


PARADIGM_MARKER: Final = {"Prompt": "o", "Report": "s", "Agent": "^"}


def plot_cost(data: Data) -> Figure:
    """Accuracy and compute (paper §6.8): (a) Strict vs cost per 1,000 molecules at off-peak list
    prices; (b) reasoning tokens per episode with thinking on (median and IQR)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.4), gridspec_kw={"wspace": 0.3})
    labels: list[Text] = []
    px: list[float] = []  # label anchors: the markers
    py: list[float] = []
    avoid_x: list[float] = []  # points labels keep clear of: markers and CI whiskers
    avoid_y: list[float] = []
    for e in EFFORTS:
        ep = data.episodes[e]
        first = ep[ep["repeat"] == 0]
        cost = first.groupby("condition")["cost_offpeak"].mean().reindex(list(CONDS)) * 1000
        s = stat(data.results[e], "strict")
        est = {k: s[k].astype(float).to_dict() for k in ("value", "ci_lo", "ci_hi")}
        for cnd in CONDS:
            filled = cnd < "G4"
            x, y = float(cost[cnd]), est["value"][cnd]
            lo, hi = est["ci_lo"][cnd], est["ci_hi"][cnd]
            a.vlines(x, lo, hi, color=EFFORT_COLOR[e], lw=0.75, alpha=0.6, zorder=2)
            a.plot(
                x,
                y,
                ls="none",
                marker=PARADIGM_MARKER[PARADIGM[cnd]],
                zorder=3,
                **marker_style(EFFORT_COLOR[e], filled, 4.8),  # type: ignore[arg-type]
            )
            avoid_x += [x] * 7
            avoid_y += np.linspace(lo, hi, 7).tolist()
            px.append(x)
            py.append(y)
            labels.append(
                a.text(x * 1.08, y, cnd, fontsize=5.5, color=INK2, ha="left", va="center")
            )
    a.set_xscale("log")
    a.set_xticks([0.1, 0.2, 0.5, 1, 2], ["$0.1", "$0.2", "$0.5", "$1", "$2"])
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xlim(0.07, 4)
    a.set_ylim(0.5, 0.8)
    percent_axis(a)
    a.set_xlabel("USD per 1,000 molecules")
    a.set_ylabel("Strict accuracy")
    handles: list[Artist] = [
        legend_handle(EFFORT_COLOR[e], "o", label=EFFORT_LABEL[e]) for e in EFFORTS
    ]
    legend_rows(a, [handles, list(input_handles())], loc="lower right")
    # condition labels placed clear of the markers, CI whiskers and each other; a hairline
    # leader where a label had to move away from its point
    adjust_text(
        labels,
        x=avoid_x,
        y=avoid_y,
        target_x=px,
        target_y=py,
        ax=a,
        expand=(1.3, 1.6),
        force_static=(0.5, 1.0),
        force_explode=(0.4, 1.2),
        min_arrow_len=4,
        arrowprops={"arrowstyle": "-", "color": AXIS, "lw": 0.4},
    )
    panel(a, "a")

    low = data.episodes["low"]
    first = low[low["repeat"] == 0]
    q = first.groupby("condition")["reasoning_tokens"].describe().reindex(list(CONDS))
    q75 = q["75%"].to_numpy(dtype=float)
    b.hlines(cpos(horizontal=True), q["25%"], q75, color=BLUE, lw=2.4, alpha=0.35, zorder=2)
    for iupac in (False, True):
        cs = [c for c in CONDS if (c in IUPAC) == iupac]
        b.plot(q.loc[cs, "50%"], cpos(cs, horizontal=True), ls="none", marker="o", zorder=3,
               **marker_style(BLUE, not iupac))  # type: ignore[arg-type]  # fmt: skip
    for yi, med, hi in zip(cpos(horizontal=True), q["50%"].to_numpy(dtype=float), q75, strict=True):
        b.annotate(
            f"{med:,.0f}",
            xy=(hi, yi),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=6,
            color=INK,
            va="center",
        )
    b.set_xscale("log")
    b.set_xticks([100, 300, 1000, 3000], ["100", "300", "1,000", "3,000"])
    b.xaxis.set_minor_formatter(NullFormatter())
    b.set_xlim(80, 8000)
    condition_yaxis(b)
    b.set_xlabel("Reasoning tokens (median, IQR)")
    panel(b, "b")
    return place_letters(fig)


def _plan(p: object) -> mp.RenderPlan:
    """Marsilea's plotter constructors are typed as returning a deferred-plot union; they
    return the plotter itself at run time."""
    return cast(mp.RenderPlan, p)


def plot_confusion(data: Data) -> Figure:
    """Class confusion matrix (paper §6.1), G1 thinking on, rows normalized (31 molecules per
    class), split into superclass blocks (Marsilea). Margins: accuracy per reference class (right)
    and wrong predictions drawn into each predicted class (top)."""
    cm = summary.confusion(data.episodes["low"], "G1")
    order = class_order()
    cm = cm.reindex(index=order, columns=order, fill_value=0)
    counts = cm.to_numpy(dtype=int)
    share = counts / counts.sum(axis=1, keepdims=True)
    diag = np.diag(counts)
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", *BLUE_RAMP[::2]])
    groups = [SUPERCLASS_OF[c] for c in order]
    group_order = list(dict.fromkeys(groups))
    text = {"fontsize": 5.5, "color": INK}
    # superclass blocks: the longest name that fits along the block; a block too short for any
    # name gets its shortest code across the block instead, in a smaller size
    side, cell = 0.25, 3.7 / len(order)  # block depth and one row, in inches
    block: list[str] = []
    props: dict[str, list[dict[str, object]]] = {"left": [], "bottom": []}
    for g in group_order:
        name = fit_name(g, 72 * cell * groups.count(g) * 0.95, 5.5)
        across = name is None
        block.append(name or SUPERCLASS_NAMES[g][-1])
        size = 5.0 if across else 5.5
        props["left"].append({"rotation": 0 if across else 90, "fontsize": size, "color": INK})
        props["bottom"].append({"rotation": 90 if across else 0, "fontsize": size, "color": INK})

    # base layer: a light tint where reference and prediction share a superclass (the diagonal
    # blocks); the share layer on top leaves empty cells transparent so the tint shows through
    sup = np.array(groups)
    same = (sup[:, None] == sup[None, :]).astype(float)
    h = ma.Heatmap(
        same,
        cmap=ListedColormap(["white", "#f1f1f1"]),
        vmin=0,
        vmax=1,
        width=3.7,
        height=3.7,
        linewidth=0.3,  # type: ignore[arg-type]  # typed int, takes any width
        linecolor="white",
        legend=False,
    )
    share_mesh = mp.ColorMesh(
        share,
        cmap=cmap,
        vmin=0,
        vmax=1,
        mask=counts == 0,
        linewidth=0.3,
        linecolor="white",
        cbar_kws={
            "fontsize": 6,
            "ticks": [0, 0.5, 1],
            "tick_color": INK2,
            "ticklocation": "right",
            "format": FuncFormatter(lambda v, _: f"{v:.0%}"),
            "rasterized": False,
        },
    )
    h.add_layer(_plan(share_mesh))
    cells = np.where(counts > 0, counts.astype(str), "")
    for dark in (False, True):  # white numbers on dark cells
        mesh = mp.TextMesh(
            np.where((share > 0.5) == dark, cells, ""), color="white" if dark else INK, fontsize=4.6
        )
        h.add_layer(_plan(mesh), legend=False)
    h.group_rows(groups, order=group_order, spacing=0.006)
    h.group_cols(groups, order=group_order, spacing=0.006)
    h.add_left(_plan(mp.Labels(order, **text)), pad=0.03)
    h.add_left(
        _plan(mp.Chunk(block, [GRID] * len(block), align="center", props=props["left"])),
        size=side,
        pad=0.1,
    )
    h.add_bottom(_plan(mp.Labels(order, **text)), pad=0.03)
    h.add_bottom(
        _plan(mp.Chunk(block, [GRID] * len(block), align="center", props=props["bottom"])),
        size=side,
        pad=0.1,
    )
    h.add_right(
        _plan(
            mp.Numbers(
                diag / counts.sum(axis=1),
                color=BLUE,
                fmt="{:.0%}",
                label="Accuracy",
                props={"fontsize": 4.8},
                label_props=text,
            )
        ),  # fmt: skip
        size=0.55,
        pad=0.06,
    )
    h.add_top(
        _plan(
            mp.Numbers(
                counts.sum(axis=0) - diag,
                color=ORANGE,
                label="Wrong predictions",
                label_loc="right",
                props={"fontsize": 4.8},
                label_props=text,
            )
        ),  # fmt: skip
        size=0.45,
        pad=0.06,
    )
    h.add_title(left="Reference class", bottom="Predicted class", fontsize=7, color=INK)
    h.add_legends(side="right", pad=0.1)
    with plt.rc_context({"axes.grid": False}):
        h.render()
    # color-bar title set vertically beside its tick labels (legendkit titles cannot rotate)
    fig = h.figure
    bar = next(
        a
        for ax in fig.axes
        for a in ax.get_children()
        if isinstance(a, AnchoredOffsetbox) and not isinstance(a, AnchoredText)
    )
    box = bar.get_window_extent(fig.canvas.get_renderer())  # type: ignore[attr-defined]
    (x, y0), (_, y1) = fig.transFigure.inverted().transform([(box.x1, box.y0), (box.x1, box.y1)])
    fig.text(x - 0.004, (y0 + y1) / 2, "Share of the reference class", rotation=90,
             ha="left", va="center", fontsize=6.5, color=INK)  # fmt: skip
    return fig


ERROR_FLOW: Final = (
    (True, "Within acceptable set", WITHIN),
    (False, "Outside acceptable set", OUTSIDE),
)
MIN_FLOW: Final = 8  # errors per (reference, predicted) pair over the six conditions


def plot_error_flows(data: Data) -> Figure:
    """Where wrong answers go (paper §6.6): chord diagram (pyCirclize) of reference class ->
    predicted class over the wrong answers of all six conditions, thinking on. Each class is an
    arc of (errors out + errors in); classes grouped by superclass, a wider gap between groups.
    Only class pairs with at least MIN_FLOW errors are drawn (the arcs count those alone)."""
    ep = data.episodes["low"]
    wrong = ~ep["strict"].astype(bool)
    d = ep[(ep["repeat"] == 0) & wrong & ep["pred_class"].isin(SUPERCLASS_OF)]
    pair_n = d.groupby(["ref_class", "pred_class"])["mol_id"].transform("size")
    d = d[pair_n >= MIN_FLOW]
    order = class_order()
    n = len(order)
    pos = {c: i for i, c in enumerate(order)}
    out_n = d.groupby("ref_class").size().reindex(order, fill_value=0)
    in_n = d.groupby("pred_class").size().reindex(order, fill_value=0)
    f = d.groupby(["ref_class", "pred_class", "acceptable"]).size().reset_index(name="n")
    flows: list[tuple[str, str, bool, int]] = list(
        zip(
            f["ref_class"].astype(str),
            f["pred_class"].astype(str),
            f["acceptable"].astype(bool),
            f["n"].to_numpy(dtype=int).tolist(),
            strict=True,
        )
    )

    # the gap after class i: wide where the superclass changes
    space = [
        4.0 if SUPERCLASS_OF[order[i]] != SUPERCLASS_OF[order[(i + 1) % n]] else 0.8
        for i in range(n)
    ]
    circos = Circos({c: max(int(out_n[c] + in_n[c]), 1) for c in order}, space=space)
    for sector in circos.sectors:
        c, o, i = sector.name, int(out_n[sector.name]), int(in_n[sector.name])
        ring = sector.add_track((96, 100))
        if o:
            ring.rect(0, o, color=INK2, lw=0)
        if i:
            ring.rect(o, o + i, color=AXIS, lw=0)
        sector.text(c, r=112, orientation="vertical", size=5.8, color=INK)

    # superclass ring outside the class arcs (named after plotting, once arc lengths are known)
    sup_span: dict[str, tuple[float, float]] = {}
    for sup in dict.fromkeys(SUPERCLASS_OF[c] for c in order):
        members = [s for s in circos.sectors if SUPERCLASS_OF[s.name] == sup]
        sup_span[sup] = (members[0].deg_lim[0], members[-1].deg_lim[1])
        circos.rect(r_lim=(101.5, 109), deg_lim=sup_span[sup], color=GRID, lw=0)

    def ahead(a: str, b: str) -> int:
        """Clockwise distance from class a to class b, in classes."""
        return (pos[b] - pos[a]) % n

    # spans inside each arc: errors out first, then errors in; within each, the partner farthest
    # clockwise first, so ribbons to neighbors sit next to them (fewer crossings)
    span_in: dict[tuple[str, str, bool], tuple[float, float]] = {}
    cursor = {c: float(out_n[c]) for c in order}
    for s, t, acc, cnt in sorted(flows, key=lambda f: (pos[f[1]], -ahead(f[1], f[0]), not f[2])):
        span_in[(s, t, acc)] = (cursor[t], cursor[t] + cnt)
        cursor[t] += cnt
    cursor = dict.fromkeys(order, 0.0)
    color = {acc: c for acc, _, c in ERROR_FLOW}
    for s, t, acc, cnt in sorted(flows, key=lambda f: (pos[f[0]], -ahead(f[0], f[1]), not f[2])):
        lo, hi = span_in[(s, t, acc)]
        circos.link(
            (s, cursor[s], cursor[s] + cnt),
            (t, lo, hi),
            r1=95,
            r2=95,
            color=color[acc],
            alpha=0.55,
            lw=0,
        )
        cursor[s] += cnt

    fig = circos.plotfig(figsize=(FULL_WIDTH, FULL_WIDTH))
    # superclass names along the ring: the longest that fits the arc, else the shortest code
    ax = fig.axes[0]
    r_mid, size = 105.25, 6.5
    center, edge = ax.transData.transform([(0.0, 0.0), (0.0, r_mid)])
    r_pt = float(np.hypot(*(edge - center))) * 72 / fig.dpi
    for sup, (lo, hi) in sup_span.items():
        name = fit_name(sup, r_pt * np.radians(hi - lo) * 0.85, size) or SUPERCLASS_NAMES[sup][-1]
        ring_text(ax, (lo + hi) / 2, r_mid, name, size, INK)
    handles: list[Artist] = [
        *(Patch(color=c, alpha=0.55, lw=0, label=lab) for _, lab, c in ERROR_FLOW),
        Patch(color=INK2, lw=0, label="Errors from the class (reference)"),
        Patch(color=AXIS, lw=0, label="Errors into the class (prediction)"),
    ]
    # the lower-left corner outside the ring is empty: the legend's upper-right corner sits at
    # the corner of the ring's axes, below the labels there
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.02, 0.0),
               bbox_transform=ax.transAxes)  # fmt: skip
    # the long labels stick out unevenly, so the tight crop would put the ring off-center:
    # mirror the farther edge of the content about the ring center with an invisible line
    fig.draw_without_rendering()
    tight = fig.get_tightbbox()
    assert tight is not None
    # ring center once drawn (the polar axes settle their position at draw time), inches
    cx, cy = fig.dpi_scale_trans.inverted().transform(ax.transData.transform((0.0, 0.0)))
    hw = max(cx - tight.x0, tight.x1 - cx)
    hh = max(cy - tight.y0, tight.y1 - cy)
    fig.add_artist(Line2D([cx - hw, cx + hw], [cy - hh, cy + hh], color="none",
                          transform=fig.dpi_scale_trans))  # fmt: skip
    return fig


@dataclass(frozen=True)
class SvgPath:
    """One <path> of an RDKit SVG drawing, in its pixel coordinates (y down)."""

    path: MplPath
    fill: str | None
    stroke: str | None
    width: float  # stroke width (px)


def _svg_paths(svg: str) -> list[SvgPath]:
    """The <path> elements of an RDKit SVG (the only element it draws: bonds as stroked lines,
    wedges as filled polygons, atom labels as filled glyph outlines; commands M, L, Q, Z)."""
    out = []
    for attrs in re.findall(r"<path\b([^>]*)/>", svg):
        a = dict(re.findall(r"([\w-]+)='([^']*)'", attrs))
        style = dict(re.findall(r"([\w-]+):([^;]+)", a.get("style", "")))
        tokens = re.findall(r"[MLQZ]|-?\d+(?:\.\d+)?", a["d"])
        verts: list[tuple[float, float]] = []
        codes: list[np.uint8] = []
        cmd, i = "M", 0
        while i < len(tokens):
            if tokens[i] in "MLQZ":
                cmd = tokens[i]
                i += 1
                if cmd == "Z":
                    verts.append(verts[-1])
                    codes.append(MplPath.CLOSEPOLY)
                continue
            n = 4 if cmd == "Q" else 2
            xy = [float(t) for t in tokens[i : i + n]]
            i += n
            if cmd == "Q":
                verts += [(xy[0], xy[1]), (xy[2], xy[3])]
                codes += [MplPath.CURVE3, MplPath.CURVE3]
            else:
                verts.append((xy[0], xy[1]))
                codes.append(MplPath.MOVETO if cmd == "M" else MplPath.LINETO)
                cmd = "L" if cmd == "M" else cmd  # coordinates after M continue as L
        fill = style.get("fill", a.get("fill", "none"))
        stroke = style.get("stroke", "none")
        out.append(SvgPath(
            path=MplPath(verts, codes),
            fill=None if fill == "none" else fill,
            stroke=None if stroke == "none" else stroke,
            width=float(style.get("stroke-width", "0px").removesuffix("px")),
        ))  # fmt: skip
    return out


@dataclass(frozen=True)
class Structure:
    """An RDKit drawing as vector paths and where to put its highlight."""

    paths: list[SvgPath]
    xy: np.ndarray  # atom positions in image pixels (x right, y down)
    segments: list[tuple[int, int]]  # highlighted bonds (atom index pairs)
    dots: list[int]  # highlighted heteroatoms, which get a round patch under their label
    bond_px: float  # bond length RDKit actually drew


def _structure(smiles: str, smarts: str, px: int, bond_px: float, rotate: float = 0
               ) -> Structure:  # fmt: skip
    """RDKit vector drawing (px square, black atoms) at `bond_px` per bond unless the molecule
    does not fit, with the atoms and bonds of every match of `smarts`. The highlight is drawn by
    matplotlib (plot_case_structures): RDKit's own is butt-ended bond bars with circles at the
    atoms."""
    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(mol)
    conf = mol.GetConformer()
    pos = conf.GetPositions()[:, :2]
    # straighten: CoordGen leaves the orientation arbitrary, so turn the six-membered-ring
    # bonds (all bonds if there are none) onto the 30-degree grid of upright hexagons; a
    # layout within 5 degrees is left alone (turning it can move H labels onto bonds)
    ring6 = {i for r in mol.GetRingInfo().BondRings() if len(r) == 6 for i in r}
    use = [b for b in mol.GetBonds() if b.GetIdx() in ring6] or list(mol.GetBonds())
    vec = np.array([pos[b.GetEndAtomIdx()] - pos[b.GetBeginAtomIdx()] for b in use])
    off = np.angle(np.exp(12j * np.arctan2(vec[:, 1], vec[:, 0])).sum()) / 12
    t = np.radians(rotate) - (off if abs(off) > np.radians(5) else 0)
    if t:
        for k in range(mol.GetNumAtoms()):
            p = conf.GetAtomPosition(k)
            x, y = p.x * np.cos(t) - p.y * np.sin(t), p.x * np.sin(t) + p.y * np.cos(t)
            conf.SetAtomPosition(k, Point3D(x, y, 0))
    hit = {i for m in mol.GetSubstructMatches(Chem.MolFromSmarts(smarts)) for i in m}
    draw = rdMolDraw2D.MolDraw2DSVG(px, px)
    opt = draw.drawOptions()
    opt.useBWAtomPalette()
    opt.clearBackground = False  # transparent, so the highlight shows beneath
    opt.fixedBondLength = bond_px  # RDKit shrinks a molecule that does not fit
    opt.bondLineWidth = 2
    opt.minFontSize = 20
    opt.padding = 0.04
    rdMolDraw2D.PrepareAndDrawMolecule(draw, mol)
    draw.FinishDrawing()
    xy = np.array([(q.x, q.y) for q in map(draw.GetDrawCoords, range(mol.GetNumAtoms()))])
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    b0, b1 = bonds[0]
    drawn = float(np.hypot(*(xy[b0] - xy[b1])) / conf.GetAtomPosition(b0).Distance(
        conf.GetAtomPosition(b1)))  # fmt: skip
    return Structure(
        paths=_svg_paths(draw.GetDrawingText()),
        xy=xy,
        segments=[(a, b) for a, b in bonds if a in hit and b in hit],
        dots=sorted(i for i in hit if mol.GetAtomWithIdx(i).GetAtomicNum() not in (1, 6)),
        bond_px=drawn,
    )


def plot_case_structures(data: Data) -> Figure:
    """Case-study molecules (paper Appendix B, figures/case_studies.md): one structure per case, the
    substructure the text discusses shaded; the first molecule of a multi-molecule case."""
    del data
    smiles = load.molecules().set_index("mol_id")["smiles"]
    cases = case_studies.CASES
    px = 900
    # one bond length for every panel: the largest at which every molecule fits
    bond_px = min(_structure(smiles[c.mol_ids[0]], c.highlight, px, px / 10, c.rotate).bond_px
                  for c in cases)  # fmt: skip
    drawn = [_structure(smiles[c.mol_ids[0]], c.highlight, px, bond_px, c.rotate)
             for c in cases]  # fmt: skip
    # one window for every panel (the largest drawing's extent), so the scale is shared
    boxes = []
    for d in drawn:
        ink = np.vstack([p.path.vertices for p in d.paths])
        boxes.append((*ink.min(axis=0)[::-1], *ink.max(axis=0)[::-1]))  # y0, x0, y1, x1
    half_h = max(b[2] - b[0] for b in boxes) / 2 + 12
    half_w = max(b[3] - b[1] for b in boxes) / 2 + 12
    cols = 3
    rows = -(-len(cases) // cols)
    cell_w = FULL_WIDTH / cols
    fig, axes = plt.subplots(
        rows, cols, figsize=(FULL_WIDTH, rows * cell_w * half_h / half_w * 1.18),
        gridspec_kw={"wspace": 0.06, "hspace": 0.3},
    )  # fmt: skip
    box = axes.flat[0].get_position()
    pt_per_px = min(box.width * fig.get_figwidth() / (2 * half_w),
                    box.height * fig.get_figheight() / (2 * half_h)) * 72  # fmt: skip
    band = 0.4 * bond_px * pt_per_px  # highlight width (pt)
    light = BLUE_RAMP[2]
    for ax, case, d, (r0, c0, r1, c1) in zip(axes.flat, cases, drawn, boxes, strict=False):
        for a, b in d.segments:
            ax.plot(*d.xy[[a, b]].T, color=light, lw=band, solid_capstyle="round",
                    solid_joinstyle="round", zorder=1)  # fmt: skip
        if d.dots:
            ax.scatter(*d.xy[d.dots].T, s=(2 * band) ** 2, color=light, linewidths=0,
                       zorder=1)  # fmt: skip
        for p in d.paths:
            ax.add_patch(PathPatch(
                p.path, facecolor=p.fill or "none", edgecolor=p.stroke or "none",
                lw=p.width * pt_per_px, capstyle="butt", joinstyle="miter", zorder=2,
            ))  # fmt: skip
        cy, cx = (r0 + r1) / 2, (c0 + c1) / 2
        ax.set_xlim(cx - half_w, cx + half_w)
        ax.set_ylim(cy + half_h, cy - half_h)
        ax.set_axis_off()
        ax.text(0.5, -0.03, case.mol_ids[0], transform=ax.transAxes, ha="center", va="top",
                fontsize=6.5, color=INK)  # fmt: skip
        panel(ax, case.key)
    for ax in axes.flat[len(cases) :]:
        ax.remove()
    return place_letters(fig)


FIGURES: Final[dict[str, Callable[[Data], Figure]]] = {
    "overview": plot_overview,
    "accuracy": plot_accuracy,
    "flips": plot_flips,
    "tiers": plot_tiers,
    "structure": plot_structure,
    "cost": plot_cost,
    "confusion": plot_confusion,
    "error_flows": plot_error_flows,
    "case_structures": plot_case_structures,
}


def clipped(ax: Axes) -> list[str]:
    """The dimensions ("x", "y") in which a point, whisker, line or bar lies outside the axis
    limits. Most limits are fixed for the layout, so new data can fall outside them."""
    drawn: list[tuple[Artist, np.ndarray]] = [(ln, np.asarray(ln.get_xydata())) for ln in ax.lines]
    for c in ax.collections:
        if isinstance(c, LineCollection):
            drawn += [(c, np.asarray(s)) for s in c.get_segments() if len(s)]
    drawn += [(p, p.get_bbox().get_points()) for p in ax.patches if isinstance(p, Rectangle)]
    out: set[str] = set()
    for artist, xy in drawn:
        # an axhline is in data coordinates in y only, an axvline in x only
        in_data = artist.get_transform().contains_branch_seperately(ax.transData)
        for k, (dim, lim) in enumerate((("x", ax.get_xlim()), ("y", ax.get_ylim()))):
            tol = 1e-9 * abs(lim[1] - lim[0])
            v = xy[:, k]
            if in_data[k] and ((v < min(lim) - tol) | (v > max(lim) + tol)).any():
                out.add(dim)
    return sorted(out)


def warn_clipped(fig: Figure, name: str) -> None:
    for ax in fig.axes:
        if ax.name != "polar" and (dims := clipped(ax)):
            panel_name = ax.get_xlabel() or ax.get_ylabel()
            print(f"WARNING: {name} ({panel_name}): data outside the {' and '.join(dims)} limits",
                  file=sys.stderr)  # fmt: skip


def save(fig: Figure, name: str, out: Path, formats: list[str]) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    files = [out / f"{name}.{fmt}" for fmt in formats]
    for f in files:
        # no timestamps in the files, so an unchanged figure is byte-identical on re-run
        stamp = {".pdf": {"CreationDate": None}, ".svg": {"Date": None}}.get(f.suffix)
        fig.savefig(f, metadata=stamp)
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, default=paths.FIGURES)
    ap.add_argument("--only", nargs="*", choices=list(FIGURES), default=None)
    ap.add_argument("--format", nargs="*", default=["pdf", "png"])
    a = ap.parse_args()
    style()
    data = load_data()
    for name in a.only or FIGURES:
        fig = FIGURES[name](data)
        warn_clipped(fig, name)
        files = save(fig, name, a.out, a.format)
        plt.close(fig)
        print(f"{name}: {', '.join(f.name for f in files)}")


if __name__ == "__main__":
    main()
