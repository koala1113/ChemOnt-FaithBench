"""Per-episode metrics (paper §5.4): one cache record + reference data -> one flat row.

Every function here is pure: it reads a record (as written by llm/agent.py) and the
molecule's reference data, and returns plain values. Aggregation across episodes,
confidence intervals and paired comparisons live in eval/summary.py.

    classification  strict / acceptable / superclass, error type
    structural      FG precision / recall / F1, hallucination, omission, rings
    grounding       agreement with the tool output, overrides of correct tool values
    quadrant        valid stated structure x strict correctness
    agent           tool calls, coverage, error types, self-correction
    cost            tokens, cache hits, latency
"""

import json
from dataclasses import dataclass
from typing import Final, Literal

from chem import fg_vocab, tools
from llm.schema import CLASSES_OF, SUPERCLASS_OF

type Row = dict[str, object]
type ErrorType = Literal["correct", "within", "outside", "parse_failure"]
type Quadrant = Literal[
    "faithful_success", "right_for_wrong_reasons", "ontology_boundary_error", "total_failure"
]

# thresholds of a valid stated structure
VALID_MIN_PRECISION: Final = 0.8
VALID_MIN_RECALL: Final = 0.5
# "No core-FG hallucination": FGs whose presence alone would change the closed-set class
# (carboxylic acids / phenylpropanoic acids / fatty acyls, phenols, organic sulfuric acids,
# purine nucleosides vs nucleotides, glycosides, coumarins, glycerolipids)
CORE_FGS: Final[frozenset[str]] = frozenset(
    {
        "carboxylic_acid",
        "phenol",
        "sulfate",
        "phosphate",
        "glycosidic_bond",
        "lactone",
        "ester",
    }
)

RING_FIELDS: Final = ("has_aromatic_ring", "has_heterocycle")


@dataclass(frozen=True)
class Reference:
    """What an episode is scored against: labels from the benchmark, structure from RDKit."""

    mol_id: str
    smiles: str
    ref_class: str
    ref_superclass: str
    acceptable: frozenset[str]
    fgs: frozenset[str]
    has_aromatic_ring: bool
    has_heterocycle: bool

    @classmethod
    def build(
        cls, mol_id: str, smiles: str, ref_class: str, ref_superclass: str, acceptable: str
    ) -> Reference:
        truth = tools.structural_truth(smiles)
        return cls(
            mol_id=mol_id,
            smiles=smiles,
            ref_class=ref_class,
            ref_superclass=ref_superclass,
            acceptable=frozenset(acceptable.split("|")),
            fgs=frozenset(truth["functional_groups"]),  # type: ignore[arg-type]
            has_aromatic_ring=bool(truth["has_aromatic_ring"]),
            has_heterocycle=bool(truth["has_heterocycle"]),
        )


def _answer(rec: Row) -> dict[str, object] | None:
    a = rec.get("answer")
    return a if isinstance(a, dict) else None


# ---- classification -------------------------------------------------------------------------
def classification(rec: Row, ref: Reference) -> Row:
    a = _answer(rec)
    if a is None:
        return {
            "pred_class": None,
            "pred_superclass": None,
            "strict": False,
            "acceptable": False,
            "superclass_ok": False,
            "hier_consistent": None,
            "error_type": "parse_failure",
        }
    pred, pred_super = str(a["class"]), str(a["superclass"])
    strict = pred == ref.ref_class
    acceptable = pred in ref.acceptable
    error: ErrorType = "correct" if strict else "within" if acceptable else "outside"
    return {
        "pred_class": pred,
        "pred_superclass": pred_super,
        "strict": strict,
        "acceptable": acceptable,
        # the stated superclass is scored as given; the class's own superclass may differ
        "superclass_ok": pred_super == ref.ref_superclass,
        "hier_consistent": SUPERCLASS_OF[pred] == pred_super,
        "error_type": error,
    }


# ---- structural perception ------------------------------------------------------------------
def _prf(pred: frozenset[str], true: frozenset[str]) -> tuple[int, int, int, float, float, float]:
    tp, fp, fn = len(pred & true), len(pred - true), len(true - pred)
    # empty prediction: nothing hallucinated (precision 1); empty truth: nothing missed
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return tp, fp, fn, p, r, f


def structural(rec: Row, ref: Reference, core: frozenset[str] = CORE_FGS) -> Row:
    a = _answer(rec)
    if a is None:
        return {"fg_pred": None, "valid_state": False}
    pred = frozenset(a["functional_groups"])  # type: ignore[arg-type]
    tp, fp, fn, p, r, f = _prf(pred, ref.fgs)
    aromatic_ok = a["has_aromatic_ring"] == ref.has_aromatic_ring
    hetero_ok = a["has_heterocycle"] == ref.has_heterocycle
    core_halluc = bool((pred - ref.fgs) & core)
    return {
        "fg_pred": "|".join(sorted(pred)),
        "fg_tp": tp,
        "fg_fp": fp,
        "fg_fn": fn,
        "fg_precision": p,
        "fg_recall": r,
        "fg_f1": f,
        "fg_exact": not fp and not fn,
        "hallucination": fp >= 1,
        "omission": fn >= 1,
        "core_hallucination": core_halluc,
        "aromatic_ok": aromatic_ok,
        "hetero_ok": hetero_ok,
        "ring_ok": aromatic_ok and hetero_ok,
        "valid_state": (
            p >= VALID_MIN_PRECISION
            and r >= VALID_MIN_RECALL
            and not core_halluc
            and aromatic_ok
            and hetero_ok
        ),
    }


# ---- quadrant ---------------------------------------------------------------------------------
def quadrant(valid_state: bool, strict: bool) -> Quadrant:
    """parse_failure has valid_state False and strict False -> total_failure (in N)."""
    if valid_state:
        return "faithful_success" if strict else "ontology_boundary_error"
    return "right_for_wrong_reasons" if strict else "total_failure"


# ---- grounding ------------------------------------------------------------------------------
def tool_results(rec: Row) -> list[tuple[Row, Row]]:
    """(trace entry, parsed tool result) per tool call, in call order.

    llm/agent.py appends one trace entry and one role=tool message per call, in the same order.
    """
    msgs = [m for m in rec.get("messages", []) if isinstance(m, dict) and m.get("role") == "tool"]  # type: ignore[union-attr]
    trace = rec.get("tool_trace", [])
    assert isinstance(trace, list) and len(trace) == len(msgs), "tool trace / message mismatch"
    return [(t, json.loads(m["content"])) for t, m in zip(trace, msgs, strict=True)]


@dataclass(frozen=True)
class ToolView:
    """What the tools told the model about the structural-state fields (None: not seen)."""

    fgs: frozenset[str] | None
    has_aromatic_ring: bool | None
    has_heterocycle: bool | None


FULL_MOLECULE: Final = frozenset({"exact", "stereo_lost"})  # FG / ring results ignore stereo


def call_transcription(trace_entry: Row, target: str) -> str | None:
    """Transcription of one tool call, recomputed from its arguments with the current
    tools.transcription() (the label stored at run time may predate a definition change)."""
    try:
        args = json.loads(str(trace_entry["arguments"]))
    except json.JSONDecodeError:
        return None
    given = args.get("smiles") if isinstance(args, dict) else None
    return tools.transcription(given, target) if isinstance(given, str) else None


def tool_view(rec: Row, ref: Reference, paradigm: str) -> ToolView | None:
    """Static report (G2/G5), or for G3/G6 the last successful call of each tool on the whole
    molecule (exact or stereo_lost): fragment queries and miscopied SMILES are not what the
    tool said about this molecule."""
    if paradigm == "prompt":
        return None
    if paradigm == "static":  # the report is computed from the target SMILES
        fg = tools.detect_functional_groups(ref.smiles)
        ring = tools.get_ring_info(ref.smiles)
    else:
        fg = ring = None
        for t, res in tool_results(rec):
            if "error" in res or call_transcription(t, ref.smiles) not in FULL_MOLECULE:
                continue
            if t["name"] == "detect_functional_groups":
                fg = res
            elif t["name"] == "get_ring_info":
                ring = res
    return ToolView(
        fgs=frozenset(fg["functional_groups"]) if fg else None,  # type: ignore[arg-type]
        has_aromatic_ring=bool(ring["n_aromatic_rings"]) if ring else None,
        has_heterocycle=bool(ring["n_heterocycles"]) if ring else None,
    )


def grounding(rec: Row, ref: Reference, view: ToolView | None) -> Row:
    """Agreement with the tool output; overrides = tool was right, the answer disagrees.

    Fields the model never saw from a tool are None (not in the denominators).
    """
    a = _answer(rec)
    if view is None or a is None:
        return {}
    row: Row = {}
    if view.fgs is not None:
        pred = frozenset(a["functional_groups"])  # type: ignore[arg-type]
        _, _, _, p, r, _ = _prf(pred, view.fgs)
        # item level: each of the 35 FGs on which the tool was correct
        correct_items = {f for f in view.fgs if f in ref.fgs} | (
            frozenset(fg_vocab.FG_NAMES) - view.fgs - ref.fgs
        )
        overridden = {f for f in correct_items if (f in pred) != (f in view.fgs)}
        row |= {
            "fg_tool_seen": True,
            "fg_grounded": pred == view.fgs,
            "fg_tool_precision": p,  # share of answered FGs the tool reported
            "fg_tool_recall": r,  # share of tool-reported FGs kept in the answer
            "fg_tool_correct": view.fgs == ref.fgs,
            "fg_override": (view.fgs == ref.fgs) and pred != view.fgs,
            "fg_items_tool_correct": len(correct_items),
            "fg_items_overridden": len(overridden),
        }
    else:
        row["fg_tool_seen"] = False
    for field in RING_FIELDS:
        seen = getattr(view, field)
        short = field.removeprefix("has_")
        if seen is None:
            row[f"{short}_tool_seen"] = False
            continue
        truth = getattr(ref, field)
        row |= {
            f"{short}_tool_seen": True,
            f"{short}_grounded": a[field] == seen,
            f"{short}_tool_correct": seen == truth,
            f"{short}_override": seen == truth and a[field] != seen,
        }
    return row


# ---- agent behavior ------------------------------------------------------------------------
def _error_kind(name: str, error: str) -> str:
    if error.startswith("could not parse SMARTS"):
        return "invalid_smarts"
    if error.startswith("could not parse SMILES"):
        return "invalid_smiles"
    return "argument"  # unknown tool, non-JSON or missing arguments


def agent(rec: Row, ref: Reference) -> Row:
    trace = [t for t in rec.get("tool_trace", []) if isinstance(t, dict)]  # type: ignore[union-attr]
    kinds = [_error_kind(str(t["name"]), str(t["error"])) for t in trace if t.get("error")]
    trans = [call_transcription(t, ref.smiles) for t in trace]
    # self-correction: a failed call at turn t followed by a successful call of the same tool
    # at turn t+1
    ok_at = {(t["turn"], t["name"]) for t in trace if not t.get("error")}
    failed = [(t["turn"], t["name"]) for t in trace if t.get("error")]
    corrected = sum((turn + 1, name) in ok_at for turn, name in failed)  # type: ignore[operator]
    return {
        "n_tool_rounds": rec.get("n_tool_rounds", 0),
        "n_tool_calls": len(trace),
        "forced_stop": bool(rec.get("forced_stop")),
        "tools_used": "|".join(sorted({str(t["name"]) for t in trace})),
        "n_tool_errors": len(kinds),
        "n_err_invalid_smarts": kinds.count("invalid_smarts"),
        "n_err_invalid_smiles": kinds.count("invalid_smiles"),
        "n_err_argument": kinds.count("argument"),
        "n_transcription_different": trans.count("different"),
        "n_transcription_stereo_lost": trans.count("stereo_lost"),
        "n_fragment_queries": trans.count("fragment"),
        "n_self_corrected": corrected,
    }


# ---- cost ------------------------------------------------------------------------------------
def cost(rec: Row) -> Row:
    u = rec.get("usage", {})
    assert isinstance(u, dict)
    calls = rec.get("calls", [])
    return {
        "n_api_calls": rec.get("n_api_calls", 0),
        "prompt_tokens": u.get("prompt_tokens", 0),
        "cache_hit_tokens": u.get("prompt_cache_hit_tokens", 0),
        "cache_miss_tokens": u.get("prompt_cache_miss_tokens", 0),
        "completion_tokens": u.get("completion_tokens", 0),
        "reasoning_tokens": u.get("completion_tokens_details.reasoning_tokens", 0),
        "latency_s": round(sum(float(c["latency_s"]) for c in calls), 2),  # type: ignore[index, union-attr]
    }


# ---- one row -------------------------------------------------------------------------------
def episode_row(rec: Row, ref: Reference, paradigm: str, core: frozenset[str] = CORE_FGS) -> Row:
    cls = classification(rec, ref)
    st = structural(rec, ref, core)
    return {
        "condition": rec["condition"],
        "variant": rec.get("variant"),
        "mol_id": rec["mol_id"],
        "repeat": rec["repeat"],
        "effort": rec.get("effort"),
        "prompt_version": rec["prompt_version"],
        "status": rec["status"],
        "started_utc": rec.get("started_utc"),
        **cls,
        **st,
        "quadrant": quadrant(bool(st["valid_state"]), bool(cls["strict"])),
        **grounding(rec, ref, tool_view(rec, ref, paradigm)),
        **(agent(rec, ref) if paradigm == "agent" else {}),
        **cost(rec),
    }


def has_sibling_classes(superclass: str) -> bool:
    """Class-given-superclass accuracy only where the superclass has >= 2 classes."""
    return len(CLASSES_OF[superclass]) >= 2
