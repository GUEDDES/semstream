"""Entity-level and aggregated (micro/macro, by source/class) fidelity metrics (E07)."""

from __future__ import annotations

from collections import Counter
from typing import Any, Optional, Sequence

from semstream.eval.triples import canonical_triples


def fidelity(pred: Optional[dict[str, Any]], gold: dict[str, Any]) -> dict[str, Any]:
    """Compute precision, recall, F1, exact match, and multiset overlap counts."""
    p: Counter[tuple[str, str]] = canonical_triples(pred)
    g: Counter[tuple[str, str]] = canonical_triples(gold)

    p_tot = sum(p.values())
    g_tot = sum(g.values())
    tp = sum((p & g).values())

    if p_tot == 0 and g_tot == 0:
        prec, rec, f1 = 1.0, 1.0, 1.0
    else:
        prec = tp / p_tot if p_tot > 0 else 0.0
        rec = tp / g_tot if g_tot > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    exact = p == g
    return {
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
        "exact": exact,
        "tp": tp,
        "pred_count": p_tot,
        "gold_count": g_tot,
    }


def _agg_slice(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "micro_precision": 0.0,
            "micro_recall": 0.0,
            "micro_f1": 0.0,
            "exact_match_rate": 0.0,
        }
    macro_p = sum(float(r["precision"]) for r in rows) / n
    macro_r = sum(float(r["recall"]) for r in rows) / n
    macro_f1 = sum(float(r["f1"]) for r in rows) / n
    exact_rate = sum(1 for r in rows if r.get("exact")) / n

    tp_tot = sum(int(r["tp"]) for r in rows)
    pred_tot = sum(int(r["pred_count"]) for r in rows)
    gold_tot = sum(int(r["gold_count"]) for r in rows)
    micro_p = tp_tot / pred_tot if pred_tot > 0 else 0.0
    micro_r = tp_tot / gold_tot if gold_tot > 0 else 0.0
    micro_f1 = (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    return {
        "n": n,
        "macro_precision": round(macro_p, 6),
        "macro_recall": round(macro_r, 6),
        "macro_f1": round(macro_f1, 6),
        "micro_precision": round(micro_p, 6),
        "micro_recall": round(micro_r, 6),
        "micro_f1": round(micro_f1, 6),
        "exact_match_rate": round(exact_rate, 6),
    }


def aggregate_fidelity(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate fidelity overall, by source, and by target_class."""
    by_source: dict[str, list[dict[str, Any]]] = {}
    by_class: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if "source" in r:
            by_source.setdefault(str(r["source"]), []).append(r)
        if "target_class" in r:
            by_class.setdefault(str(r["target_class"]), []).append(r)

    return {
        "overall": _agg_slice(rows),
        "by_source": {k: _agg_slice(v) for k, v in sorted(by_source.items())},
        "by_class": {k: _agg_slice(v) for k, v in sorted(by_class.items())},
    }
