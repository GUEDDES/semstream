"""Holm-Bonferroni step-down family-wise error rate correction (E15)."""

from __future__ import annotations

from typing import Any, Mapping


def holm_bonferroni(
    p_values: Mapping[str, float],
    *,
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Compute step-down Holm-Bonferroni adjusted p-values and rejection decisions."""
    if not p_values:
        return {}
    m = len(p_values)
    ordered = sorted(p_values.items(), key=lambda kv: (float(kv[1]), kv[0]))

    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p_raw) in enumerate(ordered):
        mult = m - idx
        adj = min(1.0, max(running_max, float(p_raw) * mult))
        running_max = adj
        adjusted[name] = adj

    results: dict[str, dict[str, Any]] = {}
    rejected_chain = True
    for idx, (name, p_raw) in enumerate(ordered):
        thresh = alpha / (m - idx)
        if rejected_chain and float(p_raw) <= thresh + 1e-12:
            rej = True
        else:
            rej = False
            rejected_chain = False
        results[name] = {
            "raw_p": round(float(p_raw), 8),
            "adjusted_p": round(adjusted[name], 8),
            "threshold": round(thresh, 8),
            "reject": rej,
            "rank": idx + 1,
        }
    return results
