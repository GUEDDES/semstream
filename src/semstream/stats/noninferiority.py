"""Confidence-interval non-inferiority testing (E15)."""

from __future__ import annotations

from typing import Any


def noninferiority_test(
    point_estimate: float,
    ci_low: float,
    ci_high: float,
    *,
    margin: float,
) -> dict[str, Any]:
    """Assert non-inferiority: lower CI bound of `(treatment - reference)` exceeds `-margin`."""
    if margin <= 0.0:
        raise ValueError("Non-inferiority `margin` must be strictly positive.")
    non_inferior = bool(ci_low > -margin)
    return {
        "point_estimate": round(float(point_estimate), 6),
        "ci_low": round(float(ci_low), 6),
        "ci_high": round(float(ci_high), 6),
        "margin": round(float(margin), 6),
        "threshold": round(-float(margin), 6),
        "non_inferior": non_inferior,
    }
