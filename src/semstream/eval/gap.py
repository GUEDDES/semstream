"""Validity-fidelity gap metrics (E07)."""

from __future__ import annotations

from typing import Any, Sequence


def validity_fidelity_gap(
    rows: Sequence[dict[str, Any]],
    *,
    f1_threshold: float = 1.0,
) -> dict[str, Any]:
    """Compute share of entities that are SHACL-valid yet have fidelity F1 < `f1_threshold`.

    Reports both:
      - `gap_over_all`   : valid & (f1 < threshold) divided by all entities
      - `gap_over_valid` : valid & (f1 < threshold) divided by all SHACL-valid entities
    """
    n = len(rows)
    valid_rows = [r for r in rows if r.get("conforms")]
    n_valid = len(valid_rows)
    valid_imperfect = sum(1 for r in valid_rows if float(r["f1"]) < f1_threshold - 1e-9)
    valid_exact = n_valid - valid_imperfect

    return {
        "n": n,
        "n_valid": n_valid,
        "n_valid_imperfect": valid_imperfect,
        "n_valid_exact": valid_exact,
        "f1_threshold": f1_threshold,
        "gap_over_all": round(valid_imperfect / n, 6) if n > 0 else 0.0,
        "gap_over_valid": round(valid_imperfect / n_valid, 6) if n_valid > 0 else 0.0,
    }
