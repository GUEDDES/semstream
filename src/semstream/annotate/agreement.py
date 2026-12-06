"""Inter-annotator agreement: Cohen's kappa and nominal Krippendorff's alpha (E16)."""

from __future__ import annotations

from collections import Counter
from typing import Any, Optional, Sequence


def cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    """Compute unweighted Cohen's kappa between two aligned categorical label sequences."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Label sequences must have identical length")
    n = len(labels_a)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    cats = set(ca) | set(cb)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(1.0 - po) < 1e-12 else 0.0
    return round((po - pe) / (1.0 - pe), 6)


def krippendorff_alpha_nominal(
    units: Sequence[Sequence[Optional[str]]],
) -> float:
    """Compute nominal Krippendorff's alpha across `units` (each unit = sequence of coder labels).

    Missing labels (`None`) are ignored; units with fewer than 2 non-None codings are excluded
    per Krippendorff (2011) standard definition:
      alpha = 1 - D_o / D_e
    where:
      D_o = (1 / N) * sum_u [ (1 / (m_u - 1)) * sum_{c != k} n_{u,c} * n_{u,k} ]
      D_e = (1 / (N * (N - 1))) * sum_{c != k} n_c * n_k
    """
    valid_units: list[list[str]] = []
    for u in units:
        codings = [str(v) for v in u if v is not None]
        if len(codings) >= 2:
            valid_units.append(codings)

    if not valid_units:
        return 0.0

    total_n = sum(len(u) for u in valid_units)
    if total_n <= 1:
        return 0.0

    # Observed disagreement D_o
    obs_num = 0.0
    overall_counts: Counter[str] = Counter()
    for u in valid_units:
        m_u = len(u)
        uc = Counter(u)
        overall_counts.update(uc)
        # Number of ordered disagreeing pairs within unit u: m_u^2 - sum(n_{u,c}^2)
        disagree_pairs = m_u * m_u - sum(c * c for c in uc.values())
        obs_num += disagree_pairs / (m_u - 1)
    d_o = obs_num / total_n

    # Expected disagreement D_e
    exp_pairs = total_n * total_n - sum(c * c for c in overall_counts.values())
    d_e = exp_pairs / (total_n * (total_n - 1))

    if d_e == 0.0:
        return 1.0 if d_o == 0.0 else 0.0
    return round(1.0 - (d_o / d_e), 6)


def sheet_agreement(
    sheet_a: Sequence[dict[str, Any]],
    sheet_b: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute pair-level agreement and disagreement list from two completed annotator sheets."""
    map_a = {str(r["entity_id"]): r for r in sheet_a}
    map_b = {str(r["entity_id"]): r for r in sheet_b}
    common_ids = sorted(set(map_a) & set(map_b))

    labels_a: list[str] = []
    labels_b: list[str] = []
    units: list[list[Optional[str]]] = []
    disagreements: list[dict[str, Any]] = []

    for eid in common_ids:
        pa = {
            (p["path"], p["value"]): p["label"]
            for p in map_a[eid].get("pairs", [])
            if p.get("label")
        }
        pb = {
            (p["path"], p["value"]): p["label"]
            for p in map_b[eid].get("pairs", [])
            if p.get("label")
        }
        for key in sorted(set(pa) | set(pb)):
            la = pa.get(key)
            lb = pb.get(key)
            units.append([la, lb])
            if la is not None and lb is not None:
                labels_a.append(la)
                labels_b.append(lb)
                if la != lb:
                    disagreements.append(
                        {
                            "entity_id": eid,
                            "path": key[0],
                            "value": key[1],
                            "label_a": la,
                            "label_b": lb,
                        }
                    )

    n_both = len(labels_a)
    exact_agree = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    return {
        "entities_compared": len(common_ids),
        "pairs_compared": n_both,
        "exact_agreement": round(exact_agree / n_both, 6) if n_both else 0.0,
        "cohens_kappa": cohens_kappa(labels_a, labels_b),
        "krippendorff_alpha": krippendorff_alpha_nominal(units),
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
    }
