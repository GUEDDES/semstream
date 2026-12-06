"""Offline downstream structured KG retrieval evaluation (secondary metric, J1 KBS/ESWA decision).

Evaluates the operational consequence of the validity-fidelity gap on a real Knowledge-Based System
querying task across all 4 Schema.org classes (`Product`, `Dataset`, `ScholarlyArticle`,
`JobPosting`), with zero extra GPU cost:
  - Only SHACL-conforming entities are ingested into the arm's knowledge graph (matching real
    schema-gated KG ingestion).
  - A deterministic workload of structured facet and range queries is derived from the gold graph
    (e.g. Product price/currency range + brand, Dataset year/publisher, ScholarlyArticle year/lang,
    JobPosting org/location/employmentType).
  - Measures query answer Precision, Recall, F1 (macro over queries & micro over returned IDs),
    plus `valid_unfaithful_fp_rate`: fraction of false-positive query answers caused by
    SHACL-valid yet factually unfaithful entities.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from semstream.eval.triples import canonical_triples, normalize_number


@dataclass(frozen=True)
class KGQuery:
    query_id: str
    target_class: str
    description: str
    predicate: Callable[[dict[str, Any]], bool]


def _extract_attr_values(doc: dict[str, Any], path: str) -> list[str]:
    triples = canonical_triples(doc)
    return [val for (p, val), mult in triples.items() if p == path for _ in range(mult)]


def _extract_float(doc: dict[str, Any], path: str) -> Optional[float]:
    vals = _extract_attr_values(doc, path)
    for v in vals:
        n = normalize_number(v)
        if n is not None:
            try:
                return float(n)
            except ValueError:
                continue
    return None


def _extract_year(doc: dict[str, Any], path: str) -> Optional[int]:
    for v in _extract_attr_values(doc, path):
        if len(v) >= 4 and v[:4].isdigit():
            return int(v[:4])
    return None


def build_query_workload(
    gold_docs: dict[str, dict[str, Any]],
    *,
    min_support: int = 2,
    max_facets_per_attr: int = 4,
) -> list[KGQuery]:
    """Deterministically build a multi-class structured KG retrieval workload from `gold_docs`."""
    by_class: dict[str, list[dict[str, Any]]] = {}
    for doc in gold_docs.values():
        cls = str(doc.get("@type", ""))
        if cls:
            by_class.setdefault(cls, []).append(doc)

    queries: list[KGQuery] = []

    # 1. Product: currency + price range + brand + category facets
    prods = by_class.get("Product", [])
    if prods:
        prices = sorted(
            p for p in (_extract_float(d, "offers.price") for d in prods) if p is not None
        )
        if len(prices) >= min_support:
            med_price = prices[len(prices) // 2]
            queries.append(
                KGQuery(
                    query_id="product:price_le_median",
                    target_class="Product",
                    description=f"Product with offers.price <= {med_price}",
                    predicate=lambda d, mp=med_price: (
                        d.get("@type") == "Product"
                        and (_extract_float(d, "offers.price") is not None)
                        and (_extract_float(d, "offers.price") <= mp)  # type: ignore[operator]
                    ),
                )
            )
            queries.append(
                KGQuery(
                    query_id="product:price_gt_median",
                    target_class="Product",
                    description=f"Product with offers.price > {med_price}",
                    predicate=lambda d, mp=med_price: (
                        d.get("@type") == "Product"
                        and (_extract_float(d, "offers.price") is not None)
                        and (_extract_float(d, "offers.price") > mp)  # type: ignore[operator]
                    ),
                )
            )
        for path, prefix in (
            ("offers.priceCurrency", "product:currency"),
            ("brand", "product:brand"),
            ("category", "product:category"),
        ):
            counts = Counter(v for d in prods for v in set(_extract_attr_values(d, path)))
            for val, cnt in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[
                :max_facets_per_attr
            ]:
                if cnt >= min_support:
                    queries.append(
                        KGQuery(
                            query_id=f"{prefix}={val}",
                            target_class="Product",
                            description=f"Product with {path} == {val!r}",
                            predicate=lambda d, p=path, target=val: (
                                d.get("@type") == "Product" and target in _extract_attr_values(d, p)
                            ),
                        )
                    )

    # 2. Dataset: publication year range + publisher + license facets
    datasets = by_class.get("Dataset", [])
    if datasets:
        years = sorted(
            y for y in (_extract_year(d, "datePublished") for d in datasets) if y is not None
        )
        if len(years) >= min_support:
            med_yr = years[len(years) // 2]
            queries.append(
                KGQuery(
                    query_id=f"dataset:year_ge_{med_yr}",
                    target_class="Dataset",
                    description=f"Dataset published >= {med_yr}",
                    predicate=lambda d, my=med_yr: (
                        d.get("@type") == "Dataset"
                        and (_extract_year(d, "datePublished") is not None)
                        and (_extract_year(d, "datePublished") >= my)  # type: ignore[operator]
                    ),
                )
            )
        for path, prefix in (
            ("publisher.name", "dataset:publisher"),
            ("license", "dataset:license"),
        ):
            counts = Counter(v for d in datasets for v in set(_extract_attr_values(d, path)))
            for val, cnt in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[
                :max_facets_per_attr
            ]:
                if cnt >= min_support:
                    queries.append(
                        KGQuery(
                            query_id=f"{prefix}={val}",
                            target_class="Dataset",
                            description=f"Dataset with {path} == {val!r}",
                            predicate=lambda d, p=path, target=val: (
                                d.get("@type") == "Dataset" and target in _extract_attr_values(d, p)
                            ),
                        )
                    )

    # 3. ScholarlyArticle: year range + inLanguage + publisher facets
    articles = by_class.get("ScholarlyArticle", [])
    if articles:
        years = sorted(
            y for y in (_extract_year(d, "datePublished") for d in articles) if y is not None
        )
        if len(years) >= min_support:
            med_yr = years[len(years) // 2]
            queries.append(
                KGQuery(
                    query_id=f"article:year_ge_{med_yr}",
                    target_class="ScholarlyArticle",
                    description=f"ScholarlyArticle published >= {med_yr}",
                    predicate=lambda d, my=med_yr: (
                        d.get("@type") == "ScholarlyArticle"
                        and (_extract_year(d, "datePublished") is not None)
                        and (_extract_year(d, "datePublished") >= my)  # type: ignore[operator]
                    ),
                )
            )
        for path, prefix in (
            ("inLanguage", "article:lang"),
            ("publisher.name", "article:publisher"),
        ):
            counts = Counter(v for d in articles for v in set(_extract_attr_values(d, path)))
            for val, cnt in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[
                :max_facets_per_attr
            ]:
                if cnt >= min_support:
                    queries.append(
                        KGQuery(
                            query_id=f"{prefix}={val}",
                            target_class="ScholarlyArticle",
                            description=f"ScholarlyArticle with {path} == {val!r}",
                            predicate=lambda d, p=path, target=val: (
                                d.get("@type") == "ScholarlyArticle"
                                and target in _extract_attr_values(d, p)
                            ),
                        )
                    )

    # 4. JobPosting: hiringOrganization + employmentType + locality facets
    jobs = by_class.get("JobPosting", [])
    if jobs:
        for path, prefix in (
            ("hiringOrganization.name", "job:org"),
            ("employmentType", "job:emp"),
            ("jobLocation.address.addressLocality", "job:loc"),
        ):
            counts = Counter(v for d in jobs for v in set(_extract_attr_values(d, path)))
            for val, cnt in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[
                :max_facets_per_attr
            ]:
                if cnt >= min_support:
                    queries.append(
                        KGQuery(
                            query_id=f"{prefix}={val}",
                            target_class="JobPosting",
                            description=f"JobPosting with {path} == {val!r}",
                            predicate=lambda d, p=path, target=val: (
                                d.get("@type") == "JobPosting"
                                and target in _extract_attr_values(d, p)
                            ),
                        )
                    )

    return queries


def evaluate_downstream_queries(
    pred_docs: dict[str, Optional[dict[str, Any]]],
    pred_conforms: dict[str, bool],
    gold_docs: dict[str, dict[str, Any]],
    *,
    queries: Optional[Sequence[KGQuery]] = None,
    require_conforms: bool = True,
) -> dict[str, Any]:
    """Execute structured KG retrieval queries on the ingested predicted graph vs gold graph."""
    workload = list(queries) if queries is not None else build_query_workload(gold_docs)
    if not workload:
        return {
            "n_queries": 0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "micro_precision": 0.0,
            "micro_recall": 0.0,
            "micro_f1": 0.0,
            "false_positives_total": 0,
            "false_negatives_total": 0,
            "valid_unfaithful_fp_count": 0,
            "by_class": {},
            "per_query": [],
        }

    # Ingest only SHACL-conforming entities when `require_conforms=True` (schema-gated KG)
    ingested: dict[str, dict[str, Any]] = {
        eid: doc
        for eid, doc in pred_docs.items()
        if isinstance(doc, dict) and (not require_conforms or pred_conforms.get(eid, False))
    }

    per_query: list[dict[str, Any]] = []
    tp_tot = fp_tot = fn_tot = valid_unfaithful_fp = 0
    by_class: dict[str, list[dict[str, Any]]] = {}

    for q in workload:
        gold_ans = {eid for eid, doc in gold_docs.items() if q.predicate(doc)}
        pred_ans = {eid for eid, doc in ingested.items() if q.predicate(doc)}
        tp = len(gold_ans & pred_ans)
        fps = pred_ans - gold_ans
        fp = len(fps)
        fn = len(gold_ans - pred_ans)
        prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if not gold_ans else 0.0)
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        # False positives coming from SHACL-conforming predictions (direct KG impact of VF gap)
        vf_fp = sum(1 for eid in fps if pred_conforms.get(eid, False))
        valid_unfaithful_fp += vf_fp
        tp_tot += tp
        fp_tot += fp
        fn_tot += fn

        row = {
            "query_id": q.query_id,
            "target_class": q.target_class,
            "gold_count": len(gold_ans),
            "pred_count": len(pred_ans),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "valid_unfaithful_fp": vf_fp,
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
        }
        per_query.append(row)
        by_class.setdefault(q.target_class, []).append(row)

    nq = len(per_query)
    macro_p = sum(r["precision"] for r in per_query) / nq
    macro_r = sum(r["recall"] for r in per_query) / nq
    macro_f1 = sum(r["f1"] for r in per_query) / nq
    micro_p = tp_tot / (tp_tot + fp_tot) if (tp_tot + fp_tot) > 0 else 0.0
    micro_r = tp_tot / (tp_tot + fn_tot) if (tp_tot + fn_tot) > 0 else 0.0
    micro_f1 = (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    class_summary = {
        cls: {
            "n_queries": len(rows),
            "macro_f1": round(sum(r["f1"] for r in rows) / len(rows), 6),
            "false_positives": sum(r["fp"] for r in rows),
            "false_negatives": sum(r["fn"] for r in rows),
        }
        for cls, rows in sorted(by_class.items())
    }

    return {
        "n_queries": nq,
        "macro_precision": round(macro_p, 6),
        "macro_recall": round(macro_r, 6),
        "macro_f1": round(macro_f1, 6),
        "micro_precision": round(micro_p, 6),
        "micro_recall": round(micro_r, 6),
        "micro_f1": round(micro_f1, 6),
        "false_positives_total": fp_tot,
        "false_negatives_total": fn_tot,
        "valid_unfaithful_fp_count": valid_unfaithful_fp,
        "by_class": class_summary,
        "per_query": per_query,
    }
