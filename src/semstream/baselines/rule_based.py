"""Legacy deterministic RuleBasedAnnotator baseline (Arm B-règles, E14).

Preserves the exact mapping logic of `nano-sem-impl/src/baselines.py` (`RuleBasedAnnotator`),
wrapped in a `Decoder`-compatible adapter (`RuleBasedDecoder`) so it runs through the exact
same `StreamRunner` and writes the exact same `entities.jsonl` format as all other arms.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Sequence

from semstream.types import Generation, Record

PRODUCT_MAPPINGS = {
    "name": "name",
    "title": "name",
    "product_name": "name",
    "description": "description",
    "desc": "description",
    "brand": "brand",
    "manufacturer": "brand",
    "category": "category",
    "sku": "sku",
    "product_id": "sku",
    "id": "identifier",
    "price": "offers.price",
    "cost": "offers.price",
    "currency": "offers.priceCurrency",
    "instock": "offers.availability",
    "in_stock": "offers.availability",
    "available": "offers.availability",
    "rating": "aggregateRating.ratingValue",
    "avg_rating": "aggregateRating.ratingValue",
    "reviewcount": "aggregateRating.reviewCount",
    "review_count": "aggregateRating.reviewCount",
}

ORDER_MAPPINGS = {
    "id": "identifier",
    "order_id": "orderNumber",
    "ordernumber": "orderNumber",
    "order_number": "orderNumber",
    "customerid": "customer.identifier",
    "customer_id": "customer.identifier",
    "customeremail": "customer.email",
    "customer_email": "customer.email",
    "total": "totalPaymentDue.price",
    "subtotal": "partOfInvoice.totalPaymentDue.price",
    "status": "orderStatus",
    "order_status": "orderStatus",
    "items": "orderedItem",
}

REVIEW_MAPPINGS = {
    "id": "identifier",
    "productid": "itemReviewed.identifier",
    "product_id": "itemReviewed.identifier",
    "productname": "itemReviewed.name",
    "authorname": "author.name",
    "author_name": "author.name",
    "author": "author.name",
    "rating": "reviewRating.ratingValue",
    "score": "reviewRating.ratingValue",
    "title": "headline",
    "text": "reviewBody",
    "review_text": "reviewBody",
    "body": "reviewBody",
    "verified": "isVerified",
    "helpful_votes": "interactionStatistic.userInteractionCount",
}


class RuleBasedAnnotator:
    """Deterministic Python dictionary/regex mapper ported from `nano-sem-impl`."""

    def __init__(self) -> None:
        self.mappings = {
            "product": PRODUCT_MAPPINGS,
            "order": ORDER_MAPPINGS,
            "review": REVIEW_MAPPINGS,
        }

    def _detect_type(self, data: dict[str, Any]) -> str:
        fields = {k.lower() for k in data.keys()}
        if any(f in fields for f in ["sku", "brand", "price", "cost", "reviewcount"]):
            return "product"
        if any(f in fields for f in ["orderid", "ordernumber", "items", "customerid"]):
            return "order"
        if any(f in fields for f in ["rating", "reviewbody", "authorname", "itemreviewed"]):
            return "review"
        return "thing"

    @staticmethod
    def _to_camel_case(s: str) -> str:
        parts = re.split(r"[_\-\s]+", s)
        return parts[0] + "".join(p.title() for p in parts[1:]) if parts else s

    @staticmethod
    def _set_nested(d: dict[str, Any], path: str, value: Any) -> None:
        keys = path.split(".")
        cur = d
        for k in keys[:-1]:
            if k not in cur or not isinstance(cur[k], dict):
                cur[k] = {}
            cur = cur[k]
        cur[keys[-1]] = value

    def annotate(
        self, payload: dict[str, Any], data_type: str = "auto"
    ) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        dtype = self._detect_type(payload) if data_type == "auto" else data_type.lower()
        mapping = self.mappings.get(dtype, {})
        schema_type = {
            "product": "Product",
            "order": "Order",
            "review": "Review",
        }.get(dtype, "Thing")
        out: dict[str, Any] = {"@context": "https://schema.org", "@type": schema_type}

        for k, v in payload.items():
            norm = k.lower().replace("-", "_")
            if k in mapping:
                target = mapping[k]
            elif norm in mapping:
                target = mapping[norm]
            else:
                target = self._to_camel_case(k)
            self._set_nested(out, target, v)

        if "offers" in out and isinstance(out["offers"], dict):
            out["offers"]["@type"] = "Offer"
        if "aggregateRating" in out and isinstance(out["aggregateRating"], dict):
            out["aggregateRating"]["@type"] = "AggregateRating"
        if "reviewRating" in out and isinstance(out["reviewRating"], dict):
            out["reviewRating"]["@type"] = "Rating"

        return out, (time.perf_counter() - t0) * 1000.0


class RuleBasedDecoder:
    """`Decoder`-compatible wrapper around `RuleBasedAnnotator` for Arm B-règles."""

    name: str = "rule_based"

    def __init__(self, *, use_record_class: bool = False) -> None:
        self.annotator = RuleBasedAnnotator()
        self.use_record_class = use_record_class

    def generate(self, records: Sequence[Record]) -> list[Generation]:
        outs: list[Generation] = []
        for rec in records:
            dtype = rec.target_class.lower() if self.use_record_class else "auto"
            doc, dt_ms = self.annotator.annotate(rec.payload, data_type=dtype)
            raw = json.dumps(doc, ensure_ascii=False)
            outs.append(
                Generation(
                    jsonld=doc,
                    raw_text=raw,
                    parse_ok=True,
                    truncated=False,
                    output_tokens=0,
                    latency_ms=round(dt_ms, 3),
                    decoder="free",
                    adapter_id=None,
                )
            )
        return outs
