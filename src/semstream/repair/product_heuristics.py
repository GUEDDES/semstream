"""Unmodified Tier-1 WDC Product heuristic repair from nano-sem-impl (baseline on WDC track)."""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Optional


def _parse_numeric_price(val: Any) -> Optional[float]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return round(float(val), 2)
    if isinstance(val, str):
        digits = re.sub(r"[^0-9.,\s]", " ", val).strip()
        m_sp = re.fullmatch(r"(\d{1,3}(?:\s+\d{3})*)\s+(\d{2})", digits)
        if m_sp:
            try:
                return round(float(f"{m_sp.group(1).replace(' ', '')}.{m_sp.group(2)}"), 2)
            except ValueError:
                pass
        m_th = re.fullmatch(r"(\d{1,3}(?:\s+\d{3})+)", digits)
        if m_th:
            try:
                return round(float(m_th.group(1).replace(" ", "")), 2)
            except ValueError:
                pass
        m = re.search(r"(\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{1,2})|\d+(?:[.,]\d{1,2})?)", val)
        if not m:
            return None
        s = m.group(1)
        if "," in s and "." in s:
            s = (
                s.replace(".", "").replace(",", ".")
                if s.rfind(",") > s.rfind(".")
                else s.replace(",", "")
            )
        elif "," in s:
            s = s.replace(",", ".") if len(s.split(",")[-1]) in (1, 2) else s.replace(",", "")
        try:
            return round(float(s), 2)
        except ValueError:
            return None
    return None


def _extract_currency_from_text(val: Any) -> Optional[str]:
    if not isinstance(val, str):
        return None
    sym_map = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY"}
    for sym, code in sym_map.items():
        if sym in val:
            return code
    m = re.search(r"\b(USD|EUR|GBP|CAD|AUD|NZD|CHF|JPY)\b", val.upper())
    return m.group(1) if m else None


CLOSED_PRODUCT_PROPS = {
    "name",
    "offers",
    "description",
    "brand",
    "category",
    "sku",
    "mpn",
    "gtin13",
    "gtin",
    "identifier",
    "productID",
    "model",
    "color",
    "weight",
    "image",
    "url",
    "aggregateRating",
    "review",
}
CLOSED_OFFER_PROPS = {"price", "priceCurrency", "availability", "url", "seller", "itemCondition"}


def _norm_key(k: str) -> str:
    return re.sub(r"[^a-z0-9]", "", k.lower())


def tier1_heuristic_repair(
    payload: Dict[str, Any],
    failed_jsonld: Optional[Dict[str, Any]],
    expected_type: str = "Product",
    field_candidates: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Optional[Dict[str, Any]]:
    """Verbatim Tier-1 algebraic repair baseline from nano-sem-impl/src/flywheel.py."""
    if not isinstance(failed_jsonld, dict) or len(failed_jsonld) == 0:
        return None

    doc = copy.deepcopy(failed_jsonld)
    doc["@context"] = "https://schema.org"
    if not doc.get("@type") or not isinstance(doc.get("@type"), str):
        doc["@type"] = expected_type

    if field_candidates:
        cand_by_norm = {_norm_key(fk): cands for fk, cands in field_candidates.items()}
        for k in list(doc.keys()):
            if k.startswith("@") or k in CLOSED_PRODUCT_PROPS or k in ("price", "priceCurrency"):
                continue
            val = doc.pop(k)
            if isinstance(val, dict):
                for sub_k, sub_v in val.items():
                    if sub_k in CLOSED_PRODUCT_PROPS and sub_k not in doc:
                        doc[sub_k] = sub_v
                continue
            cands = cand_by_norm.get(_norm_key(k), [])
            mapped = None
            for c in cands:
                cname = c.get("name")
                if cname in CLOSED_PRODUCT_PROPS or cname in ("price", "priceCurrency"):
                    mapped = cname
                    break
            if mapped and mapped not in doc:
                doc[mapped] = val
    else:
        for k in list(doc.keys()):
            if (
                not k.startswith("@")
                and k not in CLOSED_PRODUCT_PROPS
                and k not in ("price", "priceCurrency")
            ):
                doc.pop(k, None)

    if "name" in doc and not isinstance(doc["name"], str):
        doc["name"] = str(doc["name"])
    elif not doc.get("name"):
        for k in ("name", "title", "product_name", "product_title", "item_name", "label"):
            if k in payload and payload[k]:
                doc["name"] = str(payload[k])
                break

    offers = doc.get("offers")
    if isinstance(offers, list) and offers and isinstance(offers[0], dict):
        offers = offers[0]
    if not isinstance(offers, dict):
        offers = {}

    if "price" in doc:
        raw_p = doc.pop("price")
        p = _parse_numeric_price(raw_p)
        if p is not None and "price" not in offers:
            offers["price"] = p
        c_emb = _extract_currency_from_text(raw_p)
        if c_emb and "priceCurrency" not in offers:
            offers["priceCurrency"] = c_emb
    if "priceCurrency" in doc:
        c = str(doc.pop("priceCurrency")).strip().upper()[:3]
        if re.fullmatch(r"[A-Z]{3}", c) and "priceCurrency" not in offers:
            offers["priceCurrency"] = c

    if "price" in offers:
        raw_op = offers["price"]
        p = _parse_numeric_price(raw_op)
        if p is not None:
            offers["price"] = p
        c_emb = _extract_currency_from_text(raw_op)
        if c_emb and "priceCurrency" not in offers:
            offers["priceCurrency"] = c_emb
    if "priceCurrency" in offers and isinstance(offers["priceCurrency"], str):
        c = offers["priceCurrency"].strip().upper()
        sym_map = {"$": "USD", "€": "EUR", "£": "GBP"}
        c = sym_map.get(c, c[:3])
        if re.fullmatch(r"[A-Z]{3}", c):
            offers["priceCurrency"] = c

    if field_candidates:
        for fk, fv in payload.items():
            if fv is None or str(fv).strip() == "":
                continue
            cands = field_candidates.get(fk, [])
            if not cands:
                continue
            top = cands[0]
            cname = top.get("name")
            if cname in ("price", "offers"):
                if "price" not in offers:
                    p = _parse_numeric_price(fv)
                    if p is not None:
                        offers["price"] = p
                if "priceCurrency" not in offers:
                    c_emb = _extract_currency_from_text(fv)
                    if c_emb:
                        offers["priceCurrency"] = c_emb
                continue
            if cname == "priceCurrency":
                if "priceCurrency" not in offers:
                    c_str = str(fv).strip().upper()[:3]
                    if re.fullmatch(r"[A-Z]{3}", c_str):
                        offers["priceCurrency"] = c_str
                continue
            if (
                cname in CLOSED_PRODUCT_PROPS
                and cname not in doc
                and float(top.get("rank_score", 0.0)) >= 0.62
            ):
                doc[cname] = str(fv)

    if offers:
        offers["@type"] = "Offer"
        if "priceCurrency" not in offers:
            for ck in (
                "currency",
                "curr_code",
                "iso_currency",
                "currency_unit",
                "price_currency",
            ):
                if (
                    ck in payload
                    and isinstance(payload[ck], str)
                    and re.fullmatch(r"[A-Z]{3}", payload[ck].strip().upper())
                ):
                    offers["priceCurrency"] = payload[ck].strip().upper()
                    break
        if "priceCurrency" not in offers:
            for pk in ("price", "cost", "unit_price", "amount", "sale_price"):
                c_emb = _extract_currency_from_text(payload.get(pk))
                if c_emb:
                    offers["priceCurrency"] = c_emb
                    break
        for ok_key in list(offers.keys()):
            if not ok_key.startswith("@") and ok_key not in CLOSED_OFFER_PROPS:
                offers.pop(ok_key, None)
        doc["offers"] = offers

    return doc
