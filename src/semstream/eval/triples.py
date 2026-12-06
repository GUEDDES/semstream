"""Canonical (path, normalized_value) multiset extraction for JSON-LD fidelity evaluation (E07)."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation
from typing import Any, Optional

WS_RE = re.compile(r"\s+")
ISO_DATETIME_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})(?:[T\s]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
)
NUM_STR_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$")


def normalize_number(value: int | float | Decimal | str) -> Optional[str]:
    """Normalize numeric values so `20`, `20.0`, and `'20.00'` all map to `'20'`."""
    if isinstance(value, bool):
        return None
    try:
        d = Decimal(str(value).strip())
    except InvalidOperation:
        return None
    if not d.is_finite():
        return None
    # Normalize trailing zeros and negative zero
    d = d.normalize()
    if d == 0:
        return "0"
    s = format(d, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def normalize_value(value: Any, *, path: str = "") -> Optional[str]:
    """Normalize a JSON-LD leaf value (numbers, dates, whitespace, Unicode NFKC, case)."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float, Decimal)):
        return normalize_number(value)
    if isinstance(value, str):
        s = unicodedata.normalize("NFKC", value)
        s = WS_RE.sub(" ", s).strip()
        if not s:
            return None
        # Normalize ISO-8601 date/datetime strings to YYYY-MM-DD
        m_dt = ISO_DATETIME_RE.match(s)
        if m_dt:
            return m_dt.group(1)
        # Normalize plain numeric strings on numeric/price-like paths or pure decimals
        if NUM_STR_RE.match(s) and not s.startswith("0") or s in ("0", "0.0"):
            # Preserve leading-zero identifiers like GTIN/SKU/postalCode (`012345`)
            if not any(
                k in path.lower()
                for k in ("gtin", "sku", "mpn", "identifier", "postal", "productid", "version")
            ):
                num = normalize_number(s)
                if num is not None:
                    return num
        return s.casefold()
    return None


def _compact_key(key: str) -> str:
    if key.startswith("@"):
        return key
    if key.startswith("http://schema.org/"):
        return key[len("http://schema.org/") :]
    if key.startswith("https://schema.org/"):
        return key[len("https://schema.org/") :]
    if ":" in key and not key.startswith("http"):
        return key.split(":", 1)[1]
    return key


def canonical_triples(jsonld: Optional[dict[str, Any]]) -> Counter[tuple[str, str]]:
    """Extract an order-insensitive multiset of `(dotted_path, normalized_value)` pairs.

    Invariants:
      - Invariant to dict key order and list element order.
      - Skips `@context` and `null` / empty strings.
      - Normalizes numbers (`20` == `20.0`), ISO dates, whitespace, and Unicode NFKC.
      - Nested objects become dotted path prefixes (e.g., `offers.price`, `author.name`).
    """
    out: Counter[tuple[str, str]] = Counter()
    if not isinstance(jsonld, dict):
        return out

    def _walk(obj: Any, prefix: str) -> None:
        if obj is None:
            return
        if isinstance(obj, dict):
            for rk, rv in obj.items():
                k = _compact_key(str(rk))
                if k == "@context" or rv is None:
                    continue
                if k == "type":
                    k = "@type"
                new_prefix = f"{prefix}.{k}" if prefix else k
                _walk(rv, new_prefix)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item, prefix)
        else:
            norm = normalize_value(obj, path=prefix)
            if norm is not None and prefix:
                out[(prefix, norm)] += 1

    _walk(jsonld, "")
    return out
