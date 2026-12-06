"""Closed pure-Python library of deterministic transformation functions for B-map (E13).

Includes: `identity`, `parse_number`, `currency_code`, `split_price_currency` (via
`extract_price` / `extract_currency`), `iso_date`, `first_item`, `join`, `truncate`,
`doi_url`, and `hf_dataset_url`.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Callable, Optional

CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY"}
CURRENCY_CODES = {
    "USD",
    "EUR",
    "GBP",
    "CAD",
    "AUD",
    "NZD",
    "CHF",
    "JPY",
    "CNY",
    "INR",
    "SEK",
    "NOK",
    "DKK",
    "PLN",
    "BRL",
    "MXN",
    "SGD",
    "HKD",
    "ZAR",
}
ISO_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2}|\d{4}-\d{2}|\d{4})")
DOI_RE = re.compile(r"(10\.\d{4,9}/[^\s\"'<>]+)", re.IGNORECASE)


def fn_identity(val: Any, arg: Optional[str] = None) -> Any:
    if isinstance(val, str):
        s = val.strip()
        return s if s else None
    return val


def fn_parse_number(val: Any, arg: Optional[str] = None) -> Optional[float | int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return val
    s = str(val).strip()
    if not s:
        return None
    # Handle space-decimal price format like "usd 84 99" or "16 00 nzd"
    cleaned = re.sub(r"[^0-9.,\s-]", " ", s).strip()
    m_sp = re.fullmatch(r"(\d{1,3}(?:\s+\d{3})*)\s+(\d{2})", cleaned)
    if m_sp:
        try:
            return float(f"{m_sp.group(1).replace(' ', '')}.{m_sp.group(2)}")
        except ValueError:
            pass
    m_num = re.search(r"-?\d[\d,]*(?:\.\d+)?", s)
    if not m_num:
        return None
    raw = m_num.group(0).replace(",", "")
    try:
        f = float(raw)
        return int(f) if f.is_integer() and "." not in raw else f
    except ValueError:
        return None


def fn_currency_code(val: Any, arg: Optional[str] = None) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    upper = s.upper()
    if upper in CURRENCY_CODES:
        return upper
    for tok in re.findall(r"[A-Z]{3}", upper):
        if tok in CURRENCY_CODES:
            return tok
    for sym, code in CURRENCY_SYMBOLS.items():
        if sym in s:
            return code
    return None


def fn_split_price_currency(val: Any, arg: Optional[str] = None) -> Any:
    """Split a composite price/currency string (`arg='price'` or `arg='currency'`)."""
    part = (arg or "price").strip().lower()
    if part == "currency":
        return fn_currency_code(val)
    return fn_parse_number(val)


def fn_iso_date(val: Any, arg: Optional[str] = None) -> Optional[str]:
    if val is None or isinstance(val, bool):
        return None
    # Unix millisecond timestamp (e.g. Lever createdAt)
    if isinstance(val, (int, float)) or (isinstance(val, str) and val.strip().isdigit()):
        iv = int(float(val))
        if 1_000_000_000_000 <= iv <= 9_999_999_999_999:
            return datetime.fromtimestamp(iv / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        if 1_000_000_000 <= iv <= 9_999_999_999:
            return datetime.fromtimestamp(iv, tz=timezone.utc).strftime("%Y-%m-%d")
        if 1900 <= iv <= 2100:
            return str(iv)
    s = str(val).strip()
    m = ISO_DATE_RE.search(s)
    return m.group(1) if m else None


def fn_first_item(val: Any, arg: Optional[str] = None) -> Any:
    if isinstance(val, list):
        return fn_identity(val[0]) if val else None
    return fn_identity(val)


def fn_join(val: Any, arg: Optional[str] = None) -> Optional[str]:
    sep = arg if arg is not None else ", "
    if isinstance(val, list):
        parts = [str(x).strip() for x in val if x is not None and str(x).strip()]
        return sep.join(parts) if parts else None
    return str(val).strip() if val is not None and str(val).strip() else None


def fn_truncate(val: Any, arg: Optional[str] = None) -> Optional[str]:
    if val is None:
        return None
    limit = 220
    if arg is not None:
        try:
            limit = max(1, int(arg))
        except ValueError:
            limit = 220
    s = str(val).strip()
    if not s:
        return None
    return s[:limit].rstrip() if len(s) > limit else s


def fn_doi_url(val: Any, arg: Optional[str] = None) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if s.startswith(("http://", "https://")):
        return s
    m = DOI_RE.search(s)
    if m:
        return f"https://doi.org/{m.group(1).rstrip('.,;')}"
    return None


def fn_hf_dataset_url(val: Any, arg: Optional[str] = None) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    if s.startswith(("http://", "https://")):
        return s
    return f"https://huggingface.co/datasets/{s.lstrip('/')}"


CLOSED_FUNCTIONS: dict[str, Callable[[Any, Optional[str]], Any]] = {
    "identity": fn_identity,
    "parse_number": fn_parse_number,
    "currency_code": fn_currency_code,
    "split_price_currency": fn_split_price_currency,
    "iso_date": fn_iso_date,
    "first_item": fn_first_item,
    "join": fn_join,
    "truncate": fn_truncate,
    "doi_url": fn_doi_url,
    "hf_dataset_url": fn_hf_dataset_url,
}

FUNCTION_NAMES: tuple[str, ...] = tuple(CLOSED_FUNCTIONS.keys())


def apply_function(name: str, val: Any, arg: Optional[str] = None) -> Any:
    """Apply a closed-library mapping function by name."""
    if name not in CLOSED_FUNCTIONS:
        raise ValueError(f"Unknown mapping function: {name!r}")
    return CLOSED_FUNCTIONS[name](val, arg)
