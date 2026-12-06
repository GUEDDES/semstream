"""Label-free coverage signal: fraction of Record.payload leaves utilized in output (E08)."""

from __future__ import annotations

import re
import time
import unicodedata
from typing import Any, Optional

from semstream.eval.triples import canonical_triples, normalize_number
from semstream.types import Record

DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"'<>]+", re.I)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip().casefold()


def _extract_payload_leaves(payload: dict[str, Any]) -> list[tuple[str, Any]]:
    """Extract all non-null scalar `(path, value)` leaves from `payload`."""
    leaves: list[tuple[str, Any]] = []

    def _walk(obj: Any, prefix: str) -> None:
        if obj is None:
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                p = f"{prefix}.{k}" if prefix else str(k)
                _walk(v, p)
        elif isinstance(obj, list):
            for x in obj:
                _walk(x, prefix)
        elif isinstance(obj, (str, int, float, bool)):
            if isinstance(obj, str) and not obj.strip():
                return
            leaves.append((prefix, obj))

    _walk(payload, "")
    return leaves


def _leaf_used(val: Any, out_vals: set[str], out_blob: str, out_nums: set[float]) -> bool:
    if isinstance(val, bool):
        return ("true" if val else "false") in out_vals
    if isinstance(val, (int, float)):
        if isinstance(val, int) and val > 1_000_000_000_000:
            try:
                d = time.strftime("%Y-%m-%d", time.gmtime(val / 1000.0))
                if d in out_blob:
                    return True
            except Exception:
                pass
        f = round(float(val), 4)
        if any(abs(f - n) <= 1e-3 for n in out_nums):
            return True
        return str(val) in out_blob
    if isinstance(val, str):
        nv = _norm(val)
        if not nv:
            return False
        if nv in out_vals:
            return True
        if len(nv) >= 4 and nv in out_blob:
            return True
        if len(nv) > 40 and nv[:36] in out_blob:
            return True
        # Check if output contains a meaningful substring of a composite field (e.g. price+curr)
        m_doi = DOI_RE.search(nv)
        if m_doi and m_doi.group(0).rstrip(".,;") in out_blob:
            return True
        # Check if payload is "Family, Given" and output contains "Given Family"
        if "," in nv:
            parts = [w for w in re.split(r"[^\w]+", nv) if len(w) >= 2]
            if len(parts) >= 2 and all(w in out_blob for w in parts):
                return True
        # Check if a composite payload price like "usd 84 99" was split into numeric price
        digits = re.sub(r"[^0-9.,\s]", " ", nv).strip()
        m_sp = re.fullmatch(r"(\d{1,3}(?:\s+\d{3})*)\s+(\d{2})", digits)
        if m_sp:
            try:
                f = round(float(f"{m_sp.group(1).replace(' ', '')}.{m_sp.group(2)}"), 4)
                if any(abs(f - n) <= 1e-3 for n in out_nums):
                    return True
            except ValueError:
                pass
    return False


def coverage(record: Record, jsonld: Optional[dict[str, Any]]) -> float:
    """Return fraction of scalar leaves in `record.payload` reflected in `jsonld`.

    Reads ONLY `record.payload` (never any gold file).
    """
    if not isinstance(jsonld, dict) or not record.payload:
        return 0.0

    leaves = _extract_payload_leaves(record.payload)
    if not leaves:
        return 0.0

    out_triples = canonical_triples(jsonld)
    out_vals: set[str] = set()
    out_nums: set[float] = set()
    for p, v in out_triples:
        if p.endswith("@type"):
            continue
        out_vals.add(v)
        ns = normalize_number(v)
        if ns is not None:
            try:
                out_nums.add(float(ns))
            except ValueError:
                pass
    if not out_vals:
        return 0.0
    out_blob = " || ".join(sorted(out_vals))

    used = sum(1 for _, v in leaves if _leaf_used(v, out_vals, out_blob, out_nums))
    return round(used / len(leaves), 6)
