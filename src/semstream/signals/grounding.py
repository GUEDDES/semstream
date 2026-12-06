"""Label-free grounding signal: fraction of output values anchored in Record.payload (E08)."""

from __future__ import annotations

import difflib
from typing import Any, Optional

from semstream.data.gold_normalize import PayloadIndex
from semstream.eval.triples import canonical_triples
from semstream.types import Record


def grounding(
    record: Record,
    jsonld: Optional[dict[str, Any]],
    *,
    fuzzy_vc_fallback: bool = False,
) -> float:
    """Return fraction of leaf values in `jsonld` grounded in `record.payload`.

    Reads ONLY `record.payload` (never any gold file).
    Matches via exact normalized value or declared transformations (`PayloadIndex.is_derivable`).
    Optional legacy approximate matching (`fuzzy_vc_fallback`, SequenceMatcher > 0.95) is
    disabled by default.
    """
    if not isinstance(jsonld, dict) or not record.payload:
        return 0.0

    triples = canonical_triples(jsonld)
    pidx = PayloadIndex(record.payload)

    total = 0
    matched = 0.0
    for (path, val), mult in triples.items():
        if path.endswith("@type"):
            continue
        total += mult
        if pidx.is_derivable(val, prop_path=path):
            matched += float(mult)
        elif fuzzy_vc_fallback and pidx.raw_texts:
            best = max(difflib.SequenceMatcher(None, val, t).ratio() for t in pidx.raw_texts)
            if best > 0.95:
                matched += best * mult

    if total == 0:
        return 0.0
    return round(matched / total, 6)
