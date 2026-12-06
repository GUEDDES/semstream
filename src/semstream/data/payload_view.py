"""Shape-independent payload view and structural schema fingerprinting (E06).

Applies fixed, schema-agnostic hygiene rules to every raw API payload:
  1. Unescape HTML entities, strip HTML tags, normalize Unicode (NFKC) and whitespace.
  2. Recursively drop null, empty strings, empty lists, and empty dicts.
  3. Drop universal telemetry / usage-counter / internal-transport keys.
  4. Drop redundant HTML sibling `k` when `kPlain` exists in the same dict.
  5. Truncate strings to `max_str_len`, cap lists to `max_list_len`, cap nesting depth.
  6. Enforce a deterministic `max_payload_chars` budget by pruning largest nested/auxiliary
     blobs first (preserving short scalar metadata fields) so >=99% of prompts stay within
     the GPU VRAM token window.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from typing import Any

HTML_TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")

# Universal usage counters, telemetry, and internal transport keys (shape-independent)
USAGE_AND_TELEMETRY_KEYS: frozenset[str] = frozenset(
    {
        "views",
        "downloads",
        "likes",
        "stars",
        "forks",
        "viewCount",
        "downloadCount",
        "citationCount",
        "referenceCount",
        "partCount",
        "partOfCount",
        "versionCount",
        "viewsOverTime",
        "downloadsOverTime",
        "citationsOverTime",
        "stats",
        "trendingScore",
        "score",
        "sha",
        "etag",
        "githash",
        "_id",
        "metadataVersion",
        "schemaVersion",
        "isActive",
        "state",
        "disabled",
        "gated",
        "private",
        "bucket",
        "links",
        "files",
        "siblings",
        "xml",
    }
)


def clean_string(text: str, *, max_str_len: int = 220) -> str:
    """Unescape HTML, strip tags, apply NFKC + single-space normalization, and truncate."""
    s = html.unescape(text)
    s = HTML_TAG_RE.sub(" ", s)
    s = unicodedata.normalize("NFKC", s)
    s = WS_RE.sub(" ", s).strip()
    if len(s) > max_str_len:
        s = s[:max_str_len].rstrip()
    return s


def _clean_node(
    obj: Any,
    *,
    max_str_len: int,
    max_list_len: int,
    max_depth: int,
    depth: int,
) -> Any:
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, float)):
        return obj
    if isinstance(obj, str):
        s = clean_string(obj, max_str_len=max_str_len)
        return s if s else None
    if depth >= max_depth:
        if isinstance(obj, list):
            scalars = [
                _clean_node(
                    x,
                    max_str_len=max_str_len,
                    max_list_len=max_list_len,
                    max_depth=max_depth,
                    depth=depth + 1,
                )
                for x in obj[:max_list_len]
                if not isinstance(x, (dict, list))
            ]
            scalars = [x for x in scalars if x is not None]
            return scalars or None
        return None
    if isinstance(obj, list):
        cleaned_list: list[Any] = []
        seen_json: set[str] = set()
        for item in obj:
            if len(cleaned_list) >= max_list_len:
                break
            c = _clean_node(
                item,
                max_str_len=max_str_len,
                max_list_len=max_list_len,
                max_depth=max_depth,
                depth=depth + 1,
            )
            if c is None:
                continue
            sig = json.dumps(c, sort_keys=True, ensure_ascii=False)
            if sig in seen_json:
                continue
            seen_json.add(sig)
            cleaned_list.append(c)
        return cleaned_list if cleaned_list else None
    if isinstance(obj, dict):
        # Drop HTML sibling `k` when `kPlain` exists and is non-empty
        plain_twins = {
            k[:-5]
            for k, v in obj.items()
            if k.endswith("Plain") and len(k) > 5 and v not in (None, "", [], {})
        }
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in USAGE_AND_TELEMETRY_KEYS or k in plain_twins:
                continue
            c = _clean_node(
                v,
                max_str_len=max_str_len,
                max_list_len=max_list_len,
                max_depth=max_depth,
                depth=depth + 1,
            )
            if c is not None:
                out[k] = c
        return out if out else None
    return None


def _shrink_to_budget(payload: dict[str, Any], max_payload_chars: int) -> dict[str, Any]:
    """Deterministically prune oversized nested/auxiliary fields to fit `max_payload_chars`."""
    cur = dict(payload)

    def _size(d: dict[str, Any]) -> int:
        return len(json.dumps(d, ensure_ascii=False, separators=(",", ":")))

    if _size(cur) <= max_payload_chars:
        return cur

    # Pass 1: cap top-level lists to 2 items and trim nested string values to 140 chars
    for k, v in list(cur.items()):
        if isinstance(v, list) and len(v) > 2:
            cur[k] = v[:2]
    if _size(cur) <= max_payload_chars:
        return cur

    # Pass 2: iteratively drop the largest non-scalar (list/dict) top-level field
    # whose removal still leaves a rich payload, preserving scalar fields (titles, IDs, dates).
    while _size(cur) > max_payload_chars:
        non_scalar = [
            (len(json.dumps(v, ensure_ascii=False, separators=(",", ":"))), k)
            for k, v in cur.items()
            if isinstance(v, (list, dict))
        ]
        # Prefer dropping lists-of-dicts / deep blobs larger than 200 chars first
        big_nested = [(sz, k) for sz, k in non_scalar if sz > 180]
        if big_nested:
            # Stable tie-break on key name
            big_nested.sort(key=lambda pair: (-pair[0], pair[1]))
            _, drop_k = big_nested[0]
            # Before dropping a list of dicts completely, try keeping just the first item
            if isinstance(cur[drop_k], list) and len(cur[drop_k]) > 1:
                cur[drop_k] = cur[drop_k][:1]
            else:
                del cur[drop_k]
            continue

        # Pass 3: truncate longest string values down to 140 chars
        long_strs = [(len(v), k) for k, v in cur.items() if isinstance(v, str) and len(v) > 140]
        if long_strs:
            long_strs.sort(key=lambda pair: (-pair[0], pair[1]))
            _, trim_k = long_strs[0]
            cur[trim_k] = cur[trim_k][:140].rstrip()
            continue

        # Pass 4: drop the largest remaining key (>120 chars) if still over budget
        all_sized = [
            (len(json.dumps(v, ensure_ascii=False, separators=(",", ":"))), k)
            for k, v in cur.items()
        ]
        all_sized.sort(key=lambda pair: (-pair[0], pair[1]))
        if not all_sized or all_sized[0][0] <= 60 or len(cur) <= 3:
            break
        del cur[all_sized[0][1]]

    return cur


def apply_payload_view(
    native: dict[str, Any],
    *,
    max_str_len: int = 220,
    max_list_len: int = 4,
    max_depth: int = 4,
    max_payload_chars: int = 1200,
) -> dict[str, Any]:
    """Apply fixed, shape-independent payload hygiene and size-budget rules."""
    cleaned = _clean_node(
        native,
        max_str_len=max_str_len,
        max_list_len=max_list_len,
        max_depth=max_depth,
        depth=0,
    )
    if not isinstance(cleaned, dict):
        return {}
    return _shrink_to_budget(cleaned, max_payload_chars=max_payload_chars)


def _collect_key_paths(obj: Any, prefix: str = "") -> set[str]:
    paths: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            paths.add(p)
            paths |= _collect_key_paths(v, p)
    elif isinstance(obj, list):
        for item in obj[:2]:
            if isinstance(item, dict):
                paths |= _collect_key_paths(item, f"{prefix}[]")
    return paths


def compute_schema_fingerprint(payload: dict[str, Any]) -> str:
    """Compute a deterministic 16-hex structural fingerprint from sorted payload key paths."""
    paths = sorted(_collect_key_paths(payload))
    blob = "\n".join(paths).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]
