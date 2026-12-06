"""Shared polite HTTP client and timestamped JSONL raw cache helpers for E06 connectors."""

from __future__ import annotations

import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

USER_AGENT = "semstream-study/0.1 (academic research; polite low-volume harvesting)"
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def http_get(
    url: str,
    *,
    accept: str = "application/json",
    timeout: int = 30,
) -> tuple[int, dict[str, str], str]:
    """Perform a polite GET request returning (status_code, lowercase_headers, decoded_body)."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", "replace")
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        return int(resp.status), hdrs, body


def load_raw_cache(cache_path: Path) -> list[dict[str, Any]]:
    """Load existing raw cached records from a JSONL file if present."""
    if not cache_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def append_raw_cache(cache_path: Path, row: dict[str, Any]) -> None:
    """Append a single raw record to the JSONL cache (crash-safe resume)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def strip_emails(obj: Any) -> Any:
    """Recursively remove email keys and redact email strings (Zenodo CC0 policy compliance)."""
    if isinstance(obj, dict):
        return {
            k: strip_emails(v)
            for k, v in obj.items()
            if "email" not in k.lower() and "e-mail" not in k.lower()
        }
    if isinstance(obj, list):
        return [strip_emails(x) for x in obj]
    if isinstance(obj, str):
        return EMAIL_RE.sub("[redacted-email]", obj)
    return obj
