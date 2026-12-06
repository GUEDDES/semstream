"""Lever public postings API connector (native posting JSON + HTML application/ld+json)."""

from __future__ import annotations

import json
import re
import time
import urllib.error
from pathlib import Path
from typing import Any, Optional

from semstream.data.sources.common import (
    append_raw_cache,
    http_get,
    load_raw_cache,
    utc_now_iso,
)

DEFAULT_BOARDS = ("palantir", "spotify", "zoox", "veeva")


def extract_ld_jobposting(html: str) -> Optional[dict[str, Any]]:
    """Extract the first JobPosting JSON-LD block from a Lever hosted posting HTML page."""
    for m in re.finditer(
        r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
        html,
        re.S | re.I,
    ):
        try:
            obj = json.loads(m.group(1).strip())
        except Exception:
            continue
        stack: list[Any] = [obj]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                t = cur.get("@type")
                ts = t if isinstance(t, list) else [t]
                if "JobPosting" in ts:
                    return cur
                stack.extend(cur.values())
            elif isinstance(cur, list):
                stack.extend(cur)
    return None


def fetch_lever(
    n: int,
    raw_dir: Path = Path("data/raw/semstream_pairs_v1"),
    *,
    resume: bool = True,
    boards: tuple[str, ...] = DEFAULT_BOARDS,
    pause_s: float = 0.15,
) -> Path:
    """Fetch `n` public Lever JobPosting pairs across configured boards."""
    cache_path = Path(raw_dir) / "lever.jsonl"
    existing = load_raw_cache(cache_path) if resume else []
    if not resume and cache_path.exists():
        cache_path.unlink()

    seen: set[str] = {str(r["id"]) for r in existing}
    count = len(existing)
    if count >= n:
        print(f"  [lever] cache already has {count}/{n} records -> {cache_path}", flush=True)
        return cache_path

    per_board = (n + len(boards) - 1) // len(boards)
    for co in boards:
        if count >= n:
            break
        board_url = f"https://api.lever.co/v0/postings/{co}?mode=json"
        try:
            nat_status, _, raw = http_get(board_url, accept="application/json")
            posts = json.loads(raw)
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 403):
                print(f"  [lever:{co}] HTTP {exc.code}; stopping board politely.", flush=True)
                continue
            continue
        except Exception:
            continue

        got = sum(1 for r in existing if str(r["id"]).startswith(f"{co}:"))
        for p in posts:
            if got >= per_board or count >= n:
                break
            pid = f"{co}:{p.get('id')}"
            if pid in seen:
                continue
            hosted_url = p.get("hostedUrl")
            if not hosted_url:
                continue
            try:
                ld_status, _, html = http_get(hosted_url, accept="text/html,*/*")
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 403):
                    print(
                        f"  [lever:{co}] HTTP {exc.code} on HTML; stopping board politely.",
                        flush=True,
                    )
                    break
                continue
            except Exception:
                continue
            ld = extract_ld_jobposting(html)
            if ld is not None:
                seen.add(pid)
                append_raw_cache(
                    cache_path,
                    {
                        "id": pid,
                        "source": "lever",
                        "native_url": board_url,
                        "native_status": nat_status,
                        "jsonld_url": hosted_url,
                        "jsonld_status": ld_status,
                        "fetched_utc": utc_now_iso(),
                        "native": p,
                        "jsonld": ld,
                    },
                )
                got += 1
                count += 1
            time.sleep(pause_s)
        print(f"  [lever:{co}] {got} pairs (total {count}/{n})", flush=True)
    return cache_path
