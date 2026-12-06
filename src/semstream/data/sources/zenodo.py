"""Zenodo REST API connector (native JSON + Schema.org JSON-LD, CC0 metadata minus emails)."""

from __future__ import annotations

import json
import time
import urllib.error
from collections import Counter
from pathlib import Path

from semstream.data.sources.common import (
    append_raw_cache,
    http_get,
    load_raw_cache,
    strip_emails,
    utc_now_iso,
)


def _respect_zenodo_rate(hdrs: dict[str, str]) -> None:
    rem_s = hdrs.get("x-ratelimit-remaining")
    reset_s = hdrs.get("x-ratelimit-reset")
    if rem_s is not None and int(rem_s) <= 3:
        now = time.time()
        wait = max(5.0, float(reset_s) - now + 2.0) if reset_s else 60.0
        wait = min(wait, 75.0)
        print(f"  [zenodo] rate-limit low (remaining={rem_s}), sleeping {wait:.1f}s...", flush=True)
        time.sleep(wait)


def fetch_zenodo(
    n: int,
    raw_dir: Path = Path("data/raw/semstream_pairs_v1"),
    *,
    resume: bool = True,
    max_per_publisher: int = 200,
    pause_s: float = 0.5,
) -> Path:
    """Fetch `n` diverse Zenodo ScholarlyArticle pairs sorted by mostviewed (page size 25)."""
    cache_path = Path(raw_dir) / "zenodo.jsonl"
    existing = load_raw_cache(cache_path) if resume else []
    if not resume and cache_path.exists():
        cache_path.unlink()

    seen: set[str] = {str(r["id"]) for r in existing}
    pub_counts: Counter[str] = Counter()
    for r in existing:
        pub = r.get("jsonld", {}).get("publisher", {})
        pname = (pub.get("name", "") if isinstance(pub, dict) else str(pub)).strip().lower()
        if pname:
            pub_counts[pname] += 1

    count = len(existing)
    if count >= n:
        print(f"  [zenodo] cache already has {count}/{n} records -> {cache_path}", flush=True)
        return cache_path

    # Diverse scientific queries under sort=mostviewed prevent single-uploader domination
    # and stay within Zenodo's unauthenticated pagination window (max 10,000 results).
    queries = [
        "",
        "machine learning",
        "climate",
        "genomics",
        "physics",
        "medicine",
        "ecology",
        "chemistry",
        "economics",
        "astronomy",
        "engineering",
        "linguistics",
        "neuroscience",
        "biodiversity",
    ]

    for q in queries:
        if count >= n:
            break
        max_pages = 12 if q == "" else 6
        q_param = f"&q={q.replace(' ', '+')}" if q else ""
        for page in range(1, max_pages + 1):
            if count >= n:
                break
            url = (
                f"https://zenodo.org/api/records?type=publication&sort=mostviewed"
                f"&size=25&page={page}{q_param}"
            )
            try:
                nat_status, h1, raw_nat = http_get(url, accept="application/json")
                _respect_zenodo_rate(h1)
                time.sleep(pause_s)
                ld_status, h2, raw_ld = http_get(url, accept="application/ld+json")
                _respect_zenodo_rate(h2)
                time.sleep(pause_s)
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 403):
                    print(
                        f"  [zenodo] HTTP {exc.code} at {count}/{n}; stopping politely.",
                        flush=True,
                    )
                    return cache_path
                break
            except Exception as exc:
                print(f"  [zenodo] error q={q!r} p={page}: {exc}; skipping page.", flush=True)
                continue

            nat_hits = json.loads(raw_nat).get("hits", {}).get("hits", [])
            ld_hits = json.loads(raw_ld).get("hits", {}).get("hits", [])
            if not nat_hits or not ld_hits:
                break

            # Align strictly by record ID (or URL suffix) rather than positional zip alone
            ld_by_id: dict[str, dict] = {}
            for ld in ld_hits:
                if not isinstance(ld, dict):
                    continue
                u = str(ld.get("url", ""))
                rid_guess = u.rstrip("/").rsplit("/", 1)[-1] if "/" in u else ""
                if rid_guess:
                    ld_by_id[rid_guess] = ld

            ts = utc_now_iso()
            for idx, nat in enumerate(nat_hits):
                rid = str(nat.get("id", "")).strip()
                if not rid or rid in seen:
                    continue
                ld = ld_by_id.get(rid)
                if ld is None and idx < len(ld_hits) and isinstance(ld_hits[idx], dict):
                    # Verify title match before positional fallback
                    nt = str(nat.get("metadata", {}).get("title", "")).strip().lower()
                    lt = str(ld_hits[idx].get("name", "")).strip().lower()
                    if nt and lt and nt == lt:
                        ld = ld_hits[idx]
                if ld is None:
                    continue
                ltype = ld.get("@type", "")
                if "ScholarlyArticle" not in str(ltype):
                    continue
                pub = ld.get("publisher", {})
                pname = (pub.get("name", "") if isinstance(pub, dict) else str(pub)).strip().lower()
                if pname and pname != "zenodo" and pub_counts[pname] >= max_per_publisher:
                    continue
                seen.add(rid)
                if pname:
                    pub_counts[pname] += 1
                append_raw_cache(
                    cache_path,
                    {
                        "id": rid,
                        "source": "zenodo",
                        "native_url": f"https://zenodo.org/api/records/{rid}",
                        "native_status": nat_status,
                        "jsonld_url": f"https://zenodo.org/api/records/{rid}",
                        "jsonld_status": ld_status,
                        "fetched_utc": ts,
                        "native": strip_emails(nat.get("metadata", nat)),
                        "jsonld": strip_emails(ld),
                    },
                )
                count += 1
                if count >= n:
                    break
            print(f"  [zenodo] q={q or 'top'!r} p={page}: {count}/{n} pairs", flush=True)
    return cache_path
