"""DataCite REST API connector (native JSON + Schema.org JSON-LD negotiation, CC0 metadata)."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
from collections import Counter
from pathlib import Path
from typing import Any

from semstream.data.sources.common import (
    append_raw_cache,
    http_get,
    load_raw_cache,
    utc_now_iso,
)


def fetch_datacite(
    n: int,
    raw_dir: Path = Path("data/raw/semstream_pairs_v1"),
    *,
    resume: bool = True,
    max_per_publisher: int = 40,
    pause_s: float = 0.35,
) -> Path:
    """Fetch `n` diverse DataCite Dataset pairs using random sampling + bulk Schema.org lookup."""
    cache_path = Path(raw_dir) / "datacite.jsonl"
    existing = load_raw_cache(cache_path) if resume else []
    if not resume and cache_path.exists():
        cache_path.unlink()

    seen: set[str] = {str(r["id"]).lower() for r in existing}
    pub_counts: Counter[str] = Counter()
    for r in existing:
        pub = str(r.get("native", {}).get("publisher", "")).strip().lower()
        if pub:
            pub_counts[pub] += 1

    count = len(existing)
    if count >= n:
        print(f"  [datacite] cache already has {count}/{n} records -> {cache_path}", flush=True)
        return cache_path

    max_rounds = max(35, (n // 30) + 15)
    for rnd in range(1, max_rounds + 1):
        if count >= n:
            break
        nat_url = (
            "https://api.datacite.org/dois?resource-type-id=dataset&random=true&page%5Bsize%5D=100"
        )
        try:
            nat_status, _, raw_nat = http_get(nat_url, accept="application/json")
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 403):
                print(
                    f"  [datacite] HTTP {exc.code} at {count}/{n}; stopping politely.", flush=True
                )
                break
            time.sleep(1.0)
            continue
        except Exception as exc:
            print(f"  [datacite] error on round {rnd}: {exc}; continuing.", flush=True)
            time.sleep(1.0)
            continue

        time.sleep(pause_s)
        nat_items = json.loads(raw_nat).get("data", [])
        candidates: list[tuple[str, dict[str, Any], str]] = []
        for item in nat_items:
            doi = str(item.get("id", "")).strip().lower()
            attrs = item.get("attributes", item)
            if not doi or doi in seen or not isinstance(attrs, dict):
                continue
            pub = str(attrs.get("publisher", "")).strip().lower()
            if pub and pub_counts[pub] >= max_per_publisher:
                continue
            candidates.append((doi, attrs, pub))
            if len(candidates) + count >= n:
                break

        if not candidates:
            continue

        # Fetch exact matching Schema.org JSON-LD in batches of 40 DOIs (keeps URL length safe)
        for start in range(0, len(candidates), 40):
            batch = candidates[start : start + 40]
            ids_param = urllib.parse.quote(",".join(d for d, _, _ in batch), safe=",")
            ld_url = f"https://api.datacite.org/dois?ids={ids_param}&page%5Bsize%5D={len(batch)}"
            try:
                ld_status, _, raw_ld = http_get(ld_url, accept="application/vnd.schemaorg.ld+json")
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 403):
                    print(
                        f"  [datacite] HTTP {exc.code} on LD lookup at {count}/{n}; stopping.",
                        flush=True,
                    )
                    return cache_path
                continue
            except Exception:
                continue
            time.sleep(pause_s)

            ld_items = json.loads(raw_ld)
            if not isinstance(ld_items, list):
                continue
            ld_by_doi: dict[str, dict[str, Any]] = {}
            for ld in ld_items:
                if not isinstance(ld, dict):
                    continue
                lid = str(ld.get("@id", ""))
                m = re.search(r"doi\.org/(.+)$", lid, re.I)
                key = m.group(1).strip().lower() if m else lid.strip().lower()
                if key:
                    ld_by_doi[key] = ld

            ts = utc_now_iso()
            for doi, attrs, pub in batch:
                ld = ld_by_doi.get(doi)
                if ld is None or str(ld.get("@type", "")) != "Dataset":
                    continue
                if pub and pub_counts[pub] >= max_per_publisher:
                    continue
                seen.add(doi)
                if pub:
                    pub_counts[pub] += 1
                append_raw_cache(
                    cache_path,
                    {
                        "id": doi,
                        "source": "datacite",
                        "native_url": f"https://api.datacite.org/dois/{doi}",
                        "native_status": nat_status,
                        "jsonld_url": ld_url,
                        "jsonld_status": ld_status,
                        "fetched_utc": ts,
                        "native": attrs,
                        "jsonld": ld,
                    },
                )
                count += 1
                if count >= n:
                    break
        print(
            f"  [datacite] round {rnd}: {count}/{n} pairs ({len(pub_counts)} unique publishers)",
            flush=True,
        )
    return cache_path
