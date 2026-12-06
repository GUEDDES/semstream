"""Hugging Face Hub API connector (dataset JSON + Croissant JSON-LD)."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
from pathlib import Path

from semstream.data.sources.common import (
    append_raw_cache,
    http_get,
    load_raw_cache,
    utc_now_iso,
)


def _respect_hf_rate(hdrs: dict[str, str]) -> None:
    rl = hdrs.get("ratelimit", "")
    m_r = re.search(r"r=(\d+)", rl)
    m_t = re.search(r"t=(\d+)", rl)
    if m_r and int(m_r.group(1)) <= 12:
        wait = float(m_t.group(1)) + 2.0 if m_t else 60.0
        wait = min(max(wait, 5.0), 310.0)
        print(f"  [huggingface] rate-limit low ({rl}), sleeping {wait:.1f}s...", flush=True)
        time.sleep(wait)


def fetch_huggingface(
    n: int,
    raw_dir: Path = Path("data/raw/semstream_pairs_v1"),
    *,
    resume: bool = True,
    pause_s: float = 0.08,
) -> Path:
    """Fetch `n` public Hugging Face Dataset pairs (native Hub API + /croissant JSON-LD)."""
    cache_path = Path(raw_dir) / "huggingface.jsonl"
    existing = load_raw_cache(cache_path) if resume else []
    if not resume and cache_path.exists():
        cache_path.unlink()

    seen: set[str] = {str(r["id"]).lower() for r in existing}
    count = len(existing)
    if count >= n:
        print(f"  [huggingface] cache already has {count}/{n} records -> {cache_path}", flush=True)
        return cache_path

    list_limit = max(int(n * 1.8), 1000)
    list_url = f"https://huggingface.co/api/datasets?limit={list_limit}&sort=downloads&direction=-1"
    list_status, h0, raw_list = http_get(list_url, accept="application/json")
    _respect_hf_rate(h0)
    ds_list = json.loads(raw_list)
    print(f"  [huggingface] candidate list: {len(ds_list)} datasets", flush=True)

    for idx, ds in enumerate(ds_list):
        if count >= n:
            break
        ds_id = str(ds.get("id", "")).strip()
        if not ds_id or ds_id.lower() in seen or ds.get("gated") or ds.get("private"):
            continue
        croissant_url = (
            f"https://huggingface.co/api/datasets/{urllib.parse.quote(ds_id, safe='/')}/croissant"
        )
        try:
            ld_status, hdrs, body = http_get(croissant_url, accept="application/json")
            _respect_hf_rate(hdrs)
            ld = json.loads(body)
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                print(
                    f"  [huggingface] HTTP 429 at {count}/{n}; stopping politely.",
                    flush=True,
                )
                break
            continue
        except Exception:
            continue

        if isinstance(ld, dict) and ld.get("@type"):
            seen.add(ds_id.lower())
            append_raw_cache(
                cache_path,
                {
                    "id": ds_id,
                    "source": "huggingface",
                    "native_url": f"https://huggingface.co/api/datasets/{ds_id}",
                    "native_status": list_status,
                    "jsonld_url": croissant_url,
                    "jsonld_status": ld_status,
                    "fetched_utc": utc_now_iso(),
                    "native": ds,
                    "jsonld": ld,
                },
            )
            count += 1
            if count % 100 == 0 or count == n:
                print(f"  [huggingface] {count}/{n} pairs (scanned {idx + 1})", flush=True)
        time.sleep(pause_s)
    return cache_path
