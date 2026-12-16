"""Legacy WDC Product connector (reads local read-only WDC JSONL or streams official corpus)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from semstream.data.sources.common import (
    append_raw_cache,
    load_raw_cache,
    utc_now_iso,
)

WDC_URL = (
    "https://data.dws.informatik.uni-mannheim.de/"
    "largescaleproductcorpus/data/v2/offers_corpus_english_v2.json.gz"
)
DEFAULT_LEGACY_WDC_DIR: Optional[Path] = None


def fetch_wdc(
    n: int,
    raw_dir: Path = Path("data/raw/semstream_pairs_v1"),
    *,
    resume: bool = True,
    legacy_wdc_dir: Optional[Path] = None,
) -> Path:
    """Populate raw WDC Product cache from read-only local WDC files (deduped by cluster_id)."""
    cache_path = Path(raw_dir) / "wdc.jsonl"
    existing = load_raw_cache(cache_path) if resume else []
    if not resume and cache_path.exists():
        cache_path.unlink()

    if len(existing) >= n:
        print(f"  [wdc] cache already has {len(existing)}/{n} records -> {cache_path}", flush=True)
        return cache_path

    env_wdc = os.environ.get("SEMSTREAM_LEGACY_WDC_DIR")
    wdc_dir = (
        Path(legacy_wdc_dir)
        if legacy_wdc_dir is not None
        else (Path(env_wdc) if env_wdc else DEFAULT_LEGACY_WDC_DIR)
    )
    if wdc_dir is None:
        raise FileNotFoundError(
            "SEMSTREAM_LEGACY_WDC_DIR is not set. Point it to a local directory containing "
            f"wdc_stream_1400.jsonl / wdc_val_150.jsonl or obtain records from {WDC_URL}."
        )
    candidate_files = [
        wdc_dir / "wdc_stream_1400.jsonl",
        wdc_dir / "wdc_val_150.jsonl",
        wdc_dir / "wdc_stream_1008.jsonl",
        wdc_dir / "wdc_val_100.jsonl",
    ]
    available = [p for p in candidate_files if p.exists()]
    if not available:
        raise FileNotFoundError(
            f"No local WDC JSONL files found in {wdc_dir}. Set SEMSTREAM_LEGACY_WDC_DIR "
            f"or obtain records from {WDC_URL}."
        )

    seen_ids: set[str] = {str(r["id"]) for r in existing}
    seen_clusters: set[str] = {str(r.get("dedup_key", "")) for r in existing if r.get("dedup_key")}
    count = len(existing)
    ts = utc_now_iso()

    for fp in available:
        if count >= n:
            break
        for line in fp.read_text(encoding="utf-8").splitlines():
            if count >= n:
                break
            s = line.strip()
            if not s:
                continue
            row: dict[str, Any] = json.loads(s)
            eid = str(row["entity_id"])
            cid = str(row.get("wdc_cluster_id") or eid)
            if eid in seen_ids or cid in seen_clusters:
                continue
            seen_ids.add(eid)
            seen_clusters.add(cid)
            append_raw_cache(
                cache_path,
                {
                    "id": eid,
                    "source": "wdc",
                    "dedup_key": f"wdc_cluster:{cid}",
                    "vendor_schema_id": row.get("vendor_schema_id"),
                    "native_url": f"local-readonly:{fp.name}",
                    "native_status": 200,
                    "jsonld_url": f"programmatic:{fp.name}",
                    "jsonld_status": 200,
                    "fetched_utc": ts,
                    "native": row["raw_payload"],
                    "jsonld": row["ground_truth_jsonld"],
                },
            )
            count += 1

    print(
        f"  [wdc] cached {count}/{n} unique-cluster WDC Product pairs -> {cache_path}",
        flush=True,
    )
    return cache_path
