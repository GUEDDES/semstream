"""Source-specific deduplication and strictly disjoint split construction (E06)."""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass
from typing import Any

from semstream.types import Gold, Record


@dataclass(frozen=True)
class PreparedEntity:
    entity_id: str
    dedup_key: str
    source: str
    schema_fingerprint: str
    target_class: str
    shape_id: str
    payload: dict[str, Any]
    gold_jsonld: dict[str, Any]
    provenance: str  # "provider" | "programmatic"


def source_dedup_key(source: str, raw_row: dict[str, Any], payload: dict[str, Any]) -> str:
    """Compute canonical per-source deduplication key to prevent cross-split entity leakage."""
    rid = str(raw_row.get("id", "")).strip()
    if source == "wdc":
        dk = raw_row.get("dedup_key")
        if dk:
            return str(dk).lower()
        return f"wdc:{rid.lower()}"
    if source == "datacite":
        return f"datacite:{rid.lower()}"
    if source == "zenodo":
        doi = str(raw_row.get("native", {}).get("doi", "")).strip().lower()
        return f"zenodo:{doi or rid.lower()}"
    if source == "huggingface":
        return f"huggingface:{rid.lower()}"
    if source == "lever":
        # Deduplicate by posting ID and normalized (board, title, location) to prevent
        # identical reposts leaking across splits.
        board = rid.split(":", 1)[0].lower() if ":" in rid else "lever"
        title = re.sub(r"\s+", " ", str(payload.get("text", ""))).strip().lower()
        cats = payload.get("categories", {})
        loc = (
            re.sub(r"\s+", " ", str(cats.get("location", ""))).strip().lower()
            if isinstance(cats, dict)
            else ""
        )
        if title:
            return f"lever:{board}:{title}|{loc}"
        return f"lever:{rid.lower()}"
    return f"{source}:{rid.lower()}"


def _deterministic_shuffle(
    items: list[PreparedEntity], seed: int, tag: str
) -> list[PreparedEntity]:
    ordered = sorted(items, key=lambda e: (e.entity_id, e.dedup_key))
    digest = hashlib.sha256(f"{seed}:{tag}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    rng.shuffle(ordered)
    return ordered


def partition_disjoint(
    by_source: dict[str, list[PreparedEntity]],
    *,
    sources: list[str],
    split_sizes: dict[str, int],
    drift_schedule: list[dict[str, Any]],
    build_seed: int,
) -> tuple[
    list[PreparedEntity],
    list[PreparedEntity],
    list[PreparedEntity],
    list[tuple[int, int, PreparedEntity]],
]:
    """Allocate deduplicated entities into strictly disjoint pilot, holdout, val, and stream splits.

    Returns:
      - pilot_items
      - holdout_items
      - val_items
      - stream_items: list of (day, phase, PreparedEntity) following `drift_schedule`
    """
    n_sources = len(sources)
    if n_sources == 0:
        raise ValueError("sources must be non-empty")

    def _per_source_quota(total: int) -> dict[str, int]:
        base = total // n_sources
        rem = total % n_sources
        return {src: base + (1 if idx < rem else 0) for idx, src in enumerate(sources)}

    pilot_q = _per_source_quota(int(split_sizes.get("pilot", 300)))
    holdout_q = _per_source_quota(int(split_sizes.get("holdout", 100)))
    val_q = _per_source_quota(int(split_sizes.get("val", 200)))

    # Compute exact stream demand per source from drift_schedule
    stream_q: dict[str, int] = {src: 0 for src in sources}
    for block in drift_schedule:
        days = block["days"]
        for src, per_day in block["per_day"].items():
            stream_q[src] = stream_q.get(src, 0) + int(per_day) * len(days)

    expected_stream = int(split_sizes.get("stream", sum(stream_q.values())))
    if sum(stream_q.values()) != expected_stream:
        raise ValueError(
            f"drift_schedule total ({sum(stream_q.values())}) != "
            f"split_sizes.stream ({expected_stream})"
        )

    # Deduplicate globally and verify sufficient pool per source
    global_dedup: set[str] = set()
    global_ids: set[str] = set()
    pools: dict[str, list[PreparedEntity]] = {}
    for src in sources:
        clean_pool: list[PreparedEntity] = []
        for ent in _deterministic_shuffle(by_source.get(src, []), build_seed, f"pool:{src}"):
            if ent.dedup_key in global_dedup or ent.entity_id in global_ids:
                continue
            global_dedup.add(ent.dedup_key)
            global_ids.add(ent.entity_id)
            clean_pool.append(ent)
        need = pilot_q[src] + holdout_q[src] + val_q[src] + stream_q[src]
        if len(clean_pool) < need:
            raise ValueError(
                f"Source {src!r} has only {len(clean_pool)} unique valid entities, need {need} "
                f"(pilot={pilot_q[src]}, holdout={holdout_q[src]}, "
                f"val={val_q[src]}, stream={stream_q[src]})."
            )
        pools[src] = clean_pool

    pilot_items: list[PreparedEntity] = []
    holdout_items: list[PreparedEntity] = []
    val_items: list[PreparedEntity] = []
    stream_pools: dict[str, list[PreparedEntity]] = {}

    for src in sources:
        p = pools[src]
        c0 = pilot_q[src]
        c1 = c0 + holdout_q[src]
        c2 = c1 + val_q[src]
        c3 = c2 + stream_q[src]
        pilot_items.extend(p[:c0])
        holdout_items.extend(p[c0:c1])
        val_items.extend(p[c1:c2])
        stream_pools[src] = list(p[c2:c3])

    # Assign exact day and phase per drift_schedule
    cursors = {src: 0 for src in sources}
    stream_items: list[tuple[int, int, PreparedEntity]] = []
    for block in sorted(drift_schedule, key=lambda b: int(b["phase"])):
        phase = int(block["phase"])
        for day in sorted(int(d) for d in block["days"]):
            for src in sources:
                k = int(block["per_day"].get(src, 0))
                if k <= 0:
                    continue
                start = cursors[src]
                chunk = stream_pools[src][start : start + k]
                cursors[src] = start + k
                for ent in chunk:
                    stream_items.append((day, phase, ent))

    # Final strict disjointness assertion
    s_pilot = {e.entity_id for e in pilot_items}
    s_hold = {e.entity_id for e in holdout_items}
    s_val = {e.entity_id for e in val_items}
    s_stream = {e.entity_id for _, _, e in stream_items}
    sets = [s_pilot, s_hold, s_val, s_stream]
    total_unique = len(set().union(*sets))
    if total_unique != sum(len(s) for s in sets):
        raise AssertionError("Cross-partition entity_id overlap detected!")

    return pilot_items, holdout_items, val_items, stream_items


def sample_human_audit_ids(
    val_items: list[PreparedEntity],
    stream_items: list[tuple[int, int, PreparedEntity]],
    *,
    sample_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Draw a deterministic stratified sample of entity IDs from `stream` + `val` (model-free)."""
    if sample_size <= 0:
        return []
    strata: dict[tuple[str, str], list[tuple[str, int, PreparedEntity]]] = {}
    for ent in val_items:
        strata.setdefault((ent.source, ent.target_class), []).append(("val", 0, ent))
    for day, _, ent in stream_items:
        strata.setdefault((ent.source, ent.target_class), []).append(("stream", day, ent))

    keys = sorted(strata.keys())
    base = sample_size // len(keys)
    rem = sample_size % len(keys)

    selected: list[dict[str, Any]] = []
    leftovers: list[tuple[str, int, PreparedEntity]] = []
    for idx, skey in enumerate(keys):
        items = sorted(strata[skey], key=lambda t: t[2].entity_id)
        digest = hashlib.sha256(f"{seed}:human:{skey[0]}:{skey[1]}".encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        rng.shuffle(items)
        want = base + (1 if idx < rem else 0)
        take = min(want, len(items))
        for split_name, day, ent in items[:take]:
            selected.append(
                {
                    "entity_id": ent.entity_id,
                    "source": ent.source,
                    "target_class": ent.target_class,
                    "shape_id": ent.shape_id,
                    "origin_split": split_name,
                    "day": day,
                }
            )
        leftovers.extend(items[take:])

    if len(selected) < sample_size and leftovers:
        leftovers.sort(key=lambda t: t[2].entity_id)
        digest = hashlib.sha256(f"{seed}:human:overflow".encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        rng.shuffle(leftovers)
        for split_name, day, ent in leftovers[: sample_size - len(selected)]:
            selected.append(
                {
                    "entity_id": ent.entity_id,
                    "source": ent.source,
                    "target_class": ent.target_class,
                    "shape_id": ent.shape_id,
                    "origin_split": split_name,
                    "day": day,
                }
            )

    selected.sort(key=lambda r: (r["source"], r["origin_split"], r["day"], r["entity_id"]))
    return selected


def to_record(ent: PreparedEntity, *, day: int, phase: int) -> Record:
    return Record(
        entity_id=ent.entity_id,
        source=ent.source,
        schema_fingerprint=ent.schema_fingerprint,
        target_class=ent.target_class,
        shape_id=ent.shape_id,
        payload=ent.payload,
        day=day,
        phase=phase,
    )


def to_gold(ent: PreparedEntity) -> Gold:
    prov = ent.provenance if ent.provenance in ("provider", "human", "programmatic") else "provider"
    return Gold(
        entity_id=ent.entity_id,
        jsonld=ent.gold_jsonld,
        provenance=prov,  # type: ignore[arg-type]
        audited=False,
    )
