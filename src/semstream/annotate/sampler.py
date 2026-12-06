"""Model-independent stratified sampler for human gold verification (E16)."""

from __future__ import annotations

import hashlib
import random
from typing import Any, Sequence


def stratified_human_sample(
    records: Sequence[dict[str, Any]],
    *,
    sample_size: int = 600,
    seed: int = 20261205,
) -> list[dict[str, Any]]:
    """Draw a deterministic stratified sample across `(source, target_class)`."""
    if sample_size <= 0 or not records:
        return []
    strata: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        key = (str(rec["source"]), str(rec["target_class"]))
        strata.setdefault(key, []).append(dict(rec))

    keys = sorted(strata.keys())
    base = sample_size // len(keys)
    rem = sample_size % len(keys)

    selected: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []
    for idx, skey in enumerate(keys):
        bucket = sorted(strata[skey], key=lambda r: str(r["entity_id"]))
        digest = hashlib.sha256(f"{seed}:annotate:{skey[0]}:{skey[1]}".encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        rng.shuffle(bucket)
        want = base + (1 if idx < rem else 0)
        take = min(want, len(bucket))
        selected.extend(bucket[:take])
        leftovers.extend(bucket[take:])

    if len(selected) < sample_size and leftovers:
        leftovers.sort(key=lambda r: str(r["entity_id"]))
        digest = hashlib.sha256(f"{seed}:annotate:overflow".encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        rng.shuffle(leftovers)
        selected.extend(leftovers[: sample_size - len(selected)])

    selected.sort(key=lambda r: (str(r["source"]), str(r["entity_id"])))
    return selected
