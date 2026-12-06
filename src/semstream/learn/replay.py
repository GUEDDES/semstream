"""Stratified failure sampling with 20% experience replay (E10).

Preserves the exact logic of `stratified_sample_with_replay` from `nano-sem-impl/src/train.py`,
adapted to `TrainingExample` (and dict inputs) with deterministic sorting before shuffle.
"""

from __future__ import annotations

import dataclasses
import random
from collections import defaultdict
from typing import Any, Sequence

from semstream.types import TrainingExample


def _as_dict(item: TrainingExample | dict[str, Any]) -> dict[str, Any]:
    if isinstance(item, TrainingExample):
        return dataclasses.asdict(item)
    return dict(item)


def stratified_sample_with_replay(
    failure_records: Sequence[TrainingExample | dict[str, Any]],
    replay_pool: Sequence[TrainingExample | dict[str, Any]],
    replay_ratio: float = 0.20,
    seed: int = 42,
    *,
    max_failure_samples: int | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate by `entity_id`, cap dominant violation signatures at 3x median, mix replay.

    Returns `(combined_samples, n_replay_added)` as JSON-serializable dicts ready for QLoRA.
    """
    rng = random.Random(seed)
    by_sig: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_ids: set[str] = set()

    for raw in failure_records:
        rec = _as_dict(raw)
        eid = str(rec.get("entity_id", ""))
        if eid and eid in seen_ids:
            continue
        if eid:
            seen_ids.add(eid)
        sig = str(rec.get("violation_signature") or "generic")
        by_sig[sig].append(rec)

    deduped: list[dict[str, Any]] = []
    sizes = sorted(len(v) for v in by_sig.values())
    cap = max(10, 3 * sizes[len(sizes) // 2]) if sizes else 50
    for sig in sorted(by_sig.keys()):
        group = list(by_sig[sig])
        rng.shuffle(group)
        deduped.extend(group[:cap])

    if max_failure_samples is not None and len(deduped) > max_failure_samples:
        rng.shuffle(deduped)
        deduped = deduped[:max_failure_samples]

    n_replay = 0
    clean_replay = [
        _as_dict(r) for r in replay_pool if str(_as_dict(r).get("entity_id", "")) not in seen_ids
    ]
    if clean_replay and replay_ratio > 0.0 and deduped:
        target_replay = max(
            1, int(round(len(deduped) * replay_ratio / max(1e-6, 1.0 - replay_ratio)))
        )
        n_replay = min(len(clean_replay), target_replay)
        replay_samples = rng.sample(clean_replay, n_replay)
        combined = deduped + replay_samples
    else:
        combined = list(deduped)

    rng.shuffle(combined)
    return combined, n_replay
