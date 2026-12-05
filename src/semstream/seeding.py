"""Deterministic seeding and phase-preserving stream ordering."""

from __future__ import annotations

import hashlib
import random
from typing import Sequence

from semstream.types import Record


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (when installed) deterministically."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def stream_order(
    dataset_hash: str,
    seed: int,
    records: Sequence[Record] | Sequence[tuple[str, int]],
) -> list[str]:
    """Return a deterministic permutation of entity IDs within each stream phase.

    Phases are emitted in ascending numerical order. Within each phase, entity IDs are
    first sorted canonically and then shuffled with a PRNG seeded from
    `sha256(f"{dataset_hash}:{seed}:{phase}")` so the ordering is invariant to input order
    and reproducible across Python processes and platforms.
    """
    by_phase: dict[int, list[str]] = {}
    for item in records:
        if isinstance(item, Record):
            eid, phase = item.entity_id, item.phase
        else:
            eid, phase = item
        by_phase.setdefault(int(phase), []).append(str(eid))

    ordered: list[str] = []
    for phase in sorted(by_phase):
        eids = sorted(by_phase[phase])
        digest = hashlib.sha256(f"{dataset_hash}:{seed}:{phase}".encode("utf-8")).digest()
        phase_seed = int.from_bytes(digest[:8], "big")
        rng = random.Random(phase_seed)
        rng.shuffle(eids)
        ordered.extend(eids)
    return ordered
