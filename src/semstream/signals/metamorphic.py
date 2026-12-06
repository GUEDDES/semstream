"""Label-free metamorphic consistency relations for SLM annotation decoders (E08).

Implements three reference-free metamorphic relations on `Record.payload`:
  1. `key_permutation`    : permute dictionary key order -> expect identical canonical triples.
  2. `value_substitution` : replace one grounded leaf value with a fresh same-type marker ->
                            expect the new marker to appear and nothing else to change.
  3. `parasite_field`     : inject an unrelated distractor key -> expect identical triples.
"""

from __future__ import annotations

import copy
import dataclasses
import random
from typing import Any, Optional, Sequence

from semstream.eval.triples import canonical_triples, normalize_value
from semstream.generate.decode import Decoder
from semstream.types import Record

STRING_MARKER = "SEMSTREAM_META_MARKER_7F3A"
NUMBER_MARKER = 7391.42
PARASITE_KEY = "_telemetry_trace_ref"
PARASITE_VALUE = "UNRELATED_TRACE_9921_XYZ"


def apply_key_permutation(payload: dict[str, Any], *, seed: int = 0) -> dict[str, Any]:
    """Deterministically reverse/shuffle dict key order recursively while preserving values."""
    rng = random.Random(seed)

    def _perm(obj: Any) -> Any:
        if isinstance(obj, dict):
            keys = list(obj.keys())
            if len(keys) > 1:
                orig = list(keys)
                rng.shuffle(keys)
                if keys == orig:
                    keys.reverse()
            return {k: _perm(obj[k]) for k in keys}
        if isinstance(obj, list):
            return [_perm(x) for x in obj]
        return obj

    res = _perm(payload)
    assert isinstance(res, dict)
    return res


def apply_parasite_field(
    payload: dict[str, Any],
    *,
    key: str = PARASITE_KEY,
    value: str = PARASITE_VALUE,
) -> dict[str, Any]:
    """Return a shallow copy of `payload` with an unrelated distractor field appended."""
    out = copy.deepcopy(payload)
    out[key] = value
    return out


def apply_value_substitution(
    payload: dict[str, Any],
    baseline_jsonld: Optional[dict[str, Any]] = None,
) -> tuple[dict[str, Any], Optional[Any], Optional[Any]]:
    """Replace one grounded scalar leaf in `payload` with a fresh same-type marker.

    Returns `(mutated_payload, old_value, new_marker)`. If no suitable leaf exists,
    returns `(copy, None, None)`.
    """
    out = copy.deepcopy(payload)
    base_triples = canonical_triples(baseline_jsonld) if isinstance(baseline_jsonld, dict) else {}
    base_vals = {val for (p, val) in base_triples if not p.endswith("@type")}

    # Collect candidate scalar leaf paths (prefer top-level short strings/numbers present in output)
    candidates: list[tuple[int, list[Any], Any]] = []

    def _find(obj: Any, path: list[Any], depth: int) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if any(
                    bad in str(k).lower()
                    for bad in ("url", "uri", "doi", "date", "created", "currency", "id")
                ):
                    continue
                _find(v, path + [k], depth + 1)
        elif isinstance(obj, list) and obj:
            _find(obj[0], path + [0], depth + 1)
        elif isinstance(obj, str) and 3 <= len(obj.strip()) <= 80:
            s_clean = obj.strip()
            if s_clean.startswith(("http://", "https://")) or (
                len(s_clean) >= 4 and s_clean[:4].isdigit() and "-" in s_clean[:7]
            ):
                return
            nv = normalize_value(obj)
            prio = 0 if (nv and nv in base_vals) else 2
            candidates.append((prio + depth, path, obj))
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool) and 0 < float(obj) < 1e6:
            nv = normalize_value(obj)
            prio = 1 if (nv and nv in base_vals) else 3
            candidates.append((prio + depth, path, obj))

    _find(out, [], 0)
    if not candidates:
        return out, None, None

    candidates.sort(key=lambda c: (c[0], str(c[1])))
    _, target_path, old_val = candidates[0]
    marker: Any = STRING_MARKER if isinstance(old_val, str) else NUMBER_MARKER

    cur: Any = out
    for step in target_path[:-1]:
        cur = cur[step]
    cur[target_path[-1]] = marker
    return out, old_val, marker


def _replace_record_payload(record: Record, new_payload: dict[str, Any]) -> Record:
    return dataclasses.replace(record, payload=new_payload)


def _evaluate_relation(
    rel: str,
    base_triples: Any,
    mut_jsonld: Optional[dict[str, Any]],
    old_val: Optional[Any],
    marker: Optional[Any],
) -> bool:
    mut_triples = canonical_triples(mut_jsonld)
    if not mut_triples:
        return False
    if rel in ("key_permutation", "parasite_field"):
        return bool(mut_triples == base_triples)
    if rel == "value_substitution":
        if old_val is None or marker is None:
            return False
        norm_old = normalize_value(old_val)
        norm_new = normalize_value(marker)
        has_new = any(val == norm_new for (_, val) in mut_triples)
        base_other = {(p, v): c for (p, v), c in base_triples.items() if v != norm_old}
        mut_other = {(p, v): c for (p, v), c in mut_triples.items() if v != norm_new}
        return bool(has_new and (base_other == mut_other))
    raise ValueError(f"Unknown metamorphic relation: {rel!r}")


def metamorphic_batch(
    records: Sequence[Record],
    decoder: Decoder,
    relations: Sequence[str] = ("key_permutation", "value_substitution", "parasite_field"),
    *,
    baselines: Optional[Sequence[Optional[dict[str, Any]]]] = None,
    seed: int = 0,
) -> list[dict[str, bool]]:
    """Evaluate label-free metamorphic relations across a batch of records via `decoder`."""
    if not records:
        return []
    if baselines is None:
        base_gens = decoder.generate(records)
        base_docs: list[Optional[dict[str, Any]]] = [g.jsonld for g in base_gens]
    else:
        base_docs = list(baselines)

    all_results: list[dict[str, bool]] = [{rel: False for rel in relations} for _ in records]
    mutated_records: list[Record] = []
    meta_entries: list[tuple[int, str, Any, Optional[Any], Optional[Any]]] = []

    for idx, (record, base_doc) in enumerate(zip(records, base_docs)):
        base_triples = canonical_triples(base_doc)
        if not base_triples:
            continue
        for rel in relations:
            if rel == "key_permutation":
                p = apply_key_permutation(record.payload, seed=seed)
                mutated_records.append(_replace_record_payload(record, p))
                meta_entries.append((idx, rel, base_triples, None, None))
            elif rel == "parasite_field":
                p = apply_parasite_field(record.payload)
                mutated_records.append(_replace_record_payload(record, p))
                meta_entries.append((idx, rel, base_triples, None, None))
            elif rel == "value_substitution":
                p, old_val, marker = apply_value_substitution(record.payload, base_doc)
                mutated_records.append(_replace_record_payload(record, p))
                meta_entries.append((idx, rel, base_triples, old_val, marker))
            else:
                raise ValueError(f"Unknown metamorphic relation: {rel!r}")

    if mutated_records:
        gens = decoder.generate(mutated_records)
        for (idx, rel, base_triples, old_val, marker), gen in zip(meta_entries, gens):
            all_results[idx][rel] = _evaluate_relation(
                rel, base_triples, gen.jsonld, old_val, marker
            )

    return all_results


def metamorphic(
    record: Record,
    decoder: Decoder,
    relations: Sequence[str] = ("key_permutation", "value_substitution", "parasite_field"),
    *,
    baseline_jsonld: Optional[dict[str, Any]] = None,
    seed: int = 0,
) -> dict[str, bool]:
    """Evaluate label-free metamorphic relations on `record` via `decoder`.

    Reads ONLY `record` (never any gold file).
    """
    baselines = [baseline_jsonld] if baseline_jsonld is not None else None
    return metamorphic_batch(
        [record],
        decoder,
        relations=relations,
        baselines=baselines,
        seed=seed,
    )[0]
