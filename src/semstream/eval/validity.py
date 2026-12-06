"""Validity, truncation, null-key, off-shape predicate, and hallucination diagnostics (E07)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

from semstream.data.gold_normalize import NodeSpec, PayloadIndex, load_shape_specs
from semstream.eval.triples import canonical_triples


def count_null_keys(obj: Any) -> int:
    """Count all keys whose value is `None` anywhere inside a JSON object."""
    if isinstance(obj, dict):
        return sum(1 if v is None else count_null_keys(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(count_null_keys(x) for x in obj)
    return 0


def off_shape_predicates(
    jsonld: Optional[dict[str, Any]],
    shape_id: str,
    *,
    shapes_dir: Path = Path("shapes"),
    specs_cache: Optional[dict[str, tuple[str, dict[str, NodeSpec]]]] = None,
) -> list[str]:
    """Return all predicate keys emitted in `jsonld` that are outside the closed SHACL shape."""
    if not isinstance(jsonld, dict):
        return []
    if specs_cache is not None and shape_id in specs_cache:
        root_cls, all_specs = specs_cache[shape_id]
    else:
        root_cls, all_specs = load_shape_specs(shape_id, shapes_dir=shapes_dir)
        if specs_cache is not None:
            specs_cache[shape_id] = (root_cls, all_specs)

    bad: list[str] = []

    def _walk(node: dict[str, Any], cls_name: str, prefix: str) -> None:
        spec = all_specs.get(cls_name)
        if spec is None:
            return
        for k, v in node.items():
            if k in ("@context", "@type", "type"):
                continue
            path = f"{prefix}.{k}" if prefix else k
            if k not in spec.properties:
                bad.append(path)
                continue
            pspec = spec.properties[k]
            if pspec.nested_class is not None:
                items = v if isinstance(v, list) else [v]
                for it in items:
                    if isinstance(it, dict):
                        _walk(it, pspec.nested_class, path)

    _walk(jsonld, root_cls, "")
    return bad


def ungrounded_absent_from_gold(
    pred: Optional[dict[str, Any]],
    payload: dict[str, Any],
    gold: dict[str, Any],
) -> dict[str, Any]:
    """Count leaf values in `pred` that are neither grounded in `payload` nor present in `gold`."""
    if not isinstance(pred, dict):
        return {"count": 0, "total_values": 0, "rate": 0.0, "samples": []}

    p_triples = canonical_triples(pred)
    g_triples = canonical_triples(gold)
    pidx = PayloadIndex(payload)

    total = 0
    bad_samples: list[tuple[str, str]] = []
    for (path, val), mult in p_triples.items():
        if path.endswith("@type"):
            continue
        total += mult
        if (path, val) in g_triples:
            continue
        if not pidx.is_derivable(val, prop_path=path):
            for _ in range(mult):
                bad_samples.append((path, val))

    return {
        "count": len(bad_samples),
        "total_values": total,
        "rate": round(len(bad_samples) / total, 6) if total > 0 else 0.0,
        "samples": bad_samples[:5],
    }


def summarize_validity(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate validity, truncation, null-key, off-shape predicate, and ungrounded rates."""
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "parse_ok_rate": 0.0,
            "truncation_rate": 0.0,
            "validity_rate": 0.0,
            "validity_among_complete": 0.0,
            "null_key_doc_rate": 0.0,
            "off_shape_doc_rate": 0.0,
            "ungrounded_absent_value_rate": 0.0,
        }
    parse_ok = sum(1 for r in rows if r.get("parse_ok"))
    truncated = sum(1 for r in rows if r.get("truncated"))
    valid = sum(1 for r in rows if r.get("conforms"))
    null_docs = sum(1 for r in rows if int(r.get("null_key_count", 0)) > 0)
    off_docs = sum(1 for r in rows if int(r.get("off_shape_count", 0)) > 0)
    ug_cnt = sum(int(r.get("ungrounded_absent_count", 0)) for r in rows)
    ug_tot = sum(int(r.get("pred_value_count", 0)) for r in rows)
    return {
        "n": n,
        "parse_ok_rate": round(parse_ok / n, 6),
        "truncation_rate": round(truncated / n, 6),
        "validity_rate": round(valid / n, 6),
        "validity_among_complete": round(valid / parse_ok, 6) if parse_ok > 0 else 0.0,
        "null_key_doc_rate": round(null_docs / n, 6),
        "off_shape_doc_rate": round(off_docs / n, 6),
        "ungrounded_absent_value_rate": round(ug_cnt / ug_tot, 6) if ug_tot > 0 else 0.0,
    }
