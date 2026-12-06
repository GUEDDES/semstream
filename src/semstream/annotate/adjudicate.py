"""Adjudication and gold_human.jsonl materialization from double-annotated sheets (E16)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Optional, Sequence

from semstream.annotate.agreement import sheet_agreement
from semstream.eval.triples import normalize_value
from semstream.io.jsonl import write_jsonl_atomic


def _prune_rejected_pairs(
    gold_doc: dict[str, Any],
    rejected: set[tuple[str, str]],
) -> dict[str, Any]:
    """Remove leaf `(path, normalized_value)` pairs marked `incorrect` or `not_derivable`."""

    def _walk(obj: Any, prefix: str) -> Any:
        if isinstance(obj, dict):
            out: dict[str, Any] = {}
            for k, v in obj.items():
                if k in ("@context", "@type"):
                    out[k] = v
                    continue
                path = f"{prefix}.{k}" if prefix else k
                cleaned = _walk(v, path)
                if cleaned is not None and cleaned != [] and cleaned != {}:
                    out[k] = cleaned
            return out
        if isinstance(obj, list):
            kept = []
            for item in obj:
                cleaned = _walk(item, prefix)
                if cleaned is not None and cleaned != {} and cleaned != []:
                    kept.append(cleaned)
            return kept
        norm = normalize_value(obj, path=prefix)
        if norm is not None and (prefix, norm) in rejected:
            return None
        return obj

    res = _walk(copy.deepcopy(gold_doc), "")
    assert isinstance(res, dict)
    return res


def _apply_missing_pairs(
    gold_doc: dict[str, Any],
    missing_pairs: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Insert adjudicated missing `(path, value)` entries into `gold_doc`."""
    out = copy.deepcopy(gold_doc)
    for mp in missing_pairs:
        path = str(mp.get("path", "")).strip()
        val = mp.get("value")
        if not path or val is None:
            continue
        parts = path.split(".")
        cur = out
        for step in parts[:-1]:
            if step not in cur or not isinstance(cur[step], dict):
                cur[step] = {}
            cur = cur[step]
        leaf_k = parts[-1]
        if leaf_k not in cur:
            cur[leaf_k] = val
        elif isinstance(cur[leaf_k], list):
            if val not in cur[leaf_k]:
                cur[leaf_k].append(val)
        elif cur[leaf_k] != val:
            cur[leaf_k] = [cur[leaf_k], val]
    return out


def adjudicate(
    sheet_a: Sequence[dict[str, Any]],
    sheet_b: Sequence[dict[str, Any]],
    resolutions: Optional[dict[tuple[str, str, str], str]] = None,
    *,
    out_adjudication_path: Optional[Path] = None,
    out_gold_human_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Combine two independent annotator sheets plus explicit conflict `resolutions`.

    `resolutions` maps `(entity_id, path, value) -> final_label` (`correct` | `incorrect` |
    `not_derivable`). Any unresolved disagreement raises `ValueError` so no conflict is silently
    ignored. Writes adjudication log and `gold_human.jsonl` (with `provenance="human"`,
    `audited=True`) and computes the empirical provider gold error rate.
    """
    resolutions = resolutions or {}
    agr = sheet_agreement(sheet_a, sheet_b)
    map_a = {str(r["entity_id"]): r for r in sheet_a}
    map_b = {str(r["entity_id"]): r for r in sheet_b}
    common_ids = sorted(set(map_a) & set(map_b))

    adjudicated_rows: list[dict[str, Any]] = []
    gold_human_rows: list[dict[str, Any]] = []
    total_pairs = 0
    incorrect_pairs = 0
    not_derivable_pairs = 0
    added_missing = 0

    for eid in common_ids:
        ra = map_a[eid]
        rb = map_b[eid]
        pa = {(p["path"], p["value"]): p["label"] for p in ra.get("pairs", [])}
        pb = {(p["path"], p["value"]): p["label"] for p in rb.get("pairs", [])}

        rejected: set[tuple[str, str]] = set()
        final_pairs: list[dict[str, Any]] = []
        for path, val in sorted(set(pa) | set(pb)):
            la = pa.get((path, val), "")
            lb = pb.get((path, val), "")
            if la == lb and la:
                final_lbl = la
                resolved_by = "agreement"
            elif (eid, path, val) in resolutions:
                final_lbl = resolutions[(eid, path, val)]
                resolved_by = "adjudicator"
            else:
                raise ValueError(
                    f"Unresolved disagreement on ({eid!r}, {path!r}, {val!r}): {la!r} vs {lb!r}"
                )
            total_pairs += 1
            if final_lbl == "incorrect":
                incorrect_pairs += 1
                rejected.add((path, val))
            elif final_lbl == "not_derivable":
                not_derivable_pairs += 1
                rejected.add((path, val))
            final_pairs.append(
                {
                    "path": path,
                    "value": val,
                    "label_a": la,
                    "label_b": lb,
                    "final_label": final_lbl,
                    "resolved_by": resolved_by,
                }
            )

        # Merge missing pairs proposed by either annotator (deduplicated)
        merged_missing: list[dict[str, Any]] = []
        seen_m: set[tuple[str, str]] = set()
        for mp in list(ra.get("missing_pairs", [])) + list(rb.get("missing_pairs", [])):
            key = (str(mp.get("path", "")), str(mp.get("value", "")))
            if key not in seen_m and key[0]:
                seen_m.add(key)
                merged_missing.append({"path": mp["path"], "value": mp["value"]})
        added_missing += len(merged_missing)

        base_gold = ra["provider_gold_jsonld"]
        human_gold = _prune_rejected_pairs(base_gold, rejected)
        human_gold = _apply_missing_pairs(human_gold, merged_missing)

        adjudicated_rows.append(
            {
                "entity_id": eid,
                "source": ra["source"],
                "target_class": ra["target_class"],
                "pairs": final_pairs,
                "added_missing_pairs": merged_missing,
            }
        )
        gold_human_rows.append(
            {
                "entity_id": eid,
                "jsonld": human_gold,
                "provenance": "human",
                "audited": True,
            }
        )

    if out_adjudication_path is not None:
        write_jsonl_atomic(out_adjudication_path, adjudicated_rows)
    if out_gold_human_path is not None:
        write_jsonl_atomic(out_gold_human_path, gold_human_rows)

    err_pairs = incorrect_pairs + not_derivable_pairs
    return {
        "agreement": {k: v for k, v in agr.items() if k != "disagreements"},
        "entities_adjudicated": len(gold_human_rows),
        "total_provider_pairs": total_pairs,
        "provider_incorrect_pairs": incorrect_pairs,
        "provider_not_derivable_pairs": not_derivable_pairs,
        "provider_error_rate": round(err_pairs / total_pairs, 6) if total_pairs else 0.0,
        "added_missing_pairs": added_missing,
    }
