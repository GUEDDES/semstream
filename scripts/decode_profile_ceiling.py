"""Post-hoc reference analysis: reference triples unreachable under the decode profile.

The decode profile narrows multi-valued properties with ``sh:minCount <= 1`` to a single
value, so constrained decoding (A1, A6) cannot emit every reference triple of an entity
whose provider markup lists several values (e.g. several keywords or authors). This script
measures, on the stream reference only (no model output is read), how many reference triples
are unreachable and the resulting upper bound on recall and F1 at perfect precision.

Usage:
    uv run --no-sync python scripts/decode_profile_ceiling.py \
        --out results_summary/confirmatory_v1/decode_profile_ceiling.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from semstream.compile.shacl2schema import compile_shape
from semstream.eval.triples import canonical_triples


def _n_triples(value: Any) -> int:
    return sum(canonical_triples({"x": value}).values())


def _resolve(schema: Any, root: dict[str, Any]) -> Any:
    while isinstance(schema, dict) and "$ref" in schema:
        node: Any = root
        for part in schema["$ref"].lstrip("#/").split("/"):
            node = node[part]
        schema = node
    return schema


def _alternatives(schema: Any, root: dict[str, Any]) -> list[Any]:
    schema = _resolve(schema, root)
    if not isinstance(schema, dict):
        return []
    alts = [schema]
    for key in ("anyOf", "oneOf"):
        alts.extend(_resolve(a, root) for a in schema.get(key, []) or [])
    return [a for a in alts if isinstance(a, dict)]


def project(value: Any, schema: Any, root: dict[str, Any], dropped_keys: Counter[str]) -> Any:
    """Largest sub-document of ``value`` (in triples) that the decode schema can express."""
    alts = _alternatives(schema, root)
    if isinstance(value, list):
        array = next((a for a in alts if a.get("type") == "array"), None)
        if array is not None:
            items = [project(v, array.get("items", {}), root, dropped_keys) for v in value]
            max_items = array.get("maxItems")
            if max_items is not None and len(items) > max_items:
                items = sorted(items, key=_n_triples, reverse=True)[:max_items]
            return items
        candidates = [project(v, schema, root, dropped_keys) for v in value]
        return max(candidates, key=_n_triples) if candidates else None
    if isinstance(value, dict):
        props = next((a["properties"] for a in alts if "properties" in a), None)
        if props is None:
            return value
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key == "@context":
                continue
            if key in props:
                out[key] = project(item, props[key], root, dropped_keys)
            else:
                dropped_keys[key] += 1
        return out
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/built/semstream_pairs_v1"))
    parser.add_argument("--shapes-dir", type=Path, default=Path("shapes"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--v11",
        action="store_true",
        help="Use the fixed v1.1 list-enabled decode profile (default: legacy v1.0 scalar mode).",
    )
    args = parser.parse_args()

    records = {}
    with (args.dataset_dir / "stream_records.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            records[rec["entity_id"]] = rec

    schemas: dict[str, dict[str, Any]] = {}
    groups: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "affected": 0, "gold": 0, "kept": 0, "recall": [], "f1": []}
    )
    dropped_keys: Counter[str] = Counter()
    multi_valued: Counter[str] = Counter()

    with (args.dataset_dir / "stream_gold.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            gold = json.loads(line)
            rec = records[gold["entity_id"]]
            shape = rec["shape_id"]
            if shape not in schemas:
                schemas[shape] = compile_shape(
                    shape,
                    profile="decode",
                    shapes_dir=args.shapes_dir,
                    legacy_scalar_decode=not args.v11,
                )
            doc = gold["jsonld"]
            kept_doc = project(doc, schemas[shape], schemas[shape], dropped_keys)
            n_gold = sum(canonical_triples(doc).values())
            n_kept = sum(canonical_triples(kept_doc).values())
            recall = n_kept / n_gold if n_gold else 1.0
            track = "external" if rec["source"] != "wdc" else "wdc"
            for name in {track, rec["source"]}:
                grp = groups[name]
                grp["n"] += 1
                grp["affected"] += int(n_kept < n_gold)
                grp["gold"] += n_gold
                grp["kept"] += n_kept
                grp["recall"].append(recall)
                grp["f1"].append(2 * recall / (1 + recall))
            if track == "external":
                for key, item in doc.items():
                    if isinstance(item, list) and len(item) > 1:
                        multi_valued[f"{shape}.{key}"] += 1

    summary: dict[str, Any] = {
        "description": "Reference triples unreachable under the decode profile (post-hoc)",
        "off_schema_reference_keys": dict(dropped_keys),
        "multi_valued_root_properties_external": dict(multi_valued.most_common()),
        "tracks": {},
    }
    for name, grp in sorted(groups.items()):
        unreachable = grp["gold"] - grp["kept"]
        summary["tracks"][name] = {
            "n_entities": grp["n"],
            "n_entities_with_unreachable_triples": grp["affected"],
            "pct_entities_with_unreachable_triples": round(100 * grp["affected"] / grp["n"], 2),
            "n_reference_triples": grp["gold"],
            "n_unreachable_triples": unreachable,
            "pct_unreachable_triples": round(100 * unreachable / grp["gold"], 2),
            "macro_recall_ceiling_pct": round(100 * statistics.mean(grp["recall"]), 2),
            "macro_f1_ceiling_pct": round(100 * statistics.mean(grp["f1"]), 2),
        }
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
