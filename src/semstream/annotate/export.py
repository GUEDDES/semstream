"""Export per-annotator verification sheets (JSONL + CSV) for independent human audit (E16)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

from semstream.eval.triples import canonical_triples
from semstream.io.jsonl import write_jsonl_atomic

ALLOWED_LABELS = ("correct", "incorrect", "not_derivable")


def export_annotation_sheet(
    records: Sequence[dict[str, Any]],
    gold_by_id: dict[str, dict[str, Any]],
    *,
    annotator_id: str,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Export one JSONL sheet and one CSV sheet for `annotator_id`.

    Each entity lists its post-view `payload`, normalized provider `gold_jsonld`, and
    every `(path, value)` pair to label as `correct`, `incorrect`, or `not_derivable`,
    plus a `missing_pairs` field for annotators to add omitted derivable pairs.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_rows: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    for rec in records:
        eid = str(rec["entity_id"])
        gold_ld = gold_by_id.get(eid)
        if gold_ld is None:
            continue
        triples = sorted(
            (p, v) for (p, v) in canonical_triples(gold_ld).elements() if not p.endswith("@type")
        )
        items = [
            {"pair_idx": idx, "path": p, "value": v, "label": ""}
            for idx, (p, v) in enumerate(triples)
        ]
        jsonl_rows.append(
            {
                "annotator_id": annotator_id,
                "entity_id": eid,
                "source": rec["source"],
                "target_class": rec["target_class"],
                "shape_id": rec["shape_id"],
                "payload": rec["payload"],
                "provider_gold_jsonld": gold_ld,
                "pairs": items,
                "missing_pairs": [],  # annotator appends {"path": ..., "value": ...}
                "notes": "",
            }
        )
        payload_json = json.dumps(rec["payload"], ensure_ascii=False)
        for it in items:
            csv_rows.append(
                {
                    "annotator_id": annotator_id,
                    "entity_id": eid,
                    "source": rec["source"],
                    "target_class": rec["target_class"],
                    "pair_idx": it["pair_idx"],
                    "path": it["path"],
                    "value": it["value"],
                    "label": "",
                    "missing_pairs_json": "[]",
                    "payload_json": payload_json,
                }
            )

    jsonl_path = out_dir / f"sheet_{annotator_id}.jsonl"
    csv_path = out_dir / f"sheet_{annotator_id}.csv"
    write_jsonl_atomic(jsonl_path, jsonl_rows)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        fields = [
            "annotator_id",
            "entity_id",
            "source",
            "target_class",
            "pair_idx",
            "path",
            "value",
            "label",
            "missing_pairs_json",
            "payload_json",
        ]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    return jsonl_path, csv_path
