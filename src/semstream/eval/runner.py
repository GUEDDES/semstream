"""Offline GPU-free evaluation runner producing deterministic scores.jsonl and eval_summary.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from semstream.data.gold_normalize import NodeSpec, load_shape_specs
from semstream.eval.downstream_query import evaluate_downstream_queries
from semstream.eval.fidelity import aggregate_fidelity, fidelity
from semstream.eval.gap import validity_fidelity_gap
from semstream.eval.legacy import evaluate_legacy_entity
from semstream.eval.validity import (
    count_null_keys,
    off_shape_predicates,
    summarize_validity,
    ungrounded_absent_from_gold,
)
from semstream.io.jsonl import read_jsonl, write_jsonl_atomic


def _allowed_props_for_shape(
    shape_id: str,
    shapes_dir: Path,
    specs_cache: dict[str, tuple[str, dict[str, NodeSpec]]],
) -> set[str]:
    if shape_id not in specs_cache:
        specs_cache[shape_id] = load_shape_specs(shape_id, shapes_dir=shapes_dir)
    _, specs = specs_cache[shape_id]
    props: set[str] = set()
    for ns in specs.values():
        props.update(ns.properties.keys())
    return props


def evaluate_run_dir(
    run_dir: Path,
    *,
    gold_path: Path,
    records_path: Optional[Path] = None,
    shapes_dir: Path = Path("shapes"),
) -> dict[str, Any]:
    """Evaluate `run_dir/entities.jsonl` offline (no GPU) against `gold_path`.

    Writes deterministic `run_dir/scores.jsonl` and `run_dir/eval_summary.json`.
    """
    entities_path = Path(run_dir) / "entities.jsonl"
    entities = read_jsonl(entities_path)
    gold_map = {str(g["entity_id"]): g["jsonld"] for g in read_jsonl(gold_path)}
    payload_map = (
        {str(r["entity_id"]): r["payload"] for r in read_jsonl(records_path)}
        if records_path is not None and Path(records_path).exists()
        else {}
    )

    specs_cache: dict[str, tuple[str, dict[str, NodeSpec]]] = {}
    score_rows: list[dict[str, Any]] = []

    fp_rows: list[dict[str, Any]] = []
    mat_rows: list[dict[str, Any]] = []
    fp_pred_docs: dict[str, Optional[dict[str, Any]]] = {}
    fp_pred_conforms: dict[str, bool] = {}
    mat_pred_docs: dict[str, Optional[dict[str, Any]]] = {}
    mat_pred_conforms: dict[str, bool] = {}
    eval_gold_docs: dict[str, dict[str, Any]] = {}

    for ent in entities:
        eid = str(ent["entity_id"])
        if eid not in gold_map:
            continue
        gold_ld = gold_map[eid]
        eval_gold_docs[eid] = gold_ld
        source = str(ent["source"])
        target_class = str(ent["target_class"])
        shape_id = str(ent.get("shape_id") or target_class.lower())
        payload = payload_map.get(eid) or ent.get("payload") or {}
        valid_props = _allowed_props_for_shape(shape_id, shapes_dir, specs_cache)

        fp = ent.get("first_pass") or {}
        mat = ent.get("materialized") or fp

        def _score_stage(stage: dict[str, Any]) -> dict[str, Any]:
            pred = stage.get("jsonld")
            conforms = bool(stage.get("conforms", False))
            fid = fidelity(pred, gold_ld)
            off = off_shape_predicates(
                pred, shape_id, shapes_dir=shapes_dir, specs_cache=specs_cache
            )
            ug = ungrounded_absent_from_gold(pred, payload, gold_ld)
            leg = evaluate_legacy_entity(
                payload, pred, gold_ld, target_class, conforms, valid_props
            )
            return {
                "entity_id": eid,
                "source": source,
                "target_class": target_class,
                "day": int(ent.get("day", 0)),
                "phase": int(ent.get("phase", 0)),
                "parse_ok": bool(stage.get("parse_ok", pred is not None)),
                "truncated": bool(stage.get("truncated", False)),
                "conforms": conforms,
                "null_key_count": count_null_keys(pred) if isinstance(pred, dict) else 0,
                "off_shape_count": len(off),
                "ungrounded_absent_count": ug["count"],
                "pred_value_count": ug["total_values"],
                **fid,
                "legacy": leg,
            }

        fp_sc = _score_stage(fp)
        mat_sc = _score_stage(mat)
        fp_rows.append(fp_sc)
        mat_rows.append(mat_sc)

        fp_pred_docs[eid] = fp.get("jsonld")
        fp_pred_conforms[eid] = bool(fp.get("conforms", False))
        mat_pred_docs[eid] = mat.get("jsonld")
        mat_pred_conforms[eid] = bool(mat.get("conforms", False))

        score_rows.append(
            {
                "entity_id": eid,
                "day": int(ent.get("day", 0)),
                "phase": int(ent.get("phase", 0)),
                "source": source,
                "target_class": target_class,
                "shape_id": shape_id,
                "first_pass": fp_sc,
                "materialized": mat_sc,
            }
        )

    scores_path = Path(run_dir) / "scores.jsonl"
    write_jsonl_atomic(scores_path, score_rows)

    summary = {
        "n_evaluated": len(score_rows),
        "first_pass": {
            "fidelity": aggregate_fidelity(fp_rows),
            "validity": summarize_validity(fp_rows),
            "gap": validity_fidelity_gap(fp_rows),
            "downstream_kg_queries": evaluate_downstream_queries(
                fp_pred_docs, fp_pred_conforms, eval_gold_docs
            ),
        },
        "materialized": {
            "fidelity": aggregate_fidelity(mat_rows),
            "validity": summarize_validity(mat_rows),
            "gap": validity_fidelity_gap(mat_rows),
            "downstream_kg_queries": evaluate_downstream_queries(
                mat_pred_docs, mat_pred_conforms, eval_gold_docs
            ),
        },
    }
    summary_path = Path(run_dir) / "eval_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary
