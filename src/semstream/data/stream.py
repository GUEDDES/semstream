"""End-to-end deterministic SemStream-Pairs builder, token-budget checker, and manifest writer."""

from __future__ import annotations

import dataclasses
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from semstream.config import DatasetConfig, load_yaml_config
from semstream.data.gold_normalize import NormalizationStats, normalize_gold
from semstream.data.payload_view import apply_payload_view, compute_schema_fingerprint
from semstream.data.sources.common import load_raw_cache
from semstream.data.splits import (
    PreparedEntity,
    partition_disjoint,
    sample_human_audit_ids,
    source_dedup_key,
    to_gold,
    to_record,
)
from semstream.generate.prompts import ShapePromptBuilder
from semstream.io.hashing import sha256_file
from semstream.io.jsonl import write_jsonl_atomic
from semstream.rdf.validate import ShaclValidator
from semstream.types import Record


def _count_prompt_tokens(
    records: list[Record],
    *,
    shapes_dir: Path,
    tokenizer_model: Optional[str] = "unsloth/Phi-4-mini-instruct-bnb-4bit",
) -> tuple[str, list[int]]:
    """Measure full prompt token lengths with the target SLM tokenizer (or char/3.5 fallback)."""
    pb = ShapePromptBuilder(shapes_dir)
    tokenizer = None
    mode = "char_estimate"
    if tokenizer_model:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(tokenizer_model, local_files_only=True)
            mode = f"tokenizer:{tokenizer_model}"
        except Exception:
            tokenizer = None

    lengths: list[int] = []
    for rec in records:
        msgs = pb.build_messages(rec)
        if tokenizer is not None:
            if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
                txt = str(
                    tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                )
            else:
                txt = msgs[0]["content"] + "\n" + msgs[1]["content"]
            lengths.append(len(tokenizer.encode(txt)))
        else:
            txt = msgs[0]["content"] + "\n" + msgs[1]["content"]
            lengths.append(int(math.ceil(len(txt) / 3.5)) + 16)
    return mode, lengths


def _percentile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, int(q * (len(sorted_vals) - 1)))
    return sorted_vals[idx]


def build_dataset(
    config_path: Path,
    *,
    shapes_dir: Path = Path("shapes"),
    context_path: Path = Path("shapes/context/schemaorg.jsonld"),
    raw_dir_override: Optional[Path] = None,
    out_dir_override: Optional[Path] = None,
    tokenizer_model: Optional[str] = "unsloth/Phi-4-mini-instruct-bnb-4bit",
) -> dict[str, Any]:
    """Deterministically build partitions, stats, token-budget check, and manifest from cache."""
    cfg: DatasetConfig = load_yaml_config(config_path, DatasetConfig)
    raw_dir = Path(raw_dir_override) if raw_dir_override is not None else Path(cfg.raw_dir)
    out_dir = Path(out_dir_override) if out_dir_override is not None else Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    validator = ShaclValidator(shapes_dir=shapes_dir, context_path=context_path)
    shape_specs_cache: dict[str, Any] = {}

    by_source: dict[str, list[PreparedEntity]] = {}
    raw_hashes: dict[str, str] = {}
    source_norm_stats: dict[str, dict[str, Any]] = {}

    for src in cfg.sources:
        raw_path = raw_dir / f"{src}.jsonl"
        if not raw_path.exists():
            raise FileNotFoundError(
                f"Raw cache file missing for source {src!r}: {raw_path}. "
                f"Run `semstream data fetch --source {src}` first."
            )
        raw_hashes[src] = sha256_file(raw_path)
        raw_rows = load_raw_cache(raw_path)

        sm = cfg.source_shapes[src]
        shape_id = sm["shape_id"]
        target_class = sm["target_class"]
        provenance = sm.get("provenance", "provider")

        st = NormalizationStats()
        prepared: list[PreparedEntity] = []
        rejected = 0

        for row in raw_rows:
            native = row.get("native")
            raw_ld = row.get("jsonld")
            if not isinstance(native, dict) or not isinstance(raw_ld, dict):
                rejected += 1
                continue

            pv = apply_payload_view(
                native,
                max_str_len=cfg.payload_max_str_len,
                max_list_len=cfg.payload_max_list_len,
                max_depth=cfg.payload_max_depth,
                max_payload_chars=cfg.payload_max_chars,
            )
            if not pv:
                rejected += 1
                continue

            gold_ld = normalize_gold(
                raw_ld,
                pv,
                shape_id,
                shapes_dir=shapes_dir,
                validator=validator,
                shape_specs_cache=shape_specs_cache,
                max_str_len=cfg.payload_max_str_len,
                max_list_len=cfg.payload_max_list_len,
                stats=st,
            )
            if gold_ld is None:
                rejected += 1
                continue

            rid = str(row["id"]).strip()
            eid = rid if rid.startswith(f"{src}:") else f"{src}:{rid}"
            dkey = source_dedup_key(src, row, pv)
            fp = compute_schema_fingerprint(pv)
            prepared.append(
                PreparedEntity(
                    entity_id=eid,
                    dedup_key=dkey,
                    source=src,
                    schema_fingerprint=fp,
                    target_class=target_class,
                    shape_id=shape_id,
                    payload=pv,
                    gold_jsonld=gold_ld,
                    provenance=provenance,
                )
            )

        by_source[src] = prepared
        source_norm_stats[src] = {
            "raw_count": len(raw_rows),
            "accepted_count": len(prepared),
            "rejected_count": rejected,
            "acceptance_rate": round(len(prepared) / max(1, len(raw_rows)), 4),
            "dropped_properties_total": sum(st.dropped_properties.values()),
            "dropped_properties_top10": dict(
                sorted(st.dropped_properties.items(), key=lambda x: (-x[1], x[0]))[:10]
            ),
            "non_derivable_dropped_total": sum(st.non_derivable_dropped.values()),
            "non_derivable_dropped_top10": dict(
                sorted(st.non_derivable_dropped.items(), key=lambda x: (-x[1], x[0]))[:10]
            ),
            "kept_properties_counts": dict(sorted(st.kept_properties.items())),
        }

    pilot_items, holdout_items, val_items, stream_items = partition_disjoint(
        by_source,
        sources=cfg.sources,
        split_sizes=cfg.split_sizes,
        drift_schedule=cfg.drift_schedule,
        build_seed=cfg.build_seed,
    )

    # Assign pilot days 1..7 cyclically (for 7-day pilot study in E11)
    pilot_records = [
        to_record(ent, day=(idx % 7) + 1, phase=1) for idx, ent in enumerate(pilot_items)
    ]
    pilot_golds = [to_gold(ent) for ent in pilot_items]
    holdout_records = [to_record(ent, day=0, phase=0) for ent in holdout_items]
    val_records = [to_record(ent, day=0, phase=0) for ent in val_items]
    val_golds = [to_gold(ent) for ent in val_items]
    stream_records = [to_record(ent, day=day, phase=phase) for day, phase, ent in stream_items]
    stream_golds = [to_gold(ent) for _, _, ent in stream_items]

    human_sample = sample_human_audit_ids(
        val_items,
        stream_items,
        sample_size=cfg.human_sample_size,
        seed=cfg.build_seed,
    )

    # Token budget verification over all built records
    all_records = pilot_records + holdout_records + val_records + stream_records
    tok_mode, tok_lens = _count_prompt_tokens(
        all_records, shapes_dir=shapes_dir, tokenizer_model=tokenizer_model
    )
    within = sum(1 for ln in tok_lens if ln <= cfg.max_prompt_tokens)
    within_ratio = within / max(1, len(tok_lens))
    sorted_lens = sorted(tok_lens)

    by_src_lens: dict[str, list[int]] = {}
    for rec, ln in zip(all_records, tok_lens):
        by_src_lens.setdefault(rec.source, []).append(ln)
    token_budget_by_source = {}
    for src in cfg.sources:
        sl = sorted(by_src_lens.get(src, []))
        w_src = sum(1 for x in sl if x <= cfg.max_prompt_tokens)
        token_budget_by_source[src] = {
            "n": len(sl),
            "p50": _percentile(sl, 0.50),
            "p95": _percentile(sl, 0.95),
            "p99": _percentile(sl, 0.99),
            "max": max(sl) if sl else 0,
            "within_budget": w_src,
            "within_budget_ratio": round(w_src / max(1, len(sl)), 4),
        }

    token_budget = {
        "mode": tok_mode,
        "max_prompt_tokens": cfg.max_prompt_tokens,
        "min_required_ratio": cfg.min_within_budget_ratio,
        "total_records": len(tok_lens),
        "within_budget": within,
        "within_budget_ratio": round(within_ratio, 4),
        "p50": _percentile(sorted_lens, 0.50),
        "p95": _percentile(sorted_lens, 0.95),
        "p99": _percentile(sorted_lens, 0.99),
        "max": max(sorted_lens) if sorted_lens else 0,
        "passed": within_ratio >= cfg.min_within_budget_ratio,
        "by_source": token_budget_by_source,
    }
    if not token_budget["passed"]:
        raise RuntimeError(
            f"Token budget check failed: {within}/{len(tok_lens)} ({within_ratio:.4f}) "
            f"<= {cfg.max_prompt_tokens} tokens (required >= {cfg.min_within_budget_ratio})."
        )

    # Write deterministic JSONL outputs (no wall-clock timestamps inside JSONL files!)
    out_files: dict[str, Path] = {
        "pilot_records.jsonl": out_dir / "pilot_records.jsonl",
        "pilot_gold.jsonl": out_dir / "pilot_gold.jsonl",
        "holdout_records.jsonl": out_dir / "holdout_records.jsonl",
        "val_records.jsonl": out_dir / "val_records.jsonl",
        "val_gold.jsonl": out_dir / "val_gold.jsonl",
        "stream_records.jsonl": out_dir / "stream_records.jsonl",
        "stream_gold.jsonl": out_dir / "stream_gold.jsonl",
        "human_sample_ids.jsonl": out_dir / "human_sample_ids.jsonl",
    }
    write_jsonl_atomic(
        out_files["pilot_records.jsonl"], [dataclasses.asdict(r) for r in pilot_records]
    )
    write_jsonl_atomic(out_files["pilot_gold.jsonl"], [dataclasses.asdict(g) for g in pilot_golds])
    write_jsonl_atomic(
        out_files["holdout_records.jsonl"], [dataclasses.asdict(r) for r in holdout_records]
    )
    write_jsonl_atomic(out_files["val_records.jsonl"], [dataclasses.asdict(r) for r in val_records])
    write_jsonl_atomic(out_files["val_gold.jsonl"], [dataclasses.asdict(g) for g in val_golds])
    write_jsonl_atomic(
        out_files["stream_records.jsonl"], [dataclasses.asdict(r) for r in stream_records]
    )
    write_jsonl_atomic(
        out_files["stream_gold.jsonl"], [dataclasses.asdict(g) for g in stream_golds]
    )
    write_jsonl_atomic(out_files["human_sample_ids.jsonl"], human_sample)

    # Compute per-source & per-class summary statistics
    split_records_map = {
        "pilot": pilot_records,
        "holdout": holdout_records,
        "val": val_records,
        "stream": stream_records,
    }
    stats_by_source: dict[str, dict[str, Any]] = {}
    for src in cfg.sources:
        sm = cfg.source_shapes[src]
        src_recs = [r for r in all_records if r.source == src]
        fps = {r.schema_fingerprint for r in src_recs}
        stats_by_source[src] = {
            "target_class": sm["target_class"],
            "shape_id": sm["shape_id"],
            "provenance": sm.get("provenance", "provider"),
            "counts": {
                sp: sum(1 for r in recs if r.source == src)
                for sp, recs in split_records_map.items()
            },
            "total_built": len(src_recs),
            "unique_schema_fingerprints": len(fps),
            "normalization": source_norm_stats[src],
            "token_budget": token_budget_by_source[src],
        }

    class_counts = Counter(r.target_class for r in all_records)
    phase_counts = Counter(r.phase for r in stream_records)
    stats_doc = {
        "dataset_id": cfg.dataset_id,
        "total_entities": len(all_records),
        "split_counts": {k: len(v) for k, v in split_records_map.items()},
        "human_sample_count": len(human_sample),
        "by_class": dict(sorted(class_counts.items())),
        "stream_by_phase": {str(k): v for k, v in sorted(phase_counts.items())},
        "by_source": stats_by_source,
        "token_budget": token_budget,
    }
    stats_path = out_dir / "stats.json"
    stats_path.write_text(
        json.dumps(stats_doc, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    file_hashes = {name: sha256_file(path) for name, path in sorted(out_files.items())}
    file_hashes["stats.json"] = sha256_file(stats_path)

    manifest_doc = {
        "dataset_id": cfg.dataset_id,
        "config_sha256": sha256_file(config_path),
        "build_seed": cfg.build_seed,
        "raw_cache_sha256": dict(sorted(raw_hashes.items())),
        "files_sha256": file_hashes,
        "split_counts": {k: len(v) for k, v in split_records_map.items()},
        "human_sample_count": len(human_sample),
        "disjoint_verified": True,
        "token_budget_passed": token_budget["passed"],
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest_doc, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest_doc
