"""E08 & E09 pilot validation script (single GPU job, strictly < 6 GB VRAM).

Runs frozen Phi-4-mini (4-bit NF4, greedy, batch_size=8) on the 300 pilot entities of
`SemStream-Pairs v1` under both `FreeDecoder` and `ConstrainedDecoder(llguidance)`, then:

  1. (E08) Validates all three label-free signals (`grounding`, `coverage`, `metamorphic`)
     against true entity-level fidelity F1 -> `results/pilot/signals_vs_fidelity.json`.
  2. (E09) Compares generic shape-derived `repair()` against legacy `tier1_heuristic_repair`
     on (a) the 23 archived `tier3_human_queue.jsonl` failures (read-only) and (b) all
     free-decoder SHACL failures on the 300 pilot entities ->
     `results/pilot/repair_comparison.json`.

All outputs are exploratory pilot diagnostics and do NOT touch confirmatory `stream`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr

from semstream.annotate.sampler import stratified_human_sample
from semstream.data.gold_normalize import PayloadIndex
from semstream.eval.cost import GpuPowerSampler
from semstream.eval.downstream_query import evaluate_downstream_queries
from semstream.eval.fidelity import aggregate_fidelity, fidelity
from semstream.eval.gap import validity_fidelity_gap
from semstream.eval.triples import canonical_triples
from semstream.eval.validity import summarize_validity
from semstream.generate.decode import ConstrainedDecoder, FreeDecoder
from semstream.generate.model import LoadedSLM
from semstream.io import read_jsonl, write_jsonl_atomic
from semstream.rdf.validate import ShaclValidator
from semstream.repair.product_heuristics import tier1_heuristic_repair
from semstream.repair.shape_repair import repair
from semstream.seeding import set_global_seed
from semstream.signals.coverage import coverage
from semstream.signals.grounding import grounding
from semstream.signals.metamorphic import metamorphic_batch
from semstream.types import Record


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _default_archive_queue() -> Optional[Path]:
    env_dir = os.environ.get("NANOSEM_IMPL_DIR")
    if not env_dir:
        return None
    return Path(env_dir) / "experiments" / "results_v3_scale_1008" / "tier3_human_queue.jsonl"


def _roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    """Exact Mann-Whitney U ROC-AUC with average ties; None if only one class is present."""
    pairs = [(float(s), int(y)) for s, y in zip(scores, y_true) if not math.isnan(float(s))]
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    pairs.sort(key=lambda x: x[0])
    rank_sum_pos = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(1 for k in range(i, j) if pairs[k][1] == 1)
        rank_sum_pos += pos_in_tie * avg_rank
        i = j
    u = rank_sum_pos - (n_pos * (n_pos + 1) / 2.0)
    return float(u / (n_pos * n_neg))


def _signal_stats(sig_vals: Sequence[float], f1_vals: Sequence[float]) -> dict[str, Any]:
    pairs = [
        (float(s), float(f))
        for s, f in zip(sig_vals, f1_vals)
        if not (math.isnan(float(s)) or math.isnan(float(f)))
    ]
    n = len(pairs)
    if n < 3:
        return {"n": n, "error": "too_few_samples"}
    xs = np.array([p[0] for p in pairs], dtype=float)
    ys = np.array([p[1] for p in pairs], dtype=float)
    std_x = float(np.std(xs))
    std_y = float(np.std(ys))
    if std_x == 0.0 or std_y == 0.0:
        sp_r, sp_p, pe_r, pe_p = None, None, None, None
    else:
        sp = spearmanr(xs, ys)
        pe = pearsonr(xs, ys)
        sp_r = None if math.isnan(float(sp.statistic)) else round(float(sp.statistic), 6)
        sp_p = None if math.isnan(float(sp.pvalue)) else float(sp.pvalue)
        pe_r = None if math.isnan(float(pe.statistic)) else round(float(pe.statistic), 6)
        pe_p = None if math.isnan(float(pe.pvalue)) else float(pe.pvalue)

    # Higher `-signal` predicts unfaithful (`y=1` for `f1 < thresh`)
    neg_xs = [-float(v) for v in xs]
    auc_lt_1 = _roc_auc([1 if f < 1.0 - 1e-12 else 0 for f in ys], neg_xs)
    auc_lt_08 = _roc_auc([1 if f < 0.80 else 0 for f in ys], neg_xs)
    auc_lt_05 = _roc_auc([1 if f < 0.50 else 0 for f in ys], neg_xs)

    return {
        "n": n,
        "mean_signal": round(float(np.mean(xs)), 6),
        "std_signal": round(std_x, 6),
        "mean_f1": round(float(np.mean(ys)), 6),
        "spearman_r": sp_r,
        "spearman_p": sp_p,
        "pearson_r": pe_r,
        "pearson_p": pe_p,
        "roc_auc_unfaithful_f1_lt_1": round(auc_lt_1, 6) if auc_lt_1 is not None else None,
        "roc_auc_low_f1_lt_08": round(auc_lt_08, 6) if auc_lt_08 is not None else None,
        "roc_auc_low_f1_lt_05": round(auc_lt_05, 6) if auc_lt_05 is not None else None,
        "pos_rate_f1_lt_1": round(float(np.mean(ys < 1.0 - 1e-12)), 6),
        "pos_rate_f1_lt_08": round(float(np.mean(ys < 0.80)), 6),
        "pos_rate_f1_lt_05": round(float(np.mean(ys < 0.50)), 6),
    }


def _count_added_ungrounded(
    before: Optional[dict[str, Any]],
    after: Optional[dict[str, Any]],
    payload: dict[str, Any],
) -> int:
    if after is None:
        return 0
    before_vals = {v for (p, v) in canonical_triples(before).keys() if not p.endswith("@type")}
    after_pairs = [(p, v) for (p, v) in canonical_triples(after).keys() if not p.endswith("@type")]
    pidx = PayloadIndex(payload)
    added_ungrounded = 0
    for prop_path, val in after_pairs:
        if val in before_vals:
            continue
        if not pidx.is_derivable(val, prop_path=prop_path):
            added_ungrounded += 1
    return added_ungrounded


def _evaluate_archived_tier3(
    archive_path: Optional[Path],
    validator: ShaclValidator,
) -> dict[str, Any]:
    if archive_path is None or not archive_path.exists():
        return {"available": False, "path": str(archive_path) if archive_path else None}
    rows = read_jsonl(archive_path)
    items: list[dict[str, Any]] = []
    generic_ok = 0
    legacy_ok = 0
    initially_fail = 0
    generic_ungrounded_added = 0
    legacy_ungrounded_added = 0
    ops_counter: Counter[str] = Counter()

    for idx, row in enumerate(rows):
        eid = str(row.get("entity_id", f"row_{idx}"))
        payload = row.get("payload")
        raw_pred = row.get("failed_jsonld")
        if not isinstance(payload, dict) or not isinstance(raw_pred, dict):
            items.append(
                {
                    "entity_id": eid,
                    "has_parsed_jsonld": False,
                    "initially_conforms_e02": False,
                    "generic_conforms": False,
                    "legacy_conforms": False,
                }
            )
            continue

        rec = Record(
            entity_id=eid,
            source="wdc",
            schema_fingerprint="archived_v3",
            target_class="Product",
            shape_id="product",
            payload=payload,
            day=0,
            phase=0,
        )
        v0 = validator.validate(raw_pred, "product")
        if not v0.conforms:
            initially_fail += 1

        rep_gen = repair(rec, raw_pred, v0, validator, max_rounds=3)
        leg_doc = tier1_heuristic_repair(payload, raw_pred, expected_type="Product")
        leg_conforms = (
            validator.validate(leg_doc, "product").conforms if leg_doc is not None else False
        )

        g_add = _count_added_ungrounded(raw_pred, rep_gen.jsonld, payload)
        l_add = _count_added_ungrounded(raw_pred, leg_doc, payload)
        generic_ungrounded_added += g_add
        legacy_ungrounded_added += l_add

        if rep_gen.conforms:
            generic_ok += 1
        if leg_conforms:
            legacy_ok += 1
        for op in rep_gen.ops:
            ops_counter[op.split(":", 1)[0]] += 1

        items.append(
            {
                "entity_id": eid,
                "has_parsed_jsonld": True,
                "initially_conforms_e02": v0.conforms,
                "generic_conforms": rep_gen.conforms,
                "generic_ops": list(rep_gen.ops),
                "generic_ungrounded_added": g_add,
                "legacy_conforms": leg_conforms,
                "legacy_ungrounded_added": l_add,
            }
        )

    parsed_rows = [it for it in items if it["has_parsed_jsonld"]]
    n_parsed = len(parsed_rows)
    return {
        "available": True,
        "path": str(archive_path),
        "n_rows": len(rows),
        "n_parsed_objects": n_parsed,
        "n_initially_failing_e02": initially_fail,
        "generic_conforms_count": generic_ok,
        "generic_conforms_rate": round(generic_ok / n_parsed, 6) if n_parsed else 0.0,
        "generic_ungrounded_values_added": generic_ungrounded_added,
        "generic_operator_counts": dict(ops_counter.most_common()),
        "legacy_conforms_count": legacy_ok,
        "legacy_conforms_rate": round(legacy_ok / n_parsed, 6) if n_parsed else 0.0,
        "legacy_ungrounded_values_added": legacy_ungrounded_added,
        "per_entity": items,
    }


def _evaluate_regime_signals(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    def _subset_report(sub: list[dict[str, Any]]) -> dict[str, Any]:
        f1s = [r["f1"] for r in sub]
        out: dict[str, Any] = {
            "n": len(sub),
            "grounding": _signal_stats([r["grounding"] for r in sub], f1s),
            "grounding_fuzzy": _signal_stats([r["grounding_fuzzy"] for r in sub], f1s),
            "coverage": _signal_stats([r["coverage"] for r in sub], f1s),
            "combined_grounding_coverage": _signal_stats(
                [0.5 * (r["grounding"] + r["coverage"]) for r in sub], f1s
            ),
        }
        meta_sub = [r for r in sub if r.get("metamorphic") is not None]
        if meta_sub:
            mf1s = [r["f1"] for r in meta_sub]
            out["metamorphic_mean"] = _signal_stats([r["metamorphic_mean"] for r in meta_sub], mf1s)
            for rel in ("key_permutation", "value_substitution", "parasite_field"):
                out[f"metamorphic_{rel}"] = _signal_stats(
                    [1.0 if r["metamorphic"][rel] else 0.0 for r in meta_sub], mf1s
                )
            out["combined_all_three"] = _signal_stats(
                [(r["grounding"] + r["coverage"] + r["metamorphic_mean"]) / 3.0 for r in meta_sub],
                mf1s,
            )
        return out

    valid_only = [r for r in rows if r["conforms"]]
    sources = sorted({r["source"] for r in rows})
    return {
        "all_entities": _subset_report(rows),
        "shacl_valid_only": _subset_report(valid_only),
        "by_source_all": {
            src: _subset_report([r for r in rows if r["source"] == src]) for src in sources
        },
        "by_source_shacl_valid": {
            src: _subset_report([r for r in valid_only if r["source"] == src]) for src in sources
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E08 & E09 pilot evaluation on SemStream-Pairs v1")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/built/semstream_pairs_v1"),
    )
    parser.add_argument(
        "--shapes-dir",
        type=Path,
        default=Path("shapes"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/pilot"),
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-input-tokens", type=int, default=768)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--metamorphic-n", type=int, default=100)
    parser.add_argument("--limit", type=int, default=0, help="If >0, take first N pilot records")
    parser.add_argument("--resume", action="store_true", help="Reuse cached GPU stage outputs")
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--archive-queue", type=Path, default=_default_archive_queue())
    args = parser.parse_args()

    set_global_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    pilot_rec_rows = read_jsonl(args.data_dir / "pilot_records.jsonl")
    if args.limit > 0:
        # Take balanced prefix across sources when limiting for dry-run
        by_src: dict[str, list[dict[str, Any]]] = {}
        for r in pilot_rec_rows:
            by_src.setdefault(str(r["source"]), []).append(r)
        per_src = max(1, args.limit // max(1, len(by_src)))
        selected: list[dict[str, Any]] = []
        for src in sorted(by_src):
            selected.extend(by_src[src][:per_src])
        pilot_rec_rows = selected[: args.limit]
    pilot_gold_rows = read_jsonl(args.data_dir / "pilot_gold.jsonl")
    gold_by_id = {r["entity_id"]: r["jsonld"] for r in pilot_gold_rows}
    records = [
        Record(
            entity_id=r["entity_id"],
            source=r["source"],
            schema_fingerprint=r["schema_fingerprint"],
            target_class=r["target_class"],
            shape_id=r["shape_id"],
            payload=r["payload"],
            day=int(r["day"]),
            phase=int(r["phase"]),
        )
        for r in pilot_rec_rows
    ]
    print(f"Loaded {len(records)} pilot records from {args.data_dir}", flush=True)

    # Select stratified subset for metamorphic checks (never reads gold or model outputs)
    meta_sample_dicts = stratified_human_sample(
        pilot_rec_rows,
        sample_size=min(args.metamorphic_n, len(pilot_rec_rows)),
        seed=args.seed,
    )
    meta_ids = {d["entity_id"] for d in meta_sample_dicts}
    meta_indices = [i for i, rec in enumerate(records) if rec.entity_id in meta_ids]
    meta_records = [records[i] for i in meta_indices]
    print(
        f"Selected {len(meta_records)} stratified pilot records for metamorphic evaluation",
        flush=True,
    )

    validator = ShaclValidator(
        shapes_dir=args.shapes_dir,
        context_path=args.shapes_dir / "context" / "schemaorg.jsonld",
    )

    # Part A of E09 (CPU-only archived failures) runs cleanly before loading GPU
    t_arch0 = time.perf_counter()
    archived_report = _evaluate_archived_tier3(args.archive_queue, validator)
    print(
        f"[E09 archived] rows={archived_report.get('n_rows')} "
        f"generic={archived_report.get('generic_conforms_count')}/"
        f"{archived_report.get('n_parsed_objects')} "
        f"legacy={archived_report.get('legacy_conforms_count')}/"
        f"{archived_report.get('n_parsed_objects')} "
        f"({time.perf_counter() - t_arch0:.1f}s)",
        flush=True,
    )

    # Load frozen 4-bit Phi-4-mini ONCE
    import torch

    model_name = "unsloth/Phi-4-mini-instruct-bnb-4bit"
    t_load0 = time.perf_counter()
    slm = LoadedSLM(
        model_name=model_name,
        load_in_4bit=True,
        max_input_tokens=args.max_input_tokens,
    )
    load_s = time.perf_counter() - t_load0
    print(f"Loaded {model_name} in {load_s:.1f}s", flush=True)

    free_dec = FreeDecoder(
        slm,
        shapes_dir=args.shapes_dir,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    llg_dec = ConstrainedDecoder(
        slm,
        shapes_dir=args.shapes_dir,
        backend_name="llguidance",
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )

    def _run_regime(name: str, dec: Any) -> tuple[list[dict[str, Any]], dict[str, Any], list[Any]]:
        from semstream.types import Generation

        base_cache = cache_dir / f"{name}_base.jsonl"
        meta_cache = cache_dir / f"{name}_meta.jsonl"

        if args.resume and base_cache.exists():
            cached_b = read_jsonl(base_cache)
            if len(cached_b) == len(records):
                gens = [
                    Generation(
                        jsonld=c["jsonld"],
                        raw_text=c["raw_text"],
                        parse_ok=bool(c["parse_ok"]),
                        truncated=bool(c["truncated"]),
                        output_tokens=int(c["output_tokens"]),
                        latency_ms=float(c["latency_ms"]),
                        decoder=str(c["decoder"]),
                        adapter_id=c.get("adapter_id"),
                    )
                    for c in cached_b
                ]
                gen_s = float(cached_b[0].get("_stage_seconds", 0.0)) if cached_b else 0.0
                print(f"[{name}] loaded {len(gens)} cached base generations", flush=True)
            else:
                gens = []
                gen_s = 0.0
        else:
            gens = []
            gen_s = 0.0

        if not gens:
            t0 = time.perf_counter()
            gens = dec.generate(records)
            gen_s = time.perf_counter() - t0
            write_jsonl_atomic(
                base_cache,
                [
                    {
                        "entity_id": rec.entity_id,
                        **dataclasses.asdict(g),
                        "_stage_seconds": round(gen_s, 3),
                    }
                    for rec, g in zip(records, gens)
                ],
            )
            print(
                f"[{name}] base decode {len(records)} records in {gen_s:.1f}s "
                f"({gen_s / len(records):.2f}s/ent) -> cached",
                flush=True,
            )

        # Batched metamorphic on stratified subset
        meta_by_id: dict[str, dict[str, bool]] = {}
        meta_s = 0.0
        if args.resume and meta_cache.exists():
            cached_m = read_jsonl(meta_cache)
            if len(cached_m) == len(meta_records):
                meta_by_id = {c["entity_id"]: c["metamorphic"] for c in cached_m}
                meta_s = float(cached_m[0].get("_stage_seconds", 0.0)) if cached_m else 0.0
                print(f"[{name}] loaded {len(meta_by_id)} cached metamorphic rows", flush=True)

        if not meta_by_id and meta_records:
            t_m0 = time.perf_counter()
            meta_res = metamorphic_batch(
                meta_records,
                dec,
                baselines=[gens[i].jsonld for i in meta_indices],
                seed=args.seed,
            )
            meta_s = time.perf_counter() - t_m0
            meta_by_id = {rec.entity_id: res for rec, res in zip(meta_records, meta_res)}
            write_jsonl_atomic(
                meta_cache,
                [
                    {
                        "entity_id": rec.entity_id,
                        "metamorphic": res,
                        "_stage_seconds": round(meta_s, 3),
                    }
                    for rec, res in zip(meta_records, meta_res)
                ],
            )
            print(
                f"[{name}] metamorphic ({len(meta_records)}x3) in {meta_s:.1f}s -> cached",
                flush=True,
            )

        rows_out: list[dict[str, Any]] = []
        pred_map: dict[str, Optional[dict[str, Any]]] = {}
        conf_map: dict[str, bool] = {}

        for rec, gen in zip(records, gens):
            gold_ld = gold_by_id[rec.entity_id]
            val_res = (
                validator.validate(gen.jsonld, rec.shape_id)
                if gen.parse_ok and gen.jsonld is not None
                else None
            )
            conforms = bool(val_res.conforms) if val_res is not None else False
            fid = fidelity(gen.jsonld, gold_ld)
            g_exact = grounding(rec, gen.jsonld, fuzzy_vc_fallback=False)
            g_fuzzy = grounding(rec, gen.jsonld, fuzzy_vc_fallback=True)
            cov = coverage(rec, gen.jsonld)
            m_dict = meta_by_id.get(rec.entity_id)
            m_mean = (
                sum(1.0 for v in m_dict.values() if v) / len(m_dict) if m_dict is not None else None
            )
            pred_map[rec.entity_id] = gen.jsonld
            conf_map[rec.entity_id] = conforms
            rows_out.append(
                {
                    "entity_id": rec.entity_id,
                    "source": rec.source,
                    "target_class": rec.target_class,
                    "shape_id": rec.shape_id,
                    "parse_ok": gen.parse_ok,
                    "truncated": gen.truncated,
                    "conforms": conforms,
                    "output_tokens": gen.output_tokens,
                    "latency_ms": round(gen.latency_ms, 2),
                    "precision": float(fid["precision"]),
                    "recall": float(fid["recall"]),
                    "f1": float(fid["f1"]),
                    "exact": bool(fid["exact"]),
                    "tp": int(fid["tp"]),
                    "pred_count": int(fid["pred_count"]),
                    "gold_count": int(fid["gold_count"]),
                    "grounding": round(g_exact, 6),
                    "grounding_fuzzy": round(g_fuzzy, 6),
                    "coverage": round(cov, 6),
                    "metamorphic": m_dict,
                    "metamorphic_mean": round(m_mean, 6) if m_mean is not None else None,
                    "jsonld": gen.jsonld,
                }
            )

        summary = {
            "base_decode_seconds": round(gen_s, 3),
            "metamorphic_seconds": round(meta_s, 3),
            "validity": summarize_validity(rows_out),
            "fidelity": aggregate_fidelity(rows_out),
            "gap": validity_fidelity_gap(rows_out),
            "downstream_kg_queries": evaluate_downstream_queries(pred_map, conf_map, gold_by_id),
            "signals": _evaluate_regime_signals(rows_out),
        }
        return rows_out, summary, gens

    torch.cuda.reset_peak_memory_stats()
    t_gpu0 = time.perf_counter()
    with GpuPowerSampler(interval_s=1.0) as power:
        free_rows, free_summary, free_gens = _run_regime("free", free_dec)
        llg_rows, llg_summary, _ = _run_regime("constrained_llguidance", llg_dec)

    gpu_wall_s = time.perf_counter() - t_gpu0
    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024**3))
    cost_stats = dataclasses.asdict(power.summary())
    print(
        f"GPU pass done in {gpu_wall_s:.1f}s | peak_vram_alloc={peak_vram_gb:.3f} GB | "
        f"peak_vram_nvml={cost_stats.get('peak_vram_gb')} GB | "
        f"energy={cost_stats.get('energy_joules')} J",
        flush=True,
    )

    # Save auditable per-entity pilot outputs
    write_jsonl_atomic(args.out_dir / "pilot_free_entities.jsonl", free_rows)
    write_jsonl_atomic(args.out_dir / "pilot_llguidance_entities.jsonl", llg_rows)

    # Save E08 mandatory deliverable
    e08_report = {
        "status": "exploratory_pilot",
        "dataset": str(args.data_dir),
        "model_id": model_name,
        "quantization": "nf4",
        "batch_size": args.batch_size,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "pilot_n": len(records),
        "metamorphic_n": len(meta_records),
        "seed": args.seed,
        "hardware_cost": {
            "model_load_seconds": round(load_s, 3),
            "gpu_wall_seconds": round(gpu_wall_s, 3),
            "peak_vram_gb": round(peak_vram_gb, 4),
            **cost_stats,
        },
        "regimes": {
            "free": free_summary,
            "constrained_llguidance": llg_summary,
        },
    }
    write_json_atomic(args.out_dir / "signals_vs_fidelity.json", e08_report)

    # Part B of E09: compare generic repair vs legacy tier1_heuristic on free-decoder pilot failures
    pilot_fail_rows: list[dict[str, Any]] = []
    repaired_all_rows: list[dict[str, Any]] = []
    repaired_pred_map: dict[str, Optional[dict[str, Any]]] = {}
    repaired_conf_map: dict[str, bool] = {}

    for rec, gen, frow in zip(records, free_gens, free_rows):
        gold_ld = gold_by_id[rec.entity_id]
        if frow["conforms"]:
            repaired_all_rows.append(frow)
            repaired_pred_map[rec.entity_id] = gen.jsonld
            repaired_conf_map[rec.entity_id] = True
            continue

        if not gen.parse_ok or gen.jsonld is None:
            repaired_all_rows.append(frow)
            repaired_pred_map[rec.entity_id] = None
            repaired_conf_map[rec.entity_id] = False
            pilot_fail_rows.append(
                {
                    "entity_id": rec.entity_id,
                    "source": rec.source,
                    "target_class": rec.target_class,
                    "parse_ok": False,
                    "f1_before": frow["f1"],
                    "grounding_before": frow["grounding"],
                    "generic_conforms": False,
                    "generic_f1_after": 0.0,
                    "generic_grounding_after": 0.0,
                    "generic_ungrounded_added": 0,
                    "legacy_applicable": rec.shape_id == "product",
                    "legacy_conforms": False,
                }
            )
            continue

        v0 = validator.validate(gen.jsonld, rec.shape_id)
        rep_gen = repair(rec, gen.jsonld, v0, validator, max_rounds=3)
        fid_after = fidelity(rep_gen.jsonld, gold_ld)
        g_after = grounding(rec, rep_gen.jsonld, fuzzy_vc_fallback=False)
        g_added = _count_added_ungrounded(gen.jsonld, rep_gen.jsonld, rec.payload)

        leg_conforms: Optional[bool] = None
        leg_f1: Optional[float] = None
        leg_g: Optional[float] = None
        leg_added: Optional[int] = None
        if rec.shape_id == "product":
            leg_doc = tier1_heuristic_repair(rec.payload, gen.jsonld, expected_type="Product")
            leg_conforms = (
                validator.validate(leg_doc, "product").conforms if leg_doc is not None else False
            )
            leg_f1 = float(fidelity(leg_doc, gold_ld)["f1"])
            leg_g = round(grounding(rec, leg_doc, fuzzy_vc_fallback=False), 6)
            leg_added = _count_added_ungrounded(gen.jsonld, leg_doc, rec.payload)

        pilot_fail_rows.append(
            {
                "entity_id": rec.entity_id,
                "source": rec.source,
                "target_class": rec.target_class,
                "parse_ok": True,
                "f1_before": frow["f1"],
                "grounding_before": frow["grounding"],
                "generic_conforms": rep_gen.conforms,
                "generic_ops": list(rep_gen.ops),
                "generic_f1_after": float(fid_after["f1"]),
                "generic_grounding_after": round(g_after, 6),
                "generic_ungrounded_added": g_added,
                "legacy_applicable": rec.shape_id == "product",
                "legacy_conforms": leg_conforms,
                "legacy_f1_after": leg_f1,
                "legacy_grounding_after": leg_g,
                "legacy_ungrounded_added": leg_added,
            }
        )

        # Materialize repaired output if it conforms, otherwise keep failed status
        mat_doc = rep_gen.jsonld if rep_gen.conforms else gen.jsonld
        mat_fid = fid_after if rep_gen.conforms else fidelity(gen.jsonld, gold_ld)
        repaired_pred_map[rec.entity_id] = mat_doc
        repaired_conf_map[rec.entity_id] = rep_gen.conforms
        repaired_all_rows.append(
            {
                **frow,
                "conforms": rep_gen.conforms,
                "precision": float(mat_fid["precision"]),
                "recall": float(mat_fid["recall"]),
                "f1": float(mat_fid["f1"]),
                "exact": bool(mat_fid["exact"]),
                "tp": int(mat_fid["tp"]),
                "pred_count": int(mat_fid["pred_count"]),
                "gold_count": int(mat_fid["gold_count"]),
            }
        )

    def _agg_fail_bucket(bucket: list[dict[str, Any]]) -> dict[str, Any]:
        parsed = [b for b in bucket if b["parse_ok"]]
        n_p = len(parsed)
        out: dict[str, Any] = {
            "n_total_failures": len(bucket),
            "n_parse_fail": len(bucket) - n_p,
            "n_shacl_fail_parsed": n_p,
            "generic_conforms_count": sum(1 for b in parsed if b["generic_conforms"]),
            "generic_recovery_rate_parsed": (
                round(sum(1 for b in parsed if b["generic_conforms"]) / n_p, 6) if n_p else None
            ),
            "generic_ungrounded_values_added": sum(b["generic_ungrounded_added"] for b in parsed),
            "mean_f1_before": (
                round(sum(b["f1_before"] for b in parsed) / n_p, 6) if n_p else None
            ),
            "mean_f1_after_generic": (
                round(sum(b["generic_f1_after"] for b in parsed) / n_p, 6) if n_p else None
            ),
            "mean_grounding_before": (
                round(sum(b["grounding_before"] for b in parsed) / n_p, 6) if n_p else None
            ),
            "mean_grounding_after_generic": (
                round(sum(b["generic_grounding_after"] for b in parsed) / n_p, 6) if n_p else None
            ),
        }
        leg_rows = [b for b in parsed if b["legacy_applicable"]]
        if leg_rows:
            n_l = len(leg_rows)
            out["legacy_product_only"] = {
                "n_applicable": n_l,
                "legacy_conforms_count": sum(1 for b in leg_rows if b["legacy_conforms"]),
                "legacy_recovery_rate": round(
                    sum(1 for b in leg_rows if b["legacy_conforms"]) / n_l, 6
                ),
                "legacy_ungrounded_values_added": sum(
                    b["legacy_ungrounded_added"] for b in leg_rows
                ),
                "mean_f1_after_legacy": round(sum(b["legacy_f1_after"] for b in leg_rows) / n_l, 6),
                "mean_grounding_after_legacy": round(
                    sum(b["legacy_grounding_after"] for b in leg_rows) / n_l, 6
                ),
            }
        return out

    sources = sorted({r.source for r in records})
    e09_report = {
        "status": "exploratory_pilot",
        "archived_tier3_queue": archived_report,
        "pilot_free_failures": {
            "overall": _agg_fail_bucket(pilot_fail_rows),
            "by_source": {
                src: _agg_fail_bucket([b for b in pilot_fail_rows if b["source"] == src])
                for src in sources
            },
            "per_entity_failures": pilot_fail_rows,
        },
        "pilot_end_to_end_comparison": {
            "free_raw": {
                "validity": free_summary["validity"],
                "fidelity": free_summary["fidelity"]["overall"],
                "gap": free_summary["gap"],
                "downstream_kg_queries": free_summary["downstream_kg_queries"],
            },
            "free_plus_generic_repair": {
                "validity": summarize_validity(repaired_all_rows),
                "fidelity": aggregate_fidelity(repaired_all_rows)["overall"],
                "gap": validity_fidelity_gap(repaired_all_rows),
                "downstream_kg_queries": evaluate_downstream_queries(
                    repaired_pred_map, repaired_conf_map, gold_by_id
                ),
            },
            "constrained_llguidance": {
                "validity": llg_summary["validity"],
                "fidelity": llg_summary["fidelity"]["overall"],
                "gap": llg_summary["gap"],
                "downstream_kg_queries": llg_summary["downstream_kg_queries"],
            },
        },
    }
    write_json_atomic(args.out_dir / "repair_comparison.json", e09_report)
    print(f"Saved E08 -> {args.out_dir / 'signals_vs_fidelity.json'}", flush=True)
    print(f"Saved E09 -> {args.out_dir / 'repair_comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
