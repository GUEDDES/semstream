"""Clean counterbalanced warm speed, F1, replay, and <6 GB VRAM check for E05 (exploratoire).

Resolves three diagnostics observed during `e05_benchmark_backends.py`:
  1. Counterbalanced warm timing & F1 at B=16 on 3 full batches (48 entities) across
     `free`, `llguidance` (whitespace_flexible=True + required-first property order),
     `lm_format_enforcer`, and `outlines`, eliminating order/cold-start distortion.
  2. Re-check of prototype pilot replay (n=32, legacy lov_rag prompt) with updated
     `llguidance` (whitespace_flexible=True + required-first property order).
  3. Peak VRAM audit across long-payload API shapes (DataCite/Zenodo/Lever) to verify
     a strict < 6.0 GB VRAM operating envelope.

Writes JSON report to `build/e05_warm_vram.json`.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jsonschema
import torch
from transformers import LogitsProcessorList, StoppingCriteriaList

from semstream.compile.shacl2schema import compile_shape
from semstream.generate.decode import (
    ConstrainedDecoder,
    FreeDecoder,
    LLGuidanceBatchProcessor,
    _LLGuidanceStop,
    extract_json_object,
)
from semstream.generate.model import LoadedSLM
from semstream.rdf.validate import ShaclValidator
from semstream.types import Record

DEFAULT_IMPL: Path | None = None
SHAPES_DIR = Path("shapes")
CONTEXT_PATH = SHAPES_DIR / "context" / "schemaorg.jsonld"
MODEL_NAME = "unsloth/Phi-4-mini-instruct-bnb-4bit"
OUT_PATH = Path("build/e05_warm_vram.json")


def _leaves(doc: Any, prefix: str = "") -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    if isinstance(doc, dict):
        for k, v in doc.items():
            if k == "@context":
                continue
            out |= _leaves(v, f"{prefix}{k}.")
    elif isinstance(doc, list):
        for v in doc:
            out |= _leaves(v, prefix)
    else:
        val = (
            f"{float(doc):.2f}"
            if isinstance(doc, (int, float)) and not isinstance(doc, bool)
            else str(doc).strip()
        )
        out.add((prefix.rstrip("."), val))
    return out


def _f1(pred: Any, gold: dict[str, Any]) -> float:
    p = _leaves(pred) if isinstance(pred, dict) else set()
    g = _leaves(gold)
    tp = len(p & g)
    prec = tp / len(p) if p else 0.0
    rec = tp / len(g) if g else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0


def _query_gpu() -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    ).strip()
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    return {
        "gpu_name": parts[0],
        "memory_total_mib": int(parts[1]),
        "memory_used_mib": int(parts[2]),
        "memory_free_mib": int(parts[3]),
        "temperature_c": int(parts[4]),
        "power_w": float(parts[5]),
    }


def _trim_payload(obj: Any, max_str: int = 240, max_list: int = 4) -> Any:
    if isinstance(obj, dict):
        return {
            k: _trim_payload(v, max_str, max_list)
            for k, v in obj.items()
            if v is not None and v != "" and v != []
        }
    if isinstance(obj, list):
        return [_trim_payload(x, max_str, max_list) for x in obj[:max_list]]
    if isinstance(obj, str) and len(obj) > max_str:
        return obj[:max_str]
    return obj


def _reset_vram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)


def main() -> None:
    env_impl = os.environ.get("NANOSEM_IMPL_DIR")
    impl = Path(env_impl) if env_impl else DEFAULT_IMPL
    if impl is None or not impl.exists():
        raise FileNotFoundError(
            "Set NANOSEM_IMPL_DIR to the optional legacy WDC prototype directory."
        )
    pre_gpu = _query_gpu()
    print("PRE-LOAD GPU:", json.dumps(pre_gpu), flush=True)

    raw_val = [
        json.loads(line)
        for line in (impl / "data/wdc/wdc_val_100.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    records_48 = [
        Record(
            entity_id=r["entity_id"],
            source="wdc",
            schema_fingerprint="wdc",
            target_class="Product",
            shape_id="product",
            payload=r["raw_payload"],
            day=1,
            phase=1,
        )
        for r in raw_val[:48]
    ]
    golds_48 = [r["ground_truth_jsonld"] for r in raw_val[:48]]
    warmup_16 = [
        Record(
            entity_id=r["entity_id"],
            source="wdc",
            schema_fingerprint="wdc",
            target_class="Product",
            shape_id="product",
            payload=r["raw_payload"],
            day=1,
            phase=1,
        )
        for r in raw_val[50:66]
    ]

    validator = ShaclValidator(SHAPES_DIR, CONTEXT_PATH)
    check_prod = jsonschema.Draft202012Validator(
        compile_shape("product", profile="check", shapes_dir=SHAPES_DIR)
    )
    t_load = time.perf_counter()
    slm = LoadedSLM(MODEL_NAME, load_in_4bit=True, max_input_tokens=1024)
    load_s = time.perf_counter() - t_load
    print(f"Loaded {MODEL_NAME} in {load_s:.2f}s", flush=True)

    decoders: dict[str, Any] = {
        "free": FreeDecoder(slm, shapes_dir=SHAPES_DIR, batch_size=16, max_new_tokens=320),
    }
    prep_times: dict[str, dict[str, float]] = {}
    for bname in ("llguidance", "lm_format_enforcer", "outlines"):
        d = ConstrainedDecoder(
            slm,
            shapes_dir=SHAPES_DIR,
            backend_name=bname,  # type: ignore[arg-type]
            batch_size=16,
            max_new_tokens=320,
        )
        d.prepare_shape("product")
        decoders[bname] = d
        prep_times[bname] = {
            "tokenizer_prep_seconds": round(d.tokenizer_prep_seconds, 3),
            "schema_prep_seconds": round(d.schema_prep_seconds["product"], 4),
        }

    # Warm-up (excluded from measured stats)
    _ = decoders["free"].generate(warmup_16)
    _ = decoders["llguidance"].generate(warmup_16[:4])
    _ = decoders["outlines"].generate(warmup_16[:4])
    _reset_vram()
    print("Warm-up complete. GPU:", json.dumps(_query_gpu()), flush=True)

    # Part A: 3 counterbalanced full B=16 batches (48 entities)
    print("=== PART A: Counterbalanced warm B=16 comparison (n=48) ===", flush=True)
    orders = [
        ("free", "llguidance", "lm_format_enforcer", "outlines"),
        ("llguidance", "outlines", "free", "lm_format_enforcer"),
        ("outlines", "lm_format_enforcer", "llguidance", "free"),
    ]
    batch_logs: list[dict[str, Any]] = []
    agg: dict[str, dict[str, Any]] = {
        k: {
            "wall_s": 0.0,
            "steps": 0,
            "tokens": 0,
            "n": 0,
            "parse_ok": 0,
            "truncated": 0,
            "check_ok": 0,
            "shacl_ok": 0,
            "f1_sum": 0.0,
            "peak_vram_gb": 0.0,
        }
        for k in ("free", "llguidance", "lm_format_enforcer", "outlines")
    }

    for b_idx, order in enumerate(orders):
        chunk = records_48[b_idx * 16 : (b_idx + 1) * 16]
        chunk_golds = golds_48[b_idx * 16 : (b_idx + 1) * 16]
        for pos, name in enumerate(order):
            _reset_vram()
            dec = decoders[name]
            gens = dec.generate(chunk)
            st = dec.last_batch_stats[0]
            peak_gb = round(torch.cuda.max_memory_allocated(0) / 1e9, 3)
            gpu_now = _query_gpu()
            parse_ok = sum(1 for g in gens if g.parse_ok)
            truncated = sum(1 for g in gens if g.truncated)
            check_ok = sum(
                1 for g in gens if g.parse_ok and g.jsonld and check_prod.is_valid(g.jsonld)
            )
            shacl_ok = sum(
                1
                for g in gens
                if g.parse_ok and g.jsonld and validator.validate(g.jsonld, "product").conforms
            )
            f1s = [_f1(g.jsonld, gd) for g, gd in zip(gens, chunk_golds)]
            entry = {
                "batch_idx": b_idx,
                "order_pos": pos,
                "backend": name,
                "batch_size": st["batch_size"],
                "in_len": st["input_tokens"],
                "decode_steps": st["decode_steps"],
                "total_output_tokens": st["total_output_tokens"],
                "wall_s": round(st["wall_s"], 3),
                "ms_per_step": round(1000.0 * st["wall_s"] / max(1, st["decode_steps"]), 2),
                "ms_per_token": round(1000.0 * st["wall_s"] / max(1, st["total_output_tokens"]), 2),
                "amortized_ms": round(1000.0 * st["wall_s"] / st["batch_size"], 1),
                "parse_ok": parse_ok,
                "truncated": truncated,
                "check_ok": check_ok,
                "shacl_ok": shacl_ok,
                "pv_f1_mean": round(sum(f1s) / len(f1s), 4),
                "peak_vram_gb": peak_gb,
                "nvidia_smi_used_mib": gpu_now["memory_used_mib"],
                "gpu_temp_c": gpu_now["temperature_c"],
                "gpu_power_w": gpu_now["power_w"],
            }
            batch_logs.append(entry)
            print("  warm_b16:", json.dumps(entry), flush=True)

            a = agg[name]
            a["wall_s"] += st["wall_s"]
            a["steps"] += st["decode_steps"]
            a["tokens"] += st["total_output_tokens"]
            a["n"] += st["batch_size"]
            a["parse_ok"] += parse_ok
            a["truncated"] += truncated
            a["check_ok"] += check_ok
            a["shacl_ok"] += shacl_ok
            a["f1_sum"] += sum(f1s)
            a["peak_vram_gb"] = max(a["peak_vram_gb"], peak_gb)

    summary_warm: dict[str, Any] = {}
    for name, a in agg.items():
        row: dict[str, Any] = {
            "n": a["n"],
            "wall_s_total": round(a["wall_s"], 3),
            "decode_steps_total": a["steps"],
            "total_output_tokens": a["tokens"],
            "output_tokens_mean": round(a["tokens"] / max(1, a["n"]), 2),
            "ms_per_step": round(1000.0 * a["wall_s"] / max(1, a["steps"]), 2),
            "ms_per_output_token": round(1000.0 * a["wall_s"] / max(1, a["tokens"]), 2),
            "amortized_ms_per_entity": round(1000.0 * a["wall_s"] / max(1, a["n"]), 1),
            "parse_ok": a["parse_ok"],
            "truncated": a["truncated"],
            "check_schema_valid": a["check_ok"],
            "shacl_valid_e02": a["shacl_ok"],
            "pv_f1_mean": round(a["f1_sum"] / max(1, a["n"]), 4),
            "peak_vram_gb": a["peak_vram_gb"],
        }
        if name in prep_times:
            row.update(prep_times[name])
        summary_warm[name] = row

    f_step = summary_warm["free"]["ms_per_step"]
    f_tok = summary_warm["free"]["ms_per_output_token"]
    f_ent = summary_warm["free"]["amortized_ms_per_entity"]
    for name in ("llguidance", "lm_format_enforcer", "outlines"):
        summary_warm[name]["ratio_ms_per_step"] = round(
            summary_warm[name]["ms_per_step"] / f_step, 3
        )
        summary_warm[name]["ratio_ms_per_token"] = round(
            summary_warm[name]["ms_per_output_token"] / f_tok, 3
        )
        summary_warm[name]["ratio_amortized_ms"] = round(
            summary_warm[name]["amortized_ms_per_entity"] / f_ent, 3
        )
    print("SUMMARY WARM B=16:", json.dumps(summary_warm, indent=2), flush=True)

    # Part B: Re-check prototype pilot replay (n=32) for updated llguidance
    print("=== PART B: Prototype replay with updated llguidance (n=32, B=16) ===", flush=True)
    replay_msgs = json.loads(Path("build/legacy_lov_rag_msgs_32.json").read_text(encoding="utf-8"))
    replay_recs = raw_val[:32]
    llg_dec = decoders["llguidance"]
    r_parse = 0
    r_shacl = 0
    r_exact = 0
    r_f1s: list[float] = []
    r_wall = 0.0
    r_steps = 0
    for start in (0, 16):
        _reset_vram()
        chunk_msgs = replay_msgs[start : start + 16]
        chunk_raw = replay_recs[start : start + 16]
        proc = LLGuidanceBatchProcessor(
            llg_dec._tok_state,
            llg_dec._compiled_artifact["product"],
            eos_token_id=slm.tokenizer.eos_token_id,
        )
        t0 = time.perf_counter()
        raws = slm.generate_batch(
            chunk_msgs,
            max_new_tokens=320,
            repetition_penalty=1.05,
            logits_processor=LogitsProcessorList([proc]),
            stopping_criteria=StoppingCriteriaList([_LLGuidanceStop(proc)]),
        )
        r_wall += time.perf_counter() - t0
        r_steps += raws[0].decode_steps if raws else 0
        for rec, raw in zip(chunk_raw, raws):
            obj, _ = extract_json_object(raw.raw_text)
            if obj is not None:
                r_parse += 1
                if validator.validate(obj, "product").conforms:
                    r_shacl += 1
                if _leaves(obj) == _leaves(rec["ground_truth_jsonld"]):
                    r_exact += 1
            r_f1s.append(_f1(obj, rec["ground_truth_jsonld"]))
    replay_llg_updated = {
        "n": 32,
        "parse_ok": r_parse,
        "shacl_valid_e02": r_shacl,
        "shacl_among_complete": f"{r_shacl}/{r_parse}",
        "exact_match": r_exact,
        "pv_f1_mean": round(sum(r_f1s) / 32.0, 4),
        "wall_s_total": round(r_wall, 3),
        "ms_per_step": round(1000.0 * r_wall / max(1, r_steps), 2),
        "amortized_ms_per_entity": round(1000.0 * r_wall / 32.0, 1),
    }
    print("  replay[llguidance_updated]:", json.dumps(replay_llg_updated), flush=True)

    # Part C: Strict <6 GB VRAM envelope audit across long-payload shapes (llguidance)
    print("=== PART C: <6 GB VRAM envelope audit (max_input_tokens=1024) ===", flush=True)
    vram_audit: dict[str, Any] = {}
    cache_map = {
        "dataset": ("data/raw/e03_freq/datacite_500.jsonl", "Dataset", "datacite"),
        "scholarly_article": ("data/raw/e03_freq/zenodo_500.jsonl", "ScholarlyArticle", "zenodo"),
        "job_posting": ("data/raw/e03_freq/lever_500.jsonl", "JobPosting", "lever"),
    }
    llg_b4 = ConstrainedDecoder(
        slm, shapes_dir=SHAPES_DIR, backend_name="llguidance", batch_size=4, max_new_tokens=320
    )
    for sid, (fpath, tcls, src) in cache_map.items():
        lines = Path(fpath).read_text(encoding="utf-8").splitlines()[:8]
        rows = [json.loads(line) for line in lines]
        recs = [
            Record(
                entity_id=str(r["id"]),
                source=src,
                schema_fingerprint=src,
                target_class=tcls,
                shape_id=sid,
                payload=_trim_payload(r["native"]),
                day=1,
                phase=1,
            )
            for r in rows
        ]
        shape_res: dict[str, Any] = {}
        for tag, dec in (("b4_len1024", llg_b4),):
            dec.prepare_shape(sid)
            _reset_vram()
            gens = dec.generate(recs)
            peak_gb = round(torch.cuda.max_memory_allocated(0) / 1e9, 3)
            gpu_now = _query_gpu()
            shacl_ok = sum(
                1
                for g in gens
                if g.parse_ok and g.jsonld and validator.validate(g.jsonld, sid).conforms
            )
            in_lens = [s["input_tokens"] for s in dec.last_batch_stats]
            wall_s = sum(s["wall_s"] for s in dec.last_batch_stats)
            shape_res[tag] = {
                "n": len(recs),
                "max_in_len": max(in_lens),
                "shacl_ok": shacl_ok,
                "parse_ok": sum(1 for g in gens if g.parse_ok),
                "wall_s": round(wall_s, 3),
                "amortized_ms": round(1000.0 * wall_s / len(recs), 1),
                "peak_vram_allocated_gb": peak_gb,
                "nvidia_smi_used_mib": gpu_now["memory_used_mib"],
                "under_6gb": peak_gb < 6.0,
            }
            print(f"  vram[{sid}][{tag}]:", json.dumps(shape_res[tag]), flush=True)
        vram_audit[sid] = shape_res

    report = {
        "status": "exploratoire",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "pre_load_gpu": pre_gpu,
        "model_load_seconds": round(load_s, 2),
        "warm_b16_summary_n48": summary_warm,
        "warm_b16_batches": batch_logs,
        "replay_llguidance_updated_n32": replay_llg_updated,
        "vram_envelope_audit": vram_audit,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
