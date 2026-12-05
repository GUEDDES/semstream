"""E05 comprehensive GPU benchmark and acceptance verification script (exploratoire).

Executes on Phi-4-mini 4-bit (single GPU job under 6 GB VRAM):
  1. Backend comparison on 50 entities (free vs llguidance vs lm_format_enforcer vs outlines)
     at batch_size=16 (after a representative batch-16 warm-up), measuring mask prep time,
     ms/step, ms/token, ratio vs free, check-schema validity, E02 SHACL conformance, truncation.
  2. Multi-class E02 SHACL conformance across all 4 shapes (product, dataset, scholarly_article,
     job_posting) using the winning backend (llguidance).
  3. Determinism check: two identical runs of free and constrained produce identical SHA-256 hashes.
  4. Batch-size invariance check: batch_size=1 vs batch_size=16 on all 50 entities for both
     FreeDecoder and winning ConstrainedDecoder.
  5. Prototype pilot replay: replay pilot_batched.py (n=32, max_new_tokens=320, batch_size=16,
     repetition_penalty=1.05, legacy lov_rag prompt) and compare against
     suite_nanosem/prototypes/out/pilot_batched_n32_t320_b16.json.

Outputs JSON report to `build/e05_benchmark.json`.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jsonschema
import torch

from semstream.compile.shacl2schema import compile_shape
from semstream.generate.decode import (
    ConstrainedDecoder,
    FreeDecoder,
    LLGuidanceBatchProcessor,
    _BatchJSONStop,
    _LLGuidanceStop,
    extract_json_object,
)
from semstream.generate.model import LoadedSLM
from semstream.io.hashing import sha256_json
from semstream.rdf.validate import ShaclValidator
from semstream.types import Generation, Record

DEFAULT_IMPL = Path(
    "C:/Users/youss/OneDrive - Ministere de l'Enseignement Superieur et de la Recherche "
    "Scientifique/Article 2627/article web semantique/nano-sem-impl"
)
SHAPES_DIR = Path("shapes")
CONTEXT_PATH = SHAPES_DIR / "context" / "schemaorg.jsonld"
MODEL_NAME = "unsloth/Phi-4-mini-instruct-bnb-4bit"
OUT_PATH = Path("build/e05_benchmark.json")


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


def _prf(pred: Any, gold: dict[str, Any]) -> tuple[float, float, float]:
    p = _leaves(pred) if isinstance(pred, dict) else set()
    g = _leaves(gold)
    tp = len(p & g)
    prec = tp / len(p) if p else 0.0
    rec = tp / len(g) if g else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1


def _query_gpu() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,temperature.gpu",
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
        }
    except Exception as exc:
        return {"error": str(exc)}


def _summarize_gens(
    name: str,
    gens: list[Generation],
    batch_stats: list[dict[str, Any]],
    golds: list[dict[str, Any]],
    validator: ShaclValidator,
    check_val: jsonschema.Draft202012Validator,
    shape_id: str,
) -> dict[str, Any]:
    n = len(gens)
    parse_ok = sum(1 for g in gens if g.parse_ok)
    truncated = sum(1 for g in gens if g.truncated)
    check_valid = 0
    shacl_valid = 0
    shacl_fail_complete: list[dict[str, Any]] = []
    exact = 0
    f1s: list[float] = []

    for idx, (g, gold) in enumerate(zip(gens, golds)):
        if g.parse_ok and g.jsonld is not None:
            c_ok = bool(check_val.is_valid(g.jsonld))
            s_res = validator.validate(g.jsonld, shape_id)
            if c_ok:
                check_valid += 1
            if s_res.conforms:
                shacl_valid += 1
            else:
                shacl_fail_complete.append(
                    {
                        "idx": idx,
                        "check_ok": c_ok,
                        "violations": [(v.component, v.path, v.message) for v in s_res.violations],
                    }
                )
            if _leaves(g.jsonld) == _leaves(gold):
                exact += 1
        _, _, f1 = _prf(g.jsonld, gold)
        f1s.append(f1)

    wall_s = sum(b["wall_s"] for b in batch_stats)
    steps_tot = sum(b["decode_steps"] for b in batch_stats)
    toks_tot = sum(g.output_tokens for g in gens)

    # Full-batch stats (exclude tail batch of size 2 for clean B=16 step comparison)
    full_bs = [b for b in batch_stats if b["batch_size"] == 16]
    full_wall = sum(b["wall_s"] for b in full_bs)
    full_steps = sum(b["decode_steps"] for b in full_bs)
    full_ent = sum(b["batch_size"] for b in full_bs)

    return {
        "name": name,
        "n": n,
        "parse_ok": parse_ok,
        "truncated": truncated,
        "check_schema_valid": check_valid,
        "shacl_valid_e02": shacl_valid,
        "shacl_valid_among_complete": f"{shacl_valid}/{parse_ok}",
        "complete_nonconforming_count": len(shacl_fail_complete),
        "complete_nonconforming_samples": shacl_fail_complete[:3],
        "exact_match": exact,
        "valid_but_not_exact": sum(
            1
            for g, gold in zip(gens, golds)
            if g.parse_ok
            and g.jsonld is not None
            and validator.validate(g.jsonld, shape_id).conforms
            and _leaves(g.jsonld) != _leaves(gold)
        ),
        "pv_f1_mean": round(sum(f1s) / max(1, n), 4),
        "total_output_tokens": toks_tot,
        "output_tokens_mean": round(toks_tot / max(1, n), 2),
        "wall_s_total": round(wall_s, 3),
        "amortized_ms_per_entity": round(1000.0 * wall_s / max(1, n), 1),
        "decode_steps_total": steps_tot,
        "ms_per_step_all": round(1000.0 * wall_s / max(1, steps_tot), 2),
        "ms_per_output_token": round(1000.0 * wall_s / max(1, toks_tot), 2),
        "full_b16_ms_per_step": (
            round(1000.0 * full_wall / max(1, full_steps), 2) if full_bs else None
        ),
        "full_b16_amortized_ms": (
            round(1000.0 * full_wall / max(1, full_ent), 1) if full_bs else None
        ),
        "outputs_sha256": sha256_json(
            [
                {"raw_text": g.raw_text, "jsonld": g.jsonld, "tokens": g.output_tokens}
                for g in gens
            ]
        ),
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


def main() -> None:
    impl = Path(os.environ.get("NANOSEM_IMPL_DIR", str(DEFAULT_IMPL)))
    pre_gpu = _query_gpu()
    print("PRE-LOAD GPU:", json.dumps(pre_gpu), flush=True)

    raw_val = [
        json.loads(line)
        for line in (impl / "data/wdc/wdc_val_100.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    records_50 = [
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
        for r in raw_val[:50]
    ]
    golds_50 = [r["ground_truth_jsonld"] for r in raw_val[:50]]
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
    slm = LoadedSLM(MODEL_NAME, load_in_4bit=True, max_input_tokens=1536)
    load_s = time.perf_counter() - t_load
    print(f"Loaded {MODEL_NAME} in {load_s:.2f}s", flush=True)

    # Load existing partial checkpoint if resuming after an interruption
    state: dict[str, Any] = {}
    if OUT_PATH.exists():
        try:
            state = json.loads(OUT_PATH.read_text(encoding="utf-8"))
            print(f"Loaded partial checkpoint keys: {sorted(state.keys())}", flush=True)
        except Exception:
            state = {}

    def _save_state() -> None:
        state["status"] = "exploratoire"
        state["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        state["model"] = MODEL_NAME
        state["pre_load_gpu"] = pre_gpu
        state["model_load_seconds"] = round(load_s, 2)
        state["peak_vram_allocated_gb"] = round(torch.cuda.max_memory_allocated(0) / 1e9, 3)
        state["current_gpu"] = _query_gpu()
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(
            json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    # Representative batch-16 warm-up (excluded from measured stats)
    free_b16 = FreeDecoder(slm, shapes_dir=SHAPES_DIR, batch_size=16, max_new_tokens=320)
    _ = free_b16.generate(warmup_16)
    print("Warm-up batch-16 complete. GPU:", json.dumps(_query_gpu()), flush=True)

    # --- PART 1: 50-entity backend comparison at batch_size=16 ---
    print("=== PART 1: Backend comparison (n=50, batch_size=16) ===", flush=True)
    free_gens_50 = free_b16.generate(records_50)
    free_sum = _summarize_gens(
        "free", free_gens_50, free_b16.last_batch_stats, golds_50, validator, check_prod, "product"
    )
    print("free:", json.dumps(free_sum), "GPU:", json.dumps(_query_gpu()), flush=True)

    backends_summary: dict[str, Any] = {"free": free_sum}
    decoders: dict[str, ConstrainedDecoder] = {}
    constrained_gens_50: dict[str, list[Generation]] = {}

    for bname in ("llguidance", "lm_format_enforcer", "outlines"):
        try:
            dec = ConstrainedDecoder(
                slm,
                shapes_dir=SHAPES_DIR,
                backend_name=bname,  # type: ignore[arg-type]
                batch_size=16,
                max_new_tokens=320,
            )
            dec.prepare_shape("product")
            gens = dec.generate(records_50)
            s = _summarize_gens(
                bname, gens, dec.last_batch_stats, golds_50, validator, check_prod, "product"
            )
            s["tokenizer_prep_seconds"] = round(dec.tokenizer_prep_seconds, 3)
            s["schema_prep_seconds"] = round(dec.schema_prep_seconds["product"], 4)
            s["ratio_ms_per_step_all"] = round(
                s["ms_per_step_all"] / free_sum["ms_per_step_all"], 3
            )
            s["ratio_full_b16_ms_per_step"] = (
                round(s["full_b16_ms_per_step"] / free_sum["full_b16_ms_per_step"], 3)
                if s["full_b16_ms_per_step"] and free_sum["full_b16_ms_per_step"]
                else None
            )
            s["ratio_ms_per_token"] = round(
                s["ms_per_output_token"] / free_sum["ms_per_output_token"], 3
            )
            s["ratio_amortized_ms"] = round(
                s["amortized_ms_per_entity"] / free_sum["amortized_ms_per_entity"], 3
            )
            backends_summary[bname] = s
            decoders[bname] = dec
            constrained_gens_50[bname] = gens
            print(f"{bname}:", json.dumps(s), "GPU:", json.dumps(_query_gpu()), flush=True)
        except Exception as exc:
            backends_summary[bname] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"{bname} ERROR:", backends_summary[bname], flush=True)

    state["part1_backends_n50_b16"] = backends_summary
    _save_state()

    # --- PART 2: Multi-class conformance on all 4 shapes (llguidance, 8 real payloads each) ---
    print("=== PART 2: Multi-class SHACL conformance (llguidance) ===", flush=True)
    llg_dec = decoders["llguidance"]
    multiclass_res: dict[str, Any] = {}
    cache_map = {
        "dataset": ("data/raw/e03_freq/datacite_500.jsonl", "Dataset", "datacite"),
        "scholarly_article": ("data/raw/e03_freq/zenodo_500.jsonl", "ScholarlyArticle", "zenodo"),
        "job_posting": ("data/raw/e03_freq/lever_500.jsonl", "JobPosting", "lever"),
    }
    for sid, (fpath, tcls, src) in cache_map.items():
        p = Path(fpath)
        if not p.exists():
            multiclass_res[sid] = {"skipped": f"{fpath} not present"}
            continue
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()[:8]]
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
        llg_dec.prepare_shape(sid)
        gens = llg_dec.generate(recs)
        chk = jsonschema.Draft202012Validator(
            compile_shape(sid, profile="check", shapes_dir=SHAPES_DIR)
        )
        parse_ok = sum(1 for g in gens if g.parse_ok)
        truncated = sum(1 for g in gens if g.truncated)
        chk_ok = sum(1 for g in gens if g.parse_ok and g.jsonld and chk.is_valid(g.jsonld))
        shacl_ok = sum(
            1
            for g in gens
            if g.parse_ok and g.jsonld and validator.validate(g.jsonld, sid).conforms
        )
        multiclass_res[sid] = {
            "n": len(recs),
            "schema_prep_seconds": round(llg_dec.schema_prep_seconds[sid], 4),
            "parse_ok": parse_ok,
            "truncated": truncated,
            "check_valid": chk_ok,
            "shacl_valid_e02": shacl_ok,
            "shacl_among_complete": f"{shacl_ok}/{parse_ok}",
        }
        print(f"  multiclass[{sid}]:", json.dumps(multiclass_res[sid]), flush=True)
    state["part2_multiclass_llguidance"] = multiclass_res
    _save_state()

    # --- PART 3: Determinism check (two identical runs on first 16 entities) ---
    print("=== PART 3: Determinism check (n=16, batch_size=16) ===", flush=True)
    recs_16 = records_50[:16]
    f_run1 = free_b16.generate(recs_16)
    f_run2 = free_b16.generate(recs_16)
    c_run1 = llg_dec.generate(recs_16)
    c_run2 = llg_dec.generate(recs_16)
    det_report = {
        "free_hash_1": sha256_json([g.raw_text for g in f_run1]),
        "free_hash_2": sha256_json([g.raw_text for g in f_run2]),
        "free_identical": [g.raw_text for g in f_run1] == [g.raw_text for g in f_run2],
        "llg_hash_1": sha256_json([g.raw_text for g in c_run1]),
        "llg_hash_2": sha256_json([g.raw_text for g in c_run2]),
        "llg_identical": [g.raw_text for g in c_run1] == [g.raw_text for g in c_run2],
    }
    print("determinism:", json.dumps(det_report), flush=True)
    state["part3_determinism_n16"] = det_report
    _save_state()

    # --- PART 4: Batch-size invariance (B=1 vs B=16 on all 50 entities) ---
    print("=== PART 4: Batch-size invariance (B=1 vs B=16, n=50) ===", flush=True)
    free_b1 = FreeDecoder(slm, shapes_dir=SHAPES_DIR, batch_size=1, max_new_tokens=320)
    free_gens_b1 = free_b1.generate(records_50)
    free_b1_sum = _summarize_gens(
        "free_b1",
        free_gens_b1,
        free_b1.last_batch_stats,
        golds_50,
        validator,
        check_prod,
        "product",
    )
    llg_b1 = ConstrainedDecoder(
        slm, shapes_dir=SHAPES_DIR, backend_name="llguidance", batch_size=1, max_new_tokens=320
    )
    llg_b1.prepare_shape("product")
    llg_gens_b1 = llg_b1.generate(records_50)
    llg_b1_sum = _summarize_gens(
        "llguidance_b1",
        llg_gens_b1,
        llg_b1.last_batch_stats,
        golds_50,
        validator,
        check_prod,
        "product",
    )

    llg_gens_b16 = constrained_gens_50["llguidance"]
    inv_report = {
        "n": 50,
        "free_exact_text_matches": sum(
            a.raw_text == b.raw_text for a, b in zip(free_gens_b1, free_gens_50)
        ),
        "free_exact_json_matches": sum(
            a.jsonld == b.jsonld for a, b in zip(free_gens_b1, free_gens_50)
        ),
        "llg_exact_text_matches": sum(
            a.raw_text == b.raw_text for a, b in zip(llg_gens_b1, llg_gens_b16)
        ),
        "llg_exact_json_matches": sum(
            a.jsonld == b.jsonld for a, b in zip(llg_gens_b1, llg_gens_b16)
        ),
        "free_b1_ms_per_token": free_b1_sum["ms_per_output_token"],
        "llg_b1_ms_per_token": llg_b1_sum["ms_per_output_token"],
        "llg_b1_ratio_ms_per_token": round(
            llg_b1_sum["ms_per_output_token"] / free_b1_sum["ms_per_output_token"], 3
        ),
        "free_b1_shacl": free_b1_sum["shacl_valid_e02"],
        "llg_b1_shacl": llg_b1_sum["shacl_valid_e02"],
        "free_b1_f1": free_b1_sum["pv_f1_mean"],
        "llg_b1_f1": llg_b1_sum["pv_f1_mean"],
    }
    print("batch_invariance:", json.dumps(inv_report), flush=True)
    state["part4_batch_invariance_n50"] = inv_report
    _save_state()

    # --- PART 5: Prototype pilot replay (n=32, B=16, max_new=320, rep_pen=1.05, legacy prompt) ---
    print("=== PART 5: Prototype pilot replay (n=32, B=16, legacy lov_rag prompt) ===", flush=True)
    replay_recs = raw_val[:32]
    replay_msgs_path = Path("build/legacy_lov_rag_msgs_32.json")
    replay_msgs = json.loads(replay_msgs_path.read_text(encoding="utf-8"))

    # Free replay + lm_format_enforcer replay + llguidance replay using LoadedSLM
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.integrations.transformers import (
        build_transformers_prefix_allowed_tokens_fn,
    )
    from transformers import LogitsProcessorList, StoppingCriteriaList

    decode_schema_prod = compile_shape("product", profile="decode", shapes_dir=SHAPES_DIR)
    lmfe_tok_data = decoders["lm_format_enforcer"]._tok_state
    llg_tok_data = llg_dec._tok_state
    llg_gram_prod = llg_dec._compiled_artifact["product"]

    replay_summary: dict[str, Any] = {}
    for arm_name in ("free", "lm_format_enforcer", "llguidance"):
        arm_objs: list[Any] = []
        arm_parse = 0
        arm_shacl = 0
        arm_exact = 0
        arm_f1s: list[float] = []
        for start in (0, 16):
            chunk_msgs = replay_msgs[start : start + 16]
            chunk_raw = replay_recs[start : start + 16]
            prompts = [slm.format_prompt(m) for m in chunk_msgs]
            enc = slm.tokenizer(
                prompts, return_tensors="pt", padding=True, truncation=True, max_length=1280
            )
            in_len = int(enc["input_ids"].shape[1])

            lp = None
            pfn = None
            sc = StoppingCriteriaList([_BatchJSONStop(slm.tokenizer, in_len, check_every=8)])
            if arm_name == "lm_format_enforcer":
                pfn = build_transformers_prefix_allowed_tokens_fn(
                    lmfe_tok_data, JsonSchemaParser(decode_schema_prod)
                )
            elif arm_name == "llguidance":
                proc = LLGuidanceBatchProcessor(
                    llg_tok_data, llg_gram_prod, eos_token_id=slm.tokenizer.eos_token_id
                )
                lp = LogitsProcessorList([proc])
                sc = StoppingCriteriaList([_LLGuidanceStop(proc)])

            raws = slm.generate_batch(
                chunk_msgs,
                max_new_tokens=320,
                repetition_penalty=1.05,
                logits_processor=lp,
                prefix_allowed_tokens_fn=pfn,
                stopping_criteria=sc,
            )
            for rec, raw in zip(chunk_raw, raws):
                obj, _ = extract_json_object(raw.raw_text)
                ok = obj is not None
                if ok:
                    arm_parse += 1
                    if validator.validate(obj, "product").conforms:
                        arm_shacl += 1
                    if _leaves(obj) == _leaves(rec["ground_truth_jsonld"]):
                        arm_exact += 1
                _, _, f1 = _prf(obj, rec["ground_truth_jsonld"])
                arm_f1s.append(f1)
                arm_objs.append(ok)

        replay_summary[arm_name] = {
            "n": 32,
            "parse_ok": arm_parse,
            "shacl_valid_e02": arm_shacl,
            "shacl_among_complete": f"{arm_shacl}/{arm_parse}",
            "exact_match": arm_exact,
            "pv_f1_mean": round(sum(arm_f1s) / 32.0, 4),
        }
        print(f"  replay[{arm_name}]:", json.dumps(replay_summary[arm_name]), flush=True)

    state["part5_prototype_pilot_replay_n32"] = replay_summary
    _save_state()
    print(f"Saved complete E05 benchmark report -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
