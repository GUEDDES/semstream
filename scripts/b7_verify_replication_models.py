"""Decision B7 verification: 4-bit NF4 load + llguidance E02 SHACL check under 6 GB VRAM."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from semstream.config import ModelConfig, load_yaml_config
from semstream.generate.decode import ConstrainedDecoder
from semstream.generate.model import LoadedSLM
from semstream.io.jsonl import read_jsonl
from semstream.rdf.validate import ShaclValidator
from semstream.types import Record


def _check_one(
    model_yaml: Path, test_recs: list[Record], validator: ShaclValidator
) -> dict[str, Any]:
    cfg = load_yaml_config(model_yaml, ModelConfig)
    torch.cuda.init()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    slm = LoadedSLM(
        model_name=cfg.hf_name,
        load_in_4bit=cfg.load_in_4bit,
        max_input_tokens=cfg.max_input_tokens,
    )
    load_s = time.perf_counter() - t0
    dec = ConstrainedDecoder(
        slm,
        shapes_dir=Path("shapes"),
        backend_name="llguidance",
        max_new_tokens=220,
        batch_size=2,
    )
    t1 = time.perf_counter()
    gens = dec.generate(test_recs)
    gen_s = time.perf_counter() - t1
    peak_gb = float(torch.cuda.max_memory_allocated(0) / (1024**3))

    checks = []
    conforms_n = 0
    for rec, gen in zip(test_recs, gens):
        ok = False
        if gen.parse_ok and isinstance(gen.jsonld, dict):
            ok = validator.validate(gen.jsonld, rec.shape_id).conforms
        if ok:
            conforms_n += 1
        checks.append(
            {
                "entity_id": rec.entity_id,
                "shape_id": rec.shape_id,
                "parse_ok": gen.parse_ok,
                "truncated": gen.truncated,
                "conforms_e02": ok,
                "output_tokens": gen.output_tokens,
            }
        )

    slm.unload()
    return {
        "model_id": cfg.model_id,
        "hf_name": cfg.hf_name,
        "license": cfg.license,
        "load_seconds": round(load_s, 2),
        "gen_seconds": round(gen_s, 2),
        "peak_vram_alloc_gb": round(peak_gb, 4),
        "under_6gb": peak_gb < 6.0,
        "conforms_count": conforms_n,
        "total_tested": len(test_recs),
        "checks": checks,
    }


def main() -> None:
    pilot = read_jsonl(Path("data/built/semstream_pairs_v1/pilot_records.jsonl"))
    by_shape: dict[str, Record] = {}
    for r in pilot:
        sid = r["shape_id"]
        if sid not in by_shape:
            by_shape[sid] = Record(
                entity_id=r["entity_id"],
                source=r["source"],
                schema_fingerprint=r["schema_fingerprint"],
                target_class=r["target_class"],
                shape_id=sid,
                payload=r["payload"],
                day=1,
                phase=1,
            )
    test_recs = [by_shape[s] for s in ("product", "dataset", "scholarly_article", "job_posting")]
    validator = ShaclValidator(Path("shapes"), Path("shapes/context/schemaorg.jsonld"))

    results: list[dict[str, Any]] = []
    for myaml in (
        Path("configs/models/smollm2-1.7b.yaml"),
        Path("configs/models/qwen25-3b.yaml"),
    ):
        print(f"=== Verifying replication model {myaml.name} ===", flush=True)
        res = _check_one(myaml, test_recs, validator)
        print(
            f"  {res['model_id']}: peak_vram={res['peak_vram_alloc_gb']} GB "
            f"conforms={res['conforms_count']}/{res['total_tested']} load={res['load_seconds']}s",
            flush=True,
        )
        results.append(res)

    out_p = Path("results/pilot/b7_replication_models_check.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"models": results}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
