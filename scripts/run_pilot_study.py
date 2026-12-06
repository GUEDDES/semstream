"""Overnight real-GPU end-to-end Pilot Study runner (E11 + E13 + E19).

Executes all local arms on `SemStream-Pairs v1` pilot (`300` entities, `7` days, seed `11`,
`phi4-mini`, single GPU strictly < 6 GB VRAM) in priority order with automatic per-day
resume, runs offline `semstream eval` after every arm, evaluates B-map on the 5 WDC
schemas, audits A2's saved candidate adapters with offline `GoldGate`, computes the real
measured compute budget for `confirmatory_v1`, and builds pilot tables/figures/numbers.tex.

Strictly exploratory (`pilot_v1`); NEVER touches `results/confirmatory/`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from semstream.config import ArmConfig, ModelConfig, StudyConfig, load_yaml_config
from semstream.eval.fidelity import aggregate_fidelity, fidelity
from semstream.eval.runner import evaluate_run_dir
from semstream.eval.validity import summarize_validity
from semstream.generate.decode import FreeDecoder
from semstream.generate.model import LoadedSLM
from semstream.io.jsonl import read_jsonl
from semstream.learn.gate import evaluate_candidates_offline_gold
from semstream.mapping.execute import execute_mapping
from semstream.mapping.synthesize import MappingSynthesizer
from semstream.rdf.validate import ShaclValidator
from semstream.report.tables import build_full_report
from semstream.report.verify_claims import verify_paper_claims
from semstream.runner.stream_runner import run_stream
from semstream.types import Record


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _eval_bmap_on_wdc_5schemas(
    dataset_dir: Path,
    shapes_dir: Path,
    model_cfg: ModelConfig,
    out_path: Path,
) -> dict[str, Any]:
    """E13 acceptance: report B-map results across the top 5 WDC Product payload schemas."""
    if out_path.exists():
        return dict(json.loads(out_path.read_text(encoding="utf-8")))

    pilot_recs = read_jsonl(dataset_dir / "pilot_records.jsonl")
    pilot_gold = {g["entity_id"]: g["jsonld"] for g in read_jsonl(dataset_dir / "pilot_gold.jsonl")}
    val_recs = read_jsonl(dataset_dir / "val_records.jsonl")
    val_gold = {g["entity_id"]: g["jsonld"] for g in read_jsonl(dataset_dir / "val_gold.jsonl")}

    all_wdc = [r for r in pilot_recs + val_recs if r["source"] == "wdc"]
    all_gold = {**pilot_gold, **val_gold}

    by_fp: dict[str, list[Record]] = defaultdict(list)
    for r in all_wdc:
        by_fp[r["schema_fingerprint"]].append(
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
        )
    top5 = sorted(by_fp.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:5]

    validator = ShaclValidator(shapes_dir, shapes_dir / "context" / "schemaorg.jsonld")
    slm = LoadedSLM(
        model_name=model_cfg.hf_name,
        load_in_4bit=model_cfg.load_in_4bit,
        max_input_tokens=model_cfg.max_input_tokens,
    )
    synth = MappingSynthesizer(validator, shapes_dir=shapes_dir, backend=slm, max_attempts=3)

    per_schema: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    for idx, (fp, recs) in enumerate(top5, 1):
        outcome = synth.get_or_synthesize(recs[:5])
        sc_rows: list[dict[str, Any]] = []
        for rec in recs:
            doc = execute_mapping(outcome.spec, rec.payload, shapes_dir=shapes_dir)
            vres = validator.validate(doc, rec.shape_id)
            fid = fidelity(doc, all_gold[rec.entity_id])
            row = {
                "entity_id": rec.entity_id,
                "source": rec.source,
                "target_class": rec.target_class,
                "parse_ok": True,
                "truncated": False,
                "conforms": vres.conforms,
                **fid,
            }
            sc_rows.append(row)
            all_rows.append(row)
        per_schema.append(
            {
                "schema_rank": idx,
                "schema_fingerprint": fp,
                "n_entities": len(recs),
                "sample_keys": sorted(recs[0].payload.keys()),
                "synthesis_attempts": outcome.attempts,
                "synthesis_seconds": outcome.synthesis_seconds,
                "n_rules": len(outcome.spec.rules),
                "validity_rate": summarize_validity(sc_rows)["validity_rate"],
                "macro_f1": aggregate_fidelity(sc_rows)["overall"]["macro_f1"],
                "micro_f1": aggregate_fidelity(sc_rows)["overall"]["micro_f1"],
            }
        )

    slm.unload()
    report = {
        "status": "exploratory_pilot",
        "n_schemas": len(per_schema),
        "n_entities_total": len(all_rows),
        "overall_validity": summarize_validity(all_rows),
        "overall_fidelity": aggregate_fidelity(all_rows)["overall"],
        "per_schema": per_schema,
    }
    _write_json(out_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full local E11/E13 pilot study on GPU.")
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["BRULES", "BMAP", "A0", "A1", "A2", "A6", "A5", "A4", "A2G"],
        help="Ordered list of local pilot arms (A3 requires external teacher API key).",
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--gate-metamorphic-n", type=int, default=10)
    args = parser.parse_args()

    configs_dir = Path("configs")
    dataset_dir = Path("data/built/semstream_pairs_v1")
    shapes_dir = Path("shapes")
    results_root = Path("results")

    study_cfg = load_yaml_config(configs_dir / "study" / "pilot.yaml", StudyConfig)
    model_cfg = load_yaml_config(
        configs_dir / "models" / f"{study_cfg.primary_model}.yaml", ModelConfig
    )

    t_all0 = time.perf_counter()
    arm_timings: dict[str, dict[str, Any]] = {}

    # 1. Run each requested local arm sequentially on single GPU (< 6 GB VRAM)
    for aid in args.arms:
        arm_cfg = load_yaml_config(configs_dir / "arms" / f"{aid.lower()}.yaml", ArmConfig)
        out_dir = (
            results_root
            / study_cfg.study_id
            / model_cfg.model_id
            / arm_cfg.arm_id
            / f"seed_{args.seed}"
        )
        print(f"\n=== [PILOT] Running {aid} (seed={args.seed}) -> {out_dir} ===", flush=True)
        t0 = time.perf_counter()
        res = run_stream(
            study_cfg,
            arm_cfg,
            model_cfg,
            args.seed,
            out_dir,
            dataset_dir=dataset_dir,
            shapes_dir=shapes_dir,
            split="pilot",
            pilot_days=7,
            isolated_qlora=True,
            gate_metamorphic_n=args.gate_metamorphic_n,
            enforce_prereg=False,
        )
        wall = time.perf_counter() - t0

        # Offline evaluation immediately after arm finishes
        ev = evaluate_run_dir(
            out_dir,
            gold_path=dataset_dir / "pilot_gold.jsonl",
            records_path=dataset_dir / "pilot_records.jsonl",
            shapes_dir=shapes_dir,
        )
        cost = json.loads((out_dir / "cost.json").read_text(encoding="utf-8"))
        fp = ev["first_pass"]
        mat = ev["materialized"]
        arm_timings[aid] = {
            "status": res.get("status"),
            "wall_seconds": round(float(cost.get("wall_seconds", wall)), 2),
            "peak_vram_gb": cost.get("peak_vram_gb"),
            "energy_wh": cost.get("energy_wh"),
            "first_pass_validity": fp["validity"]["validity_rate"],
            "first_pass_macro_f1": fp["fidelity"]["overall"]["macro_f1"],
            "first_pass_gap_over_valid": fp["gap"]["gap_over_valid"],
            "first_pass_kg_f1": fp["downstream_kg_queries"]["macro_f1"],
            "materialized_validity": mat["validity"]["validity_rate"],
            "materialized_macro_f1": mat["fidelity"]["overall"]["macro_f1"],
        }
        print(
            f"  [{aid}] DONE in {arm_timings[aid]['wall_seconds']}s | "
            f"fp_valid={fp['validity']['validity_rate']:.4f} "
            f"fp_f1={fp['fidelity']['overall']['macro_f1']:.4f} "
            f"mat_f1={mat['fidelity']['overall']['macro_f1']:.4f} "
            f"kg_f1={fp['downstream_kg_queries']['macro_f1']:.4f}",
            flush=True,
        )

    # 2. E13 WDC 5-schema B-map evaluation
    print("\n=== [E13] Evaluating B-map on top 5 WDC Product schemas ===", flush=True)
    wdc_bmap = _eval_bmap_on_wdc_5schemas(
        dataset_dir,
        shapes_dir,
        model_cfg,
        results_root / "pilot" / "bmap_wdc_5schemas.json",
    )
    print(
        f"  [E13 WDC 5-schemas] n={wdc_bmap['n_entities_total']} "
        f"valid={wdc_bmap['overall_validity']['validity_rate']:.4f} "
        f"f1={wdc_bmap['overall_fidelity']['macro_f1']:.4f}",
        flush=True,
    )

    # 3. E10 Offline GoldGate shadow audit on A2's saved candidate adapters
    a2_gate_path = (
        results_root
        / study_cfg.study_id
        / model_cfg.model_id
        / "A2"
        / f"seed_{args.seed}"
        / "gate.jsonl"
    )
    gate_audit: dict[str, Any] = {"available": False}
    if a2_gate_path.exists():
        print("\n=== [E10] Offline GoldGate shadow audit on A2 candidate adapters ===", flush=True)
        validator = ShaclValidator(shapes_dir, shapes_dir / "context" / "schemaorg.jsonld")
        val_recs = [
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
            for r in read_jsonl(dataset_dir / "val_records.jsonl")
        ]
        val_gold = {g["entity_id"]: g["jsonld"] for g in read_jsonl(dataset_dir / "val_gold.jsonl")}
        slm = LoadedSLM(
            model_name=model_cfg.hf_name,
            load_in_4bit=model_cfg.load_in_4bit,
            max_input_tokens=model_cfg.max_input_tokens,
        )
        dec = FreeDecoder(
            slm,
            shapes_dir=shapes_dir,
            max_new_tokens=study_cfg.decoding.max_new_tokens,
            batch_size=study_cfg.decoding.batch_size,
        )
        gate_audit = evaluate_candidates_offline_gold(
            read_jsonl(a2_gate_path), dec, validator, val_recs, val_gold
        )
        slm.unload()
        _write_json(
            results_root / study_cfg.study_id / "a2_offline_gold_gate_audit.json", gate_audit
        )
        print(f"  [E10 shadow audit] {gate_audit}", flush=True)

    # 4. Measured compute budget extrapolation to confirmatory_v1 (3,360 entities)
    scale = 3360.0 / 300.0
    a0_h = (arm_timings.get("A0", {}).get("wall_seconds", 1740.0) * scale) / 3600.0
    a1_h = (arm_timings.get("A1", {}).get("wall_seconds", 1380.0) * scale) / 3600.0
    a2_h = (arm_timings.get("A2", {}).get("wall_seconds", 2400.0) * scale) / 3600.0
    budget = {
        "status": "measured_pilot_extrapolation",
        "pilot_total_seconds": round(time.perf_counter() - t_all0, 2),
        "pilot_arms": arm_timings,
        "extrapolated_3360_hours_per_run": {
            "A0_free_single_pass": round(a0_h, 2),
            "A1_llguidance_single_pass": round(a1_h, 2),
            "A2_learning_run_upper_bound": round(a2_h, 2),
        },
        "extrapolated_minimal_plan_phi4_6seeds_hours": round(a0_h + a1_h + 3 * 6 * a2_h, 1),
        "extrapolated_primary_full_phi4_8seeds_hours": round(
            a0_h + a1_h + 5 * 8 * a2_h + 8 * a1_h, 1
        ),
        "a3_note": "Arm A3 (teacher) skipped in local pilot pending B6 teacher API selection.",
    }
    _write_json(results_root / study_cfg.study_id / "measured_compute_budget.json", budget)

    # 5. Build pilot tables, figures, and numbers.tex -> verify-claims paper
    local_study = configs_dir / "study" / "pilot_local_generated.yaml"
    local_study.write_text(
        f"""study_id: {study_cfg.study_id}
dataset: {study_cfg.dataset}
primary_model: {study_cfg.primary_model}
arms: {json.dumps(args.arms)}
seeds: [{args.seed}]
decoding:
  strategy: {study_cfg.decoding.strategy}
  max_new_tokens: {study_cfg.decoding.max_new_tokens}
  repetition_penalty: {study_cfg.decoding.repetition_penalty}
  batch_size: {study_cfg.decoding.batch_size}
  backend: {study_cfg.decoding.backend}
""",
        encoding="utf-8",
    )
    try:
        rep_sum = build_full_report(
            study_config_path=local_study,
            results_dir=results_root,
            out_dir=Path("paper/generated"),
            configs_dir=configs_dir,
            dataset_dir=dataset_dir,
            fragment_report_path=Path("build/fragment_report.json"),
            pilot_signals_path=results_root / "pilot" / "signals_vs_fidelity.json",
            pilot_repair_path=results_root / "pilot" / "repair_comparison.json",
        )
        viols = verify_paper_claims(Path("paper"))
        print(
            f"\n=== [E19] Pilot report built ({rep_sum['n_macros']} macros) | "
            f"verify-claims violations={len(viols)} ===",
            flush=True,
        )
        assert len(viols) == 0, f"verify-claims failed: {viols}"
    finally:
        local_study.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
