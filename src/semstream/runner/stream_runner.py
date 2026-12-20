"""Unified resumable prequential stream runner across all 10 experimental arms (E11)."""

from __future__ import annotations

import dataclasses
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from semstream.config import ArmConfig, ModelConfig, StudyConfig
from semstream.eval.cost import GpuPowerSampler
from semstream.generate.model import LoadedSLM
from semstream.generate.teacher import TeacherClient
from semstream.io.hashing import sha256_json
from semstream.io.jsonl import append_jsonl, read_jsonl
from semstream.io.manifest import build_run_manifest
from semstream.learn.scheduler import UpdateScheduler
from semstream.learn.targets import make_valid_replay_example
from semstream.mapping.execute import execute_mapping
from semstream.prereg.protocol import check_protocol
from semstream.rdf.validate import ShaclValidator
from semstream.repair.product_heuristics import tier1_heuristic_repair
from semstream.repair.shape_repair import repair
from semstream.runner.arm import build_arm_components
from semstream.seeding import set_global_seed, stream_order
from semstream.types import Generation, Record, RepairResult, Validation


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _records_from_jsonl(path: Path) -> list[Record]:
    return [
        Record(
            entity_id=str(r["entity_id"]),
            source=str(r["source"]),
            schema_fingerprint=str(r["schema_fingerprint"]),
            target_class=str(r["target_class"]),
            shape_id=str(r["shape_id"]),
            payload=dict(r["payload"]),
            day=int(r["day"]),
            phase=int(r["phase"]),
        )
        for r in read_jsonl(path)
    ]


def assign_pilot_days(records: Sequence[Record], *, n_days: int = 7) -> list[Record]:
    """If pilot records have `day == 0`, deterministically assign balanced days `1..n_days`."""
    if not records or any(r.day > 0 for r in records):
        return list(records)
    by_src: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        by_src[r.source].append(r)
    assigned: list[Record] = []
    for src in sorted(by_src):
        for idx, rec in enumerate(by_src[src]):
            day = (idx % n_days) + 1
            assigned.append(dataclasses.replace(rec, day=day, phase=1))
    return assigned


def _materialize(
    arm_cfg: ArmConfig,
    rec: Record,
    gen: Generation,
    val: Validation,
    validator: ShaclValidator,
) -> RepairResult:
    if val.conforms and isinstance(gen.jsonld, dict):
        return RepairResult(jsonld=gen.jsonld, conforms=True, ops=())
    if not gen.parse_ok or not isinstance(gen.jsonld, dict):
        return RepairResult(jsonld=None, conforms=False, ops=())
    if arm_cfg.materialize == "none":
        return RepairResult(jsonld=gen.jsonld, conforms=False, ops=())
    if arm_cfg.materialize == "product_heuristics" and rec.shape_id == "product":
        leg = tier1_heuristic_repair(rec.payload, gen.jsonld, expected_type="Product")
        ok = validator.validate(leg, "product").conforms if isinstance(leg, dict) else False
        return RepairResult(jsonld=leg, conforms=ok, ops=("legacy_tier1",))
    return repair(rec, gen.jsonld, val, validator, max_rounds=3)


def run_stream(
    study: StudyConfig,
    arm: ArmConfig,
    model: ModelConfig,
    seed: int,
    out_dir: Path,
    *,
    dataset_dir: Path = Path("data/built/semstream_pairs_v1"),
    shapes_dir: Path = Path("shapes"),
    split: str = "stream",
    pilot_days: int = 7,
    slm_factory: Optional[Callable[[ModelConfig], Any]] = None,
    teacher_client: Optional[TeacherClient] = None,
    isolated_qlora: bool = True,
    gate_metamorphic_n: int = 20,
    bmap_proposer_fn: Any = None,
    repo_root: Path = Path("."),
    stop_after_day: Optional[int] = None,
    enforce_prereg: bool = True,
) -> dict[str, Any]:
    """Execute one resumable prequential run `(study, arm, model, seed)` into `out_dir`."""
    out_dir = Path(out_dir)

    # E17 guard: never write confirmatory runs when protocol lock or git tree is invalid
    if enforce_prereg and "confirmatory" in out_dir.as_posix().lower():
        ok, errs = check_protocol(repo_root=repo_root, require_clean_git=True)
        if not ok:
            raise RuntimeError(
                "Refusing to write to confirmatory directory; `prereg check` failed:\n"
                + "\n".join(f"  - {e}" for e in errs)
            )

    done_marker = out_dir / "DONE"
    if done_marker.exists():
        return {"status": "already_done", "out_dir": str(out_dir)}

    out_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(seed)

    # Load stream records (NEVER reads gold unless arm explicitly requires A4/A2G)
    split_records_path = dataset_dir / f"{split}_records.jsonl"
    raw_records = _records_from_jsonl(split_records_path)
    if split == "pilot":
        raw_records = assign_pilot_days(raw_records, n_days=pilot_days)
    ds_hash = sha256_json([r.entity_id for r in sorted(raw_records, key=lambda x: x.entity_id)])
    ordered_ids = stream_order(ds_hash, seed, raw_records)
    by_id = {r.entity_id: r for r in raw_records}
    ordered = [by_id[eid] for eid in ordered_ids]
    order_hash = sha256_json(ordered_ids)

    holdout_records = (
        _records_from_jsonl(dataset_dir / "holdout_records.jsonl")
        if (dataset_dir / "holdout_records.jsonl").exists()
        else []
    )
    val_records = (
        _records_from_jsonl(dataset_dir / "val_records.jsonl")
        if (dataset_dir / "val_records.jsonl").exists()
        else []
    )

    # Read gold ONLY for A2G (GoldGate) and A4 (GoldTargetBuilder)
    val_gold_by_id: Optional[dict[str, dict[str, Any]]] = None
    stream_gold_by_id: Optional[dict[str, dict[str, Any]]] = None
    if arm.learning and arm.learning.gate and arm.learning.gate.type == "gold":
        val_gold_by_id = {
            r["entity_id"]: r["jsonld"] for r in read_jsonl(dataset_dir / "val_gold.jsonl")
        }
    if arm.learning and arm.learning.targets == "gold":
        stream_gold_by_id = {
            r["entity_id"]: r["jsonld"] for r in read_jsonl(dataset_dir / f"{split}_gold.jsonl")
        }

    validator = ShaclValidator(shapes_dir, shapes_dir / "context" / "schemaorg.jsonld")

    needs_slm = arm.arm_id.upper() != "BRULES" and not (
        arm.arm_id.upper() == "BMAP" and bmap_proposer_fn is not None
    )

    def _default_load(mcfg: ModelConfig) -> LoadedSLM:
        return LoadedSLM(
            model_name=mcfg.hf_name,
            load_in_4bit=mcfg.load_in_4bit,
            max_input_tokens=mcfg.max_input_tokens,
        )

    loader = slm_factory or _default_load
    slm: Any = loader(model) if needs_slm else None

    sibling_runs_root = out_dir.parent.parent
    if (
        arm.learning is not None
        and arm.learning.targets == "teacher"
        and teacher_client is None
    ):
        teacher_client = TeacherClient.from_env(
            cache_dir=sibling_runs_root / "_teacher_cache",
            shapes_dir=shapes_dir,
            dotenv_path=repo_root / ".env",
        )
    comps = build_arm_components(
        arm,
        study.decoding,
        slm=slm,
        validator=validator,
        shapes_dir=shapes_dir,
        holdout_records=holdout_records,
        val_records=val_records,
        val_gold_by_id=val_gold_by_id,
        stream_gold_by_id=stream_gold_by_id,
        teacher_client=teacher_client,
        sibling_runs_root=sibling_runs_root,
        seed=seed,
        gate_metamorphic_n=gate_metamorphic_n,
        bmap_proposer_fn=bmap_proposer_fn,
    )

    scheduler: Optional[UpdateScheduler] = None
    if (
        arm.learning
        and arm.learning.targets not in ("none",)
        and not arm.learning.targets.startswith("replay_of:")
    ):
        scheduler = UpdateScheduler(
            arm.learning,
            model_name=model.hf_name,
            out_dir=out_dir,
            shapes_dir=shapes_dir,
            seed=seed,
            isolated=isolated_qlora,
            device=getattr(slm, "device", None),
            load_in_4bit=model.load_in_4bit,
            max_length=min(928, model.max_input_tokens + study.decoding.max_new_tokens),
            fixed_example_count=(
                arm.learning.trigger.threshold if arm.learning.trigger is not None else None
            ),
        )

    # Restore resume state if interrupted previously
    state_path = out_dir / "state.json"
    last_completed_day = 0
    if state_path.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        if st.get("stream_order_sha256") != order_hash:
            raise RuntimeError("Resume mismatch: stream_order_sha256 changed since checkpoint.")
        last_completed_day = int(st.get("last_completed_day", 0))
        if scheduler is not None and "scheduler" in st:
            scheduler.load_state_dict(st["scheduler"])
            if scheduler.active_adapter is not None and slm is not None:
                slm.attach_lora_adapter(scheduler.active_adapter)
        if comps.synthesizer is not None and "bmap_cache" in st:
            from semstream.mapping.dsl import MappingSpec
            from semstream.mapping.synthesize import SynthesisOutcome

            for item in st["bmap_cache"]:
                spec = MappingSpec.from_dict(
                    item["spec"],
                    shape_id=item["spec"]["shape_id"],
                    target_class=item["spec"]["target_class"],
                    schema_fingerprint=item["spec"]["schema_fingerprint"],
                )
                comps.synthesizer.cache[(spec.shape_id, spec.schema_fingerprint)] = (
                    SynthesisOutcome(
                        spec=spec,
                        attempts=int(item["attempts"]),
                        shacl_pass_rate=float(item["shacl_pass_rate"]),
                        mean_grounding=float(item["mean_grounding"]),
                        mean_coverage=float(item["mean_coverage"]),
                        synthesis_seconds=float(item["synthesis_seconds"]),
                    )
                )

    # Write run manifest (including stream_order_sha256 for paired-stream invariant)
    manifest = build_run_manifest(
        repo_root=repo_root,
        study_id=study.study_id,
        arm_id=arm.arm_id,
        model_id=model.model_id,
        seed=seed,
        config_paths={},
        data_hashes={"stream_order_sha256": order_hash},
    ).model_copy(
        update={
            "config_hashes": {
                "study": sha256_json(study.model_dump()),
                "arm": sha256_json(arm.model_dump()),
                "model": sha256_json(model.model_dump()),
            }
        }
    )
    _write_json_atomic(out_dir / "manifest.json", manifest.model_dump())

    # Group ordered stream by day preserving exact within-day order
    by_day: dict[int, list[Record]] = defaultdict(list)
    for rec in ordered:
        by_day[rec.day].append(rec)
    days = sorted(by_day.keys())

    entities_path = out_dir / "entities.jsonl"
    specs_cache: dict[str, Any] = {}
    t_run0 = time.perf_counter()

    with GpuPowerSampler(interval_s=1.0) as power:
        for day in days:
            if day <= last_completed_day:
                continue

            # Arm A6: attach sibling A2's promoted adapter from any strictly earlier day `< day`
            if comps.replay_schedule and slm is not None:
                eligible = [d for d in sorted(comps.replay_schedule) if d < day]
                target_adapter = comps.replay_schedule[eligible[-1]] if eligible else None
                if target_adapter is not None and str(target_adapter) != slm.active_adapter:
                    slm.attach_lora_adapter(target_adapter)
                elif target_adapter is None and slm.active_adapter is not None:
                    slm.detach_adapter()

            day_recs = by_day[day]

            # Generate first-pass outputs for this day
            if arm.arm_id.upper() == "BMAP" and comps.synthesizer is not None:
                # Group by (shape_id, schema_fingerprint) to synthesize once per unseen schema
                by_fp: dict[tuple[str, str], list[Record]] = defaultdict(list)
                for r in day_recs:
                    by_fp[(r.shape_id, r.schema_fingerprint)].append(r)
                for key, grp in by_fp.items():
                    comps.synthesizer.get_or_synthesize(grp)

                gens: list[Generation] = []
                for r in day_recs:
                    outcome = comps.synthesizer.cache[(r.shape_id, r.schema_fingerprint)]
                    t0 = time.perf_counter()
                    doc = execute_mapping(
                        outcome.spec,
                        r.payload,
                        shapes_dir=shapes_dir,
                        specs_cache=specs_cache,
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    gens.append(
                        Generation(
                            jsonld=doc,
                            raw_text=json.dumps(doc, ensure_ascii=False),
                            parse_ok=True,
                            truncated=False,
                            output_tokens=0,
                            latency_ms=round(dt_ms, 3),
                            decoder="free",
                            adapter_id=f"bmap:{r.schema_fingerprint[:8]}",
                        )
                    )
            else:
                gens = comps.decoder.generate(day_recs)

            # Validate, materialize, write entities.jsonl, and collect end-of-day training targets
            for rec, gen in zip(day_recs, gens):
                if gen.parse_ok and isinstance(gen.jsonld, dict):
                    val = validator.validate(gen.jsonld, rec.shape_id)
                else:
                    val = Validation(conforms=False, vacuous=True, violations=(), elapsed_ms=0.0)

                rep = _materialize(arm, rec, gen, val, validator)

                training_use: Optional[dict[str, Any]] = None
                if scheduler is not None and comps.target_builder is not None:
                    tex = comps.target_builder.build(rec, gen, val, rep)
                    if tex is not None:
                        scheduler.add_target(tex)
                        training_use = {"origin": tex.origin, "day_collected": day}
                    rex = make_valid_replay_example(rec, gen, val)
                    if rex is not None:
                        scheduler.add_replay(rex)

                row = {
                    "entity_id": rec.entity_id,
                    "day": rec.day,
                    "phase": rec.phase,
                    "source": rec.source,
                    "target_class": rec.target_class,
                    "shape_id": rec.shape_id,
                    "schema_fingerprint": rec.schema_fingerprint,
                    "decoder": gen.decoder,
                    "adapter_id": gen.adapter_id,
                    "first_pass": {
                        "jsonld": gen.jsonld,
                        "parse_ok": gen.parse_ok,
                        "truncated": gen.truncated,
                        "conforms": val.conforms,
                        "vacuous": val.vacuous,
                        "violations": [f"{v.component}@{v.path or 'root'}" for v in val.violations],
                        "latency_ms": round(gen.latency_ms, 3),
                        "output_tokens": gen.output_tokens,
                    },
                    "materialized": {
                        "jsonld": rep.jsonld,
                        "parse_ok": isinstance(rep.jsonld, dict),
                        "truncated": False if isinstance(rep.jsonld, dict) else gen.truncated,
                        "conforms": rep.conforms,
                        "ops": list(rep.ops),
                    },
                    "training_use": training_use,
                }
                append_jsonl(entities_path, row)

            # End-of-day continual update ONLY after all entities of `day` are scored & logged
            if scheduler is not None and comps.gate is not None:

                def _before_train() -> None:
                    if slm is not None and isolated_qlora:
                        slm.unload()

                def _after_train() -> None:
                    nonlocal slm
                    if slm is not None and isolated_qlora:
                        slm = loader(model)
                        comps.decoder.backend = slm
                        if hasattr(comps.gate, "decoder"):
                            comps.gate.decoder.backend = slm

                scheduler.maybe_update(
                    day=day,
                    gate=comps.gate,
                    before_train=_before_train if isolated_qlora else None,
                    after_train=_after_train if isolated_qlora else None,
                )
                if slm is not None:
                    if scheduler.active_adapter is not None:
                        if str(scheduler.active_adapter) != str(
                            getattr(slm, "active_adapter", None)
                        ):
                            slm.attach_lora_adapter(scheduler.active_adapter)
                    elif getattr(slm, "active_adapter", None) is not None:
                        slm.detach_adapter()

            # Atomic end-of-day checkpoint
            st_out: dict[str, Any] = {
                "last_completed_day": day,
                "stream_order_sha256": order_hash,
            }
            if scheduler is not None:
                st_out["scheduler"] = scheduler.to_state_dict()
            if comps.synthesizer is not None:
                st_out["bmap_cache"] = [
                    {
                        "spec": o.spec.to_dict(),
                        "attempts": o.attempts,
                        "shacl_pass_rate": o.shacl_pass_rate,
                        "mean_grounding": o.mean_grounding,
                        "mean_coverage": o.mean_coverage,
                        "synthesis_seconds": o.synthesis_seconds,
                    }
                    for o in comps.synthesizer.cache.values()
                ]
            _write_json_atomic(state_path, st_out)

            if stop_after_day is not None and day >= stop_after_day:
                if slm is not None and hasattr(slm, "unload"):
                    slm.unload()
                return {"status": "paused_for_test", "last_completed_day": day}

    cost_dict = dataclasses.asdict(power.summary())
    cost_dict["wall_seconds"] = round(time.perf_counter() - t_run0, 3)
    _write_json_atomic(out_dir / "cost.json", cost_dict)

    if slm is not None and hasattr(slm, "unload"):
        slm.unload()

    done_marker.write_text(
        json.dumps(
            {
                "status": "DONE",
                "study_id": study.study_id,
                "arm_id": arm.arm_id,
                "model_id": model.model_id,
                "seed": seed,
                "stream_order_sha256": order_hash,
                "n_entities": len(ordered),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"status": "DONE", "out_dir": str(out_dir), "stream_order_sha256": order_hash}
