"""E10 GPU acceptance test: one real isolated QLoRA update on pilot failures under 6 GB VRAM."""

from __future__ import annotations

from pathlib import Path

from semstream.config import GateConfig, LearningConfig, LoraConfig, TriggerConfig
from semstream.io.jsonl import read_jsonl
from semstream.learn.gate import NoGate
from semstream.learn.scheduler import UpdateScheduler
from semstream.rdf.validate import ShaclValidator
from semstream.repair.shape_repair import repair
from semstream.types import Record, TrainingExample


def main() -> None:
    pilot_recs = {
        r["entity_id"]: Record(
            entity_id=r["entity_id"],
            source=r["source"],
            schema_fingerprint=r["schema_fingerprint"],
            target_class=r["target_class"],
            shape_id=r["shape_id"],
            payload=r["payload"],
            day=int(r["day"]),
            phase=int(r["phase"]),
        )
        for r in read_jsonl(Path("data/built/semstream_pairs_v1/pilot_records.jsonl"))
    }
    free_rows = read_jsonl(Path("results/pilot/pilot_free_entities.jsonl"))
    validator = ShaclValidator(Path("shapes"), Path("shapes/context/schemaorg.jsonld"))

    out_dir = Path("results/pilot/e10_gpu_update_check")
    if (out_dir / "updates.jsonl").exists():
        (out_dir / "updates.jsonl").unlink()
    if (out_dir / "gate.jsonl").exists():
        (out_dir / "gate.jsonl").unlink()

    lcfg = LearningConfig(
        targets="shape_repair",
        trigger=TriggerConfig(type="repaired_failures", threshold=25),
        replay_ratio=0.20,
        lora=LoraConfig(r=8, alpha=32, dropout=0.1, learning_rate=2.0e-4, epochs=2),
        gate=GateConfig(type="none"),
    )
    sched = UpdateScheduler(
        lcfg,
        model_name="unsloth/Phi-4-mini-instruct-bnb-4bit",
        out_dir=out_dir,
        shapes_dir=Path("shapes"),
        seed=11,
        isolated=True,
        load_in_4bit=True,
        max_length=1024,
        fixed_example_count=25,
    )

    for row in free_rows:
        rec = pilot_recs[row["entity_id"]]
        doc = row.get("jsonld")
        if row.get("conforms") and isinstance(doc, dict):
            sched.add_replay(
                TrainingExample(
                    entity_id=rec.entity_id,
                    payload=rec.payload,
                    target_jsonld=doc,
                    origin="valid_first_pass",
                    violation_signature="valid_first_pass",
                    shape_id=rec.shape_id,
                    target_class=rec.target_class,
                    source=rec.source,
                    day=1,
                )
            )
        elif row.get("parse_ok") and isinstance(doc, dict) and len(sched.pending_targets) < 25:
            v0 = validator.validate(doc, rec.shape_id)
            rep = repair(rec, doc, v0, validator, max_rounds=3)
            if rep.conforms and isinstance(rep.jsonld, dict):
                sched.add_target(
                    TrainingExample(
                        entity_id=rec.entity_id,
                        payload=rec.payload,
                        target_jsonld=rep.jsonld,
                        origin="shape_repair",
                        violation_signature="repaired",
                        shape_id=rec.shape_id,
                        target_class=rec.target_class,
                        source=rec.source,
                        day=1,
                    )
                )

    print(
        f"Triggering isolated QLoRA update: targets={len(sched.pending_targets)} "
        f"replay_pool={len(sched.replay_pool)}",
        flush=True,
    )
    upd = sched.maybe_update(day=1, gate=NoGate())
    assert upd is not None
    print("E10_GPU_UPDATE_OK:", upd, flush=True)
    assert float(upd["peak_vram_gb"]) < 6.0, f"Peak VRAM {upd['peak_vram_gb']} >= 6.0 GB!"


if __name__ == "__main__":
    main()
