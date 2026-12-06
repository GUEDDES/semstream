"""Arm factory composing decoder, target builder, gate, and A6 replay schedule (E11)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from semstream.baselines.rule_based import RuleBasedDecoder
from semstream.config import ArmConfig, DecodingConfig
from semstream.generate.decode import ConstrainedDecoder, FreeDecoder
from semstream.generate.teacher import TeacherClient
from semstream.io.jsonl import read_jsonl
from semstream.learn.gate import Gate, GoldGate, LabelFreeGate, NoGate
from semstream.learn.targets import (
    GoldTargetBuilder,
    PlaceboTargetBuilder,
    ShapeRepairTargetBuilder,
    TargetBuilder,
    TeacherTargetBuilder,
)
from semstream.mapping.synthesize import MappingSynthesizer
from semstream.rdf.validate import ShaclValidator
from semstream.types import Record


@dataclass
class ArmComponents:
    arm_id: str
    decoder: Any
    target_builder: Optional[TargetBuilder]
    gate: Optional[Gate]
    replay_schedule: dict[int, Path]  # For A6: maps day -> adapter_dir active starting after day
    synthesizer: Optional[MappingSynthesizer] = None


def load_replay_adapter_schedule(
    source_updates_jsonl: Path,
) -> dict[int, Path]:
    """Read promoted `(day -> adapter_dir)` transitions from a sibling arm's `updates.jsonl`."""
    if not source_updates_jsonl.exists():
        raise FileNotFoundError(
            f"Replay source updates.jsonl not found: {source_updates_jsonl}. "
            "Run the referenced arm (e.g. A2) before A6 for the same seed."
        )
    schedule: dict[int, Path] = {}
    for row in read_jsonl(source_updates_jsonl):
        if bool(row.get("promoted")) and row.get("active_adapter_after"):
            schedule[int(row["day"])] = Path(str(row["active_adapter_after"]))
    return schedule


def build_arm_components(
    arm_cfg: ArmConfig,
    decoding_cfg: DecodingConfig,
    *,
    slm: Any,
    validator: ShaclValidator,
    shapes_dir: Path,
    holdout_records: Sequence[Record],
    val_records: Sequence[Record],
    val_gold_by_id: Optional[dict[str, dict[str, Any]]] = None,
    stream_gold_by_id: Optional[dict[str, dict[str, Any]]] = None,
    teacher_client: Optional[TeacherClient] = None,
    sibling_runs_root: Optional[Path] = None,
    seed: int = 11,
    gate_metamorphic_n: int = 20,
    bmap_proposer_fn: Any = None,
) -> ArmComponents:
    """Instantiate all runtime components for `arm_cfg` with zero reference leaks."""
    arm_id = arm_cfg.arm_id.upper()

    if arm_id == "BRULES":
        return ArmComponents(
            arm_id=arm_id,
            decoder=RuleBasedDecoder(use_record_class=False),
            target_builder=None,
            gate=None,
            replay_schedule={},
        )

    if arm_id == "BMAP":
        synth = MappingSynthesizer(
            validator,
            shapes_dir=shapes_dir,
            backend=slm,
            proposer_fn=bmap_proposer_fn,
            max_attempts=3,
        )
        return ArmComponents(
            arm_id=arm_id,
            decoder=None,
            target_builder=None,
            gate=None,
            replay_schedule={},
            synthesizer=synth,
        )

    if arm_cfg.decoder == "free":
        decoder: Any = FreeDecoder(
            slm,
            shapes_dir=shapes_dir,
            max_new_tokens=decoding_cfg.max_new_tokens,
            repetition_penalty=decoding_cfg.repetition_penalty,
            batch_size=decoding_cfg.batch_size,
        )
    elif arm_cfg.decoder == "constrained":
        decoder = ConstrainedDecoder(
            slm,
            shapes_dir=shapes_dir,
            backend_name=decoding_cfg.backend,
            max_new_tokens=decoding_cfg.max_new_tokens,
            repetition_penalty=decoding_cfg.repetition_penalty,
            batch_size=decoding_cfg.batch_size,
        )
    else:
        raise ValueError(f"Unsupported decoder {arm_cfg.decoder!r} for arm {arm_id}")

    lcfg = arm_cfg.learning
    if lcfg is None or lcfg.targets == "none":
        return ArmComponents(
            arm_id=arm_id,
            decoder=decoder,
            target_builder=None,
            gate=None,
            replay_schedule={},
        )

    if lcfg.targets.startswith("replay_of:"):
        src_arm = lcfg.targets.split(":", 1)[1].strip()
        if sibling_runs_root is None:
            raise ValueError(f"Arm {arm_id} requires `sibling_runs_root` to locate {src_arm}")
        src_updates = sibling_runs_root / src_arm / f"seed_{seed}" / "updates.jsonl"
        schedule = load_replay_adapter_schedule(src_updates)
        return ArmComponents(
            arm_id=arm_id,
            decoder=decoder,
            target_builder=None,
            gate=None,
            replay_schedule=schedule,
        )

    # Target builder
    tbuilder: TargetBuilder
    if lcfg.targets == "shape_repair":
        tbuilder = ShapeRepairTargetBuilder()
    elif lcfg.targets == "teacher":
        if teacher_client is None:
            raise ValueError(f"Arm {arm_id} requires a configured `teacher_client`.")
        tbuilder = TeacherTargetBuilder(teacher_client, validator)
    elif lcfg.targets == "gold":
        if stream_gold_by_id is None:
            raise ValueError(f"Arm {arm_id} requires `stream_gold_by_id`.")
        tbuilder = GoldTargetBuilder(stream_gold_by_id)
    elif lcfg.targets == "placebo":
        tbuilder = PlaceboTargetBuilder()
    else:
        raise ValueError(f"Unknown learning.targets={lcfg.targets!r}")

    # Promotion gate
    gcfg = lcfg.gate
    gate: Gate
    if gcfg is None or gcfg.type == "none":
        gate = NoGate()
    elif gcfg.type == "label_free":
        gate = LabelFreeGate(
            decoder,
            validator,
            holdout_records,
            tolerances=gcfg.tolerances,
            metamorphic_n=gate_metamorphic_n,
            seed=seed,
        )
    elif gcfg.type == "gold":
        if val_gold_by_id is None:
            raise ValueError(f"Arm {arm_id} with GoldGate requires `val_gold_by_id`.")
        gate = GoldGate(
            decoder,
            validator,
            val_records,
            val_gold_by_id,
            tolerances=gcfg.tolerances,
        )
    else:
        raise ValueError(f"Unknown gate.type={gcfg.type!r}")

    return ArmComponents(
        arm_id=arm_id,
        decoder=decoder,
        target_builder=tbuilder,
        gate=gate,
        replay_schedule={},
    )
