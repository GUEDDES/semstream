"""Supervised target builders for all continual-learning arms (E10).

Five target sources matching `03_architecture_solution.md`, section 6:
  - `shape_repair` (A2, A2G) : failed first-pass repaired into a conforming target
  - `teacher`      (A3)      : failed first-pass corrected by cached Teacher LLM & validated
  - `gold`         (A4)      : reference gold target on failures (ceiling; ONLY A4 reads gold)
  - `placebo`      (A5)      : already-valid first-pass outputs (same example count as A2)
"""

from __future__ import annotations

import random
from typing import Any, Optional, Protocol, Sequence

from semstream.rdf.validate import ShaclValidator
from semstream.types import Generation, Record, RepairResult, TrainingExample, Validation


def violation_signature(validation: Validation) -> str:
    """Build a canonical, sorted violation signature from structured SHACL violations."""
    if validation.conforms:
        return "valid"
    if validation.vacuous:
        return "VacuousConformance"
    parts = sorted({f"{v.component}@{v.path or 'root'}" for v in validation.violations})
    return "|".join(parts) if parts else "unknown_violation"


class TargetBuilder(Protocol):
    origin: str

    def build(
        self,
        record: Record,
        generation: Generation,
        validation: Validation,
        repaired: RepairResult,
    ) -> Optional[TrainingExample]: ...


class ShapeRepairTargetBuilder:
    """Arms A2 and A2G: learn from shape-repaired failures confirmed conformant by pySHACL."""

    origin = "shape_repair"

    def build(
        self,
        record: Record,
        generation: Generation,
        validation: Validation,
        repaired: RepairResult,
    ) -> Optional[TrainingExample]:
        if validation.conforms:
            return None
        if not repaired.conforms or not isinstance(repaired.jsonld, dict):
            return None
        return TrainingExample(
            entity_id=record.entity_id,
            payload=record.payload,
            target_jsonld=repaired.jsonld,
            origin="shape_repair",
            violation_signature=violation_signature(validation),
            shape_id=record.shape_id,
            target_class=record.target_class,
            source=record.source,
            day=record.day,
        )


class TeacherTargetBuilder:
    """Arm A3: query a cached OpenAI-compatible teacher on failures and admit only valid outputs."""

    origin = "teacher"

    def __init__(self, teacher: Any, validator: ShaclValidator) -> None:
        self.teacher = teacher
        self.validator = validator

    def build(
        self,
        record: Record,
        generation: Generation,
        validation: Validation,
        repaired: RepairResult,
    ) -> Optional[TrainingExample]:
        if validation.conforms:
            return None
        candidate = self.teacher.correct(record, generation, validation)
        if not isinstance(candidate, dict):
            return None
        v_check = self.validator.validate(candidate, record.shape_id)
        if not v_check.conforms:
            return None
        return TrainingExample(
            entity_id=record.entity_id,
            payload=record.payload,
            target_jsonld=candidate,
            origin="teacher",
            violation_signature=violation_signature(validation),
            shape_id=record.shape_id,
            target_class=record.target_class,
            source=record.source,
            day=record.day,
        )


class GoldTargetBuilder:
    """Arm A4 (ceiling): use gold reference JSON-LD as supervision on first-pass failures."""

    origin = "gold"

    def __init__(self, gold_by_id: dict[str, dict[str, Any]]) -> None:
        self.gold_by_id = gold_by_id

    def build(
        self,
        record: Record,
        generation: Generation,
        validation: Validation,
        repaired: RepairResult,
    ) -> Optional[TrainingExample]:
        if validation.conforms:
            return None
        gold_ld = self.gold_by_id.get(record.entity_id)
        if not isinstance(gold_ld, dict):
            return None
        return TrainingExample(
            entity_id=record.entity_id,
            payload=record.payload,
            target_jsonld=gold_ld,
            origin="gold",
            violation_signature=violation_signature(validation),
            shape_id=record.shape_id,
            target_class=record.target_class,
            source=record.source,
            day=record.day,
        )


class PlaceboTargetBuilder:
    """Arm A5 (placebo): collect already-valid first-pass outputs (no error correction)."""

    origin = "placebo"

    def build(
        self,
        record: Record,
        generation: Generation,
        validation: Validation,
        repaired: RepairResult,
    ) -> Optional[TrainingExample]:
        if not validation.conforms or not isinstance(generation.jsonld, dict):
            return None
        return TrainingExample(
            entity_id=record.entity_id,
            payload=record.payload,
            target_jsonld=generation.jsonld,
            origin="placebo",
            violation_signature="valid_first_pass",
            shape_id=record.shape_id,
            target_class=record.target_class,
            source=record.source,
            day=record.day,
        )


def make_valid_replay_example(
    record: Record,
    generation: Generation,
    validation: Validation,
) -> Optional[TrainingExample]:
    """Capture a valid first-pass output for the 20% historical replay buffer."""
    if not validation.conforms or not isinstance(generation.jsonld, dict):
        return None
    return TrainingExample(
        entity_id=record.entity_id,
        payload=record.payload,
        target_jsonld=generation.jsonld,
        origin="valid_first_pass",
        violation_signature="valid_first_pass",
        shape_id=record.shape_id,
        target_class=record.target_class,
        source=record.source,
        day=record.day,
    )


def equalize_example_count(
    examples: Sequence[TrainingExample],
    target_count: int,
    *,
    seed: int = 42,
) -> list[TrainingExample]:
    """Deterministically cap or sample `examples` to match `target_count` across arms."""
    if target_count <= 0 or not examples:
        return []
    ordered = sorted(examples, key=lambda e: (e.day, e.entity_id))
    if len(ordered) <= target_count:
        return ordered
    rng = random.Random(seed)
    return rng.sample(ordered, target_count)
