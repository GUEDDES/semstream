"""Continual QLoRA learning: targets, replay, isolated training, gates, and scheduler (E10)."""

from semstream.learn.gate import (
    Gate,
    GoldGate,
    LabelFreeGate,
    NoGate,
    evaluate_candidates_offline_gold,
)
from semstream.learn.qlora import train_qlora_candidate, train_qlora_isolated
from semstream.learn.replay import stratified_sample_with_replay
from semstream.learn.scheduler import UpdateScheduler
from semstream.learn.targets import (
    GoldTargetBuilder,
    PlaceboTargetBuilder,
    ShapeRepairTargetBuilder,
    TargetBuilder,
    TeacherTargetBuilder,
    violation_signature,
)

__all__ = [
    "Gate",
    "GoldGate",
    "GoldTargetBuilder",
    "LabelFreeGate",
    "NoGate",
    "PlaceboTargetBuilder",
    "ShapeRepairTargetBuilder",
    "TargetBuilder",
    "TeacherTargetBuilder",
    "UpdateScheduler",
    "evaluate_candidates_offline_gold",
    "stratified_sample_with_replay",
    "train_qlora_candidate",
    "train_qlora_isolated",
    "violation_signature",
]
