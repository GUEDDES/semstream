"""Strict Pydantic v2 configuration schemas rejecting unknown keys."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T", bound="StrictModel")


class StrictModel(BaseModel):
    """Base configuration model forbidding unknown keys."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelConfig(StrictModel):
    model_id: str
    hf_name: str
    load_in_4bit: bool = True
    quant_type: Literal["nf4", "fp4"] = "nf4"
    double_quant: bool = True
    compute_dtype: Literal["bfloat16", "float16"] = "bfloat16"
    max_input_tokens: int = 1536
    license: Optional[str] = None


class TriggerConfig(StrictModel):
    type: Literal["repaired_failures", "all_failures", "fixed_day"] = "repaired_failures"
    threshold: int = Field(default=25, ge=1)


class LoraConfig(StrictModel):
    r: int = Field(default=8, ge=1)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    learning_rate: float = Field(default=2.0e-4, gt=0.0)
    epochs: int = Field(default=2, ge=1)


class GateConfig(StrictModel):
    type: Literal["label_free", "gold", "none"]
    tolerances: dict[str, float] = Field(default_factory=dict)


class LearningConfig(StrictModel):
    targets: str  # "none" | "shape_repair" | "teacher" | "gold" | "placebo" | "replay_of:<arm>"
    trigger: Optional[TriggerConfig] = None
    replay_ratio: float = Field(default=0.20, ge=0.0, le=1.0)
    lora: LoraConfig = Field(default_factory=LoraConfig)
    gate: Optional[GateConfig] = None


class ArmConfig(StrictModel):
    arm_id: str
    decoder: Literal["free", "constrained", "none"]
    materialize: Literal["shape_repair", "product_heuristics", "none"] = "shape_repair"
    learning: Optional[LearningConfig] = None


class DecodingConfig(StrictModel):
    strategy: Literal["greedy"] = "greedy"
    max_new_tokens: int = Field(default=320, ge=16)
    repetition_penalty: float = Field(default=1.0, ge=1.0)
    batch_size: int = Field(default=16, ge=1)
    backend: Literal["lm_format_enforcer", "llguidance", "outlines"] = "llguidance"


class DatasetConfig(StrictModel):
    dataset_id: str
    sources: list[str]
    source_shapes: dict[str, dict[str, str]] = Field(default_factory=dict)
    source_fetch_targets: dict[str, int] = Field(default_factory=dict)
    raw_dir: str = "data/raw/semstream_pairs_v1"
    out_dir: str = "data/built/semstream_pairs_v1"
    build_seed: int = 20261205
    split_sizes: dict[str, int] = Field(default_factory=dict)
    human_sample_size: int = Field(default=600, ge=0)
    drift_schedule: list[dict[str, Any]] = Field(default_factory=list)
    payload_max_str_len: int = Field(default=220, ge=32)
    payload_max_list_len: int = Field(default=4, ge=1)
    payload_max_depth: int = Field(default=4, ge=1)
    payload_max_chars: int = Field(default=1200, ge=256)
    max_prompt_tokens: int = Field(default=768, ge=256)
    min_within_budget_ratio: float = Field(default=0.99, gt=0.0, le=1.0)


class StudyConfig(StrictModel):
    study_id: str
    dataset: str
    primary_model: str
    replication_models: list[str] = Field(default_factory=list)
    arms: list[str]
    replication_arms: list[str] = Field(default_factory=list)
    seeds: list[int]
    replication_seeds: list[int] = Field(default_factory=list)
    decoding: DecodingConfig = Field(default_factory=DecodingConfig)


class HypothesisSpec(StrictModel):
    id: str
    rq: str
    statement: str
    metric: str
    test: str
    margin: Optional[float] = None
    direction: Literal["greater", "less", "two_sided", "non_inferior"] = "two_sided"


class HypothesesConfig(StrictModel):
    protocol_version: str
    primary_metric: str
    seeds: list[int]
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    hypotheses: list[HypothesisSpec]
    exclusion_rules: list[str] = Field(default_factory=list)


class ShapeEntry(StrictModel):
    shape_id: str
    file: str
    target_class: str
    extended_file: Optional[str] = None
    examples_dir: Optional[str] = None


class ShapeRegistryConfig(StrictModel):
    namespace: str = "http://schema.org/"
    context_file: str = "context/schemaorg.jsonld"
    context_sha256_file: str = "context/schemaorg.sha256"
    shapes: dict[str, ShapeEntry]


def load_yaml_config(path: Path, model_cls: type[T]) -> T:
    """Load a YAML file and validate it strictly against `model_cls`."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping at root of {path}, got {type(raw).__name__}")
    return model_cls.model_validate(raw)
