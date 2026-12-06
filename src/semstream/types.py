"""Core immutable data types for semstream-study.

Matches `suite_nanosem/03_architecture_solution.md`, section 4.
`Record` intentionally has no gold/reference field so generation code cannot leak references.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional


@dataclass(frozen=True)
class Record:
    """One entity in the stream, strictly without reference/gold data."""

    entity_id: str
    source: str  # "datacite", "zenodo", "huggingface", "lever", "wdc"
    schema_fingerprint: str
    target_class: str  # "Dataset", "ScholarlyArticle", "JobPosting", "Product"
    shape_id: str
    payload: dict[str, Any]
    day: int
    phase: int


@dataclass(frozen=True)
class Gold:
    """Reference annotation read only by eval/, annotate/, GoldGate, and arm A4."""

    entity_id: str
    jsonld: dict[str, Any]
    provenance: Literal["provider", "human", "programmatic"]
    audited: bool


@dataclass(frozen=True)
class Generation:
    """Model output for one entity."""

    jsonld: Optional[dict[str, Any]]
    raw_text: str
    parse_ok: bool
    truncated: bool
    output_tokens: int
    latency_ms: float
    decoder: Literal["free", "constrained"]
    adapter_id: Optional[str]


@dataclass(frozen=True)
class Violation:
    """One structured SHACL violation extracted from a pySHACL report graph."""

    component: str  # e.g. "ClosedConstraintComponent"
    path: str  # path from root, e.g. "offers.priceCurrency"
    value: Optional[str]
    message: str


@dataclass(frozen=True)
class Validation:
    """Outcome of SHACL validation against a pinned context and shape."""

    conforms: bool
    vacuous: bool  # True when no targetClass node was found (always conforms=False)
    violations: tuple[Violation, ...]
    elapsed_ms: float


@dataclass(frozen=True)
class RepairResult:
    """Outcome of shape-driven deterministic repair."""

    jsonld: Optional[dict[str, Any]]
    conforms: bool
    ops: tuple[str, ...]  # e.g. ("drop:fooBar", "coerce_number:offers.price")


@dataclass(frozen=True)
class TrainingExample:
    """One supervised example constructed for continual QLoRA adaptation."""

    entity_id: str
    payload: dict[str, Any]
    target_jsonld: dict[str, Any]
    origin: Literal["valid_first_pass", "shape_repair", "teacher", "gold", "placebo"]
    violation_signature: Optional[str]
    shape_id: str = "product"
    target_class: str = "Product"
    source: str = ""
    day: int = 0


@dataclass(frozen=True)
class GateDecision:
    """Promotion decision for a candidate LoRA adapter."""

    promoted: bool
    gate: Literal["label_free", "gold", "none"]
    before: dict[str, Any]
    after: dict[str, Any]
