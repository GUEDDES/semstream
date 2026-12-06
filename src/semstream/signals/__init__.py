"""Label-free fidelity signals: grounding, coverage, and metamorphic consistency (E08)."""

from semstream.signals.coverage import coverage
from semstream.signals.grounding import grounding
from semstream.signals.metamorphic import (
    apply_key_permutation,
    apply_parasite_field,
    apply_value_substitution,
    metamorphic,
    metamorphic_batch,
)

__all__ = [
    "apply_key_permutation",
    "apply_parasite_field",
    "apply_value_substitution",
    "coverage",
    "grounding",
    "metamorphic",
    "metamorphic_batch",
]
