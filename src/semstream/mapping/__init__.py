"""Declarative JSON mapping synthesis baseline (Arm B-map, E13)."""

from semstream.mapping.dsl import MappingRule, MappingSpec, mapping_dsl_json_schema
from semstream.mapping.execute import execute_mapping
from semstream.mapping.functions import CLOSED_FUNCTIONS, apply_function
from semstream.mapping.synthesize import MappingSynthesizer

__all__ = [
    "CLOSED_FUNCTIONS",
    "MappingRule",
    "MappingSpec",
    "MappingSynthesizer",
    "apply_function",
    "execute_mapping",
    "mapping_dsl_json_schema",
]
