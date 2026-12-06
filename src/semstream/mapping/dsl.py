"""JSON mapping DSL and its JSON Schema for constrained synthesis (E13)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from semstream.data.gold_normalize import load_shape_specs
from semstream.mapping.functions import FUNCTION_NAMES


@dataclass(frozen=True)
class MappingRule:
    """One declarative field mapping rule from a payload dot-path to a Schema.org target path."""

    target: str
    source_path: str
    fn: str = "identity"
    arg: Optional[str] = None


@dataclass(frozen=True)
class MappingSpec:
    """Complete mapping specification for one `(shape_id, schema_fingerprint)` pair."""

    shape_id: str
    target_class: str
    schema_fingerprint: str
    constants: dict[str, Any] = field(default_factory=dict)
    rules: tuple[MappingRule, ...] = ()

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        shape_id: str,
        target_class: str,
        schema_fingerprint: str,
    ) -> "MappingSpec":
        raw_rules = data.get("rules") or []
        parsed_rules: list[MappingRule] = []
        for item in raw_rules:
            if not isinstance(item, dict):
                continue
            target = str(item.get("target") or "").strip()
            src = str(item.get("source_path") or "").strip()
            fn = str(item.get("fn") or "identity").strip()
            arg = item.get("arg")
            if target and src and fn in FUNCTION_NAMES:
                parsed_rules.append(
                    MappingRule(
                        target=target,
                        source_path=src,
                        fn=fn,
                        arg=str(arg) if arg is not None else None,
                    )
                )
        raw_consts = data.get("constants")
        consts = dict(raw_consts) if isinstance(raw_consts, dict) else {}
        return cls(
            shape_id=shape_id,
            target_class=target_class,
            schema_fingerprint=schema_fingerprint,
            constants=consts,
            rules=tuple(parsed_rules),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape_id": self.shape_id,
            "target_class": self.target_class,
            "schema_fingerprint": self.schema_fingerprint,
            "constants": dict(self.constants),
            "rules": [
                {
                    "target": r.target,
                    "source_path": r.source_path,
                    "fn": r.fn,
                    **({"arg": r.arg} if r.arg is not None else {}),
                }
                for r in self.rules
            ],
        }


def allowed_target_paths(shape_id: str, shapes_dir: Path = Path("shapes")) -> list[str]:
    """Enumerate all valid scalar and nested leaf target paths for `shape_id`."""
    root_cls, all_specs = load_shape_specs(shape_id, shapes_dir=shapes_dir)
    paths: list[str] = []

    def _walk(cls_name: str, prefix: str, depth: int) -> None:
        if depth > 4 or cls_name not in all_specs:
            return
        spec = all_specs[cls_name]
        for pname, pspec in spec.properties.items():
            full = f"{prefix}.{pname}" if prefix else pname
            if pspec.nested_class is not None:
                _walk(pspec.nested_class, full, depth + 1)
            else:
                paths.append(full)

    _walk(root_cls, "", 0)
    return sorted(set(paths))


def mapping_dsl_json_schema(
    shape_id: str,
    *,
    shapes_dir: Path = Path("shapes"),
    observed_source_paths: Optional[list[str]] = None,
    max_rules: int = 8,
) -> dict[str, Any]:
    """Build a strict JSON Schema constraining synthesized mappings for `shape_id`."""
    targets = allowed_target_paths(shape_id, shapes_dir=shapes_dir)
    if observed_source_paths:
        src_prop: dict[str, Any] = {"type": "string", "enum": sorted(set(observed_source_paths))}
    else:
        src_prop = {"type": "string", "minLength": 1, "maxLength": 120}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["rules"],
        "properties": {
            "rules": {
                "type": "array",
                "minItems": 1,
                "maxItems": max_rules,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["target", "source_path", "fn"],
                    "properties": {
                        "target": {"type": "string", "enum": targets},
                        "source_path": src_prop,
                        "fn": {"type": "string", "enum": list(FUNCTION_NAMES)},
                        "arg": {"type": "string", "enum": ["price", "currency", ", ", "220"]},
                    },
                },
            },
        },
    }
