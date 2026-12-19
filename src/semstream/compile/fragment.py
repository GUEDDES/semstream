"""SHACL fragment classification and FragmentReport generation (E04)."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import rdflib
import yaml
from rdflib import RDF, Namespace, URIRef

SH = Namespace("http://www.w3.org/ns/shacl#")

ConstructStatus = Literal["compiled", "approximated", "excluded"]

# Supported node-level and property-level predicates in the compilable fragment
SUPPORTED_NODE_PREDICATES = frozenset(
    {
        RDF.type,
        SH.targetClass,
        SH.closed,
        SH.ignoredProperties,
        SH.property,
        SH.message,
        SH.name,
        SH.description,
    }
)

SUPPORTED_PROPERTY_PREDICATES = frozenset(
    {
        SH.path,
        SH.datatype,
        SH.minCount,
        SH.maxCount,
        SH.minLength,
        SH.maxLength,
        SH.pattern,
        SH["in"],
        SH.hasValue,
        SH.minInclusive,
        SH.maxInclusive,
        SH.node,
        SH["or"],
        SH.nodeKind,
        SH.message,
        SH.name,
        SH.description,
    }
)

EXPLICITLY_EXCLUDED_PREDICATES = frozenset(
    {
        SH.sparql,
        SH.lessThan,
        SH.lessThanOrEquals,
        SH.equals,
        SH.disjoint,
        SH.qualifiedValueShape,
        SH.qualifiedMinCount,
        SH.qualifiedMaxCount,
        SH["class"],
        SH.uniqueLang,
        SH.languageIn,
    }
)


class UnsupportedConstraint(Exception):
    """Raised when a SHACL shape uses a construct outside the compilable fragment."""


@dataclass(frozen=True)
class ConstructEntry:
    construct: str
    count: int
    status: ConstructStatus
    translation: str
    note: str = ""


@dataclass(frozen=True)
class FragmentReport:
    shape_id: str
    target_class: str
    constructs: tuple[ConstructEntry, ...]
    extended_constructs: tuple[ConstructEntry, ...]
    approximations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape_id": self.shape_id,
            "target_class": self.target_class,
            "constructs": [asdict(c) for c in self.constructs],
            "extended_constructs": [asdict(c) for c in self.extended_constructs],
            "approximations": list(self.approximations),
        }


_TRANSLATIONS: dict[str, tuple[ConstructStatus, str, str]] = {
    "sh:targetClass": (
        "compiled",
        'root/nested "@type" const/enum',
        "Strict canonical serialization: single class string",
    ),
    "sh:closed": ("compiled", "additionalProperties: false", ""),
    "sh:ignoredProperties": (
        "compiled",
        'allow "@type" (and root "@context") only',
        "Requires ignoredProperties subset of {rdf:type}",
    ),
    "sh:path": ("compiled", "JSON object property key", "Bare predicate IRI only"),
    "sh:datatype": (
        "compiled",
        "type: string | boolean | integer",
        "Checked against context @type coercions",
    ),
    "sh:minCount": (
        "compiled",
        "required + array minItems",
        "uniqueItems preserves RDF set cardinality",
    ),
    "sh:maxCount": (
        "compiled",
        "single value (maxCount=1) / bounded array maxItems (check & decode v1.1)",
        "v1.0 decode used singletons (legacy_scalar_decode=True); lifted in v1.1",
    ),
    "sh:minLength": ("compiled", "minLength", ""),
    "sh:maxLength": ("compiled", "maxLength", ""),
    "sh:pattern": (
        "compiled",
        "pattern",
        "Common ECMA-262 / Python regex subset",
    ),
    "sh:in": ("compiled", "enum", ""),
    "sh:hasValue": ("compiled", "const (check) / enum (decode)", ""),
    "sh:minInclusive": ("compiled", "minimum", ""),
    "sh:maxInclusive": ("compiled", "maximum", ""),
    "sh:node": ("compiled", "$ref to compiled nested NodeShape", ""),
    "sh:or": (
        "compiled",
        "type: number (numeric datatype union)",
        "Restricted to bare datatype disjunctions",
    ),
    "sh:nodeKind": (
        "approximated",
        'string pattern "^https?://..." for @id-coerced IRI terms',
        "Restricted to sh:IRI on context-coerced @id terms",
    ),
    "sh:sparql": ("excluded", "none", "Arbitrary SPARQL outside JSON Schema"),
    "sh:lessThan": ("excluded", "none", "Cross-property comparison"),
    "sh:lessThanOrEquals": ("excluded", "none", "Cross-property comparison"),
    "sh:equals": ("excluded", "none", "Cross-property comparison"),
    "sh:disjoint": ("excluded", "none", "Cross-property comparison"),
    "sh:qualifiedValueShape": ("excluded", "none", "Qualified counting"),
    "sh:class": ("excluded", "none", "Requires RDFS/subclass reasoning"),
    "sh:uniqueLang": ("excluded", "none", "Language-tagged literals excluded"),
    "sh:languageIn": ("excluded", "none", "Language-tagged literals excluded"),
    "sh:compoundPath": ("excluded", "none", "Compound SHACL property paths"),
}


def _short_sh(pred: URIRef) -> str:
    s = str(pred)
    sh_prefix = str(SH)
    if s.startswith(sh_prefix):
        return f"sh:{s[len(sh_prefix) :]}"
    return s


def inspect_graph_constructs(shacl_graph: rdflib.Graph) -> tuple[ConstructEntry, ...]:
    """Count and classify all SHACL constructs appearing in `shacl_graph`."""
    counts: Counter[str] = Counter()
    for ns in shacl_graph.subjects(RDF.type, SH.NodeShape):
        for pred in set(shacl_graph.predicates(ns, None)):
            if pred in (RDF.type, SH.property, SH.message, SH.name, SH.description):
                continue
            counts[_short_sh(pred)] += 1
        for ps in shacl_graph.objects(ns, SH.property):
            path_obj = shacl_graph.value(ps, SH.path)
            if path_obj is not None:
                if isinstance(path_obj, URIRef):
                    counts["sh:path"] += 1
                else:
                    counts["sh:compoundPath"] += 1
            for pred in set(shacl_graph.predicates(ps, None)):
                if pred in (SH.path, SH.message, SH.name, SH.description):
                    continue
                counts[_short_sh(pred)] += 1

    entries: list[ConstructEntry] = []
    for name, cnt in sorted(counts.items()):
        status, trans, note = _TRANSLATIONS.get(
            name, ("excluded", "none", "Unrecognized SHACL predicate")
        )
        entries.append(
            ConstructEntry(
                construct=name,
                count=cnt,
                status=status,
                translation=trans,
                note=note,
            )
        )
    return tuple(entries)


def write_fragment_report_all(
    shapes_dir: Path,
    out_path: Path = Path("build/fragment_report.json"),
) -> dict[str, Any]:
    """Generate and save `build/fragment_report.json` covering all registered shapes."""
    from semstream.compile.shacl2schema import fragment_report

    reg = yaml.safe_load((shapes_dir / "registry.yaml").read_text(encoding="utf-8"))
    reports = {}
    for shape_id in reg["shapes"]:
        rep = fragment_report(shape_id, shapes_dir=shapes_dir)
        reports[shape_id] = rep.to_dict()

    payload = {
        "context_file": reg["context_file"],
        "namespace": reg.get("namespace", "http://schema.org/"),
        "shapes": reports,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload
