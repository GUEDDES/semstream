"""SHACL shape example validation and atomic constraint coverage verification (E03)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import rdflib
import yaml
from pyshacl import validate as pyshacl_validate
from rdflib import RDF, Namespace

from semstream.rdf.jsonld import to_graph
from semstream.rdf.report import extract_violations
from semstream.rdf.validate import ShaclValidator

SH = Namespace("http://www.w3.org/ns/shacl#")

PREDICATE_TO_COMPONENT: dict[rdflib.URIRef, str] = {
    SH.minCount: "MinCountConstraintComponent",
    SH.maxCount: "MaxCountConstraintComponent",
    SH.datatype: "DatatypeConstraintComponent",
    SH.minLength: "MinLengthConstraintComponent",
    SH.maxLength: "MaxLengthConstraintComponent",
    SH.pattern: "PatternConstraintComponent",
    SH["in"]: "InConstraintComponent",
    SH.hasValue: "HasValueConstraintComponent",
    SH.minInclusive: "MinInclusiveConstraintComponent",
    SH.maxInclusive: "MaxInclusiveConstraintComponent",
    SH.node: "NodeConstraintComponent",
    SH["or"]: "OrConstraintComponent",
    SH.nodeKind: "NodeKindConstraintComponent",
    SH.disjoint: "DisjointConstraintComponent",
    SH.lessThan: "LessThanConstraintComponent",
    SH.lessThanOrEquals: "LessThanOrEqualsConstraintComponent",
    SH.equals: "EqualsConstraintComponent",
}


def _local(node: rdflib.term.Node, namespace: str = "http://schema.org/") -> str:
    s = str(node)
    if s.startswith(namespace):
        return s[len(namespace) :]
    if "#" in s:
        return s.rsplit("#", 1)[-1]
    if "/" in s:
        return s.rsplit("/", 1)[-1]
    return s


@dataclass(frozen=True)
class ConstraintKey:
    """Unique atomic SHACL constraint within a shape file."""

    shape_name: str
    prop: str  # property local name, or "__closed__"
    component: str

    def as_str(self) -> str:
        return f"{self.shape_name}.{self.prop}:{self.component}"


@dataclass
class ShapeCheckReport:
    shape_id: str
    valid_checked: int
    invalid_checked: int
    extended_checked: int
    total_constraints: int
    covered_constraints: int
    missing_constraints: list[str]
    failures: list[str]

    @property
    def ok(self) -> bool:
        return not self.failures and not self.missing_constraints


def enumerate_constraints(
    shape_path: Path,
    namespace: str = "http://schema.org/",
) -> list[ConstraintKey]:
    """Enumerate every atomic SHACL constraint defined in `shape_path`."""
    g = rdflib.Graph()
    g.parse(shape_path.as_posix(), format="turtle")
    keys: set[ConstraintKey] = set()

    for node_shape in g.subjects(RDF.type, SH.NodeShape):
        sname = _local(node_shape, namespace)
        closed_val = g.value(node_shape, SH.closed)
        if closed_val is not None and bool(closed_val):
            keys.add(ConstraintKey(sname, "__closed__", "ClosedConstraintComponent"))

        for ps in g.objects(node_shape, SH.property):
            path_node = g.value(ps, SH.path)
            if path_node is None:
                continue
            prop_name = _local(path_node, namespace)
            for pred, comp in PREDICATE_TO_COMPONENT.items():
                if (ps, pred, None) in g:
                    keys.add(ConstraintKey(sname, prop_name, comp))

    return sorted(keys, key=lambda c: (c.shape_name, c.prop, c.component))


def check_all_shapes(shapes_dir: Path) -> list[ShapeCheckReport]:
    """Validate every registered shape's examples and verify 100% constraint coverage."""
    reg_path = shapes_dir / "registry.yaml"
    reg = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
    namespace = reg.get("namespace", "http://schema.org/")
    context_path = shapes_dir / reg["context_file"]
    validator = ShaclValidator(
        shapes_dir=shapes_dir, context_path=context_path, namespace=namespace
    )

    reports: list[ShapeCheckReport] = []
    for shape_id, entry in reg["shapes"].items():
        shape_file = shapes_dir / entry["file"]
        ex_dir = shapes_dir / entry["examples_dir"]
        exp_path = ex_dir / "expectations.yaml"
        failures: list[str] = []

        constraints = enumerate_constraints(shape_file, namespace=namespace)
        constraint_set = {c.as_str() for c in constraints}
        covered: set[str] = set()

        if not exp_path.exists():
            reports.append(
                ShapeCheckReport(
                    shape_id=shape_id,
                    valid_checked=0,
                    invalid_checked=0,
                    extended_checked=0,
                    total_constraints=len(constraints),
                    covered_constraints=0,
                    missing_constraints=sorted(constraint_set),
                    failures=[f"Missing expectations manifest: {exp_path}"],
                )
            )
            continue

        manifest = yaml.safe_load(exp_path.read_text(encoding="utf-8"))
        valid_files: list[str] = manifest.get("valid", [])
        invalid_specs: list[dict[str, Any]] = manifest.get("invalid", [])
        extended_specs: list[dict[str, Any]] = manifest.get("extended_invalid", [])

        if not valid_files:
            failures.append(f"{shape_id}: at least one valid example is required")

        for fname in valid_files:
            doc = json.loads((ex_dir / fname).read_text(encoding="utf-8"))
            res = validator.validate(doc, shape_id)
            if not res.conforms or res.vacuous:
                failures.append(f"{shape_id}/{fname}: expected valid, got {res.violations}")

        for spec in invalid_specs:
            fname = spec["file"]
            exp_comp = spec["expected_component"]
            exp_path_suffix = spec.get("expected_path_suffix")
            covers_key = spec["covers"]
            doc = json.loads((ex_dir / fname).read_text(encoding="utf-8"))
            res = validator.validate(doc, shape_id)
            if res.conforms:
                failures.append(
                    f"{shape_id}/{fname}: expected invalid ({exp_comp}), got conforms=True"
                )
                continue
            matched = False
            for v in res.violations:
                if v.component == exp_comp and (
                    not exp_path_suffix
                    or v.path == exp_path_suffix
                    or v.path.endswith(f".{exp_path_suffix}")
                ):
                    matched = True
                    break
            if not matched:
                actual = [(v.component, v.path) for v in res.violations]
                failures.append(
                    f"{shape_id}/{fname}: expected ({exp_comp}, {exp_path_suffix}), got {actual}"
                )
            elif covers_key in constraint_set:
                covered.add(covers_key)
            else:
                failures.append(f"{shape_id}/{fname}: unknown covers key {covers_key!r}")

        # Verify extended (uncompilable) shape constraints on merged core + extended graph
        ext_file = entry.get("extended_file")
        ext_checked = 0
        if ext_file:
            ext_path = shapes_dir / ext_file
            merged_shacl = rdflib.Graph()
            merged_shacl.parse(shape_file.as_posix(), format="turtle")
            merged_shacl.parse(ext_path.as_posix(), format="turtle")
            if not extended_specs:
                failures.append(
                    f"{shape_id}: extended shape {ext_file} has no extended_invalid example"
                )
            for spec in extended_specs:
                fname = spec["file"]
                exp_comp = spec["expected_component"]
                doc = json.loads((ex_dir / fname).read_text(encoding="utf-8"))
                # Must pass core shape alone, and fail merged core + extended with exp_comp
                core_res = validator.validate(doc, shape_id)
                if not core_res.conforms:
                    failures.append(
                        f"{shape_id}/{fname}: extended should satisfy core, "
                        f"got {core_res.violations}"
                    )
                    continue
                data_graph, root_node = to_graph(doc, validator.pinned_context)
                conforms, r_graph, _ = pyshacl_validate(
                    data_graph,
                    shacl_graph=merged_shacl,
                    inference="none",
                    abort_on_first=False,
                    meta_shacl=False,
                )
                viols = extract_violations(r_graph, data_graph, root_node, namespace=namespace)
                if conforms or not any(v.component == exp_comp for v in viols):
                    failures.append(
                        f"{shape_id}/{fname}: extended expected {exp_comp}, "
                        f"got conforms={conforms} viols={viols}"
                    )
                ext_checked += 1

        missing = sorted(constraint_set - covered)
        reports.append(
            ShapeCheckReport(
                shape_id=shape_id,
                valid_checked=len(valid_files),
                invalid_checked=len(invalid_specs),
                extended_checked=ext_checked,
                total_constraints=len(constraints),
                covered_constraints=len(covered),
                missing_constraints=missing,
                failures=failures,
            )
        )
    return reports
