"""Offline pySHACL validator with pinned Schema.org context and vacuous-conformance guard."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import rdflib
import yaml
from pyshacl import validate as pyshacl_validate
from rdflib import RDF, Namespace, URIRef

from semstream.rdf.jsonld import ContextProfileError, load_pinned_context, to_graph
from semstream.rdf.report import extract_violations
from semstream.types import Validation, Violation

SH = Namespace("http://www.w3.org/ns/shacl#")


class ShaclValidator:
    """Context-faithful SHACL validator (no inference, no network access)."""

    def __init__(
        self,
        shapes_dir: Path,
        context_path: Path,
        namespace: str = "http://schema.org/",
    ) -> None:
        self.shapes_dir = Path(shapes_dir)
        self.context_path = Path(context_path)
        self.namespace = namespace
        self.pinned_context = load_pinned_context(self.context_path)
        self._shape_cache: dict[str, tuple[rdflib.Graph, URIRef]] = {}
        self._registry = self._load_registry()

    def _load_registry(self) -> dict[str, dict[str, Any]]:
        reg_path = self.shapes_dir / "registry.yaml"
        if not reg_path.exists():
            return {}
        raw = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("shapes"), dict):
            return raw["shapes"]
        return {}

    def _resolve_shape(self, shape_id: str) -> tuple[rdflib.Graph, URIRef]:
        if shape_id in self._shape_cache:
            return self._shape_cache[shape_id]

        target_override: Optional[URIRef] = None
        if shape_id in self._registry:
            entry = self._registry[shape_id]
            shape_path = self.shapes_dir / entry["file"]
            if entry.get("target_class"):
                tc = str(entry["target_class"])
                target_override = URIRef(tc if "://" in tc else f"{self.namespace}{tc}")
        else:
            candidate = Path(shape_id)
            if candidate.suffix == "":
                candidate = candidate.with_suffix(".ttl")
            shape_path = candidate if candidate.is_absolute() else self.shapes_dir / candidate

        if not shape_path.exists():
            raise FileNotFoundError(f"SHACL shape file not found: {shape_path}")

        shacl_graph = rdflib.Graph()
        shacl_graph.parse(shape_path.as_posix(), format="turtle")

        primary_target = target_override or self._infer_primary_target_class(shacl_graph)
        self._shape_cache[shape_id] = (shacl_graph, primary_target)
        return shacl_graph, primary_target

    @staticmethod
    def _infer_primary_target_class(shacl_graph: rdflib.Graph) -> URIRef:
        """Select root NodeShape sh:targetClass (not referenced via sh:node)."""
        node_shapes = list(shacl_graph.subjects(RDF.type, SH.NodeShape))
        referenced = set(shacl_graph.objects(None, SH.node))
        roots = [s for s in node_shapes if s not in referenced]
        candidates = roots or node_shapes
        for shape in sorted(candidates, key=str):
            target = shacl_graph.value(shape, SH.targetClass)
            if isinstance(target, URIRef):
                return target
        raise ValueError("No sh:NodeShape with sh:targetClass found in SHACL graph")

    def validate(self, jsonld: dict[str, Any], shape_id: str) -> Validation:
        """Validate `jsonld` against `shape_id` using the pinned context and pySHACL."""
        t0 = time.perf_counter()
        if not isinstance(jsonld, dict):
            return Validation(
                conforms=False,
                vacuous=False,
                violations=(
                    Violation(
                        component="JsonTypeError",
                        path="",
                        value=type(jsonld).__name__,
                        message="Input document is not a JSON object",
                    ),
                ),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        try:
            data_graph, root_node = to_graph(jsonld, self.pinned_context)
        except ContextProfileError as exc:
            return Validation(
                conforms=False,
                vacuous=False,
                violations=(
                    Violation(
                        component="ContextProfileError",
                        path="@context",
                        value=str(jsonld.get("@context")),
                        message=str(exc),
                    ),
                ),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:
            return Validation(
                conforms=False,
                vacuous=False,
                violations=(
                    Violation(
                        component="JsonLdParseError",
                        path="",
                        value=None,
                        message=f"JSON-LD expansion error: {exc}",
                    ),
                ),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        shacl_graph, primary_target = self._resolve_shape(shape_id)

        # Vacuous conformance guard: the root node itself MUST carry the target class.
        if root_node is None or (root_node, RDF.type, primary_target) not in data_graph:
            return Validation(
                conforms=False,
                vacuous=True,
                violations=(
                    Violation(
                        component="VacuousConformanceGuard",
                        path="@type",
                        value=str(jsonld.get("@type")),
                        message=f"Root node does not carry target class {primary_target}",
                    ),
                ),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        try:
            conforms, report_graph, _ = pyshacl_validate(
                data_graph,
                shacl_graph=shacl_graph,
                inference="none",
                abort_on_first=False,
                meta_shacl=False,
            )
        except Exception as exc:
            return Validation(
                conforms=False,
                vacuous=False,
                violations=(
                    Violation(
                        component="ShaclEngineError",
                        path="",
                        value=None,
                        message=f"SHACL validation engine error: {exc}",
                    ),
                ),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        violations = (
            ()
            if conforms
            else extract_violations(report_graph, data_graph, root_node, namespace=self.namespace)
        )
        return Validation(
            conforms=bool(conforms),
            vacuous=False,
            violations=violations,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
