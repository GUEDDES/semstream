"""Extract structured Violation tuples from a pySHACL validation report graph."""

from __future__ import annotations

from collections import deque
from typing import Optional

import rdflib
from rdflib import RDF, Namespace
from rdflib.term import Node

from semstream.types import Violation

SH = Namespace("http://www.w3.org/ns/shacl#")


def _local_name(node: Optional[Node], namespace: str = "http://schema.org/") -> str:
    if node is None:
        return ""
    s = str(node)
    if s.startswith(namespace):
        return s[len(namespace) :]
    if "#" in s:
        return s.rsplit("#", 1)[-1]
    if "/" in s:
        return s.rsplit("/", 1)[-1]
    return s


def _paths_from_root(
    data_graph: rdflib.Graph,
    root_node: Optional[Node],
    namespace: str,
) -> dict[Node, str]:
    """Compute shortest dotted paths from `root_node` to reachable nodes in `data_graph`."""
    if root_node is None:
        return {}
    paths: dict[Node, str] = {root_node: ""}
    queue: deque[Node] = deque([root_node])
    while queue:
        current = queue.popleft()
        prefix = paths[current]
        outgoing = sorted(
            ((pred, obj) for _, pred, obj in data_graph.triples((current, None, None))),
            key=lambda pair: (str(pair[0]), str(pair[1])),
        )
        for pred, obj in outgoing:
            if pred == RDF.type:
                continue
            if isinstance(obj, (rdflib.BNode, rdflib.URIRef)) and obj not in paths:
                step = _local_name(pred, namespace)
                paths[obj] = f"{prefix}.{step}" if prefix else step
                queue.append(obj)
    return paths


def extract_violations(
    report_graph: Optional[rdflib.Graph],
    data_graph: rdflib.Graph,
    root_node: Optional[Node],
    namespace: str = "http://schema.org/",
) -> tuple[Violation, ...]:
    """Transform a pySHACL report graph into deterministic structured `Violation` objects."""
    if report_graph is None:
        return ()

    node_paths = _paths_from_root(data_graph, root_node, namespace)
    violations: list[Violation] = []

    for result in report_graph.subjects(RDF.type, SH.ValidationResult):
        comp_node = report_graph.value(result, SH.sourceConstraintComponent)
        component = _local_name(comp_node, namespace) or "UnknownConstraintComponent"

        focus_node = report_graph.value(result, SH.focusNode)
        result_path = report_graph.value(result, SH.resultPath)

        prefix = node_paths.get(focus_node, "") if focus_node is not None else ""
        leaf = _local_name(result_path, namespace) if result_path is not None else ""
        if prefix and leaf:
            full_path = f"{prefix}.{leaf}"
        elif prefix:
            full_path = prefix
        else:
            full_path = leaf

        val_node = report_graph.value(result, SH.value)
        value_str = str(val_node) if val_node is not None else None

        msg_node = report_graph.value(result, SH.resultMessage)
        message = str(msg_node) if msg_node is not None else f"{component}@{full_path}"

        violations.append(
            Violation(
                component=component,
                path=full_path,
                value=value_str,
                message=message,
            )
        )

    violations.sort(key=lambda v: (v.path, v.component, v.value or "", v.message))
    return tuple(violations)
