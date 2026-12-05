"""Shape-derived prompt construction with zero dataset-specific rules (E05)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import rdflib
import yaml
from rdflib import RDF, Namespace, URIRef
from rdflib.collection import Collection

from semstream.types import Record

SH = Namespace("http://www.w3.org/ns/shacl#")
XSD = Namespace("http://www.w3.org/2001/XMLSchema#")


def _local(node: rdflib.term.Node, namespace: str) -> str:
    s = str(node)
    if s.startswith(namespace):
        return s[len(namespace) :]
    if "#" in s:
        return s.rsplit("#", 1)[-1]
    if "/" in s:
        return s.rsplit("/", 1)[-1]
    return s


def _describe_shape(
    g: rdflib.Graph,
    shape: rdflib.term.Node,
    shapes_by_node: dict[rdflib.term.Node, str],
    namespace: str,
) -> str:
    """Render a compact, shape-derived schema specification (tight prompt budget under 6 GB)."""
    req_parts: list[str] = []
    opt_parts: list[str] = []
    prop_shapes = sorted(
        g.objects(shape, SH.property),
        key=lambda ps: str(g.value(ps, SH.path) or ""),
    )
    for ps in prop_shapes:
        path = g.value(ps, SH.path)
        if not isinstance(path, URIRef):
            continue
        pname = _local(path, namespace)
        min_c = int(g.value(ps, SH.minCount) or 0)
        node_ref = g.value(ps, SH.node)
        if node_ref is not None and node_ref in shapes_by_node:
            sub_cls = shapes_by_node[node_ref]
            sub_desc = _describe_shape(g, node_ref, shapes_by_node, namespace)
            spec = f"{pname}({sub_cls}{{{sub_desc}}})"
        else:
            dt = g.value(ps, SH.datatype)
            or_list = g.value(ps, SH["or"])
            if dt is not None:
                t_tag = _local(dt, str(XSD))
                t_tag = {"string": "str", "integer": "int", "boolean": "bool"}.get(t_tag, t_tag)
            elif or_list is not None:
                alts = [
                    _local(g.value(a, SH.datatype), str(XSD))
                    for a in Collection(g, or_list)
                    if g.value(a, SH.datatype) is not None
                ]
                t_tag = (
                    "num"
                    if any("double" in a or "integer" in a for a in alts)
                    else "/".join(alts)
                )
            else:
                t_tag = "str"
            pat = g.value(ps, SH.pattern)
            pat_s = f":{pat}" if pat is not None else ""
            spec = f"{pname}:{t_tag}{pat_s}"

        if min_c >= 1:
            req_parts.append(spec)
        else:
            opt_parts.append(spec)

    parts = []
    if req_parts:
        parts.append("req=[" + ", ".join(req_parts) + "]")
    if opt_parts:
        parts.append("opt=[" + ", ".join(opt_parts) + "]")
    return "; ".join(parts)


class ShapePromptBuilder:
    """Derives compact system + user chat prompts directly from a SHACL shape and its example."""

    def __init__(self, shapes_dir: Path = Path("shapes")) -> None:
        self.shapes_dir = Path(shapes_dir)
        reg = yaml.safe_load((self.shapes_dir / "registry.yaml").read_text(encoding="utf-8"))
        self.namespace: str = reg.get("namespace", "http://schema.org/")
        self._registry: dict[str, dict[str, Any]] = reg["shapes"]
        self._system_cache: dict[str, str] = {}

    def system_prompt(self, shape_id: str) -> str:
        if shape_id in self._system_cache:
            return self._system_cache[shape_id]

        entry = self._registry[shape_id]
        shape_file = self.shapes_dir / entry["file"]
        target_class = entry["target_class"]

        g = rdflib.Graph()
        g.parse(shape_file.as_posix(), format="turtle")

        shapes_by_node: dict[rdflib.term.Node, str] = {}
        root_shape: rdflib.term.Node | None = None
        for ns in g.subjects(RDF.type, SH.NodeShape):
            tc = g.value(ns, SH.targetClass)
            if tc is not None:
                cls_name = _local(tc, self.namespace)
                shapes_by_node[ns] = cls_name
                if cls_name == target_class:
                    root_shape = ns

        if root_shape is None:
            raise ValueError(f"Root shape for {target_class} not found in {shape_file}")

        spec_str = _describe_shape(g, root_shape, shapes_by_node, self.namespace)

        # Load single canonical example from shapes/examples/<shape_id>/valid_01.json
        ex_path = self.shapes_dir / entry["examples_dir"] / "valid_01.json"
        ex_doc = json.loads(ex_path.read_text(encoding="utf-8"))
        ex_compact = self._compact_example(ex_doc, g, root_shape, self.namespace)

        sys_msg = (
            f'Convert the Input JSON into one valid Schema.org JSON-LD object '
            f'("@context":"https://schema.org", "@type":"{target_class}").\n'
            f"Closed schema: {spec_str}\n"
            "Use ONLY listed keys; copy factual values faithfully; omit unsupported optional keys; "
            "never emit null; output ONLY raw JSON.\n"
            f"Example: {json.dumps(ex_compact, ensure_ascii=False, separators=(',', ':'))}"
        )
        self._system_cache[shape_id] = sys_msg
        return sys_msg

    @staticmethod
    def _compact_example(
        doc: dict[str, Any],
        g: rdflib.Graph,
        root_shape: rdflib.term.Node,
        namespace: str,
    ) -> dict[str, Any]:
        """Keep only @context, @type, required properties, and 1 optional property."""
        req_keys: set[str] = set()
        for ps in g.objects(root_shape, SH.property):
            if int(g.value(ps, SH.minCount) or 0) >= 1:
                p = g.value(ps, SH.path)
                if isinstance(p, URIRef):
                    req_keys.add(_local(p, namespace))

        out: dict[str, Any] = {}
        opt_kept = 0
        for k, v in doc.items():
            if k in ("@context", "@type") or k in req_keys:
                out[k] = v[0] if isinstance(v, list) and v else v
            elif opt_kept < 1:
                out[k] = v[0] if isinstance(v, list) and v else v
                opt_kept += 1
        return out

    def build_messages(self, record: Record) -> list[dict[str, str]]:
        """Build identical system/user chat messages for FreeDecoder and ConstrainedDecoder."""
        sys_msg = self.system_prompt(record.shape_id)
        usr_msg = f"Input JSON:\n{json.dumps(record.payload, ensure_ascii=False)}"
        return [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": usr_msg},
        ]
