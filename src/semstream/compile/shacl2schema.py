"""Context-relative SHACL-to-JSON-Schema compiler (profiles `check` and `decode`).

Soundness target: every JSON document accepted by the compiled schema (under either `check`
or `decode`) expands via the pinned Schema.org context to an RDF graph that conforms to the
SHACL shape under pySHACL (inference='none') and passes the root-node vacuous-conformance guard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import rdflib
import yaml
from rdflib import RDF, Namespace, URIRef
from rdflib.collection import Collection

from semstream.compile.fragment import (
    EXPLICITLY_EXCLUDED_PREDICATES,
    SUPPORTED_NODE_PREDICATES,
    SUPPORTED_PROPERTY_PREDICATES,
    FragmentReport,
    UnsupportedConstraint,
    inspect_graph_constructs,
)
from semstream.rdf.jsonld import keyword_aliases, load_pinned_context

SH = Namespace("http://www.w3.org/ns/shacl#")
XSD = Namespace("http://www.w3.org/2001/XMLSchema#")

PLAIN_KEY_PATTERN = "^[A-Za-z][A-Za-z0-9_]*$"
SAFE_IRI_PATTERN = r"^https?://[^\s\"'<>]+$"
NUMERIC_DATATYPES = frozenset({XSD.integer, XSD.double, XSD.decimal, XSD.float})


def _local(iri: rdflib.term.Node, namespace: str) -> str:
    if not isinstance(iri, URIRef):
        raise UnsupportedConstraint(f"Expected bare IRI, got {iri!r}")
    s = str(iri)
    if not s.startswith(namespace):
        raise UnsupportedConstraint(f"IRI outside namespace {namespace}: {s}")
    return s[len(namespace) :]


def _context_coercion(ctx: dict[str, Any], key: str) -> Optional[str]:
    defn = ctx.get(key)
    if isinstance(defn, dict):
        coerc = defn.get("@type")
        if isinstance(coerc, str):
            return coerc
    return None


def _rdf_literal_to_json(node: rdflib.term.Node) -> Any:
    if isinstance(node, rdflib.Literal):
        py = node.toPython()
        if isinstance(py, (str, int, float, bool)):
            return py
        return str(node)
    raise UnsupportedConstraint(f"Non-literal constant in sh:in/sh:hasValue: {node!r}")


def _datatype_schema(dts: set[URIRef], coercion: Optional[str], namespace: str) -> dict[str, Any]:
    """Map a SHACL datatype set + context coercion to a sound JSON Schema value type."""
    if coercion is not None:
        if coercion == "@id":
            raise UnsupportedConstraint(
                "Context coerces term to @id (IRI); sh:datatype on string literal cannot hold"
            )
        # Context coerces JSON string to a typed literal (e.g. schema:Date)
        expected_iri = URIRef(coercion if "://" in coercion else f"{namespace}{coercion}")
        if dts == {expected_iri}:
            return {"type": "string"}
        raise UnsupportedConstraint(
            f"Context coerces values to {coercion!r} ({expected_iri}), "
            f"incompatible with sh:datatype {sorted(map(str, dts))}"
        )

    if dts == {XSD.string}:
        return {"type": "string"}
    if dts == {XSD.boolean}:
        return {"type": "boolean"}
    if dts == {XSD.integer}:
        return {"type": "integer"}
    # A JSON number expands to xsd:integer or xsd:double depending on its lexical form;
    # "type": "number" is sound only when both xsd:integer and xsd:double are admitted.
    if XSD.integer in dts and XSD.double in dts and dts <= NUMERIC_DATATYPES:
        return {"type": "number"}
    raise UnsupportedConstraint(f"Datatype set not soundly compilable: {sorted(map(str, dts))}")


def compile_shape_graph(
    shacl_graph: rdflib.Graph,
    pinned_context: dict[str, Any],
    root_class: str,
    profile: Literal["check", "decode"] = "check",
    namespace: str = "http://schema.org/",
) -> dict[str, Any]:
    """Compile a SHACL rdflib Graph into a sound Draft 2020-12 JSON Schema."""
    if profile not in ("check", "decode"):
        raise ValueError(f"Unsupported profile: {profile!r}")

    aliases = keyword_aliases(pinned_context)
    type_keys = ["@type"] + aliases.get("@type", [])
    forbidden_alias_keys = [k for kw, ks in aliases.items() if kw != "@type" for k in ks]
    id_keys = ["@id"] + aliases.get("@id", [])

    # Collect all NodeShapes and their targeted classes
    shapes: dict[rdflib.term.Node, str] = {}
    for shape in shacl_graph.subjects(RDF.type, SH.NodeShape):
        target = shacl_graph.value(shape, SH.targetClass)
        if target is None:
            raise UnsupportedConstraint(f"NodeShape without sh:targetClass: {shape}")
        shapes[shape] = _local(target, namespace)

    targeted = sorted(set(shapes.values()))
    if root_class not in targeted:
        raise UnsupportedConstraint(f"No sh:NodeShape targets root class {root_class!r}")

    defs: dict[str, Any] = {}
    if profile == "check":
        # Any untyped nested node must never carry a targeted class, any @id/alias,
        # any JSON-LD framing keyword (@context, @reverse, @graph, @set, @list, @value),
        # or any context-coerced @id key with an invalid IRI.
        safe_type_item: dict[str, Any] = {
            "type": "string",
            "pattern": PLAIN_KEY_PATTERN,
            "not": {"enum": targeted},
        }
        defs["_safe_type"] = {
            "anyOf": [
                safe_type_item,
                {"type": "array", "items": safe_type_item, "minItems": 1},
            ]
        }
        node_props: dict[str, Any] = {
            **{k: {"$ref": "#/$defs/_safe_type"} for k in type_keys},
            **{k: False for k in sorted(set(id_keys + forbidden_alias_keys))},
        }
        # If the pinned context coerces any plain keys to @id, restrict them to valid IRIs
        for term, defn in pinned_context.items():
            if isinstance(defn, dict) and defn.get("@type") == "@id" and term not in node_props:
                node_props[term] = {"type": "string", "pattern": SAFE_IRI_PATTERN}

        defs["_any_node"] = {
            "type": "object",
            "propertyNames": {"anyOf": [{"const": "@type"}, {"pattern": PLAIN_KEY_PATTERN}]},
            "properties": node_props,
            "additionalProperties": {"$ref": "#/$defs/_any_value"},
        }
        single_choices = [
            {"type": "string"},
            {"type": "number"},
            {"type": "boolean"},
            {"$ref": "#/$defs/_any_node"},
        ]
        defs["_any_single"] = {"anyOf": single_choices}
        defs["_any_value"] = {
            "anyOf": single_choices
            + [
                {
                    "type": "array",
                    "items": {"$ref": "#/$defs/_any_single"},
                    "minItems": 1,
                    "uniqueItems": True,
                }
            ]
        }
        any_single: dict[str, Any] = {"$ref": "#/$defs/_any_single"}
    else:
        # In decode profile, untyped properties conservatively restrict to plain strings
        any_single = {"type": "string"}

    def _value_schema(ps: rdflib.term.Node, key: str) -> dict[str, Any]:
        # Reject explicitly excluded predicates first with clear diagnostics
        preds = set(shacl_graph.predicates(ps, None))
        excluded = preds & EXPLICITLY_EXCLUDED_PREDICATES
        if excluded:
            raise UnsupportedConstraint(
                f"{key}: excluded SHACL construct(s) {sorted(map(str, excluded))}"
            )
        unknown = preds - SUPPORTED_PROPERTY_PREDICATES
        if unknown:
            raise UnsupportedConstraint(
                f"{key}: unsupported property constraint(s) {sorted(map(str, unknown))}"
            )

        dts: set[URIRef] = set()
        for dt in shacl_graph.objects(ps, SH.datatype):
            if not isinstance(dt, URIRef):
                raise UnsupportedConstraint(f"{key}: non-IRI sh:datatype {dt!r}")
            dts.add(dt)

        or_list = shacl_graph.value(ps, SH["or"])
        if or_list is not None:
            if dts:
                raise UnsupportedConstraint(f"{key}: sh:or combined with sh:datatype")
            for alt in Collection(shacl_graph, or_list):
                alt_preds = set(shacl_graph.predicates(alt, None))
                if alt_preds != {SH.datatype}:
                    raise UnsupportedConstraint(
                        f"{key}: sh:or alternative must be bare sh:datatype, got {alt_preds}"
                    )
                for dt in shacl_graph.objects(alt, SH.datatype):
                    if not isinstance(dt, URIRef):
                        raise UnsupportedConstraint(f"{key}: non-IRI datatype in sh:or: {dt!r}")
                    dts.add(dt)

        node_ref = shacl_graph.value(ps, SH.node)
        node_kind = shacl_graph.value(ps, SH.nodeKind)
        coercion = _context_coercion(pinned_context, key)

        string_facets = [
            p
            for p in (SH.minLength, SH.maxLength, SH.pattern)
            if shacl_graph.value(ps, p) is not None
        ]
        num_facets = [
            p for p in (SH.minInclusive, SH.maxInclusive) if shacl_graph.value(ps, p) is not None
        ]

        if node_ref is not None:
            if dts or node_kind or string_facets or num_facets:
                raise UnsupportedConstraint(f"{key}: sh:node combined with literal constraints")
            if node_ref not in shapes:
                raise UnsupportedConstraint(f"{key}: sh:node references unknown shape {node_ref}")
            return {"$ref": f"#/$defs/{shapes[node_ref]}"}

        if node_kind is not None:
            if node_kind == SH.IRI:
                if coercion != "@id":
                    raise UnsupportedConstraint(
                        f"{key}: sh:nodeKind sh:IRI requires context @type:'@id' coercion"
                    )
                schema: dict[str, Any] = {"type": "string", "pattern": SAFE_IRI_PATTERN}
            elif node_kind == SH.Literal and dts:
                schema = _datatype_schema(dts, coercion, namespace)
            else:
                raise UnsupportedConstraint(f"{key}: unsupported sh:nodeKind {node_kind}")
        elif not dts:
            if string_facets or num_facets:
                raise UnsupportedConstraint(f"{key}: literal facets without sh:datatype")
            if coercion == "@id":
                return {"type": "string", "pattern": SAFE_IRI_PATTERN}
            schema = dict(any_single)
        else:
            schema = _datatype_schema(dts, coercion, namespace)

        # Apply string facets
        if schema.get("type") == "string":
            min_len = shacl_graph.value(ps, SH.minLength)
            if min_len is not None:
                schema["minLength"] = int(min_len)
            max_len = shacl_graph.value(ps, SH.maxLength)
            if max_len is not None:
                schema["maxLength"] = int(max_len)
            pat = shacl_graph.value(ps, SH.pattern)
            if pat is not None:
                schema["pattern"] = str(pat)
        elif string_facets:
            raise UnsupportedConstraint(f"{key}: string facets on non-string type {schema}")

        # Apply numeric range facets
        if schema.get("type") in ("integer", "number"):
            min_inc = shacl_graph.value(ps, SH.minInclusive)
            if min_inc is not None:
                val = min_inc.toPython()
                schema["minimum"] = int(val) if schema["type"] == "integer" else float(val)
            max_inc = shacl_graph.value(ps, SH.maxInclusive)
            if max_inc is not None:
                val = max_inc.toPython()
                schema["maximum"] = int(val) if schema["type"] == "integer" else float(val)
        elif num_facets:
            raise UnsupportedConstraint(f"{key}: numeric facets on non-numeric type {schema}")

        # Apply sh:in / sh:hasValue
        in_list = shacl_graph.value(ps, SH["in"])
        if in_list is not None:
            values = [_rdf_literal_to_json(v) for v in Collection(shacl_graph, in_list)]
            schema["enum"] = values
        has_val = shacl_graph.value(ps, SH.hasValue)
        if has_val is not None:
            jv = _rdf_literal_to_json(has_val)
            if profile == "check":
                schema["const"] = jv
            else:
                schema["enum"] = [jv]

        return schema

    def _node_schema(shape: rdflib.term.Node, is_root: bool) -> dict[str, Any]:
        preds = set(shacl_graph.predicates(shape, None))
        excluded = preds & EXPLICITLY_EXCLUDED_PREDICATES
        if excluded:
            raise UnsupportedConstraint(
                f"NodeShape {shape}: excluded construct(s) {sorted(map(str, excluded))}"
            )
        extra = preds - SUPPORTED_NODE_PREDICATES
        if extra:
            raise UnsupportedConstraint(
                f"NodeShape {shape} uses unsupported {sorted(map(str, extra))}"
            )
        closed = shacl_graph.value(shape, SH.closed)
        if closed is None or not bool(closed):
            raise UnsupportedConstraint(f"Open NodeShape outside compilable fragment: {shape}")

        ign = shacl_graph.value(shape, SH.ignoredProperties)
        if ign is not None:
            ign_set = set(Collection(shacl_graph, ign))
            if not (ign_set <= {RDF.type}):
                raise UnsupportedConstraint(
                    f"NodeShape {shape} ignores properties beyond rdf:type: {ign_set}"
                )

        props: dict[str, Any] = {}
        required: list[str] = []

        prop_shapes = sorted(
            shacl_graph.objects(shape, SH.property),
            key=lambda ps: (
                0 if int(shacl_graph.value(ps, SH.minCount) or 0) >= 1 else 1,
                str(shacl_graph.value(ps, SH.path) or ""),
            ),
        )
        for ps in prop_shapes:
            path_node = shacl_graph.value(ps, SH.path)
            if path_node is None or not isinstance(path_node, URIRef):
                raise UnsupportedConstraint(f"Compound or missing sh:path: {path_node!r}")
            key = _local(path_node, namespace)
            if key in props:
                raise UnsupportedConstraint(f"Duplicate sh:property for {key!r} on {shape}")

            val_schema = _value_schema(ps, key)
            min_c = int(shacl_graph.value(ps, SH.minCount) or 0)
            max_c_node = shacl_graph.value(ps, SH.maxCount)
            max_c = int(max_c_node) if max_c_node is not None else None

            if max_c == 1 or (profile == "decode" and min_c <= 1):
                props[key] = val_schema
            else:
                arr: dict[str, Any] = {
                    "type": "array",
                    "items": val_schema,
                    "minItems": max(1, min_c),
                }
                if profile == "check":
                    arr["uniqueItems"] = True
                if max_c is not None:
                    arr["maxItems"] = max_c
                props[key] = arr if min_c > 1 else {"anyOf": [val_schema, arr]}

            if min_c >= 1:
                required.append(key)

        class_name = shapes[shape]
        type_schema = (
            {"const": class_name}
            if profile == "check"
            else {"type": "string", "enum": [class_name]}
        )
        out_props: dict[str, Any] = {}
        if is_root:
            ctx_schema = (
                {"const": "https://schema.org"}
                if profile == "check"
                else {"type": "string", "enum": ["https://schema.org"]}
            )
            out_props["@context"] = ctx_schema
            out_props["@type"] = type_schema
            required = ["@context", "@type"] + required
        else:
            out_props["@type"] = type_schema
            required = ["@type"] + required

        out_props.update(props)
        return {
            "type": "object",
            "properties": out_props,
            "required": required,
            "additionalProperties": False,
        }

    root_shape = next(s for s, name in shapes.items() if name == root_class)
    for shape, name in sorted(shapes.items(), key=lambda pair: pair[1]):
        if shape != root_shape:
            defs[name] = _node_schema(shape, is_root=False)

    schema: dict[str, Any] = {"$schema": "https://json-schema.org/draft/2020-12/schema"}
    schema.update(_node_schema(root_shape, is_root=True))
    if defs:
        schema["$defs"] = defs
    return schema


def _load_shape_spec(
    shape_id: str,
    shapes_dir: Path,
    context_path: Optional[Path] = None,
) -> tuple[rdflib.Graph, dict[str, Any], str, str, Optional[Path]]:
    reg_path = shapes_dir / "registry.yaml"
    reg = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
    namespace = reg.get("namespace", "http://schema.org/")
    ctx_path = context_path or (shapes_dir / reg["context_file"])
    pinned_ctx = load_pinned_context(ctx_path)

    entry = reg["shapes"][shape_id]
    shape_file = shapes_dir / entry["file"]
    g = rdflib.Graph()
    g.parse(shape_file.as_posix(), format="turtle")

    ext_file = shapes_dir / entry["extended_file"] if entry.get("extended_file") else None
    return g, pinned_ctx, entry["target_class"], namespace, ext_file


def compile_shape(
    shape_id: str,
    profile: Literal["check", "decode"] = "check",
    shapes_dir: Path = Path("shapes"),
    context_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Compile a registered shape by `shape_id` for profile `check` or `decode`."""
    g, pinned_ctx, root_class, namespace, _ = _load_shape_spec(shape_id, shapes_dir, context_path)
    return compile_shape_graph(
        g, pinned_ctx, root_class=root_class, profile=profile, namespace=namespace
    )


def fragment_report(
    shape_id: str,
    shapes_dir: Path = Path("shapes"),
    context_path: Optional[Path] = None,
) -> FragmentReport:
    """Return a structured `FragmentReport` for `shape_id` (core and extended shapes)."""
    g, _, root_class, _, ext_file = _load_shape_spec(shape_id, shapes_dir, context_path)
    core_entries = inspect_graph_constructs(g)
    ext_entries: tuple = ()
    if ext_file and ext_file.exists():
        ext_g = rdflib.Graph()
        ext_g.parse(ext_file.as_posix(), format="turtle")
        ext_entries = inspect_graph_constructs(ext_g)

    approximations = (
        "Canonical JSON-LD subset only: no null, @id/id, @graph/@reverse/@set/@list/@value, "
        "or nested @context.",
        "Nested NodeShapes always emit explicit @type.",
        "decode profile restricts optional/singleton-capable multi-valued properties "
        "(minCount <= 1) to single values so token masks need not enforce set uniqueItems.",
        "decode profile restricts untyped SHACL properties to plain strings.",
    )
    return FragmentReport(
        shape_id=shape_id,
        target_class=root_class,
        constructs=core_entries,
        extended_constructs=ext_entries,
        approximations=approximations,
    )
