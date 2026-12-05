"""Offline JSON-LD expansion using a pinned Schema.org context."""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import rdflib
from rdflib import RDF, BNode, URIRef
from rdflib.plugins.parsers import jsonld as _rdflib_jsonld
from rdflib.plugins.shared.jsonld.context import Context as _JsonLdContext
from rdflib.term import Node

from semstream.io.hashing import sha256_file

_COMPILED_CTX_CACHE: dict[int, tuple[dict[str, Any], _JsonLdContext]] = {}
_JSONLD_PARSER = _rdflib_jsonld.Parser(generalized_rdf=False)


def _get_compiled_context(pinned_context: dict[str, Any]) -> _JsonLdContext:
    """Return a cached compiled rdflib JSON-LD Context for `pinned_context`."""
    key = id(pinned_context)
    cached = _COMPILED_CTX_CACHE.get(key)
    if cached is not None and cached[0] is pinned_context:
        return cached[1]
    compiled = _JsonLdContext(source=pinned_context)
    _COMPILED_CTX_CACHE[key] = (pinned_context, compiled)
    return compiled


ALLOWED_SCHEMA_CONTEXTS = frozenset(
    {
        "http://schema.org",
        "https://schema.org",
        "http://schema.org/",
        "https://schema.org/",
    }
)


class ContextProfileError(ValueError):
    """Raised when a JSON-LD document violates the pinned Schema.org context profile."""


def load_pinned_context(
    context_path: Path,
    sha256_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Load the pinned JSON-LD context and verify its SHA-256 checksum if available."""
    ctx_file = Path(context_path)
    if not ctx_file.exists():
        raise FileNotFoundError(f"Pinned context file not found: {ctx_file}")

    checksum_file = sha256_path if sha256_path is not None else ctx_file.with_suffix(".sha256")
    if checksum_file.exists():
        expected = checksum_file.read_text(encoding="utf-8").strip().split()[0].lower()
        actual = sha256_file(ctx_file).lower()
        if actual != expected:
            raise ContextProfileError(
                f"Pinned context SHA-256 mismatch for {ctx_file}: expected {expected}, got {actual}"
            )

    doc = json.loads(ctx_file.read_text(encoding="utf-8"))
    if isinstance(doc, dict) and isinstance(doc.get("@context"), dict):
        return doc["@context"]
    if isinstance(doc, dict):
        return doc
    raise ContextProfileError(f"Invalid context document format in {ctx_file}")


def keyword_aliases(pinned_context: dict[str, Any]) -> dict[str, list[str]]:
    """Return mapping from JSON-LD keywords (e.g. '@type', '@id') to context aliases."""
    aliases: dict[str, list[str]] = {}
    for term, definition in pinned_context.items():
        if isinstance(definition, str) and definition.startswith("@"):
            aliases.setdefault(definition, []).append(term)
    return aliases


def find_null_keys(doc: Any, prefix: str = "") -> list[str]:
    """Return sorted dotted paths of keys whose value is JSON `null` (`None`)."""
    found: list[str] = []
    if isinstance(doc, dict):
        for key, value in doc.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if value is None:
                found.append(path)
            else:
                found.extend(find_null_keys(value, path))
    elif isinstance(doc, list):
        for idx, item in enumerate(doc):
            path = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            if item is None:
                found.append(path)
            else:
                found.extend(find_null_keys(item, path))
    return sorted(found)


def count_null_keys(doc: Any) -> int:
    """Count keys whose value is JSON `null` (`None`) in `doc`."""
    return len(find_null_keys(doc))


def _sanitize_nested_contexts(obj: Any, pinned_context: dict[str, Any]) -> Any:
    """Block any remote @context URL inside nested objects while preserving offline inline dicts."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "@context":
                if isinstance(v, str):
                    if v.strip() in ALLOWED_SCHEMA_CONTEXTS:
                        out[k] = pinned_context
                    else:
                        raise ContextProfileError(f"Disallowed nested @context URL: {v!r}")
                elif isinstance(v, dict):
                    out[k] = _sanitize_nested_contexts(v, pinned_context)
                elif isinstance(v, list):
                    sanitized_list = []
                    for item in v:
                        if isinstance(item, str):
                            if item.strip() in ALLOWED_SCHEMA_CONTEXTS:
                                sanitized_list.append(pinned_context)
                            else:
                                raise ContextProfileError(
                                    f"Disallowed nested @context URL in list: {item!r}"
                                )
                        elif isinstance(item, dict):
                            sanitized_list.append(_sanitize_nested_contexts(item, pinned_context))
                        else:
                            raise ContextProfileError(f"Disallowed nested @context entry: {item!r}")
                    out[k] = sanitized_list
                else:
                    raise ContextProfileError(f"Invalid nested @context value: {v!r}")
            else:
                out[k] = _sanitize_nested_contexts(v, pinned_context)
        return out
    if isinstance(obj, list):
        return [_sanitize_nested_contexts(item, pinned_context) for item in obj]
    return obj


def prepare_document(
    doc: dict[str, Any],
    pinned_context: dict[str, Any],
) -> dict[str, Any]:
    """Validate the top-level @context profile and inline the pinned Schema.org context."""
    if not isinstance(doc, dict):
        raise ContextProfileError(f"Expected JSON object, got {type(doc).__name__}")
    raw_ctx = doc.get("@context")
    if not isinstance(raw_ctx, str) or raw_ctx.strip() not in ALLOWED_SCHEMA_CONTEXTS:
        raise ContextProfileError(
            f"Top-level @context must be one of {sorted(ALLOWED_SCHEMA_CONTEXTS)}, got {raw_ctx!r}"
        )
    prepared = copy.deepcopy(doc)
    prepared["@context"] = pinned_context
    for key in list(prepared.keys()):
        if key != "@context":
            prepared[key] = _sanitize_nested_contexts(prepared[key], pinned_context)
    return prepared


def _explicit_root_id(doc: dict[str, Any], id_keys: list[str]) -> Optional[str]:
    for key in id_keys:
        val = doc.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _parse_prepared_to_graph(
    prepared: dict[str, Any],
    pinned_context: dict[str, Any],
) -> rdflib.Graph:
    """Parse a prepared JSON-LD dict offline using the cached compiled Context."""
    compiled_ctx = _get_compiled_context(pinned_context)
    body = {k: v for k, v in prepared.items() if k != "@context"}
    dataset = rdflib.Dataset()
    _JSONLD_PARSER.parse(body, compiled_ctx, dataset)
    return dataset.default_graph


def _identify_root_node(
    graph: rdflib.Graph,
    doc: dict[str, Any],
    pinned_context: dict[str, Any],
) -> Optional[Node]:
    """Identify the RDF node corresponding to the top-level JSON-LD object."""
    if len(graph) == 0:
        return None

    aliases = keyword_aliases(pinned_context)
    id_keys = ["@id"] + aliases.get("@id", [])
    explicit_id = _explicit_root_id(doc, id_keys)
    if explicit_id is not None:
        if explicit_id.startswith("_:"):
            cand: Node = BNode(explicit_id[2:])
            if (cand, None, None) in graph or (None, None, cand) in graph:
                return cand
        else:
            cand = URIRef(explicit_id)
            if (cand, None, None) in graph or (None, None, cand) in graph:
                return cand
            for subj in graph.subjects():
                if isinstance(subj, URIRef) and str(subj).endswith(explicit_id):
                    return subj

    subjects = set(graph.subjects())
    in_degree: Counter[Node] = Counter()
    for _, _, obj in graph:
        if obj in subjects:
            in_degree[obj] += 1

    zero_in = [s for s in subjects if in_degree[s] == 0]
    if len(zero_in) == 1:
        return zero_in[0]
    if len(zero_in) > 1:
        typed_zero = [s for s in zero_in if (s, RDF.type, None) in graph]
        if len(typed_zero) == 1:
            return typed_zero[0]
        if typed_zero:
            return sorted(typed_zero, key=str)[0]
        return sorted(zero_in, key=str)[0]

    # Cycle or @reverse at root: all subjects have incoming edges.
    probe = copy.deepcopy(doc)
    sentinel = "urn:semstream:root-probe"
    probe["@id"] = sentinel
    probe_prepared = prepare_document(probe, pinned_context)
    probe_graph = _parse_prepared_to_graph(probe_prepared, pinned_context)
    sentinel_node = URIRef(sentinel)
    probe_types = set(probe_graph.objects(sentinel_node, RDF.type))
    if probe_types:
        for subj in sorted(subjects, key=str):
            if probe_types <= set(graph.objects(subj, RDF.type)):
                return subj
    return sorted(subjects, key=str)[0] if subjects else None


def to_graph(
    doc: dict[str, Any],
    pinned_context: dict[str, Any],
) -> tuple[rdflib.Graph, Optional[Node]]:
    """Expand `doc` into an rdflib Graph strictly offline using `pinned_context`.

    Returns `(graph, root_node)`. Raises `ContextProfileError` if `@context` violates the profile.
    """
    prepared = prepare_document(doc, pinned_context)
    graph = _parse_prepared_to_graph(prepared, pinned_context)
    root_node = _identify_root_node(graph, doc, pinned_context)
    return graph, root_node
