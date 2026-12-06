"""Pure-Python, zero-model executor for declarative JSON mappings (B-map, E13)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from semstream.data.gold_normalize import NodeSpec, load_shape_specs
from semstream.mapping.dsl import MappingSpec
from semstream.mapping.functions import apply_function


def resolve_source_path(payload: dict[str, Any], source_path: str) -> Any:
    """Resolve dot/index/wildcard path (`a.b`, `items[0].name`, `creators[*].name`) in `payload`."""
    cur: Any = payload
    tokens = [t for t in source_path.replace("]", "").replace("[", ".").split(".") if t != ""]

    def _step(obj: Any, idx: int) -> Any:
        if obj is None or idx >= len(tokens):
            return obj
        tok = tokens[idx]
        if tok == "*":
            if isinstance(obj, list):
                out = [_step(el, idx + 1) for el in obj]
                return [x for x in out if x is not None]
            return None
        if isinstance(obj, list):
            if tok.isdigit():
                i = int(tok)
                return _step(obj[i], idx + 1) if 0 <= i < len(obj) else None
            # Implicit map over list of dicts when accessing a key directly
            out = [_step(el, idx) for el in obj if isinstance(el, dict)]
            out = [x for x in out if x is not None]
            return out if out else None
        if isinstance(obj, dict):
            return _step(obj.get(tok), idx + 1)
        return None

    return _step(cur, 0)


def _set_nested_value(
    doc: dict[str, Any],
    target_path: str,
    value: Any,
    root_cls: str,
    all_specs: dict[str, NodeSpec],
) -> None:
    """Place `value` at `target_path`, populating `@type` on nested nodes per SHACL shape."""
    if value is None:
        return
    parts = target_path.split(".")
    cur_doc = doc
    cur_cls = root_cls

    for depth, part in enumerate(parts[:-1]):
        spec = all_specs.get(cur_cls)
        pspec = spec.properties.get(part) if spec else None
        nested_cls = pspec.nested_class if pspec else None
        is_multi = pspec is not None and (pspec.max_count is None or pspec.max_count > 1)

        if is_multi and isinstance(value, list) and depth == len(parts) - 2:
            # Map a list of values into a list of nested objects (e.g. author[*].name)
            leaf_key = parts[-1]
            existing = cur_doc.get(part)
            nodes: list[dict[str, Any]] = (
                existing
                if isinstance(existing, list)
                else ([existing] if isinstance(existing, dict) else [])
            )
            max_items = pspec.max_count if (pspec and pspec.max_count is not None) else len(value)
            for idx, v in enumerate(value[:max_items]):
                if v is None or v == "":
                    continue
                while len(nodes) <= idx:
                    nodes.append({"@type": nested_cls} if nested_cls else {})
                nodes[idx][leaf_key] = v
            if nodes:
                cur_doc[part] = nodes
            return

        nxt = cur_doc.get(part)
        if not isinstance(nxt, dict):
            nxt = {"@type": nested_cls} if nested_cls else {}
            cur_doc[part] = nxt
        elif nested_cls and "@type" not in nxt:
            nxt["@type"] = nested_cls
        cur_doc = nxt
        if nested_cls:
            cur_cls = nested_cls

    leaf = parts[-1]
    spec = all_specs.get(cur_cls)
    pspec = spec.properties.get(leaf) if spec else None
    if isinstance(value, list):
        cleaned = [x for x in value if x is not None and x != ""]
        if not cleaned:
            return
        if pspec and pspec.max_count == 1:
            cur_doc[leaf] = cleaned[0]
        elif pspec and pspec.max_count is not None:
            cur_doc[leaf] = cleaned[: pspec.max_count]
        else:
            cur_doc[leaf] = cleaned
    else:
        cur_doc[leaf] = value


def execute_mapping(
    spec: MappingSpec,
    payload: dict[str, Any],
    *,
    shapes_dir: Path = Path("shapes"),
    specs_cache: Optional[dict[str, tuple[str, dict[str, NodeSpec]]]] = None,
) -> dict[str, Any]:
    """Execute a declarative `MappingSpec` on `payload` in pure Python (no LLM call)."""
    if specs_cache is not None and spec.shape_id in specs_cache:
        root_cls, all_specs = specs_cache[spec.shape_id]
    else:
        root_cls, all_specs = load_shape_specs(spec.shape_id, shapes_dir=shapes_dir)
        if specs_cache is not None:
            specs_cache[spec.shape_id] = (root_cls, all_specs)

    out: dict[str, Any] = {
        "@context": "https://schema.org",
        "@type": spec.target_class or root_cls,
    }

    for k, v in spec.constants.items():
        if k.startswith("@"):
            continue
        _set_nested_value(out, k, v, root_cls, all_specs)

    for rule in spec.rules:
        raw_val = resolve_source_path(payload, rule.source_path)
        if raw_val is None:
            continue
        if isinstance(raw_val, list) and rule.fn not in ("first_item", "join"):
            mapped = [apply_function(rule.fn, x, rule.arg) for x in raw_val]
            mapped = [x for x in mapped if x is not None and x != ""]
            val: Any = mapped if mapped else None
        else:
            val = apply_function(rule.fn, raw_val, rule.arg)
        if val is not None and val != "":
            _set_nested_value(out, rule.target, val, root_cls, all_specs)

    return out
