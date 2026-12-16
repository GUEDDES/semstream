"""Differential soundness verification of compiled JSON Schemas against pySHACL (E04).

Combines:
  1. All shape examples (valid + invalid)
  2. Archived corpus (when validating `product` and nano-sem-impl is available)
  3. 37 hand-crafted mutation operators adapted per shape
  4. Random valid-by-schema documents generated via `hypothesis-jsonschema` (check + decode)
  5. Random multi-step mutation chains

Soundness violation: schema accepts a document that pySHACL rejects (`unsound` must be 0).
"""

from __future__ import annotations

import copy
import json
import os
import random
import sqlite3
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import jsonschema
import yaml
from hypothesis import HealthCheck, Phase, settings
from hypothesis_jsonschema import from_schema

from semstream.compile.shacl2schema import compile_shape
from semstream.rdf.validate import ShaclValidator


def _cap_unbounded_containers(node: Any, max_items: int = 3) -> None:
    """Bound unbounded arrays/strings in a generator sub-schema for fast Hypothesis sampling."""
    if isinstance(node, dict):
        if node.get("type") == "array":
            min_it = int(node.get("minItems", 0))
            cur_max = node.get("maxItems")
            target = max(min_it, max_items)
            node["maxItems"] = min(int(cur_max), target) if cur_max is not None else target
        if (
            node.get("type") == "string"
            and "pattern" not in node
            and "enum" not in node
            and "const" not in node
        ):
            min_len = int(node.get("minLength", 0))
            cur_max_l = node.get("maxLength")
            target_l = max(min_len, 24)
            node["maxLength"] = min(int(cur_max_l), target_l) if cur_max_l is not None else target_l
        for v in node.values():
            _cap_unbounded_containers(v, max_items=max_items)
    elif isinstance(node, list):
        for item in node:
            _cap_unbounded_containers(item, max_items=max_items)


def unroll_for_hypothesis(schema: dict[str, Any], max_depth: int = 1) -> dict[str, Any]:
    """Produce a tractable, acyclic sub-schema for fast `hypothesis-jsonschema` generation.

    `hypothesis-jsonschema` cannot resolve cyclic `$ref` chains and becomes exponential when
    combining `not` + `pattern` inside `propertyNames` across many untyped properties.
    Every document generated from the returned sub-schema is strictly valid under the original
    recursive `check` schema (verified explicitly in tests and differential runs).
    """
    out = copy.deepcopy(schema)
    defs = out.get("$defs")
    if isinstance(defs, dict) and "_any_node" in defs:
        targeted = set()
        st = defs.get("_safe_type", {})
        for branch in st.get("anyOf", []):
            if isinstance(branch, dict) and "not" in branch:
                targeted.update(branch["not"].get("enum", []))
        safe_classes = [
            c
            for c in ("Thing", "Brand", "Review", "QuantitativeValue", "Rating")
            if c not in targeted
        ]
        defs["_safe_type"] = {"type": "string", "enum": safe_classes or ["Thing"]}

        scalars: list[dict[str, Any]] = [
            {"type": "string", "maxLength": 20},
            {"type": "number", "minimum": -1000, "maximum": 1000},
            {"type": "boolean"},
        ]

        def _build_node(depth: int) -> dict[str, Any]:
            leaf_val: dict[str, Any] = {"anyOf": copy.deepcopy(scalars)}
            child_val = (
                leaf_val
                if depth <= 0
                else {"anyOf": copy.deepcopy(scalars) + [_build_node(depth - 1)]}
            )
            return {
                "type": "object",
                "properties": {
                    "@type": {"type": "string", "enum": safe_classes or ["Thing"]},
                    "name": {"type": "string", "maxLength": 20},
                    "value": child_val,
                },
                "additionalProperties": False,
                "minProperties": 1,
            }

        unrolled_single = copy.deepcopy(scalars) + [_build_node(max_depth)]
        defs["_any_node"] = _build_node(max_depth)
        defs["_any_single"] = {"anyOf": copy.deepcopy(unrolled_single)}
        defs["_any_value"] = {
            "anyOf": copy.deepcopy(unrolled_single)
            + [
                {
                    "type": "array",
                    "items": {"anyOf": copy.deepcopy(unrolled_single)},
                    "minItems": 1,
                    "uniqueItems": True,
                    "maxItems": 3,
                }
            ]
        }

    _cap_unbounded_containers(out, max_items=3)
    return out


DEFAULT_LEGACY_IMPL: Path | None = None

# Worker-local state for ProcessPoolExecutor
_WORKER_VALIDATOR: ShaclValidator | None = None
_WORKER_CHECK: jsonschema.Draft202012Validator | None = None
_WORKER_DECODE: jsonschema.Draft202012Validator | None = None
_WORKER_SHAPE_ID: str = ""


def _init_worker(shapes_dir_str: str, context_path_str: str, shape_id: str) -> None:
    global _WORKER_VALIDATOR, _WORKER_CHECK, _WORKER_DECODE, _WORKER_SHAPE_ID
    shapes_dir = Path(shapes_dir_str)
    context_path = Path(context_path_str)
    _WORKER_VALIDATOR = ShaclValidator(shapes_dir=shapes_dir, context_path=context_path)
    _WORKER_CHECK = jsonschema.Draft202012Validator(
        compile_shape(shape_id, profile="check", shapes_dir=shapes_dir, context_path=context_path)
    )
    _WORKER_DECODE = jsonschema.Draft202012Validator(
        compile_shape(shape_id, profile="decode", shapes_dir=shapes_dir, context_path=context_path)
    )
    _WORKER_SHAPE_ID = shape_id


def _eval_batch(batch: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    assert _WORKER_VALIDATOR is not None
    assert _WORKER_CHECK is not None
    assert _WORKER_DECODE is not None

    counts: Counter[tuple[str, bool, bool]] = Counter()
    decode_unsound: list[dict[str, Any]] = []
    check_unsound: list[dict[str, Any]] = []
    for source, doc in batch:
        c_ok = bool(_WORKER_CHECK.is_valid(doc))
        d_ok = bool(_WORKER_DECODE.is_valid(doc))
        o_ok = _WORKER_VALIDATOR.validate(doc, _WORKER_SHAPE_ID).conforms
        counts[(source, c_ok, o_ok)] += 1
        if c_ok and not o_ok and len(check_unsound) < 5:
            check_unsound.append({"source": source, "profile": "check", "doc": doc})
        if d_ok and not o_ok and len(decode_unsound) < 5:
            decode_unsound.append({"source": source, "profile": "decode", "doc": doc})

    return {
        "counts": {f"{s}|{c}|{o}": n for (s, c, o), n in counts.items()},
        "check_unsound": check_unsound,
        "decode_unsound": decode_unsound,
    }


def build_37_mutations(
    base_doc: dict[str, Any], target_class: str
) -> dict[str, Callable[[dict], dict]]:
    """Build 37 mutation operators covering structural, typing, cardinality, and JSON-LD traps."""
    req_str_keys = [k for k, v in base_doc.items() if not k.startswith("@") and isinstance(v, str)]
    nested_keys = [k for k, v in base_doc.items() if not k.startswith("@") and isinstance(v, dict)]
    list_keys = [k for k, v in base_doc.items() if not k.startswith("@") and isinstance(v, list)]
    k_str = req_str_keys[0] if req_str_keys else "name"
    k_str2 = req_str_keys[1] if len(req_str_keys) > 1 else k_str
    k_nested = nested_keys[0] if nested_keys else k_str
    k_multi = list_keys[0] if list_keys else k_str
    nested_sub = (
        next((sk for sk in base_doc[k_nested] if not sk.startswith("@")), "name")
        if isinstance(base_doc.get(k_nested), dict)
        else "name"
    )
    nested_type = (
        base_doc[k_nested].get("@type", "Offer")
        if isinstance(base_doc.get(k_nested), dict)
        else "Offer"
    )

    def _set(key: str, val: Any) -> Callable[[dict], dict]:
        def fn(d: dict) -> dict:
            d[key] = copy.deepcopy(val)
            return d

        return fn

    def _sub(fn_inner: Callable[[dict], None]) -> Callable[[dict], dict]:
        def fn(d: dict) -> dict:
            if isinstance(d.get(k_nested), dict):
                fn_inner(d[k_nested])
            return d

        return fn

    return {
        "01_unknown_root_key": _set("fooBar", "x"),
        "02_unknown_nested_key": _sub(lambda o: o.__setitem__("fooBar", 1)),
        "03_nested_sub_as_number": _sub(lambda o: o.__setitem__(nested_sub, 999)),
        "04_nested_sub_as_bool": _sub(lambda o: o.__setitem__(nested_sub, True)),
        "05_nested_sub_as_null": _sub(lambda o: o.__setitem__(nested_sub, None)),
        "06_nested_sub_as_empty": _sub(lambda o: o.__setitem__(nested_sub, "")),
        "07_drop_first_str": lambda d: (d.pop(k_str, None), d)[1],
        "08_drop_nested": lambda d: (d.pop(k_nested, None), d)[1],
        "09_empty_first_str": _set(k_str, ""),
        "10_first_str_in_array": lambda d: (d.__setitem__(k_str, [d.get(k_str, "x")]), d)[1],
        "11_first_str_language_obj": _set(k_str, {"@value": "x", "@language": "en"}),
        "12_second_str_as_number": _set(k_str2, 12345),
        "13_second_str_as_bool": _set(k_str2, False),
        "14_second_str_null": _set(k_str2, None),
        "15_second_str_two_values": _set(k_str2, ["a", "b"]),
        "16_second_str_value_obj": _set(k_str2, {"@value": "x"}),
        "17_nested_as_plain_node": _set(k_nested, {"@type": "Thing", "name": "acme"}),
        "18_nested_typed_target": _set(k_nested, {"@type": nested_type}),
        "19_nested_alias_typed_target": _set(k_nested, {"type": nested_type}),
        "20_nested_https_iri_typed": _set(k_nested, {"@type": f"https://schema.org/{nested_type}"}),
        "21_nested_http_iri_typed": _set(k_nested, {"@type": f"http://schema.org/{nested_type}"}),
        "22_nested_curie_typed": _set(k_nested, {"@type": f"schema:{nested_type}"}),
        "23_nested_set_two_values": _set(k_nested, {"@set": ["a", "b"]}),
        "24_nested_list": _set(k_nested, {"@list": ["a", "b"]}),
        "25_nested_value_obj": _set(k_nested, {"@value": 5}),
        "26_nested_context": _set(
            k_nested, {"@context": {"name": "http://schema.org/price"}, "name": "x"}
        ),
        "27_root_wrong_type": _set("@type", "Thing"),
        "28_multi_exceed_max": _set(k_multi, [f"val_{i}" for i in range(25)]),
        "29_multi_nested_array": _set(k_multi, [["a", "b"]]),
        "30_nested_duplicated_array": lambda d: (
            d.__setitem__(k_nested, [copy.deepcopy(d[k_nested]), copy.deepcopy(d[k_nested])])
            if k_nested in d
            else None,
            d,
        )[1],
        "31_root_id": _set("@id", "https://example.org/entity/1"),
        "32_root_alias_id": _set("id", "https://example.org/entity/1"),
        "33_nested_id_merges_root": lambda d: (
            d.update(
                {
                    "@id": "https://example.org/e/1",
                    k_nested: {"@id": "https://example.org/e/1", "fooBar": "x"},
                }
            ),
            d,
        )[1],
        "34_root_reverse": _set("@reverse", {k_nested: {"@type": nested_type}}),
        "35_type_array": _set("@type", [target_class, "Thing"]),
        "36_deep_nested_root_type": _set(
            k_str2, {"@type": "Thing", "about": {"@type": target_class}}
        ),
        "37_deep_nested_alias_root_type": _set(
            k_str2, {"@type": "Thing", "about": {"type": target_class}}
        ),
    }


def _gen_from_pattern(pattern: str, rng: random.Random) -> str:
    """Generate diverse strings matching the common SHACL regex patterns used in shapes."""
    if pattern == "^[A-Z]{3}$":
        return "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=3))
    if pattern.startswith("^https?://"):
        scheme = rng.choice(["http", "https"])
        host = rng.choice(["example.org", "zenodo.org", "doi.org", "sub.domain.edu"])
        path = "".join(
            rng.choices("abcdefghijklmnopqrstuvwxyz0123456789-/_.", k=rng.randint(1, 18))
        )
        return f"{scheme}://{host}/{path}"
    if pattern.startswith("^[0-9]{4}(-[0-9]{2}(-[0-9]{2})?)?"):
        y = rng.randint(1990, 2030)
        mode = rng.choice([0, 1, 2])
        if mode == 0:
            return f"{y:04d}"
        if mode == 1:
            return f"{y:04d}-{rng.randint(1, 12):02d}"
        return f"{y:04d}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    if pattern.startswith("^[0-9]{4}-[0-9]{2}-[0-9]{2}"):
        y = rng.randint(1990, 2030)
        suffix = rng.choice(["", "T12:34:56Z", "T00:00:00+00:00"])
        return f"{y:04d}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}{suffix}"
    if pattern == "^[A-Za-z][A-Za-z0-9_]*$":
        first = rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
        rest = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz0123456789_", k=rng.randint(1, 10)))
        return first + rest
    return "A"


def _sample_node_fast(
    node: dict[str, Any],
    defs: dict[str, Any],
    rng: random.Random,
    depth: int = 0,
) -> Any:
    if "$ref" in node:
        ref_name = node["$ref"].split("/")[-1]
        return _sample_node_fast(defs[ref_name], defs, rng, depth=depth)
    if "const" in node:
        return copy.deepcopy(node["const"])
    if "enum" in node:
        return copy.deepcopy(rng.choice(node["enum"]))
    if "anyOf" in node:
        branches = node["anyOf"]
        if depth >= 2:
            # Prefer non-recursive branches at depth >= 2
            simple = [
                b for b in branches if b.get("type") in ("string", "number", "integer", "boolean")
            ]
            branch = rng.choice(simple or branches)
        else:
            branch = rng.choice(branches)
        return _sample_node_fast(branch, defs, rng, depth=depth + 1)

    t = node.get("type")
    if t == "string":
        if "pattern" in node:
            for _ in range(10):
                cand = _gen_from_pattern(node["pattern"], rng)
                if "not" in node and cand in node["not"].get("enum", []):
                    continue
                return cand
            return "SafeThing"
        min_l = int(node.get("minLength", 0))
        max_l = min(int(node.get("maxLength", 24)), 24)
        length = rng.randint(min_l, max(min_l, max_l))
        alphabet = rng.choice(
            [
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -_.,",
                "éàèùçôîâ €日本語Ω abc123",
            ]
        )
        return "".join(rng.choices(alphabet, k=length))
    if t == "integer":
        lo = int(node.get("minimum", -1000))
        hi = int(node.get("maximum", 1000))
        return rng.randint(lo, hi)
    if t == "number":
        lo = float(node.get("minimum", -1000.0))
        hi = float(node.get("maximum", 1000.0))
        if rng.random() < 0.35:
            return rng.randint(int(lo), int(hi))
        return round(rng.uniform(lo, hi), rng.choice([1, 2, 4]))
    if t == "boolean":
        return rng.choice([True, False])
    if t == "array":
        min_it = int(node.get("minItems", 1))
        max_it = min(int(node.get("maxItems", min_it + 3)), min_it + 3)
        k = rng.randint(min_it, max(min_it, max_it))
        items_out: list[Any] = []
        seen_json: set[str] = set()
        for _ in range(k * 5):
            if len(items_out) >= k:
                break
            it = _sample_node_fast(node["items"], defs, rng, depth=depth + 1)
            key = json.dumps(it, sort_keys=True, ensure_ascii=False)
            if node.get("uniqueItems") and key in seen_json:
                continue
            seen_json.add(key)
            items_out.append(it)
        return items_out
    if t == "object":
        obj: dict[str, Any] = {}
        props = node.get("properties", {})
        req = set(node.get("required", []))
        for k, sub in props.items():
            if sub is False:
                continue
            if k in req or rng.random() < 0.45:
                obj[k] = _sample_node_fast(sub, defs, rng, depth=depth + 1)
        add_props = node.get("additionalProperties", True)
        if isinstance(add_props, dict) and depth < 2:
            for _ in range(rng.randint(0, 2)):
                extra_k = _gen_from_pattern("^[A-Za-z][A-Za-z0-9_]*$", rng)
                if extra_k not in props and extra_k not in ("id", "type"):
                    obj[extra_k] = _sample_node_fast(add_props, defs, rng, depth=depth + 1)
        return obj
    return "fallback"


def _fast_schema_samples(schema: dict[str, Any], count: int, seed: int) -> list[dict[str, Any]]:
    """Generate `count` diverse documents validated against `schema`."""
    rng = random.Random(seed)
    defs = schema.get("$defs", {})
    validator = jsonschema.Draft202012Validator(schema)
    out: list[dict[str, Any]] = []
    attempts = 0
    while len(out) < count and attempts < count * 5:
        attempts += 1
        doc = _sample_node_fast(schema, defs, rng, depth=0)
        if isinstance(doc, dict) and validator.is_valid(doc):
            out.append(doc)
    return out


def _hypothesis_batch_sample(schema: dict[str, Any], count: int, seed: int) -> list[dict[str, Any]]:
    """Collect `count` random valid documents using Hypothesis `@given` with deterministic seed."""
    from hypothesis import given
    from hypothesis import seed as hyp_seed

    docs: list[dict[str, Any]] = []
    strategy = from_schema(unroll_for_hypothesis(schema, max_depth=1))

    @hyp_seed(seed)
    @settings(
        max_examples=count,
        deadline=None,
        database=None,
        phases=[Phase.generate],
        suppress_health_check=list(HealthCheck),
    )
    @given(doc=strategy)
    def _collect(doc: dict[str, Any]) -> None:
        docs.append(doc)

    _collect()
    return docs[:count]


@dataclass
class DifferentialResult:
    shape_id: str
    total_checked: int
    unsound_check: int
    unsound_decode: int
    incomplete_check: int
    agree_check: int
    elapsed_seconds: float
    by_source: dict[str, dict[str, int]]
    unsound_examples: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape_id": self.shape_id,
            "total_checked": self.total_checked,
            "unsound_check": self.unsound_check,
            "unsound_decode": self.unsound_decode,
            "incomplete_check": self.incomplete_check,
            "agree_check": self.agree_check,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "by_source": self.by_source,
            "unsound_examples": self.unsound_examples,
        }


def verify_shape(
    shape_id: str,
    *,
    n: int = 10000,
    shapes_dir: Path = Path("shapes"),
    seed: int = 42,
    workers: int | None = None,
) -> DifferentialResult:
    """Run differential verification of `shape_id` up to `n` documents against pySHACL."""
    t0 = time.perf_counter()
    reg = yaml.safe_load((shapes_dir / "registry.yaml").read_text(encoding="utf-8"))
    entry = reg["shapes"][shape_id]
    context_path = shapes_dir / reg["context_file"]
    target_class = entry["target_class"]

    check_schema = compile_shape(shape_id, profile="check", shapes_dir=shapes_dir)
    decode_schema = compile_shape(shape_id, profile="decode", shapes_dir=shapes_dir)
    ex_dir = shapes_dir / entry["examples_dir"]
    base_valid = json.loads((ex_dir / "valid_01.json").read_text(encoding="utf-8"))

    corpus: list[tuple[str, dict[str, Any]]] = []

    # 1. All examples from E03
    for p in sorted(ex_dir.glob("*.json")):
        corpus.append(("example", json.loads(p.read_text(encoding="utf-8"))))

    # 2. Archived corpus for product if available locally
    if shape_id == "product":
        env_impl = os.environ.get("NANOSEM_IMPL_DIR")
        impl_dir = Path(env_impl) if env_impl else DEFAULT_LEGACY_IMPL
        res_dir = (
            impl_dir / "experiments" / "results_v3_scale_1008" if impl_dir is not None else None
        )
        db_path = res_dir / "benchmark_shadow_store.db" if res_dir is not None else None
        if db_path is not None and db_path.exists():
            con = sqlite3.connect(str(db_path))
            for (j,) in con.execute("SELECT json_ld FROM semantic_metadata"):
                if j:
                    corpus.append(("archived_valid", json.loads(j)))
            con.close()
        t3_path = res_dir / "tier3_human_queue.jsonl" if res_dir is not None else None
        if t3_path is not None and t3_path.exists():
            for line in t3_path.read_text(encoding="utf-8").splitlines():
                d = json.loads(line).get("failed_jsonld")
                if isinstance(d, dict):
                    corpus.append(("archived_failed", d))

    # 3. Generate valid random docs: hypothesis-jsonschema fuzzing + fast schema-driven sampling
    remaining = max(0, n - len(corpus))
    n_hyp_check = min(100, max(20, int(remaining * 0.02)))
    n_hyp_decode = min(100, max(20, int(remaining * 0.02)))
    n_fast_check = int(remaining * 0.40)
    n_fast_decode = int(remaining * 0.25)
    n_mut_target = max(
        37 * 5, remaining - n_hyp_check - n_hyp_decode - n_fast_check - n_fast_decode
    )

    hyp_check = _hypothesis_batch_sample(check_schema, n_hyp_check, seed=seed)
    hyp_decode = _hypothesis_batch_sample(decode_schema, n_hyp_decode, seed=seed + 101)
    fast_check = _fast_schema_samples(check_schema, n_fast_check, seed=seed + 202)
    fast_decode = _fast_schema_samples(decode_schema, n_fast_decode, seed=seed + 303)
    for d in hyp_check:
        corpus.append(("hyp_check", d))
    for d in hyp_decode:
        corpus.append(("hyp_decode", d))
    for d in fast_check:
        corpus.append(("rand_check", d))
    for d in fast_decode:
        corpus.append(("rand_decode", d))

    # 4. 37 hand-crafted mutation operators + random multi-step mutation chains
    rng = random.Random(seed + 7)
    mut_ops = build_37_mutations(base_valid, target_class)
    op_names = list(mut_ops.keys())
    seed_pool = [base_valid] + fast_decode[:50] + fast_check[:50] + hyp_decode[:20]

    per_op = max(3, (n_mut_target // 2) // len(op_names))
    for name in op_names:
        fn = mut_ops[name]
        for _ in range(per_op):
            src_doc = copy.deepcopy(rng.choice(seed_pool))
            corpus.append(("mutation_1step", fn(src_doc)))

    # Fill up to exact `n` with random 2-to-3 step mutation chains
    while len(corpus) < n:
        doc = copy.deepcopy(rng.choice(seed_pool))
        k_steps = rng.randint(2, 3)
        for op_name in rng.sample(op_names, k_steps):
            doc = mut_ops[op_name](doc)
        corpus.append(("mutation_chain", doc))

    corpus = corpus[:n]

    n_workers = workers if workers is not None else max(1, min(8, (os.cpu_count() or 2)))
    chunk_size = max(1, (len(corpus) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [corpus[i : i + chunk_size] for i in range(0, len(corpus), chunk_size)]

    agg_counts: Counter[tuple[str, bool, bool]] = Counter()
    unsound_check_ex: list[dict[str, Any]] = []
    unsound_decode_ex: list[dict[str, Any]] = []

    if n_workers == 1 or len(corpus) <= 200:
        _init_worker(str(shapes_dir), str(context_path), shape_id)
        results = [_eval_batch(ch) for ch in chunks]
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(str(shapes_dir), str(context_path), shape_id),
        ) as pool:
            results = list(pool.map(_eval_batch, chunks))

    for part in results:
        for key, cnt in part["counts"].items():
            src, c_str, o_str = key.split("|")
            agg_counts[(src, c_str == "True", o_str == "True")] += cnt
        unsound_check_ex.extend(part["check_unsound"])
        unsound_decode_ex.extend(part["decode_unsound"])

    by_source: dict[str, dict[str, int]] = {}
    unsound_check = 0
    incomplete_check = 0
    agree_check = 0
    for (src, c_ok, o_ok), cnt in sorted(agg_counts.items()):
        bucket = by_source.setdefault(src, {"agree": 0, "incomplete": 0, "unsound": 0, "total": 0})
        bucket["total"] += cnt
        if c_ok and not o_ok:
            bucket["unsound"] += cnt
            unsound_check += cnt
        elif not c_ok and o_ok:
            bucket["incomplete"] += cnt
            incomplete_check += cnt
        else:
            bucket["agree"] += cnt
            agree_check += cnt

    elapsed = time.perf_counter() - t0
    return DifferentialResult(
        shape_id=shape_id,
        total_checked=len(corpus),
        unsound_check=unsound_check,
        unsound_decode=len(unsound_decode_ex),
        incomplete_check=incomplete_check,
        agree_check=agree_check,
        elapsed_seconds=elapsed,
        by_source=by_source,
        unsound_examples=(unsound_check_ex + unsound_decode_ex)[:10],
    )
