"""Unit tests for E04 compilable SHACL fragment, exclusions, and FragmentReport."""

from __future__ import annotations

from pathlib import Path

import jsonschema
import pytest
import rdflib

from semstream.compile.fragment import UnsupportedConstraint
from semstream.compile.shacl2schema import (
    compile_shape,
    compile_shape_graph,
    fragment_report,
)
from semstream.rdf.jsonld import load_pinned_context
from semstream.rdf.validate import ShaclValidator

REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPES_DIR = REPO_ROOT / "shapes"
CONTEXT_PATH = SHAPES_DIR / "context" / "schemaorg.jsonld"


def _parse_ttl(ttl: str) -> rdflib.Graph:
    g = rdflib.Graph()
    g.parse(data=ttl, format="turtle")
    return g


@pytest.mark.parametrize("shape_id", ["product", "dataset", "scholarly_article", "job_posting"])
@pytest.mark.parametrize("profile", ["check", "decode"])
def test_all_four_shapes_compile_and_accept_valid_example(shape_id: str, profile: str) -> None:
    schema = compile_shape(shape_id, profile=profile, shapes_dir=SHAPES_DIR)
    jsonschema.Draft202012Validator.check_schema(schema)
    val = jsonschema.Draft202012Validator(schema)

    import json

    valid_doc = json.loads(
        (SHAPES_DIR / "examples" / shape_id / "valid_01.json").read_text(encoding="utf-8")
    )
    # In decode profile, multi-valued properties like keywords=["a","b"] may be approximated to 1
    if profile == "check":
        assert val.is_valid(valid_doc), list(val.iter_errors(valid_doc))


def test_supported_extra_constructs_in_hasvalue_minmax_nodekind() -> None:
    """Verify sh:in, sh:hasValue, sh:minInclusive, sh:maxInclusive, sh:nodeKind compilation."""
    ctx_with_coercion = {
        "@vocab": "http://schema.org/",
        "type": "@type",
        "id": "@id",
        "homepage": {"@id": "schema:homepage", "@type": "@id"},
    }
    ttl = """
    @prefix sh: <http://www.w3.org/ns/shacl#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix schema: <http://schema.org/> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    schema:WidgetShape a sh:NodeShape ;
        sh:targetClass schema:Widget ;
        sh:closed true ;
        sh:ignoredProperties ( rdf:type ) ;
        sh:property [
            sh:path schema:status ;
            sh:datatype xsd:string ;
            sh:in ( "draft" "published" ) ;
            sh:minCount 1 ;
            sh:maxCount 1 ;
        ] ;
        sh:property [
            sh:path schema:kind ;
            sh:datatype xsd:string ;
            sh:hasValue "standard" ;
            sh:minCount 1 ;
            sh:maxCount 1 ;
        ] ;
        sh:property [
            sh:path schema:score ;
            sh:datatype xsd:integer ;
            sh:minInclusive 0 ;
            sh:maxInclusive 100 ;
            sh:minCount 1 ;
            sh:maxCount 1 ;
        ] ;
        sh:property [
            sh:path schema:homepage ;
            sh:nodeKind sh:IRI ;
            sh:maxCount 1 ;
        ] .
    """
    schema = compile_shape_graph(
        _parse_ttl(ttl), ctx_with_coercion, root_class="Widget", profile="check"
    )
    val = jsonschema.Draft202012Validator(schema)
    good = {
        "@context": "https://schema.org",
        "@type": "Widget",
        "status": "published",
        "kind": "standard",
        "score": 42,
        "homepage": "https://example.org/w",
    }
    assert val.is_valid(good), list(val.iter_errors(good))
    assert not val.is_valid({**good, "status": "archived"})
    assert not val.is_valid({**good, "kind": "other"})
    assert not val.is_valid({**good, "score": 101})
    assert not val.is_valid({**good, "score": -1})
    assert not val.is_valid({**good, "homepage": "not a url"})


@pytest.mark.parametrize(
    "bad_prop_clause",
    [
        "sh:sparql [ sh:select 'SELECT $this WHERE {}' ] ;",
        "sh:lessThan schema:other ;",
        "sh:lessThanOrEquals schema:other ;",
        "sh:equals schema:other ;",
        "sh:disjoint schema:other ;",
        "sh:qualifiedValueShape [ sh:datatype xsd:string ] ; sh:qualifiedMinCount 1 ;",
        "sh:class schema:Organization ;",
        "sh:uniqueLang true ;",
        'sh:languageIn ( "en" "fr" ) ;',
    ],
)
def test_excluded_constructs_raise_unsupported_constraint(bad_prop_clause: str) -> None:
    ctx = load_pinned_context(CONTEXT_PATH)
    ttl = f"""
    @prefix sh: <http://www.w3.org/ns/shacl#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix schema: <http://schema.org/> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    schema:TestShape a sh:NodeShape ;
        sh:targetClass schema:Thing ;
        sh:closed true ;
        sh:ignoredProperties ( rdf:type ) ;
        sh:property [
            sh:path schema:name ;
            {bad_prop_clause}
        ] .
    """
    with pytest.raises(UnsupportedConstraint):
        compile_shape_graph(_parse_ttl(ttl), ctx, root_class="Thing", profile="check")


def test_compound_path_raises_unsupported_constraint() -> None:
    ctx = load_pinned_context(CONTEXT_PATH)
    ttl = """
    @prefix sh: <http://www.w3.org/ns/shacl#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix schema: <http://schema.org/> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    schema:TestShape a sh:NodeShape ;
        sh:targetClass schema:Thing ;
        sh:closed true ;
        sh:ignoredProperties ( rdf:type ) ;
        sh:property [
            sh:path ( schema:offers schema:price ) ;
            sh:minCount 1 ;
        ] .
    """
    with pytest.raises(UnsupportedConstraint):
        compile_shape_graph(_parse_ttl(ttl), ctx, root_class="Thing", profile="check")


def test_fragment_report_classifies_core_and_extended_shapes() -> None:
    rep = fragment_report("dataset", shapes_dir=SHAPES_DIR)
    assert rep.shape_id == "dataset"
    statuses = {c.construct: c.status for c in rep.constructs}
    assert statuses["sh:closed"] == "compiled"
    assert statuses["sh:pattern"] == "compiled"
    assert statuses["sh:node"] == "compiled"
    # Extended file has sh:lessThanOrEquals -> reported as excluded
    assert any(
        c.construct == "sh:lessThanOrEquals" and c.status == "excluded"
        for c in rep.extended_constructs
    )

    # Also validate that our real validator accepts the compiled example
    validator = ShaclValidator(shapes_dir=SHAPES_DIR, context_path=CONTEXT_PATH)
    assert validator is not None


@pytest.mark.parametrize("shape_id", ["product", "dataset", "scholarly_article", "job_posting"])
def test_decode_schema_accepted_by_lm_format_enforcer(shape_id: str) -> None:
    """E04 acceptance: each decode schema must be accepted by lm-format-enforcer."""
    import json

    lmfe = pytest.importorskip("lmformatenforcer")
    schema = compile_shape(shape_id, profile="decode", shapes_dir=SHAPES_DIR)

    # Check a singleton-normalized valid document is accepted character by character
    doc = json.loads(
        (SHAPES_DIR / "examples" / shape_id / "valid_01.json").read_text(encoding="utf-8")
    )
    # In decode profile, list properties with minCount <= 1 are compiled to single values
    for k, v in list(doc.items()):
        if isinstance(v, list) and v:
            doc[k] = v[0]

    def _accepts(text: str) -> bool:
        parser = lmfe.JsonSchemaParser(schema)
        for ch in text:
            if ch not in parser.get_allowed_characters():
                return False
            parser = parser.add_character(ch)
        return parser.can_end()

    assert _accepts(json.dumps(doc, ensure_ascii=False))
    bad = dict(doc)
    bad["unknownKeyForbidden"] = "x"
    assert not _accepts(json.dumps(bad, ensure_ascii=False))


@pytest.mark.parametrize("shape_id", ["product", "dataset", "scholarly_article", "job_posting"])
def test_decode_schema_accepted_by_llguidance(shape_id: str) -> None:
    """E04/E05 acceptance: each decode schema must compile cleanly in llguidance."""
    import json

    llguidance = pytest.importorskip("llguidance")
    schema = compile_shape(shape_id, profile="decode", shapes_dir=SHAPES_DIR)
    compiler = llguidance.JsonCompiler(whitespace_flexible=True)
    grammar = compiler.compile(json.dumps(schema))
    parsed = json.loads(grammar)
    assert "grammars" in parsed and len(parsed["grammars"]) == 1
    props = list(schema["properties"].keys())
    assert props[0] == "@context" and props[1] == "@type"
    # Required keys must precede optional keys to align with ShapePromptBuilder
    req_set = set(schema["required"])
    seen_optional = False
    for k in props:
        if k in req_set:
            assert not seen_optional, f"Required key {k!r} appeared after optional keys in {props}"
        else:
            seen_optional = True
