"""Unit tests for all 8 E04 compiler soundness pitfalls (04_plan_implementation_agent.md, E04.4)."""

from __future__ import annotations

import copy
from pathlib import Path

import jsonschema
import pytest
import rdflib

from semstream.compile.fragment import UnsupportedConstraint
from semstream.compile.shacl2schema import compile_shape, compile_shape_graph
from semstream.rdf.validate import ShaclValidator

REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPES_DIR = REPO_ROOT / "shapes"
CONTEXT_PATH = SHAPES_DIR / "context" / "schemaorg.jsonld"


def _valid_product() -> dict:
    return {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "USB Mouse",
        "offers": {"@type": "Offer", "price": 19.99, "priceCurrency": "USD"},
    }


def _check_validator() -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator(
        compile_shape("product", profile="check", shapes_dir=SHAPES_DIR)
    )


def test_pitfall_1_null_values_rejected() -> None:
    v = _check_validator()
    doc = _valid_product()
    doc["mpn"] = None
    assert not v.is_valid(doc)
    doc2 = _valid_product()
    doc2["brand"] = None
    assert not v.is_valid(doc2)


def test_pitfall_2_arrays_unique_items_and_no_nested_arrays() -> None:
    v = _check_validator()
    # Duplicated array elements rejected (RDF sets collapse duplicates)
    dup_offers = _valid_product()
    dup_offers["offers"] = [dup_offers["offers"], copy.deepcopy(dup_offers["offers"])]
    assert not v.is_valid(dup_offers)

    # Nested array rejected
    nested_img = _valid_product()
    nested_img["image"] = [["https://example.org/a.png"]]
    assert not v.is_valid(nested_img)


def test_pitfall_3_at_id_and_alias_id_forbidden() -> None:
    v = _check_validator()
    for key in ("@id", "id"):
        d_root = _valid_product()
        d_root[key] = "https://example.org/p/1"
        assert not v.is_valid(d_root)

        d_nested = _valid_product()
        d_nested["brand"] = {key: "https://example.org/p/1", "name": "Acme"}
        assert not v.is_valid(d_nested)


def test_pitfall_4_keyword_aliases_type_and_id_handled() -> None:
    v = _check_validator()
    # Nested node using context alias 'type' with targeted class Offer MUST be rejected!
    d = _valid_product()
    d["brand"] = {"type": "Offer"}
    assert not v.is_valid(d)

    # Even deeply nested under an untyped property
    d_deep = _valid_product()
    d_deep["review"] = {"@type": "Review", "itemReviewed": {"type": "Product"}}
    assert not v.is_valid(d_deep)


@pytest.mark.parametrize(
    "type_value",
    [
        "Offer",
        "Product",
        "http://schema.org/Offer",
        "https://schema.org/Offer",
        "schema:Offer",
        ["Thing", "Offer"],
    ],
)
def test_pitfall_5_nested_targeted_class_under_all_iri_writings(type_value: object) -> None:
    v = _check_validator()
    for tkey in ("@type", "type"):
        doc = _valid_product()
        doc["brand"] = {tkey: type_value}
        assert not v.is_valid(doc), f"Schema unsoundly accepted {tkey}={type_value!r}"


@pytest.mark.parametrize(
    "bad_nested",
    [
        {"@context": {"name": "http://schema.org/price"}, "name": "x"},
        {"@reverse": {"offers": {"@type": "Offer"}}},
        {"@set": ["a", "b"]},
        {"@list": ["a", "b"]},
        {"@value": "x"},
        {"@graph": [{"@type": "Offer"}]},
    ],
)
def test_pitfall_6_jsonld_framing_and_graph_keywords_rejected(bad_nested: dict) -> None:
    v = _check_validator()
    doc = _valid_product()
    doc["brand"] = bad_nested
    assert not v.is_valid(doc)

    # Also at root level
    for kw in ("@reverse", "@graph", "@list", "@set", "@value"):
        d_root = _valid_product()
        d_root[kw] = bad_nested.get(kw, [])
        assert not v.is_valid(d_root)


def test_pitfall_7_json_number_xsd_integer_vs_double_soundness() -> None:
    ctx = {"@vocab": "http://schema.org/", "type": "@type", "id": "@id"}
    # Bare xsd:double WITHOUT xsd:integer is unsound for JSON `number` (20 -> xsd:integer)
    ttl_bare_double = """
    @prefix sh: <http://www.w3.org/ns/shacl#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix schema: <http://schema.org/> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    schema:NumShape a sh:NodeShape ;
        sh:targetClass schema:Thing ;
        sh:closed true ;
        sh:ignoredProperties ( rdf:type ) ;
        sh:property [ sh:path schema:ratingValue ; sh:datatype xsd:double ; sh:maxCount 1 ] .
    """
    g_dbl = rdflib.Graph()
    g_dbl.parse(data=ttl_bare_double, format="turtle")
    with pytest.raises(UnsupportedConstraint):
        compile_shape_graph(g_dbl, ctx, root_class="Thing", profile="check")

    # Bare xsd:integer compiles to JSON `integer`
    ttl_int = ttl_bare_double.replace("xsd:double", "xsd:integer")
    g_int = rdflib.Graph()
    g_int.parse(data=ttl_int, format="turtle")
    schema_int = compile_shape_graph(g_int, ctx, root_class="Thing", profile="check")
    assert schema_int["properties"]["ratingValue"]["type"] == "integer"

    # Union {xsd:integer, xsd:double} compiles to JSON `number` (passes pySHACL for int & float)
    val = ShaclValidator(shapes_dir=SHAPES_DIR, context_path=CONTEXT_PATH)
    for price in (20, 20.5, 0):
        d = _valid_product()
        d["offers"]["price"] = price
        assert _check_validator().is_valid(d)
        assert val.validate(d, "product").conforms is True


def test_pitfall_8_context_coercions_respected() -> None:
    ctx_coerced = {
        "@vocab": "http://schema.org/",
        "type": "@type",
        "id": "@id",
        "url": {"@id": "schema:url", "@type": "@id"},
        "datePublished": {"@id": "schema:datePublished", "@type": "Date"},
    }
    # Requiring xsd:string on a context-coerced @id term is unsound -> UnsupportedConstraint
    ttl_bad = """
    @prefix sh: <http://www.w3.org/ns/shacl#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix schema: <http://schema.org/> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    schema:DocShape a sh:NodeShape ;
        sh:targetClass schema:CreativeWork ;
        sh:closed true ;
        sh:ignoredProperties ( rdf:type ) ;
        sh:property [ sh:path schema:url ; sh:datatype xsd:string ; sh:maxCount 1 ] .
    """
    g_bad = rdflib.Graph()
    g_bad.parse(data=ttl_bad, format="turtle")
    with pytest.raises(UnsupportedConstraint):
        compile_shape_graph(g_bad, ctx_coerced, root_class="CreativeWork", profile="check")

    # Matching sh:nodeKind sh:IRI (@id) and schema:Date (Date coercion) compiles cleanly
    ttl_ok = """
    @prefix sh: <http://www.w3.org/ns/shacl#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix schema: <http://schema.org/> .

    schema:DocShape a sh:NodeShape ;
        sh:targetClass schema:CreativeWork ;
        sh:closed true ;
        sh:ignoredProperties ( rdf:type ) ;
        sh:property [ sh:path schema:url ; sh:nodeKind sh:IRI ; sh:maxCount 1 ] ;
        sh:property [ sh:path schema:datePublished ; sh:datatype schema:Date ; sh:maxCount 1 ] .
    """
    g_ok = rdflib.Graph()
    g_ok.parse(data=ttl_ok, format="turtle")
    schema_ok = compile_shape_graph(g_ok, ctx_coerced, root_class="CreativeWork", profile="check")
    v = jsonschema.Draft202012Validator(schema_ok)
    assert v.is_valid(
        {
            "@context": "https://schema.org",
            "@type": "CreativeWork",
            "url": "https://example.org/doc",
            "datePublished": "2026-12-05",
        }
    )
    assert not v.is_valid(
        {
            "@context": "https://schema.org",
            "@type": "CreativeWork",
            "url": "not a valid uri",
        }
    )
