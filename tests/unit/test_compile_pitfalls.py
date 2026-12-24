"""Unit tests for all 8 SHACL-to-JSON-Schema compiler soundness pitfalls."""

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
    # Non-object literal arrays reject duplicates in check profile (uniqueItems: true)
    dup_kw = _valid_product()
    dup_kw["image"] = ["https://example.org/a.png", "https://example.org/a.png"]
    assert not v.is_valid(dup_kw)

    # Distinct sh:node objects create fresh blank nodes per array element, so identical
    # sub-object JSON values still expand to distinct RDF triples under set semantics
    dup_offers = _valid_product()
    dup_offers["offers"] = [dup_offers["offers"], copy.deepcopy(dup_offers["offers"])]
    assert v.is_valid(dup_offers)
    assert ShaclValidator(shapes_dir=SHAPES_DIR, context_path=CONTEXT_PATH).validate(
        dup_offers, "product"
    ).conforms is True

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


def test_pitfall_9_sh_node_cycle_rejected() -> None:
    ctx = {"@vocab": "http://schema.org/", "type": "@type", "id": "@id"}
    ttl_cycle = """
    @prefix sh: <http://www.w3.org/ns/shacl#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix schema: <http://schema.org/> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    schema:PersonShape a sh:NodeShape ;
        sh:targetClass schema:Person ;
        sh:closed true ;
        sh:ignoredProperties ( rdf:type ) ;
        sh:property [
            sh:path schema:name ; sh:datatype xsd:string ; sh:minCount 1 ; sh:maxCount 1
        ] ;
        sh:property [ sh:path schema:knows ; sh:node schema:PersonShape ; sh:maxCount 1 ] .
    """
    g = rdflib.Graph()
    g.parse(data=ttl_cycle, format="turtle")
    with pytest.raises(UnsupportedConstraint, match="Cyclic sh:node"):
        compile_shape_graph(g, ctx, root_class="Person", profile="check")


def test_pitfall_10_multivalued_decode_rdf_set_soundness() -> None:
    # In v1.1 decode profile, duplicate literal entries in a minCount<=1 array stay SHACL-sound
    # under RDF set semantics (1 <= |set| <= k <= maxCount).
    dec = jsonschema.Draft202012Validator(
        compile_shape("dataset", profile="decode", shapes_dir=SHAPES_DIR)
    )
    val = ShaclValidator(shapes_dir=SHAPES_DIR, context_path=CONTEXT_PATH)
    doc = {
        "@context": "https://schema.org",
        "@type": "Dataset",
        "name": "Climate observations",
        "keywords": ["climate", "climate", "temperature"],
    }
    assert dec.is_valid(doc)
    assert val.validate(doc, "dataset").conforms is True

    # Legacy v1.0 scalar mode still reproduces the singleton restriction when explicitly requested
    dec_legacy = jsonschema.Draft202012Validator(
        compile_shape("dataset", profile="decode", shapes_dir=SHAPES_DIR, legacy_scalar_decode=True)
    )
    assert not dec_legacy.is_valid(doc)

    # Non-object sh:minCount >= 2 in decode profile raises UnsupportedConstraint (needs uniqueItems)
    ctx = {"@vocab": "http://schema.org/", "type": "@type", "id": "@id"}
    ttl_min2 = """
    @prefix sh: <http://www.w3.org/ns/shacl#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix schema: <http://schema.org/> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    schema:PairShape a sh:NodeShape ;
        sh:targetClass schema:Thing ;
        sh:closed true ;
        sh:ignoredProperties ( rdf:type ) ;
        sh:property [
            sh:path schema:keywords ; sh:datatype xsd:string ; sh:minCount 2 ; sh:maxCount 5
        ] .
    """
    g = rdflib.Graph()
    g.parse(data=ttl_min2, format="turtle")
    with pytest.raises(UnsupportedConstraint, match="minCount=2"):
        compile_shape_graph(g, ctx, root_class="Thing", profile="decode")


def test_pitfall_11_closed_requires_rdf_type_ignored_distinct_targets_context_hygiene() -> None:
    ctx = {"@vocab": "http://schema.org/", "type": "@type", "id": "@id"}

    # 1. sh:closed true without sh:ignoredProperties ( rdf:type ) would fail pySHACL on @type
    ttl_no_ign = """
    @prefix sh: <http://www.w3.org/ns/shacl#> .
    @prefix schema: <http://schema.org/> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    schema:NoIgnShape a sh:NodeShape ;
        sh:targetClass schema:Thing ;
        sh:closed true ;
        sh:property [
            sh:path schema:name ; sh:datatype xsd:string ; sh:minCount 1 ; sh:maxCount 1
        ] .
    """
    g1 = rdflib.Graph()
    g1.parse(data=ttl_no_ign, format="turtle")
    with pytest.raises(UnsupportedConstraint, match="ignoredProperties"):
        compile_shape_graph(g1, ctx, root_class="Thing", profile="check")

    # 2. Duplicate sh:targetClass across NodeShapes rejected
    ttl_dup = """
    @prefix sh: <http://www.w3.org/ns/shacl#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix schema: <http://schema.org/> .

    schema:S1 a sh:NodeShape ;
        sh:targetClass schema:Thing ; sh:closed true ; sh:ignoredProperties ( rdf:type ) .
    schema:S2 a sh:NodeShape ;
        sh:targetClass schema:Thing ; sh:closed true ; sh:ignoredProperties ( rdf:type ) .
    """
    g2 = rdflib.Graph()
    g2.parse(data=ttl_dup, format="turtle")
    with pytest.raises(UnsupportedConstraint, match="Duplicate sh:targetClass"):
        compile_shape_graph(g2, ctx, root_class="Thing", profile="check")

    # 3. Context term with @container/@reverse/@nest rejected
    ttl_ok = """
    @prefix sh: <http://www.w3.org/ns/shacl#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix schema: <http://schema.org/> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    schema:S1 a sh:NodeShape ;
        sh:targetClass schema:Thing ;
        sh:closed true ;
        sh:ignoredProperties ( rdf:type ) ;
        sh:property [ sh:path schema:keywords ; sh:datatype xsd:string ; sh:maxCount 3 ] .
    """
    g3 = rdflib.Graph()
    g3.parse(data=ttl_ok, format="turtle")
    bad_ctx = {**ctx, "keywords": {"@id": "schema:keywords", "@container": "@list"}}
    with pytest.raises(UnsupportedConstraint, match="@container"):
        compile_shape_graph(g3, bad_ctx, root_class="Thing", profile="check")

    # 4. Empty nested untyped object {} rejected in check profile (minProperties: 1)
    v = _check_validator()
    doc = _valid_product()
    doc["brand"] = {}
    assert not v.is_valid(doc)
