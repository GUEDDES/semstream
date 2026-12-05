"""Unit and invariant tests for E02: context-faithful RDF expansion and SHACL validation."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

from semstream.rdf.jsonld import (
    ContextProfileError,
    count_null_keys,
    find_null_keys,
    load_pinned_context,
    to_graph,
)
from semstream.rdf.validate import ShaclValidator

REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPES_DIR = REPO_ROOT / "shapes"
CONTEXT_PATH = SHAPES_DIR / "context" / "schemaorg.jsonld"


def _valid_product() -> dict:
    return {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "Wireless Mouse",
        "offers": {
            "@type": "Offer",
            "price": 29.99,
            "priceCurrency": "USD",
        },
    }


def test_pinned_context_checksum_and_offline_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """No network socket may ever be opened during JSON-LD expansion or SHACL validation."""
    def _no_network(*args, **kwargs):
        raise RuntimeError("Network access is forbidden during RDF/SHACL validation")

    monkeypatch.setattr(socket, "socket", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)

    validator = ShaclValidator(shapes_dir=SHAPES_DIR, context_path=CONTEXT_PATH)
    for ctx_str in (
        "http://schema.org",
        "https://schema.org",
        "http://schema.org/",
        "https://schema.org/",
    ):
        doc = _valid_product()
        doc["@context"] = ctx_str
        res = validator.validate(doc, "product")
        assert res.conforms is True
        assert res.vacuous is False
        assert res.violations == ()


def test_disallowed_context_raises_profile_error() -> None:
    ctx = load_pinned_context(CONTEXT_PATH)
    for bad_ctx in (
        "https://example.org/context.jsonld",
        {"@vocab": "https://schema.org/"},
        ["https://schema.org", "https://example.org/ext"],
        None,
    ):
        doc = _valid_product()
        if bad_ctx is None:
            doc.pop("@context")
        else:
            doc["@context"] = bad_ctx
        with pytest.raises(ContextProfileError):
            to_graph(doc, ctx)


def test_nested_type_alias_is_recognized_as_offer() -> None:
    """Official Schema.org context aliases 'type' -> '@type'.

    Therefore a nested node `{"type": "Offer"}` with missing price/priceCurrency MUST trigger
    OfferShape violations (unlike the legacy validator which ignored the alias).
    """
    validator = ShaclValidator(shapes_dir=SHAPES_DIR, context_path=CONTEXT_PATH)

    # Valid nested Offer using 'type' alias
    valid_alias = _valid_product()
    valid_alias["offers"] = {"type": "Offer", "price": 19.5, "priceCurrency": "EUR"}
    r_ok = validator.validate(valid_alias, "product")
    assert r_ok.conforms is True

    # Invalid nested Offer inside 'brand' using 'type' alias triggers OfferShape!
    bad_brand = _valid_product()
    bad_brand["brand"] = {"type": "Offer"}
    r_bad = validator.validate(bad_brand, "product")
    assert r_bad.conforms is False
    paths = {v.path for v in r_bad.violations}
    assert "brand.price" in paths or "brand.priceCurrency" in paths


def test_vacuous_conformance_guard_rejects_wrong_root_class() -> None:
    validator = ShaclValidator(shapes_dir=SHAPES_DIR, context_path=CONTEXT_PATH)

    # Root is Thing, even though a nested node is a valid Product -> must fail as vacuous
    nested_only = {
        "@context": "https://schema.org",
        "@type": "Thing",
        "review": _valid_product(),
    }
    res = validator.validate(nested_only, "product")
    assert res.conforms is False
    assert res.vacuous is True


def test_structured_violations_extract_nested_paths_and_components() -> None:
    validator = ShaclValidator(shapes_dir=SHAPES_DIR, context_path=CONTEXT_PATH)
    bad = _valid_product()
    bad["unknownRootProp"] = "oops"
    bad["offers"]["priceCurrency"] = "usd"
    res = validator.validate(bad, "product")
    assert res.conforms is False
    assert res.vacuous is False
    pairs = {(v.component, v.path) for v in res.violations}
    assert ("ClosedConstraintComponent", "unknownRootProp") in pairs
    assert ("PatternConstraintComponent", "offers.priceCurrency") in pairs


def test_null_keys_counted_separately_and_not_shacl_violation() -> None:
    validator = ShaclValidator(shapes_dir=SHAPES_DIR, context_path=CONTEXT_PATH)
    doc = _valid_product()
    doc["mpn"] = None
    doc["offers"]["seller"] = None
    assert find_null_keys(doc) == ["mpn", "offers.seller"]
    assert count_null_keys(doc) == 2
    res = validator.validate(doc, "product")
    assert res.conforms is True
