"""Unit tests for E08 label-free signals: grounding, coverage, and metamorphic relations."""

from __future__ import annotations

import inspect

import pytest

from semstream.signals import coverage, grounding, metamorphic, metamorphic_batch
from semstream.signals import coverage as cov_mod
from semstream.signals import grounding as gnd_mod
from semstream.signals import metamorphic as met_mod
from semstream.types import Generation, Record


def _sample_record() -> Record:
    return Record(
        entity_id="wdc:1",
        source="wdc",
        schema_fingerprint="fp1",
        target_class="Product",
        shape_id="product",
        payload={
            "title": "Wireless Ergonomic Mouse",
            "brand": "Logitech",
            "price": "usd 49 99",
            "sku": "LOG-400",
        },
        day=1,
        phase=1,
    )


def test_grounding_exact_declared_and_hallucinated_values() -> None:
    rec = _sample_record()
    faithful = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "Wireless Ergonomic Mouse",
        "brand": "Logitech",
        "offers": {"@type": "Offer", "price": 49.99, "priceCurrency": "USD"},
    }
    assert grounding(rec, faithful) == 1.0

    # Inject 1 ungrounded hallucinated value out of 4 non-@type leaf values -> 3/4 = 0.75
    halluc = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "Wireless Ergonomic Mouse",
        "brand": "FakeCorpXYZ",
        "offers": {"@type": "Offer", "price": 49.99, "priceCurrency": "USD"},
    }
    assert grounding(rec, halluc) == 0.75

    # Approximate typo match disabled by default, enabled only via explicit opt-in
    typo = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "Wireless Ergonomic Mouse!",
        "brand": "Logitech",
        "offers": {"@type": "Offer", "price": 49.99, "priceCurrency": "USD"},
    }
    assert grounding(rec, typo, fuzzy_vc_fallback=False) == 0.75
    assert grounding(rec, typo, fuzzy_vc_fallback=True) > 0.98


def test_coverage_measures_used_payload_leaves() -> None:
    rec = _sample_record()
    # Payload has 4 leaves: title, brand, price ("usd 49 99"), sku
    partial = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "Wireless Ergonomic Mouse",
        "offers": {"@type": "Offer", "price": 49.99, "priceCurrency": "USD"},
    }
    # title and price used -> 2/4 = 0.5
    assert coverage(rec, partial) == 0.5

    full = {**partial, "brand": "Logitech", "sku": "LOG-400"}
    assert coverage(rec, full) == 1.0
    assert coverage(rec, None) == 0.0


def test_metamorphic_relations_pass_for_faithful_decoder_and_fail_for_brittle_decoder() -> None:
    rec = _sample_record()

    class _FaithfulDecoder:
        name = "mock_faithful"

        def generate(self, records):
            outs = []
            for r in records:
                p = r.payload
                doc = {
                    "@context": "https://schema.org",
                    "@type": "Product",
                    "name": p["title"],
                    "brand": p["brand"],
                    "offers": {"@type": "Offer", "price": 49.99, "priceCurrency": "USD"},
                }
                outs.append(
                    Generation(
                        jsonld=doc,
                        raw_text="{}",
                        parse_ok=True,
                        truncated=False,
                        output_tokens=20,
                        latency_ms=1.0,
                        decoder="free",
                        adapter_id=None,
                    )
                )
            return outs

    class _BrittleDecoder:
        """Copies parasite keys, ignores substituted brand, and depends on dict key order."""

        name = "mock_brittle"

        def generate(self, records):
            outs = []
            for r in records:
                p = r.payload
                first_key = next(iter(p.keys()))
                doc = {
                    "@context": "https://schema.org",
                    "@type": "Product",
                    "name": f"{p['title']}-{first_key}",
                    "brand": "HardcodedBrand",
                    "offers": {"@type": "Offer", "price": 49.99, "priceCurrency": "USD"},
                }
                if "_telemetry_trace_ref" in p:
                    doc["sku"] = p["_telemetry_trace_ref"]
                outs.append(
                    Generation(
                        jsonld=doc,
                        raw_text="{}",
                        parse_ok=True,
                        truncated=False,
                        output_tokens=20,
                        latency_ms=1.0,
                        decoder="free",
                        adapter_id=None,
                    )
                )
            return outs

    ok = metamorphic(rec, _FaithfulDecoder(), seed=7)
    assert ok == {
        "key_permutation": True,
        "value_substitution": True,
        "parasite_field": True,
    }
    assert metamorphic_batch([rec, rec], _FaithfulDecoder(), seed=7) == [ok, ok]

    bad = metamorphic(rec, _BrittleDecoder(), seed=7)
    assert bad["key_permutation"] is False
    assert bad["value_substitution"] is False
    assert bad["parasite_field"] is False
    assert metamorphic_batch([rec], _BrittleDecoder(), seed=7) == [bad]


def test_signal_modules_never_reference_gold() -> None:
    """Invariant: signal functions receive only Record and cannot access gold files."""
    for mod in (gnd_mod, cov_mod, met_mod):
        src = inspect.getsource(mod)
        assert "gold_path" not in src
        assert "Gold(" not in src
        assert "_gold.jsonl" not in src
    for fn in (grounding, coverage, metamorphic, metamorphic_batch):
        sig = inspect.signature(fn)
        assert "gold" not in sig.parameters
    with pytest.raises(ValueError):
        metamorphic(
            _sample_record(),
            type("D", (), {"name": "d", "generate": lambda self, rs: []})(),
            relations=("unknown_rel",),
            baseline_jsonld={"@type": "Product", "name": "x"},
        )
