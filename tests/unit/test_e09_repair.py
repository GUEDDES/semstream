"""Unit and Hypothesis property tests for E09 shape-derived repair and legacy heuristic baseline."""

from __future__ import annotations

from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from semstream.data.gold_normalize import PayloadIndex
from semstream.eval.triples import canonical_triples
from semstream.rdf.validate import ShaclValidator
from semstream.repair import repair, tier1_heuristic_repair
from semstream.types import Record

REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPES_DIR = REPO_ROOT / "shapes"
CONTEXT_PATH = SHAPES_DIR / "context" / "schemaorg.jsonld"


def _validator() -> ShaclValidator:
    return ShaclValidator(SHAPES_DIR, CONTEXT_PATH)


def test_repair_operators_across_all_four_shapes() -> None:
    val = _validator()

    # 1. Product: closed violation + flat price/currency + nested Brand dict -> fixed & conforms
    prod_rec = Record(
        entity_id="p1",
        source="wdc",
        schema_fingerprint="fp",
        target_class="Product",
        shape_id="product",
        payload={"title": "USB-C Hub", "brand": "Anker", "price": "usd 34 99"},
        day=1,
        phase=1,
    )
    bad_prod = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "USB-C Hub",
        "brand": {"@type": "Brand", "name": "Anker"},
        "price": "usd 34 99",
        "priceCurrency": "$",
        "productCategory": "Accessories",
    }
    v0 = val.validate(bad_prod, "product")
    assert not v0.conforms
    rep = repair(prod_rec, bad_prod, v0, val)
    assert rep.conforms is True
    assert rep.jsonld is not None
    assert val.validate(rep.jsonld, "product").conforms is True
    assert rep.jsonld["brand"] == "Anker"
    assert rep.jsonld["offers"]["price"] == 34.99
    assert rep.jsonld["offers"]["priceCurrency"] == "USD"
    assert "productCategory" not in rep.jsonld

    # 2. Dataset: string publisher wrapped into Organization, extra key dropped, date normalized
    ds_rec = Record(
        entity_id="d1",
        source="datacite",
        schema_fingerprint="fp",
        target_class="Dataset",
        shape_id="dataset",
        payload={
            "title": "Arctic Ice Extent",
            "publisher": "NSIDC",
            "date": "2024-06-15T00:00:00Z",
        },
        day=1,
        phase=1,
    )
    bad_ds = {
        "@context": "https://schema.org",
        "@type": "Dataset",
        "name": "Arctic Ice Extent",
        "publisher": "NSIDC",
        "datePublished": "published: 2024-06-15",
        "extraBogus": "remove-me",
    }
    v_ds = val.validate(bad_ds, "dataset")
    assert not v_ds.conforms
    rep_ds = repair(ds_rec, bad_ds, v_ds, val)
    assert rep_ds.conforms is True
    assert rep_ds.jsonld is not None
    assert rep_ds.jsonld["publisher"] == {"@type": "Organization", "name": "NSIDC"}
    assert rep_ds.jsonld["datePublished"] == "2024-06-15"
    assert val.validate(rep_ds.jsonld, "dataset").conforms is True

    # 3. ScholarlyArticle: missing required identifier filled from unique DOI + maxCount trimmed
    art_rec = Record(
        entity_id="a1",
        source="zenodo",
        schema_fingerprint="fp",
        target_class="ScholarlyArticle",
        shape_id="scholarly_article",
        payload={
            "title": "Graph Validation Study",
            "doi": "10.5281/zenodo.777",
            "date": "2025-02-01",
            "authors": ["Ada Lovelace"],
        },
        day=8,
        phase=2,
    )
    bad_art = {
        "@context": "https://schema.org",
        "@type": "ScholarlyArticle",
        "name": "Graph Validation Study",
        "author": "Ada Lovelace",
        "datePublished": "2025-02-01",
        "keywords": [f"kw{i}" for i in range(20)],
    }
    v_art = val.validate(bad_art, "scholarly_article")
    assert not v_art.conforms
    rep_art = repair(art_rec, bad_art, v_art, val)
    assert rep_art.conforms is True
    assert rep_art.jsonld is not None
    assert rep_art.jsonld["identifier"] == "https://doi.org/10.5281/zenodo.777"
    assert len(rep_art.jsonld["keywords"]) <= 15
    assert val.validate(rep_art.jsonld, "scholarly_article").conforms is True

    # 4. JobPosting: missing datePosted filled from unique Unix ms timestamp
    job_rec = Record(
        entity_id="j1",
        source="lever",
        schema_fingerprint="fp",
        target_class="JobPosting",
        shape_id="job_posting",
        payload={
            "text": "Research Scientist",
            "descriptionPlain": "Work on knowledge graphs.",
            "createdAt": 1700000000000,
            "hostedUrl": "https://jobs.lever.co/acme/1",
            "categories": {"location": "London"},
        },
        day=22,
        phase=4,
    )
    bad_job = {
        "@context": "https://schema.org",
        "@type": "JobPosting",
        "title": "Research Scientist",
        "description": "Work on knowledge graphs.",
        "hiringOrganization": {"@type": "Organization", "name": "Acme Corp"},
        "jobLocation": {
            "@type": "Place",
            "address": {"@type": "PostalAddress", "addressLocality": "London"},
        },
    }
    v_job = val.validate(bad_job, "job_posting")
    assert not v_job.conforms
    rep_job = repair(job_rec, bad_job, v_job, val)
    assert rep_job.conforms is True
    assert rep_job.jsonld is not None
    assert rep_job.jsonld["datePosted"] == "2023-11-14"
    assert val.validate(rep_job.jsonld, "job_posting").conforms is True


def test_repair_never_hallucinates_missing_required_currency() -> None:
    """When payload has NO currency at all, repair must NOT invent 'USD' and must fail honestly."""
    val = _validator()
    rec = Record(
        entity_id="p_nocurr",
        source="wdc",
        schema_fingerprint="fp",
        target_class="Product",
        shape_id="product",
        payload={"title": "Mystery Item", "price": 99},
        day=1,
        phase=1,
    )
    bad = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "Mystery Item",
        "offers": {"@type": "Offer", "price": 99},
    }
    v0 = val.validate(bad, "product")
    assert not v0.conforms
    rep = repair(rec, bad, v0, val)
    assert rep.conforms is False
    assert rep.jsonld is not None
    assert "priceCurrency" not in rep.jsonld.get("offers", {})


@given(
    title=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789 ", min_size=4, max_size=30),
    price=st.floats(min_value=1.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
    curr=st.sampled_from(["USD", "EUR", "GBP", None]),
    extra_key=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=4, max_size=12),
    extra_val=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=4, max_size=12),
)
@settings(max_examples=40, deadline=None)
def test_property_repair_never_introduces_ungrounded_values(
    title: str,
    price: float,
    curr: str | None,
    extra_key: str,
    extra_val: str,
) -> None:
    """E09 property invariant: no value newly added by `repair` may be ungrounded in `payload`."""
    val = _validator()
    price_r = round(price, 2)
    payload: dict[str, object] = {"title": title.strip() or "Item", "price": price_r}
    if curr is not None:
        payload["currency"] = curr

    rec = Record(
        entity_id="prop:1",
        source="wdc",
        schema_fingerprint="fp",
        target_class="Product",
        shape_id="product",
        payload=payload,
        day=1,
        phase=1,
    )
    initial: dict[str, object] = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": payload["title"],
        f"bogus_{extra_key}": extra_val,
    }
    before_triples = canonical_triples(initial)
    v0 = val.validate(initial, "product")
    rep = repair(rec, initial, v0, val)
    after_triples = canonical_triples(rep.jsonld)

    # Every newly introduced non-@type leaf value MUST be grounded in record.payload
    pidx = PayloadIndex(payload)
    added = after_triples - before_triples
    for path, value in added:
        if path.endswith("@type"):
            continue
        assert pidx.is_derivable(value, prop_path=path), (
            f"Repair introduced ungrounded value {(path, value)!r} for payload={payload!r}"
        )

    # Revalidation invariant: conforms=True iff pySHACL actually conforms
    if rep.conforms:
        assert rep.jsonld is not None
        assert val.validate(rep.jsonld, "product").conforms is True


def test_legacy_tier1_heuristic_baseline_runs_cleanly() -> None:
    val = _validator()
    payload = {"title": "Desk Lamp", "price": "usd 29 50"}
    bad = {"name": "Desk Lamp", "price": "usd 29 50", "unknownKey": "drop"}
    out = tier1_heuristic_repair(payload, bad, expected_type="Product")
    assert out is not None
    assert val.validate(out, "product").conforms is True
