"""Unit and invariant tests for E06: payload view, gold normalization, splits, and rebuild."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from semstream.data.gold_normalize import NormalizationStats, normalize_gold
from semstream.data.payload_view import apply_payload_view, compute_schema_fingerprint
from semstream.data.splits import PreparedEntity, partition_disjoint, source_dedup_key
from semstream.data.stream import build_dataset
from semstream.rdf.validate import ShaclValidator

REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPES_DIR = REPO_ROOT / "shapes"
CONTEXT_PATH = SHAPES_DIR / "context" / "schemaorg.jsonld"


def test_payload_view_hygiene_truncation_and_budget() -> None:
    raw = {
        "title": "  <b>Quantum</b> &amp; AI   Study  ",
        "empty_str": "",
        "null_val": None,
        "empty_list": [],
        "empty_dict": {},
        "downloads": 9999,
        "views": 12345,
        "sha": "deadbeef",
        "description": "<p>HTML twin</p>",
        "descriptionPlain": "Plain twin text",
        "tags": ["a", "a", "b", "c", "d", "e"],
        "long_text": "x" * 500,
    }
    pv = apply_payload_view(raw, max_str_len=120, max_list_len=3, max_payload_chars=900)
    assert pv["title"] == "Quantum & AI Study"
    dropped_keys = (
        "empty_str",
        "null_val",
        "empty_list",
        "empty_dict",
        "downloads",
        "views",
        "sha",
    )
    for dropped in dropped_keys:
        assert dropped not in pv
    # HTML sibling `description` dropped because `descriptionPlain` exists
    assert "description" not in pv
    assert pv["descriptionPlain"] == "Plain twin text"
    # Deduplicated & capped list
    assert pv["tags"] == ["a", "b", "c"]
    assert len(pv["long_text"]) <= 120

    # Structural fingerprint invariant to value changes but sensitive to key changes
    pv2 = dict(pv, title="Other Title")
    assert compute_schema_fingerprint(pv) == compute_schema_fingerprint(pv2)
    pv3 = dict(pv, extra_key="v")
    assert compute_schema_fingerprint(pv) != compute_schema_fingerprint(pv3)


def test_gold_normalize_derivability_and_shacl_across_transformations() -> None:
    validator = ShaclValidator(SHAPES_DIR, CONTEXT_PATH)

    # 1. Lever JobPosting: Unix ms date, org slug in hostedUrl, logo dropped as non-derivable
    lever_native = {
        "text": "Senior ML Engineer",
        "descriptionPlain": "Acme builds reliable knowledge graphs.",
        "createdAt": 1700000000000,  # 2023-11-14
        "categories": {"location": "Paris, France", "commitment": "Full-time"},
        "hostedUrl": "https://jobs.lever.co/acme/abc-123",
    }
    lever_pv = apply_payload_view(lever_native)
    lever_ld = {
        "@context": "https://schema.org",
        "@type": "JobPosting",
        "title": "Senior ML Engineer",
        "description": "<p>Acme builds&nbsp;reliable knowledge graphs.</p>",
        "datePosted": "2023-11-14",
        "employmentType": "Full-time",
        "hiringOrganization": {
            "@type": "Organization",
            "name": "Acme Technologies",
            "logo": "https://s3.amazonaws.com/not-in-native/logo.png",
        },
        "jobLocation": {
            "@type": "Place",
            "address": {
                "@type": "PostalAddress",
                "addressLocality": "Paris, France",
                "addressRegion": None,
            },
        },
        "untrackedExtraProp": "should be counted as dropped",
    }
    st = NormalizationStats()
    gold = normalize_gold(lever_ld, lever_pv, "job_posting", validator=validator, stats=st)
    assert gold is not None
    assert gold["hiringOrganization"] == {"@type": "Organization", "name": "Acme Technologies"}
    assert "logo" not in gold["hiringOrganization"]
    assert st.dropped_properties.get("untrackedExtraProp", 0) == 1
    assert st.non_derivable_dropped.get("hiringOrganization(Organization).logo", 0) == 1
    assert validator.validate(gold, "job_posting").conforms

    # 2. DataCite Dataset: "Family, Given" -> "Given Family" reorder + DOI + synthetic desc dropped
    dc_native = {
        "doi": "10.5281/zenodo.987654",
        "titles": [{"title": "Ocean Salinity 2025"}],
        "creators": [{"name": "Curie, Marie", "givenName": "Marie", "familyName": "Curie"}],
        "publicationYear": 2025,
        "publisher": "Marine Data Center",
    }
    dc_pv = apply_payload_view(dc_native)
    dc_ld = {
        "@context": "https://schema.org",
        "@type": "Dataset",
        "name": "Ocean Salinity 2025",
        "identifier": "https://doi.org/10.5281/zenodo.987654",
        "description": "Completely synthetic text absent from native payload",
        "author": [
            {
                "@type": "Person",
                "name": "Marie Curie",
                "givenName": "Marie",
                "familyName": "Curie",
            }
        ],
        "publisher": {"@type": "Organization", "name": "Marine Data Center"},
        "datePublished": "2025",
    }
    st2 = NormalizationStats()
    gold2 = normalize_gold(dc_ld, dc_pv, "dataset", validator=validator, stats=st2)
    assert gold2 is not None
    assert gold2["author"] == {
        "@type": "Person",
        "name": "Marie Curie",
        "givenName": "Marie",
        "familyName": "Curie",
    }
    assert "description" not in gold2
    assert st2.non_derivable_dropped.get("description", 0) == 1
    assert validator.validate(gold2, "dataset").conforms

    # 3. WDC Product: space-tokenized price "usd 84 99" -> price 84.99 + priceCurrency USD
    wdc_pv = apply_payload_view({"product_title": "Mechanical Keyboard", "unit_price": "usd 84 99"})
    wdc_ld = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "Mechanical Keyboard",
        "offers": {"@type": "Offer", "price": 84.99, "priceCurrency": "USD"},
    }
    gold3 = normalize_gold(wdc_ld, wdc_pv, "product", validator=validator)
    assert gold3 is not None
    assert gold3["offers"]["price"] == 84.99
    assert gold3["offers"]["priceCurrency"] == "USD"


def test_deterministic_disjoint_build_and_rebuild_identical_hashes(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    # Create synthetic cached raw files for two sources (`wdc` and `datacite`), including duplicates
    wdc_rows = []
    for i in range(45):
        # Intentionally inject 3 cluster duplicates to verify dedup
        cid = f"c{i % 42}"
        wdc_rows.append(
            {
                "id": f"wdc_{i}",
                "source": "wdc",
                "dedup_key": f"wdc_cluster:{cid}",
                "native": {"title": f"Product Item {i}", "price": 10.0 + i, "currency": "USD"},
                "jsonld": {
                    "@context": "https://schema.org",
                    "@type": "Product",
                    "name": f"Product Item {i}",
                    "offers": {"@type": "Offer", "price": 10.0 + i, "priceCurrency": "USD"},
                },
            }
        )
    (raw_dir / "wdc.jsonl").write_text(
        "\n".join(json.dumps(r) for r in wdc_rows) + "\n", encoding="utf-8"
    )

    dc_rows = []
    for i in range(42):
        dc_rows.append(
            {
                "id": f"10.1000/ds.{i}",
                "source": "datacite",
                "native": {
                    "doi": f"10.1000/ds.{i}",
                    "titles": [{"title": f"Climate Dataset {i}"}],
                    "publicationYear": 2024,
                },
                "jsonld": {
                    "@context": "https://schema.org",
                    "@type": "Dataset",
                    "name": f"Climate Dataset {i}",
                    "datePublished": "2024",
                },
            }
        )
    (raw_dir / "datacite.jsonl").write_text(
        "\n".join(json.dumps(r) for r in dc_rows) + "\n", encoding="utf-8"
    )

    cfg_doc = {
        "dataset_id": "test_pairs",
        "sources": ["wdc", "datacite"],
        "source_shapes": {
            "wdc": {"shape_id": "product", "target_class": "Product", "provenance": "programmatic"},
            "datacite": {
                "shape_id": "dataset",
                "target_class": "Dataset",
                "provenance": "provider",
            },
        },
        "raw_dir": str(raw_dir),
        "out_dir": str(tmp_path / "built_1"),
        "build_seed": 12345,
        "split_sizes": {"pilot": 10, "holdout": 6, "val": 8, "stream": 40},
        "human_sample_size": 12,
        "drift_schedule": [
            {"phase": 1, "days": [1, 2], "per_day": {"wdc": 10, "datacite": 10}},
        ],
        "payload_max_str_len": 220,
        "payload_max_list_len": 4,
        "payload_max_depth": 4,
        "payload_max_chars": 1200,
        "max_prompt_tokens": 768,
        "min_within_budget_ratio": 0.99,
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_doc), encoding="utf-8")

    m1 = build_dataset(
        cfg_path,
        shapes_dir=SHAPES_DIR,
        context_path=CONTEXT_PATH,
        out_dir_override=tmp_path / "built_1",
        tokenizer_model=None,
    )
    m2 = build_dataset(
        cfg_path,
        shapes_dir=SHAPES_DIR,
        context_path=CONTEXT_PATH,
        out_dir_override=tmp_path / "built_2",
        tokenizer_model=None,
    )

    # Identical SHA-256 across rebuilds
    assert m1["files_sha256"] == m2["files_sha256"]
    assert m1["token_budget_passed"] is True
    assert not (tmp_path / "built_1" / "holdout_gold.jsonl").exists()

    # Strict disjointness across all 4 splits
    splits_ids = {}
    for sp in ("pilot", "holdout", "val", "stream"):
        rec_path = tmp_path / "built_1" / f"{sp}_records.jsonl"
        rows = [json.loads(line) for line in rec_path.read_text(encoding="utf-8").splitlines()]
        splits_ids[sp] = {r["entity_id"] for r in rows}
    all_sets = list(splits_ids.values())
    assert len(set().union(*all_sets)) == sum(len(s) for s in all_sets)

    # Human sample drawn strictly from stream + val
    h_path = tmp_path / "built_1" / "human_sample_ids.jsonl"
    human_rows = [json.loads(line) for line in h_path.read_text(encoding="utf-8").splitlines()]
    assert len(human_rows) == 12
    allowed_human = splits_ids["stream"] | splits_ids["val"]
    assert all(r["entity_id"] in allowed_human for r in human_rows)


def test_source_dedup_key_and_partition_disjoint_rejects_insufficient_pool() -> None:
    dk = source_dedup_key(
        "lever", {"id": "palantir:123"}, {"text": "ML Eng", "categories": {"location": "NYC"}}
    )
    assert dk == "lever:palantir:ml eng|nyc"

    ent = PreparedEntity(
        entity_id="wdc:1",
        dedup_key="wdc:1",
        source="wdc",
        schema_fingerprint="fp",
        target_class="Product",
        shape_id="product",
        payload={"name": "A"},
        gold_jsonld={"@context": "https://schema.org", "@type": "Product"},
        provenance="programmatic",
    )
    try:
        partition_disjoint(
            {"wdc": [ent]},
            sources=["wdc"],
            split_sizes={"pilot": 1, "holdout": 1, "val": 1, "stream": 1},
            drift_schedule=[{"phase": 1, "days": [1], "per_day": {"wdc": 1}}],
            build_seed=1,
        )
        raise AssertionError("Expected ValueError for insufficient pool")
    except ValueError as exc:
        assert "need 4" in str(exc)
