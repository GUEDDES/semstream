"""Unit tests for E07 evaluation metrics (>=18 hand-calculated cases, GPU-free offline replay)."""

from __future__ import annotations

from pathlib import Path

import pytest

from semstream.eval.cost import integrate_power_joules
from semstream.eval.downstream_query import build_query_workload, evaluate_downstream_queries
from semstream.eval.drift import forgetting_delta, recovery_days
from semstream.eval.fidelity import aggregate_fidelity, fidelity
from semstream.eval.gap import validity_fidelity_gap
from semstream.eval.legacy import evaluate_legacy_entity
from semstream.eval.runner import evaluate_run_dir
from semstream.eval.triples import canonical_triples
from semstream.eval.validity import (
    count_null_keys,
    off_shape_predicates,
    summarize_validity,
    ungrounded_absent_from_gold,
)
from semstream.io.hashing import sha256_file
from semstream.io.jsonl import write_jsonl_atomic

REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPES_DIR = REPO_ROOT / "shapes"


def test_case01_key_order_invariance() -> None:
    d1 = {"@context": "https://schema.org", "@type": "Product", "name": "Mouse", "sku": "M1"}
    d2 = {"sku": "M1", "name": "Mouse", "@type": "Product", "@context": "https://schema.org"}
    assert canonical_triples(d1) == canonical_triples(d2)
    res = fidelity(d1, d2)
    assert res == {
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "exact": True,
        "tp": 3,
        "pred_count": 3,
        "gold_count": 3,
    }


def test_case02_number_normalization_20_vs_20_0() -> None:
    d_int = {"@type": "Product", "offers": {"@type": "Offer", "price": 20, "priceCurrency": "USD"}}
    d_flt = {
        "@type": "Product",
        "offers": {"@type": "Offer", "price": 20.0, "priceCurrency": "USD"},
    }
    d_str = {
        "@type": "Product",
        "offers": {"@type": "Offer", "price": "20.00", "priceCurrency": "USD"},
    }
    assert canonical_triples(d_int) == canonical_triples(d_flt) == canonical_triples(d_str)
    assert fidelity(d_int, d_flt)["exact"] is True


def test_case03_iso_date_and_datetime_normalization() -> None:
    g = {"@type": "Dataset", "name": "D", "datePublished": "2025-03-14"}
    p = {"@type": "Dataset", "name": "D", "datePublished": "2025-03-14T18:30:00Z"}
    assert fidelity(p, g)["f1"] == 1.0
    assert fidelity(p, g)["exact"] is True


def test_case04_whitespace_unicode_nfkc_and_case_normalization() -> None:
    # 'e\u0301' (NFD) vs '\u00e9' (NFC) + extra spaces + case
    g = {"@type": "Product", "name": "Café   Crème"}
    p = {"@type": "Product", "name": "cafe\u0301 cre\u0300me"}
    assert fidelity(p, g)["exact"] is True


def test_case05_leading_zero_identifier_preserved() -> None:
    g = {"@type": "Product", "gtin13": "0012345678905"}
    p = {"@type": "Product", "gtin13": "12345678905"}
    assert canonical_triples(g) != canonical_triples(p)
    assert fidelity(p, g)["exact"] is False


def test_case06_list_order_invariance_and_multiset_counts() -> None:
    g = {"@type": "Dataset", "keywords": ["alpha", "beta", "alpha"]}
    p_same = {"@type": "Dataset", "keywords": ["beta", "alpha", "alpha"]}
    p_one = {"@type": "Dataset", "keywords": ["beta", "alpha"]}
    assert fidelity(p_same, g)["exact"] is True
    # Hand calculation: g has 4 triples (@type, alpha x2, beta), p_one has 3 (@type, alpha, beta)
    # tp = 3, prec = 3/3 = 1.0, rec = 3/4 = 0.75, f1 = 2*1*0.75 / 1.75 = 6/7 = 0.857143
    res = fidelity(p_one, g)
    assert res["tp"] == 3
    assert res["precision"] == 1.0
    assert res["recall"] == 0.75
    assert res["f1"] == pytest.approx(6.0 / 7.0, abs=1e-6)


def test_case07_hand_calculated_precision_recall_f1_nested() -> None:
    # Gold (5): @type=Product, name=x, offers.@type=Offer, offers.price=10, priceCurrency=USD
    # Pred (6): @type=Product, name=x, offers.@type=Offer, price=12, priceCurrency=USD, brand=foo
    # Matches (tp=4): @type, name, offers.@type, offers.priceCurrency
    # prec = 4/6 = 0.666667, rec = 4/5 = 0.8, f1 = 2*(4/6)*(4/5) / (4/6 + 4/5) = 8/11 = 0.727273
    gold = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "X",
        "offers": {"@type": "Offer", "price": 10, "priceCurrency": "USD"},
    }
    pred = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "X",
        "brand": "Foo",
        "offers": {"@type": "Offer", "price": 12, "priceCurrency": "USD"},
    }
    res = fidelity(pred, gold)
    assert res["tp"] == 4
    assert res["pred_count"] == 6
    assert res["gold_count"] == 5
    assert res["precision"] == pytest.approx(4 / 6, abs=1e-6)
    assert res["recall"] == pytest.approx(4 / 5, abs=1e-6)
    assert res["f1"] == pytest.approx(8 / 11, abs=1e-6)
    assert res["exact"] is False


def test_case08_none_prediction_scores_zero() -> None:
    gold = {"@type": "Dataset", "name": "D1"}
    res = fidelity(None, gold)
    assert res["precision"] == 0.0 and res["recall"] == 0.0 and res["f1"] == 0.0
    assert res["exact"] is False and res["gold_count"] == 2


def test_case09_micro_vs_macro_aggregation_by_source_and_class() -> None:
    # Row 1 (wdc): tp=2, pred=2, gold=2 -> p=1, r=1, f1=1
    # Row 2 (datacite): tp=2, pred=8, gold=8 -> p=0.25, r=0.25, f1=0.25
    # Macro F1 = (1 + 0.25)/2 = 0.625; Micro F1 = (2+2)/(2+8) = 4/10 = 0.4
    rows = [
        {
            "source": "wdc",
            "target_class": "Product",
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "exact": True,
            "tp": 2,
            "pred_count": 2,
            "gold_count": 2,
        },
        {
            "source": "datacite",
            "target_class": "Dataset",
            "precision": 0.25,
            "recall": 0.25,
            "f1": 0.25,
            "exact": False,
            "tp": 2,
            "pred_count": 8,
            "gold_count": 8,
        },
    ]
    agg = aggregate_fidelity(rows)
    assert agg["overall"]["macro_f1"] == 0.625
    assert agg["overall"]["micro_f1"] == 0.4
    assert agg["overall"]["exact_match_rate"] == 0.5
    assert agg["by_source"]["wdc"]["macro_f1"] == 1.0
    assert agg["by_class"]["Dataset"]["macro_f1"] == 0.25


def test_case10_null_keys_and_off_shape_predicates() -> None:
    doc = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "A",
        "brand": None,
        "bogusField": "x",
        "offers": {"@type": "Offer", "price": 5, "priceCurrency": "USD", "extraOfferKey": 1},
    }
    assert count_null_keys(doc) == 1
    off = off_shape_predicates(doc, "product", shapes_dir=SHAPES_DIR)
    assert off == ["bogusField", "offers.extraOfferKey"]


def test_case11_ungrounded_absent_from_gold() -> None:
    payload = {"title": "Camera", "price": "50 USD"}
    gold = {
        "@type": "Product",
        "name": "Camera",
        "offers": {"@type": "Offer", "price": 50, "priceCurrency": "USD"},
    }
    pred = {
        "@type": "Product",
        "name": "Camera",
        "brand": "HallucinatedBrand",
        "offers": {"@type": "Offer", "price": 50, "priceCurrency": "USD"},
    }
    ug = ungrounded_absent_from_gold(pred, payload, gold)
    # 4 non-@type values (Camera, HallucinatedBrand, 50, USD); 1 ungrounded & absent from gold
    assert ug["total_values"] == 4
    assert ug["count"] == 1
    assert ug["rate"] == 0.25


def test_case12_validity_fidelity_gap_hand_calculated() -> None:
    # 5 entities: 4 valid (1 exact, 3 imperfect), 1 invalid
    # gap_over_all = 3/5 = 0.6 ; gap_over_valid = 3/4 = 0.75
    rows = [
        {"conforms": True, "f1": 1.0},
        {"conforms": True, "f1": 0.9},
        {"conforms": True, "f1": 0.8},
        {"conforms": True, "f1": 0.5},
        {"conforms": False, "f1": 0.4},
    ]
    g = validity_fidelity_gap(rows)
    assert g["n_valid"] == 4
    assert g["n_valid_imperfect"] == 3
    assert g["gap_over_all"] == 0.6
    assert g["gap_over_valid"] == 0.75


def test_case13_drift_recovery_days_hand_calculated() -> None:
    # Zenodo arrives day 8; last week (days 22-28) mean = 0.80 -> target = 0.78
    # Day 8: 0.60, Day 9: 0.70, Day 10: 0.79 (>= 0.78) -> recovery_days = 10 - 8 = 2
    daily = [
        {"source": "zenodo", "day": 8, "f1": 0.60},
        {"source": "zenodo", "day": 9, "f1": 0.70},
        {"source": "zenodo", "day": 10, "f1": 0.79},
        {"source": "zenodo", "day": 22, "f1": 0.80},
        {"source": "zenodo", "day": 23, "f1": 0.80},
    ]
    rec = recovery_days(
        daily, source="zenodo", arrival_day=8, last_week_start_day=22, tolerance=0.02
    )
    assert rec["last_week_mean"] == 0.8
    assert rec["target_threshold"] == 0.78
    assert rec["recovered_on_day"] == 10
    assert rec["recovery_days"] == 2


def test_case14_forgetting_delta_hand_calculated() -> None:
    before = {"wdc": 0.80, "datacite": 0.70}
    after = {"wdc": 0.76, "datacite": 0.72}
    res = forgetting_delta(before, after, ["wdc", "datacite"])
    assert res["per_source_delta"] == {"wdc": -0.04, "datacite": 0.02}
    assert res["mean_delta"] == -0.01
    assert res["worst_delta"] == -0.04


def test_case15_power_trapezoidal_integration() -> None:
    # t=0s: 20W, t=2s: 40W -> avg 30W * 2s = 60J; t=2s..5s: 40W -> 40W * 3s = 120J; total = 180J
    j = integrate_power_joules([(0.0, 20.0), (2.0, 40.0), (5.0, 40.0)])
    assert j == pytest.approx(180.0)


def test_case16_legacy_metrics_continuity() -> None:
    payload = {"title": "Widget", "price": "usd 25 50", "brand": "Acme"}
    gold = {
        "@type": "Product",
        "name": "Widget",
        "brand": "Acme",
        "offers": {"@type": "Offer", "price": 25.5, "priceCurrency": "USD"},
    }
    pred = dict(gold)
    valid_props = {"name", "brand", "offers", "price", "priceCurrency"}
    res = evaluate_legacy_entity(payload, pred, gold, "Product", True, valid_props)
    assert res == {
        "elp": 1.0,
        "pmr": 1.0,
        "sv": 1.0,
        "vc": 1.0,
        "og": 1.0,
        "hallucination_rate": 0.0,
        "composite": 1.0,
    }


def test_case17_downstream_kg_queries_capture_valid_unfaithful_false_positives() -> None:
    # 3 Products: p1 ($10 USD, Acme), p2 ($20 USD, Acme), p3 ($50 EUR, Beta)
    # Pred for p3 is SHACL-valid, but hallucinates currency=USD and price=15!
    # Queries `currency=usd` and `price_le_median` return p3 as valid-unfaithful FALSE POSITIVE!
    golds = {
        "p1": {
            "@type": "Product",
            "name": "A",
            "brand": "Acme",
            "offers": {"@type": "Offer", "price": 10, "priceCurrency": "USD"},
        },
        "p2": {
            "@type": "Product",
            "name": "B",
            "brand": "Acme",
            "offers": {"@type": "Offer", "price": 20, "priceCurrency": "USD"},
        },
        "p3": {
            "@type": "Product",
            "name": "C",
            "brand": "Beta",
            "offers": {"@type": "Offer", "price": 50, "priceCurrency": "EUR"},
        },
    }
    preds = {
        "p1": golds["p1"],
        "p2": golds["p2"],
        "p3": {
            "@type": "Product",
            "name": "C",
            "brand": "Beta",
            "offers": {"@type": "Offer", "price": 15, "priceCurrency": "USD"},
        },
    }
    conforms = {"p1": True, "p2": True, "p3": True}
    wl = build_query_workload(golds, min_support=2)
    assert len(wl) >= 3
    res = evaluate_downstream_queries(preds, conforms, golds, queries=wl)
    assert res["false_positives_total"] >= 2
    assert res["valid_unfaithful_fp_count"] == res["false_positives_total"]
    assert res["macro_f1"] < 1.0

    # Perfect predictions yield macro_f1 == 1.0 and 0 false positives
    perf = evaluate_downstream_queries(golds, conforms, golds, queries=wl)
    assert perf["macro_f1"] == 1.0
    assert perf["false_positives_total"] == 0


def test_case18_offline_evaluate_run_dir_repeatable_without_gpu(tmp_path: Path) -> None:
    gold_path = tmp_path / "gold.jsonl"
    rec_path = tmp_path / "records.jsonl"
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    gold_doc = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "Keyboard",
        "offers": {"@type": "Offer", "price": 40, "priceCurrency": "USD"},
    }
    write_jsonl_atomic(gold_path, [{"entity_id": "wdc:1", "jsonld": gold_doc}])
    write_jsonl_atomic(
        rec_path,
        [{"entity_id": "wdc:1", "payload": {"title": "Keyboard", "price": 40, "currency": "USD"}}],
    )
    write_jsonl_atomic(
        run_dir / "entities.jsonl",
        [
            {
                "entity_id": "wdc:1",
                "day": 1,
                "phase": 1,
                "source": "wdc",
                "target_class": "Product",
                "shape_id": "product",
                "first_pass": {
                    "jsonld": gold_doc,
                    "parse_ok": True,
                    "truncated": False,
                    "conforms": True,
                },
                "materialized": {
                    "jsonld": gold_doc,
                    "parse_ok": True,
                    "truncated": False,
                    "conforms": True,
                },
            }
        ],
    )

    s1 = evaluate_run_dir(
        run_dir, gold_path=gold_path, records_path=rec_path, shapes_dir=SHAPES_DIR
    )
    h1_scores = sha256_file(run_dir / "scores.jsonl")
    h1_sum = sha256_file(run_dir / "eval_summary.json")

    s2 = evaluate_run_dir(
        run_dir, gold_path=gold_path, records_path=rec_path, shapes_dir=SHAPES_DIR
    )
    assert s1 == s2
    assert sha256_file(run_dir / "scores.jsonl") == h1_scores
    assert sha256_file(run_dir / "eval_summary.json") == h1_sum
    assert s1["first_pass"]["fidelity"]["overall"]["macro_f1"] == 1.0
    assert (
        summarize_validity([{"parse_ok": True, "truncated": False, "conforms": True}])[
            "validity_rate"
        ]
        == 1.0
    )
