"""Regression tests for E02: controlled divergences and 1,007-doc archived migration."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest

from semstream.rdf.jsonld import find_null_keys
from semstream.rdf.validate import ShaclValidator

REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPES_DIR = REPO_ROOT / "shapes"
CONTEXT_PATH = SHAPES_DIR / "context" / "schemaorg.jsonld"

DEFAULT_LEGACY_IMPL = Path(
    "C:/Users/youss/OneDrive - Ministere de l'Enseignement Superieur et de la Recherche "
    "Scientifique/Article 2627/article web semantique/nano-sem-impl"
)


def _legacy_impl_dir() -> Path | None:
    env_dir = os.environ.get("NANOSEM_IMPL_DIR")
    candidate = Path(env_dir) if env_dir else DEFAULT_LEGACY_IMPL
    return candidate if candidate.exists() else None


def _base_valid_product() -> dict:
    return {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "Test Item",
        "offers": {"@type": "Offer", "price": 12.5, "priceCurrency": "USD"},
    }


def test_controlled_divergence_classes_on_new_validator() -> None:
    """Verify the 3 structural divergence classes directly on the new context-faithful validator."""
    validator = ShaclValidator(shapes_dir=SHAPES_DIR, context_path=CONTEXT_PATH)

    # Class 1: nested 'type' alias triggers OfferShape
    d1 = _base_valid_product()
    d1["brand"] = {"type": "Offer"}
    r1 = validator.validate(d1, "product")
    assert r1.conforms is False
    assert any(v.path.startswith("brand.") for v in r1.violations)

    # Class 2: dict @context rejected by strict context profile
    d2 = _base_valid_product()
    d2["@context"] = {"@vocab": "https://schema.org/"}
    r2 = validator.validate(d2, "product")
    assert r2.conforms is False
    assert r2.violations[0].component == "ContextProfileError"

    # Class 3: nested Product under Thing root rejected as vacuous
    d3 = {
        "@context": "https://schema.org",
        "@type": "Thing",
        "review": _base_valid_product(),
    }
    r3 = validator.validate(d3, "product")
    assert r3.conforms is False
    assert r3.vacuous is True


def test_archived_1007_docs_migration_and_legacy_divergence() -> None:
    """Compare legacy nano-sem-impl validator vs new validator on all 1,007 archived docs."""
    impl = _legacy_impl_dir()
    if impl is None:
        pytest.skip("Read-only nano-sem-impl archive not available in this environment")

    if str(impl) not in sys.path:
        sys.path.insert(0, str(impl))
    from src.validator import SHACLValidator as LegacyValidator  # type: ignore[import-not-found]

    legacy = LegacyValidator(shapes_dir=str(impl / "data" / "shapes"))
    new_val = ShaclValidator(shapes_dir=SHAPES_DIR, context_path=CONTEXT_PATH)

    # Confirm actual divergence between legacy and new on Class 1 & Class 2 & Class 3
    d1 = _base_valid_product()
    d1["brand"] = {"type": "Offer"}
    assert legacy.validate_json_ld(d1, api_path="/products")[0] is True
    assert new_val.validate(d1, "product").conforms is False

    d2 = _base_valid_product()
    d2["@context"] = {"@vocab": "https://schema.org/"}
    assert legacy.validate_json_ld(d2, api_path="/products")[0] is True
    assert new_val.validate(d2, "product").conforms is False

    nested_prod = _base_valid_product()
    nested_prod.pop("@context")
    d3 = {"@context": "https://schema.org", "@type": "Thing", "review": nested_prod}
    assert legacy.validate_json_ld(d3, api_path="/products")[0] is True
    assert new_val.validate(d3, "product").conforms is False
    assert new_val.validate(d3, "product").vacuous is True

    # Load all 1,007 archived documents (984 stored_valid + 23 tier3 dict failures)
    res_dir = impl / "experiments" / "results_v3_scale_1008"
    con = sqlite3.connect(str(res_dir / "benchmark_shadow_store.db"))
    stored = [json.loads(j) for (j,) in con.execute("SELECT json_ld FROM semantic_metadata") if j]
    con.close()
    tier3 = []
    for line in (res_dir / "tier3_human_queue.jsonl").read_text(encoding="utf-8").splitlines():
        failed = json.loads(line).get("failed_jsonld")
        if isinstance(failed, dict):
            tier3.append(failed)

    assert len(stored) == 984
    assert len(tier3) == 23
    assert sum(1 for d in stored if find_null_keys(d)) == 300
    assert sum(1 for d in tier3 if find_null_keys(d)) == 17

    for doc in stored:
        assert legacy.validate_json_ld(doc, api_path="/products")[0] is True
        res = new_val.validate(doc, "product")
        assert res.conforms is True
        assert res.vacuous is False

    for doc in tier3:
        assert legacy.validate_json_ld(doc, api_path="/products")[0] is False
        res = new_val.validate(doc, "product")
        assert res.conforms is False
        assert res.vacuous is False
        assert len(res.violations) >= 1
