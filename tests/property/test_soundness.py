"""Property-based soundness tests using hypothesis-jsonschema against pySHACL (E04)."""

from __future__ import annotations

from pathlib import Path

import jsonschema
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis_jsonschema import from_schema

from semstream.compile.differential import unroll_for_hypothesis
from semstream.compile.shacl2schema import compile_shape
from semstream.rdf.validate import ShaclValidator

REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPES_DIR = REPO_ROOT / "shapes"
CONTEXT_PATH = SHAPES_DIR / "context" / "schemaorg.jsonld"

VALIDATOR = ShaclValidator(shapes_dir=SHAPES_DIR, context_path=CONTEXT_PATH)

SCHEMAS = {
    (sid, prof): compile_shape(sid, profile=prof, shapes_dir=SHAPES_DIR)
    for sid in ("product", "dataset", "scholarly_article", "job_posting")
    for prof in ("check", "decode")
}


@pytest.mark.parametrize("shape_id", ["product", "dataset", "scholarly_article", "job_posting"])
@pytest.mark.parametrize("profile", ["check", "decode"])
def test_random_schema_accepted_docs_always_conform_to_shacl(shape_id: str, profile: str) -> None:
    real_schema = SCHEMAS[(shape_id, profile)]
    js_val = jsonschema.Draft202012Validator(real_schema)
    bounded_schema = unroll_for_hypothesis(real_schema, max_depth=1)

    @settings(
        max_examples=25,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )
    @given(doc=from_schema(bounded_schema))
    def _check(doc: dict) -> None:
        assert js_val.is_valid(doc)
        res = VALIDATOR.validate(doc, shape_id)
        assert res.conforms is True, f"UNSOUND ({shape_id}/{profile}): {doc!r} -> {res.violations}"

    _check()
