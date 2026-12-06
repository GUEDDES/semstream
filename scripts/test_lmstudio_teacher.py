"""Quick local connectivity and SHACL-repair smoke test for LM Studio / OpenAI teacher (Arm A3).

Run from your local terminal while LM Studio server is active:
    uv run python scripts/test_lmstudio_teacher.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from semstream.generate.teacher import TeacherClient
from semstream.rdf.validate import ShaclValidator
from semstream.types import Generation, Record, Validation, Violation


def main() -> None:
    validator = ShaclValidator(Path("shapes"), Path("shapes/context/schemaorg.jsonld"))
    with tempfile.TemporaryDirectory() as td:
        client = TeacherClient.from_env(cache_dir=Path(td), shapes_dir=Path("shapes"))
        print(
            f"Testing TeacherClient: base_url={client.base_url} model={client.model_id} "
            f"json_object_format={client._use_json_object_format}"
        )
        rec = Record(
            entity_id="smoke:1",
            source="wdc",
            schema_fingerprint="smoke_fp",
            target_class="Product",
            shape_id="product",
            payload={"title": "Anker 65W USB-C Charger", "price": "usd 39 99", "brand": "Anker"},
            day=1,
            phase=1,
        )
        gen = Generation(
            jsonld={"@context": "https://schema.org", "@type": "Product", "name": "Anker 65W"},
            raw_text="{}",
            parse_ok=True,
            truncated=False,
            output_tokens=15,
            latency_ms=10.0,
            decoder="free",
            adapter_id=None,
        )
        val = Validation(
            conforms=False,
            vacuous=False,
            violations=(
                Violation("MinCountConstraintComponent", "offers", None, "missing offers"),
            ),
            elapsed_ms=2.0,
        )
        doc = client.correct(rec, gen, val)
        print("Returned JSON-LD:", json.dumps(doc, indent=2, ensure_ascii=False))
        if isinstance(doc, dict):
            v_after = validator.validate(doc, "product")
            print(f"pySHACL conforms={v_after.conforms} violations={len(v_after.violations)}")
        else:
            print("WARNING: could not parse JSON-LD object from teacher response.")


if __name__ == "__main__":
    main()
