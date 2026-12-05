"""CPU unit tests for E05: shape-derived prompts, JSON extraction, truncation, and Decoder API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from semstream.generate.decode import ConstrainedDecoder, FreeDecoder, extract_json_object
from semstream.generate.prompts import ShapePromptBuilder
from semstream.types import Record

REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPES_DIR = REPO_ROOT / "shapes"


@pytest.mark.parametrize("shape_id", ["product", "dataset", "scholarly_article", "job_posting"])
def test_shape_prompt_derived_from_ttl_and_examples_only(shape_id: str) -> None:
    builder = ShapePromptBuilder(shapes_dir=SHAPES_DIR)
    rec = Record(
        entity_id="test:1",
        source="datacite",
        schema_fingerprint="fp",
        target_class="Dataset",
        shape_id=shape_id,
        payload={"title": "Sample entity", "date": "2026-01-01"},
        day=1,
        phase=1,
    )
    msgs = builder.build_messages(rec)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    sys_txt = msgs[0]["content"]
    usr_txt = msgs[1]["content"]

    # Must NOT contain dataset-specific legacy prompt artifacts
    assert "LOV-RAG" not in sys_txt
    assert "usd 84 99" not in sys_txt

    # Must reference @context and the shape's valid_01.json example
    assert "https://schema.org" in sys_txt
    ex = json.loads(
        (SHAPES_DIR / "examples" / shape_id / "valid_01.json").read_text(encoding="utf-8")
    )
    assert ex["@type"] in sys_txt
    assert "Sample entity" in usr_txt


def test_extract_json_object_and_truncation_detection() -> None:
    obj, err = extract_json_object('{"@type": "Product", "name": "Mouse"}')
    assert err is None
    assert obj == {"@type": "Product", "name": "Mouse"}

    obj2, err2 = extract_json_object('```json\n{"a": 1, "b": {"c": 2}}\n```')
    assert err2 is None
    assert obj2 == {"a": 1, "b": {"c": 2}}

    obj3, err3 = extract_json_object('{"@type": "Product", "name": "Cut off')
    assert obj3 is None
    assert err3 is not None


def test_free_and_constrained_decoders_produce_identical_prompts_via_mock() -> None:
    """Verify FreeDecoder and ConstrainedDecoder share the exact same prompt messages."""
    captured: list[tuple[str, list]] = []

    class _DummyBackend:
        active_adapter = None

        def generate_batch(self, messages_list, **kwargs):
            mode = "constrained" if (
                kwargs.get("logits_processor") or kwargs.get("prefix_allowed_tokens_fn")
            ) else "free"
            captured.append((mode, messages_list))
            from semstream.generate.model import RawGenOutput

            return [
                RawGenOutput(
                    raw_text='{"@context":"https://schema.org","@type":"Dataset","name":"X"}',
                    output_tokens=15,
                    latency_ms=10.0,
                    hit_max_tokens=False,
                )
                for _ in messages_list
            ]

    backend = _DummyBackend()
    rec = Record(
        entity_id="e1",
        source="datacite",
        schema_fingerprint="fp",
        target_class="Dataset",
        shape_id="dataset",
        payload={"title": "X"},
        day=1,
        phase=1,
    )
    free = FreeDecoder(backend=backend, shapes_dir=SHAPES_DIR, batch_size=4)  # type: ignore[arg-type]
    cons = ConstrainedDecoder(
        backend=backend,  # type: ignore[arg-type]
        shapes_dir=SHAPES_DIR,
        backend_name="llguidance",
        batch_size=4,
        _skip_mask_for_test=True,
    )
    out_f = free.generate([rec])
    out_c = cons.generate([rec])
    assert out_f[0].decoder == "free"
    assert out_c[0].decoder == "constrained"
    assert out_f[0].parse_ok is True
    assert out_f[0].truncated is False
    assert captured[0][1] == captured[1][1]
