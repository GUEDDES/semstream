"""Unit tests for E12 (TeacherClient), E13 (B-map DSL/functions/execute/synthesize), E14."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from semstream.baselines import LargeLLMBaseline, RuleBasedDecoder
from semstream.generate.teacher import TeacherBudgetExceeded, TeacherClient
from semstream.mapping import (
    MappingRule,
    MappingSpec,
    MappingSynthesizer,
    apply_function,
    execute_mapping,
    mapping_dsl_json_schema,
)
from semstream.rdf.validate import ShaclValidator
from semstream.types import Generation, Record, Validation, Violation

SHAPES_DIR = Path("shapes")
CONTEXT_PATH = SHAPES_DIR / "context" / "schemaorg.jsonld"


def test_e12_teacher_cache_offline_replay_and_no_secret_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_val = "sk-SUPER-SECRET-TEST-KEY-9999"
    monkeypatch.setenv("TEST_TEACHER_KEY", secret_val)

    calls = {"n": 0}

    def fake_caller(model_id: str, messages: list[dict[str, str]]) -> dict[str, Any]:
        calls["n"] += 1
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "@context": "https://schema.org",
                                "@type": "Product",
                                "name": "USB Hub",
                                "offers": {
                                    "@type": "Offer",
                                    "price": 29.99,
                                    "priceCurrency": "USD",
                                },
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 40},
        }

    rec = Record(
        entity_id="p1",
        source="wdc",
        schema_fingerprint="fp1",
        target_class="Product",
        shape_id="product",
        payload={"title": "USB Hub", "price": 29.99, "currency": "USD"},
        day=1,
        phase=1,
    )
    gen = Generation(
        jsonld={"@type": "Product", "name": "USB Hub"},
        raw_text="{}",
        parse_ok=True,
        truncated=False,
        output_tokens=10,
        latency_ms=1.0,
        decoder="free",
        adapter_id=None,
    )
    val = Validation(
        conforms=False,
        vacuous=False,
        violations=(Violation("MinCountConstraintComponent", "offers", None, "missing offers"),),
        elapsed_ms=1.0,
    )

    c_dir = tmp_path / "teacher_cache"
    client = TeacherClient(
        model_id="mock-teacher-v1",
        cache_dir=c_dir,
        shapes_dir=SHAPES_DIR,
        api_key_env="TEST_TEACHER_KEY",
        max_cost_usd=1.0,
        http_caller=fake_caller,
    )
    doc1 = client.correct(rec, gen, val)
    assert doc1 is not None and doc1["name"] == "USB Hub"
    assert calls["n"] == 1

    # Offline replay from cache must return identical result with zero API calls
    offline = TeacherClient(
        model_id="mock-teacher-v1",
        cache_dir=c_dir,
        shapes_dir=SHAPES_DIR,
        api_key_env="TEST_TEACHER_KEY",
        offline_only=True,
    )
    doc2 = offline.correct(rec, gen, val)
    assert doc2 == doc1

    # Verify API key never appears in any file written to cache_dir
    for p in c_dir.rglob("*"):
        if p.is_file():
            assert secret_val not in p.read_text(encoding="utf-8")

    # Cost cap enforcement
    capped = TeacherClient(
        model_id="mock-teacher-v2",
        cache_dir=tmp_path / "capped",
        shapes_dir=SHAPES_DIR,
        max_cost_usd=0.0,
        http_caller=fake_caller,
    )
    with pytest.raises(TeacherBudgetExceeded):
        capped.correct(rec, gen, val)


def test_e12_teacher_from_env_lmstudio_and_response_format_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import urllib.error

    # Clear env so .env file values are exercised
    for k in (
        "TEACHER_BASE_URL",
        "TEACHER_MODEL",
        "TEACHER_PRICE_PROMPT",
        "TEACHER_PRICE_COMPLETION",
        "TEACHER_JSON_OBJECT_FORMAT",
        "OPENAI_API_KEY",
        "TEACHER_API_KEY",
    ):
        monkeypatch.delenv(k, raising=False)

    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "TEACHER_BASE_URL=http://localhost:1234/v1\n"
        "TEACHER_MODEL=google/gemma-4-12b\n",
        encoding="utf-8",
    )
    local_client = TeacherClient.from_env(
        cache_dir=tmp_path / "lmstudio_cache",
        shapes_dir=SHAPES_DIR,
        dotenv_path=dotenv,
    )
    assert local_client.base_url == "http://localhost:1234/v1"
    assert local_client.model_id == "google/gemma-4-12b"
    assert local_client.price_per_1k_prompt_usd == 0.0
    assert local_client.price_per_1k_completion_usd == 0.0
    assert local_client._use_json_object_format is False
    assert local_client.max_tokens == 2048

    # Verify Gemma 4 <|channel>thought ... <channel|> block stripping
    from semstream.generate.decode import extract_json_object

    gemma_out = (
        '<|channel>thought\nFailed draft had {"bad": 1}, fix offers.\n<channel|>\n'
        '```json\n{"@type":"Product","name":"Anker"}\n```'
    )
    parsed, err = extract_json_object(gemma_out)
    assert err is None and parsed == {"@type": "Product", "name": "Anker"}

    # Verify Anthropic Messages API auto-detection & response normalization
    anth_env = tmp_path / ".env_anth"
    anth_env.write_text(
        'ANTHROPIC_BASE_URL="https://api.example-relay.invalid"\n'
        'ANTHROPIC_AUTH_TOKEN="tok-fake-test"\n'
        'TEACHER_MODEL="claude-sonnet-4-5"\n',
        encoding="utf-8",
    )
    anth_client = TeacherClient.from_env(
        cache_dir=tmp_path / "anth_cache",
        shapes_dir=SHAPES_DIR,
        dotenv_path=anth_env,
    )
    assert anth_client.api_format == "anthropic"
    assert anth_client.base_url == "https://api.example-relay.invalid"
    assert anth_client.api_key_env == "ANTHROPIC_AUTH_TOKEN"

    seen_anth: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    def fake_anth_post(
        url: str, payload: dict[str, Any], headers: dict[str, str]
    ) -> dict[str, Any]:
        seen_anth.append((url, dict(payload), dict(headers)))
        return {
            "content": [{"type": "text", "text": '{"@type":"Product","name":"Anker"}'}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 80, "output_tokens": 25},
        }

    monkeypatch.setattr(anth_client, "_post_chat", fake_anth_post)
    aresp = anth_client._call_api(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
    )
    assert seen_anth[0][0] == "https://api.example-relay.invalid/v1/messages"
    assert seen_anth[0][2]["Authorization"] == "Bearer tok-fake-test"
    assert seen_anth[0][1]["system"] == "sys"
    assert aresp["choices"][0]["message"]["content"] == '{"@type":"Product","name":"Anker"}'
    assert aresp["usage"] == {"prompt_tokens": 80, "completion_tokens": 25}

    # Verify HTTP 400 response_format fallback when use_json_object_format starts True
    seen_payloads: list[dict[str, Any]] = []

    def fake_post(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        seen_payloads.append(dict(payload))
        if "response_format" in payload:
            raise urllib.error.HTTPError(
                url,
                400,
                "Bad Request",
                {},  # type: ignore[arg-type]
                io.BytesIO(b'{"error": "response_format.type must be json_schema or text"}'),
            )
        return {
            "choices": [{"message": {"content": '{"@type":"Product","name":"OK"}'}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
        }

    fb_client = TeacherClient(
        model_id="google/gemma-4-12b",
        cache_dir=tmp_path / "fb_cache",
        shapes_dir=SHAPES_DIR,
        base_url="http://localhost:1234/v1",
        price_per_1k_prompt_usd=0.0,
        price_per_1k_completion_usd=0.0,
        use_json_object_format=True,
    )
    monkeypatch.setattr(fb_client, "_post_chat", fake_post)
    resp = fb_client._call_api([{"role": "user", "content": "hi"}])
    assert len(seen_payloads) == 2
    assert "response_format" in seen_payloads[0]
    assert "response_format" not in seen_payloads[1]
    assert fb_client._use_json_object_format is False
    assert resp["choices"][0]["message"]["content"] == '{"@type":"Product","name":"OK"}'


def test_e13_closed_functions_and_executor_across_shapes() -> None:
    assert apply_function("identity", "  hello  ") == "hello"
    assert apply_function("parse_number", "usd 84 99") == 84.99
    assert apply_function("parse_number", "1,250") == 1250
    assert apply_function("currency_code", "€49.00") == "EUR"
    assert apply_function("currency_code", "16 00 nzd") == "NZD"
    assert apply_function("split_price_currency", "usd 49 95", "price") == 49.95
    assert apply_function("split_price_currency", "usd 49 95", "currency") == "USD"
    assert apply_function("iso_date", 1718409600000) == "2024-06-15"
    assert apply_function("iso_date", "2025-03-10T12:00:00Z") == "2025-03-10"
    assert apply_function("first_item", ["a", "b"]) == "a"
    assert apply_function("join", ["a", "b"], "; ") == "a; b"
    assert apply_function("truncate", "abcdef", "3") == "abc"
    assert apply_function("doi_url", "10.5281/zenodo.123") == "https://doi.org/10.5281/zenodo.123"
    assert apply_function("hf_dataset_url", "squad") == "https://huggingface.co/datasets/squad"

    validator = ShaclValidator(SHAPES_DIR, CONTEXT_PATH)

    # Product execution
    prod_spec = MappingSpec(
        shape_id="product",
        target_class="Product",
        schema_fingerprint="wdc_s1",
        rules=(
            MappingRule("name", "item_name", "identity"),
            MappingRule("offers.price", "amount", "split_price_currency", "price"),
            MappingRule("offers.priceCurrency", "amount", "split_price_currency", "currency"),
            MappingRule("brand", "vendor", "identity"),
        ),
    )
    prod_doc = execute_mapping(
        prod_spec,
        {"item_name": "Mouse", "amount": "usd 24 99", "vendor": "Logi"},
        shapes_dir=SHAPES_DIR,
    )
    assert validator.validate(prod_doc, "product").conforms is True
    assert prod_doc["offers"]["price"] == 24.99
    assert prod_doc["offers"]["priceCurrency"] == "USD"

    # Dataset execution with nested publisher & list of authors
    ds_spec = MappingSpec(
        shape_id="dataset",
        target_class="Dataset",
        schema_fingerprint="dc_s1",
        rules=(
            MappingRule("name", "titles[0].title", "identity"),
            MappingRule("publisher.name", "publisher", "identity"),
            MappingRule("author.name", "creators[*].name", "identity"),
            MappingRule("datePublished", "publicationYear", "iso_date"),
            MappingRule("url", "doi", "doi_url"),
        ),
    )
    ds_doc = execute_mapping(
        ds_spec,
        {
            "titles": [{"title": "Ocean Temps"}],
            "publisher": "NOAA",
            "creators": [{"name": "Alice Smith"}, {"name": "Bob Jones"}],
            "publicationYear": 2024,
            "doi": "10.1234/ocean.1",
        },
        shapes_dir=SHAPES_DIR,
    )
    assert validator.validate(ds_doc, "dataset").conforms is True
    assert len(ds_doc["author"]) == 2

    # Mapping DSL schema compiles cleanly for every shape
    for sid in ("product", "dataset", "scholarly_article", "job_posting"):
        sc = mapping_dsl_json_schema(sid, shapes_dir=SHAPES_DIR)
        assert "rules" in sc["properties"]


def test_e13_synthesizer_retry_and_schema_fingerprint_trigger() -> None:
    validator = ShaclValidator(SHAPES_DIR, CONTEXT_PATH)
    calls = {"n": 0}

    def proposer(messages: list[dict[str, str]], schema: dict[str, Any]) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            # First attempt misses offers -> triggers SHACL feedback retry!
            return json.dumps({"rules": [{"target": "name", "source_path": "t", "fn": "identity"}]})
        if calls["n"] == 2:
            return json.dumps(
                {
                    "rules": [
                        {"target": "name", "source_path": "t", "fn": "identity"},
                        {
                            "target": "offers.price",
                            "source_path": "p",
                            "fn": "split_price_currency",
                            "arg": "price",
                        },
                        {
                            "target": "offers.priceCurrency",
                            "source_path": "p",
                            "fn": "split_price_currency",
                            "arg": "currency",
                        },
                    ]
                }
            )
        return json.dumps(
            {
                "rules": [
                    {"target": "name", "source_path": "item_title", "fn": "identity"},
                    {
                        "target": "offers.price",
                        "source_path": "cost",
                        "fn": "split_price_currency",
                        "arg": "price",
                    },
                    {
                        "target": "offers.priceCurrency",
                        "source_path": "cost",
                        "fn": "split_price_currency",
                        "arg": "currency",
                    },
                ]
            }
        )

    synth = MappingSynthesizer(validator, shapes_dir=SHAPES_DIR, proposer_fn=proposer)
    recs_fp1 = [
        Record("e1", "wdc", "fp_A", "Product", "product", {"t": "Cap", "p": "usd 10 00"}, 1, 1),
        Record("e2", "wdc", "fp_A", "Product", "product", {"t": "Hat", "p": "usd 15 00"}, 1, 1),
    ]
    out1 = synth.get_or_synthesize(recs_fp1)
    assert out1.attempts == 2
    assert out1.shacl_pass_rate == 1.0
    assert calls["n"] == 2

    # Compatible fingerprint (extra optional field) reuses cached mapping without extra LLM call
    recs_fp_compat = [
        Record(
            "e2b",
            "wdc",
            "fp_B",
            "Product",
            "product",
            {"t": "Bag", "p": "usd 25 00", "opt": "x"},
            2,
            1,
        ),
    ]
    out_compat = synth.get_or_synthesize(recs_fp_compat)
    assert out_compat.attempts == 0
    assert out_compat.shacl_pass_rate == 1.0
    assert calls["n"] == 2

    # True schema drift (renamed keys) triggers fresh synthesis
    recs_fp_drift = [
        Record(
            "e3",
            "wdc",
            "fp_C",
            "Product",
            "product",
            {"item_title": "Bag", "cost": "usd 25 00"},
            2,
            1,
        ),
    ]
    out2 = synth.get_or_synthesize(recs_fp_drift)
    assert out2.shacl_pass_rate == 1.0
    assert calls["n"] == 3


def test_e14_rule_based_and_large_llm_baselines(tmp_path: Path) -> None:
    rec = Record(
        entity_id="p1",
        source="wdc",
        schema_fingerprint="fp1",
        target_class="Product",
        shape_id="product",
        payload={"title": "Mouse", "price": 19.99, "currency": "USD", "brand": "Acme"},
        day=1,
        phase=1,
    )
    rb = RuleBasedDecoder()
    gens = rb.generate([rec])
    assert len(gens) == 1
    assert gens[0].parse_ok is True
    assert gens[0].jsonld is not None
    assert gens[0].jsonld["offers"]["price"] == 19.99

    def fake_caller(model_id: str, messages: list[dict[str, str]]) -> dict[str, Any]:
        return {
            "choices": [{"message": {"content": json.dumps(gens[0].jsonld)}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 30},
        }

    llm = LargeLLMBaseline(
        model_id="mock-large",
        cache_dir=tmp_path / "zs_cache",
        shapes_dir=SHAPES_DIR,
        http_caller=fake_caller,
    )
    g_llm = llm.generate([rec])
    assert g_llm[0].parse_ok is True and g_llm[0].jsonld is not None
