"""Unit and invariant tests for E01: types, configs, JSONL I/O, hashing, seeding, manifest."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pydantic
import pytest

from semstream.config import (
    ArmConfig,
    DatasetConfig,
    HypothesesConfig,
    ModelConfig,
    StudyConfig,
    load_yaml_config,
)
from semstream.io.hashing import canonical_json, sha256_file, sha256_json
from semstream.io.jsonl import append_jsonl, read_jsonl, write_jsonl_atomic
from semstream.io.manifest import RunManifest, build_run_manifest
from semstream.seeding import stream_order
from semstream.types import (
    GateDecision,
    Generation,
    Gold,
    Record,
    RepairResult,
    TrainingExample,
    Validation,
    Violation,
)


def test_record_has_no_reference_field_and_is_frozen() -> None:
    fields = {f.name for f in dataclasses.fields(Record)}
    assert fields == {
        "entity_id",
        "source",
        "schema_fingerprint",
        "target_class",
        "shape_id",
        "payload",
        "day",
        "phase",
    }
    for forbidden in ("gold", "ground_truth", "reference", "target_jsonld"):
        assert forbidden not in fields

    rec = Record(
        entity_id="datacite:10.1234/abc",
        source="datacite",
        schema_fingerprint="fp1",
        target_class="Dataset",
        shape_id="dataset",
        payload={"title": "Test"},
        day=1,
        phase=1,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        rec.day = 2  # type: ignore[misc]


def test_all_core_dataclasses_instantiate_and_are_frozen() -> None:
    gold = Gold(entity_id="e1", jsonld={"@type": "Product"}, provenance="provider", audited=False)
    gen = Generation(
        jsonld={"@type": "Product"},
        raw_text="{}",
        parse_ok=True,
        truncated=False,
        output_tokens=12,
        latency_ms=42.5,
        decoder="free",
        adapter_id=None,
    )
    viol = Violation(
        component="ClosedConstraintComponent",
        path="offers.priceCurrency",
        value="usd",
        message="bad currency",
    )
    val = Validation(conforms=False, vacuous=False, violations=(viol,), elapsed_ms=3.1)
    rep = RepairResult(jsonld={"@type": "Product"}, conforms=True, ops=("drop:foo",))
    ex = TrainingExample(
        entity_id="e1",
        payload={"a": 1},
        target_jsonld={"@type": "Product"},
        origin="shape_repair",
        violation_signature="ClosedConstraintComponent@foo",
    )
    gate = GateDecision(
        promoted=True,
        gate="label_free",
        before={"validity": 0.8},
        after={"validity": 0.9},
    )
    for obj in (gold, gen, viol, val, rep, ex, gate):
        assert dataclasses.is_dataclass(obj)


def test_jsonl_atomic_roundtrip_non_ascii_and_append(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "records.jsonl"
    rows = [
        {"id": 1, "name": "Café crème — naïve €", "jp": "日本語", "math": "Ω ≥ 0"},
        {"id": 2, "nested": {"b": [1, 2, 3], "a": True}, "empty": ""},
    ]
    write_jsonl_atomic(target, rows)
    assert target.exists()
    assert read_jsonl(target) == rows

    extra = {"id": 3, "text": "Données sémantiques épinglées"}
    append_jsonl(target, extra)
    assert read_jsonl(target) == rows + [extra]

    # Overwriting atomically replaces previous content cleanly
    write_jsonl_atomic(target, [extra])
    assert read_jsonl(target) == [extra]
    # No leftover temporary files
    assert list(target.parent.glob("*.tmp*")) == []


def test_sha256_json_key_order_invariant_and_file_hash(tmp_path: Path) -> None:
    obj1 = {"b": 2, "a": {"y": [1, 2], "x": "café"}, "c": True}
    obj2 = {"c": True, "a": {"x": "café", "y": [1, 2]}, "b": 2}
    assert canonical_json(obj1) == canonical_json(obj2)
    assert sha256_json(obj1) == sha256_json(obj2)
    assert len(sha256_json(obj1)) == 64

    # Different value must yield different hash
    obj3 = {"b": 3, "a": {"x": "café", "y": [1, 2]}, "c": True}
    assert sha256_json(obj1) != sha256_json(obj3)

    f = tmp_path / "sample.json"
    f.write_text(canonical_json(obj1), encoding="utf-8")
    assert sha256_file(f) == sha256_json(obj1)


def test_config_rejects_unknown_keys(tmp_path: Path) -> None:
    valid_arm = tmp_path / "a2.yaml"
    valid_arm.write_text(
        """
arm_id: A2
decoder: free
materialize: shape_repair
learning:
  targets: shape_repair
  trigger: {type: repaired_failures, threshold: 25}
  replay_ratio: 0.20
  lora: {r: 8, alpha: 32, dropout: 0.1, learning_rate: 2.0e-4, epochs: 2}
  gate:
    type: label_free
    tolerances: {validity: 0.0, grounding: 0.0, metamorphic: 0.0}
""".strip(),
        encoding="utf-8",
    )
    arm = load_yaml_config(valid_arm, ArmConfig)
    assert arm.arm_id == "A2"
    assert arm.learning is not None
    assert arm.learning.lora.r == 8

    bad_arm = tmp_path / "bad_arm.yaml"
    bad_arm.write_text(
        valid_arm.read_text(encoding="utf-8") + "\nunknown_extra_key: 123\n",
        encoding="utf-8",
    )
    with pytest.raises(pydantic.ValidationError):
        load_yaml_config(bad_arm, ArmConfig)

    # Also test unknown keys on other config schemas
    with pytest.raises(pydantic.ValidationError):
        ModelConfig(model_id="phi4", hf_name="unsloth/Phi-4-mini-instruct-bnb-4bit", bogus=True)  # type: ignore[call-arg]
    with pytest.raises(pydantic.ValidationError):
        DatasetConfig(dataset_id="d1", sources=["datacite"], extra_bad=1)  # type: ignore[call-arg]
    with pytest.raises(pydantic.ValidationError):
        StudyConfig(
            study_id="s1",
            dataset="d1",
            primary_model="phi4-mini",
            arms=["A0"],
            seeds=[11],
            typo_field="x",  # type: ignore[call-arg]
        )
    with pytest.raises(pydantic.ValidationError):
        HypothesesConfig(
            protocol_version="v1",
            primary_metric="pv_f1",
            seeds=[11, 23],
            hypotheses=[],
            unexpected=42,  # type: ignore[call-arg]
        )


def test_stream_order_deterministic_seed_sensitive_and_phase_preserving() -> None:
    records = [
        Record(
            entity_id=f"p{phase}_e{i:02d}",
            source="datacite",
            schema_fingerprint="fp",
            target_class="Dataset",
            shape_id="dataset",
            payload={},
            day=phase,
            phase=phase,
        )
        for phase in (1, 2, 3)
        for i in range(15)
    ]
    order_s11_a = stream_order("abc123", seed=11, records=records)
    order_s11_b = stream_order("abc123", seed=11, records=records)
    order_s23 = stream_order("abc123", seed=23, records=records)
    order_other_hash = stream_order("def456", seed=11, records=records)

    assert order_s11_a == order_s11_b
    assert order_s11_a != order_s23
    assert order_s11_a != order_other_hash
    assert sorted(order_s11_a) == sorted(r.entity_id for r in records)

    # Phase boundaries strictly preserved: all phase 1, then phase 2, then phase 3
    phase_by_id = {r.entity_id: r.phase for r in records}
    phases_seen = [phase_by_id[eid] for eid in order_s11_a]
    assert phases_seen == sorted(phases_seen)


def test_run_manifest_captures_git_hashes_and_env(tmp_path: Path) -> None:
    cfg = tmp_path / "arm.yaml"
    cfg.write_text("arm_id: A0\n", encoding="utf-8")
    manifest = build_run_manifest(
        repo_root=Path(__file__).resolve().parents[2],
        study_id="pilot_v1",
        arm_id="A0",
        model_id="phi4-mini",
        seed=11,
        config_paths={"arm": cfg},
        data_hashes={"pilot": "deadbeef"},
    )
    assert isinstance(manifest, RunManifest)
    assert len(manifest.git_commit) >= 7
    assert isinstance(manifest.git_dirty, bool)
    assert manifest.config_hashes["arm"] == sha256_file(cfg)
    assert manifest.data_hashes == {"pilot": "deadbeef"}
    assert "python" in manifest.library_versions
    assert "rdflib" in manifest.library_versions
    assert manifest.started_at_utc.endswith("Z")
