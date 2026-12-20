"""Unit & integration tests for E11 (resumable prequential runner), E17 (prereg), E18 (queue)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import pytest

from semstream.config import (
    ArmConfig,
    DecodingConfig,
    GateConfig,
    LearningConfig,
    LoraConfig,
    ModelConfig,
    StudyConfig,
    TriggerConfig,
    load_yaml_config,
)
from semstream.io.hashing import sha256_file
from semstream.io.jsonl import read_jsonl, write_jsonl_atomic
from semstream.prereg import build_protocol, check_protocol
from semstream.runner import build_run_plan, execute_queue, run_stream
from semstream.types import Generation, Record

SHAPES_DIR = Path("shapes")


class _MockSLM:
    """Fast deterministic CPU mock SLM for testing resumable stream runner & A6 replay."""

    def __init__(self) -> None:
        self.device = "cpu"
        self.active_adapter: str | None = None
        self.tokenizer = None

    def attach_lora_adapter(self, adapter_dir: Path | str) -> None:
        self.active_adapter = str(adapter_dir)

    def detach_adapter(self) -> None:
        self.active_adapter = None

    def unload(self) -> None:
        pass


class _DeterministicMockDecoder:
    name = "free"

    def __init__(self, slm: _MockSLM) -> None:
        self.backend = slm

    def generate(self, records: Sequence[Record]) -> list[Generation]:
        outs: list[Generation] = []
        for rec in records:
            # If an adapter is active, emit clean conforming JSON-LD; otherwise emit extra key!
            doc: dict[str, Any] = {
                "@context": "https://schema.org",
                "@type": "Product",
                "name": rec.payload["title"],
                "offers": {
                    "@type": "Offer",
                    "price": rec.payload["price"],
                    "priceCurrency": rec.payload["currency"],
                },
            }
            if self.backend.active_adapter is None:
                doc["bogusExtra"] = "violates-closed-shape"
            outs.append(
                Generation(
                    jsonld=doc,
                    raw_text=json.dumps(doc),
                    parse_ok=True,
                    truncated=False,
                    output_tokens=20,
                    latency_ms=1.5,
                    decoder="free",
                    adapter_id=self.backend.active_adapter,
                )
            )
        return outs


def _make_mini_dataset(ds_dir: Path) -> None:
    ds_dir.mkdir(parents=True, exist_ok=True)
    stream_recs = []
    stream_gold = []
    for day in range(1, 5):
        for i in range(4):
            eid = f"wdc:d{day}_{i}"
            pl = {"title": f"Item {day}-{i}", "price": 10.0 + i, "currency": "USD"}
            stream_recs.append(
                {
                    "entity_id": eid,
                    "source": "wdc",
                    "schema_fingerprint": "fp_wdc_1",
                    "target_class": "Product",
                    "shape_id": "product",
                    "payload": pl,
                    "day": day,
                    "phase": 1,
                }
            )
            stream_gold.append(
                {
                    "entity_id": eid,
                    "jsonld": {
                        "@context": "https://schema.org",
                        "@type": "Product",
                        "name": pl["title"],
                        "offers": {
                            "@type": "Offer",
                            "price": pl["price"],
                            "priceCurrency": "USD",
                        },
                    },
                    "provenance": "programmatic",
                    "audited": False,
                }
            )
    write_jsonl_atomic(ds_dir / "stream_records.jsonl", stream_recs)
    write_jsonl_atomic(ds_dir / "stream_gold.jsonl", stream_gold)
    write_jsonl_atomic(ds_dir / "holdout_records.jsonl", stream_recs[:2])
    write_jsonl_atomic(ds_dir / "val_records.jsonl", stream_recs[:2])
    write_jsonl_atomic(ds_dir / "val_gold.jsonl", stream_gold[:2])


def test_e11_resume_determinism_stream_order_and_baselines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds_dir = tmp_path / "ds"
    _make_mini_dataset(ds_dir)

    study = StudyConfig(
        study_id="test_study",
        dataset="mini",
        primary_model="mock",
        arms=["A0", "BRULES", "BMAP", "A2", "A6"],
        seeds=[11],
        decoding=DecodingConfig(batch_size=4, backend="llguidance"),
    )
    model = ModelConfig(model_id="mock", hf_name="mock", load_in_4bit=False)
    arm_a0 = ArmConfig(arm_id="A0", decoder="free", materialize="shape_repair")
    arm_brules = ArmConfig(arm_id="BRULES", decoder="none", materialize="none")
    arm_bmap = ArmConfig(arm_id="BMAP", decoder="none", materialize="shape_repair")

    # Patch FreeDecoder & ConstrainedDecoder to use fast deterministic mock
    import semstream.runner.arm as arm_mod

    monkeypatch.setattr(arm_mod, "FreeDecoder", lambda slm, **kw: _DeterministicMockDecoder(slm))
    monkeypatch.setattr(
        arm_mod, "ConstrainedDecoder", lambda slm, **kw: _DeterministicMockDecoder(slm)
    )

    # 1. Continuous run vs killed-at-day-2-and-resumed run must yield identical entities.jsonl!
    out_cont = tmp_path / "runs" / "A0_cont" / "seed_11"
    r_cont = run_stream(
        study,
        arm_a0,
        model,
        11,
        out_cont,
        dataset_dir=ds_dir,
        shapes_dir=SHAPES_DIR,
        slm_factory=lambda _: _MockSLM(),
        enforce_prereg=False,
    )
    assert r_cont["status"] == "DONE"
    assert (out_cont / "DONE").exists()

    out_res = tmp_path / "runs" / "A0_res" / "seed_11"
    r_part = run_stream(
        study,
        arm_a0,
        model,
        11,
        out_res,
        dataset_dir=ds_dir,
        shapes_dir=SHAPES_DIR,
        slm_factory=lambda _: _MockSLM(),
        stop_after_day=2,
        enforce_prereg=False,
    )
    assert r_part["status"] == "paused_for_test"
    assert not (out_res / "DONE").exists()
    r_done = run_stream(
        study,
        arm_a0,
        model,
        11,
        out_res,
        dataset_dir=ds_dir,
        shapes_dir=SHAPES_DIR,
        slm_factory=lambda _: _MockSLM(),
        enforce_prereg=False,
    )
    assert r_done["status"] == "DONE"
    assert sha256_file(out_cont / "entities.jsonl") == sha256_file(out_res / "entities.jsonl")

    # 2. BRULES & BMAP share exact same stream_order_sha256 and entities.jsonl schema
    out_br = tmp_path / "runs" / "BRULES" / "seed_11"
    run_stream(
        study,
        arm_brules,
        model,
        11,
        out_br,
        dataset_dir=ds_dir,
        shapes_dir=SHAPES_DIR,
        enforce_prereg=False,
    )
    out_bm = tmp_path / "runs" / "BMAP" / "seed_11"
    def proposer(msgs, sc):
        return json.dumps(
            {
                "rules": [
                    {"target": "name", "source_path": "title", "fn": "identity"},
                    {"target": "offers.price", "source_path": "price", "fn": "parse_number"},
                    {
                        "target": "offers.priceCurrency",
                        "source_path": "currency",
                        "fn": "currency_code",
                    },
                ]
            }
        )
    run_stream(
        study,
        arm_bmap,
        model,
        11,
        out_bm,
        dataset_dir=ds_dir,
        shapes_dir=SHAPES_DIR,
        bmap_proposer_fn=proposer,
        enforce_prereg=False,
    )

    m_a0 = json.loads((out_cont / "manifest.json").read_text(encoding="utf-8"))
    m_br = json.loads((out_br / "manifest.json").read_text(encoding="utf-8"))
    m_bm = json.loads((out_bm / "manifest.json").read_text(encoding="utf-8"))
    assert m_a0["data_hashes"]["stream_order_sha256"] == m_br["data_hashes"]["stream_order_sha256"]
    assert m_a0["data_hashes"]["stream_order_sha256"] == m_bm["data_hashes"]["stream_order_sha256"]

    bm_rows = read_jsonl(out_bm / "entities.jsonl")
    assert len(bm_rows) == 16
    assert all(r["first_pass"]["conforms"] for r in bm_rows)

    # 3. Prequential A2 learning + A6 adapter replay at exact days
    import semstream.learn.scheduler as sched_mod

    def fake_train(model_name, samples, output_dir, **kw):
        ad = Path(output_dir) / "adapter"
        ad.mkdir(parents=True, exist_ok=True)
        (ad / "adapter_config.json").write_text("{}", encoding="utf-8")
        return {
            "adapter_dir": str(ad),
            "n_samples": len(samples),
            "train_loss": 0.1,
            "train_seconds": 0.1,
            "peak_vram_gb": 1.0,
        }

    monkeypatch.setattr(sched_mod, "train_qlora_candidate", fake_train)
    arm_a2 = ArmConfig(
        arm_id="A2",
        decoder="free",
        materialize="shape_repair",
        learning=LearningConfig(
            targets="shape_repair",
            trigger=TriggerConfig(type="repaired_failures", threshold=4),
            replay_ratio=0.20,
            lora=LoraConfig(r=4, alpha=8, dropout=0.0, learning_rate=1e-4, epochs=1),
            gate=GateConfig(type="label_free", tolerances={"validity": 0.0, "grounding": 0.0}),
        ),
    )
    out_a2 = tmp_path / "runs" / "A2" / "seed_11"
    run_stream(
        study,
        arm_a2,
        model,
        11,
        out_a2,
        dataset_dir=ds_dir,
        shapes_dir=SHAPES_DIR,
        slm_factory=lambda _: _MockSLM(),
        isolated_qlora=False,
        gate_metamorphic_n=0,
        enforce_prereg=False,
    )
    a2_updates = read_jsonl(out_a2 / "updates.jsonl")
    assert len(a2_updates) == 1
    assert a2_updates[0]["day"] == 1
    assert a2_updates[0]["max_example_day"] <= 1
    a2_rows = read_jsonl(out_a2 / "entities.jsonl")
    # Day 1 had adapter_id=None; Day 2+ used promoted adapter -> prequential!
    assert all(r["adapter_id"] is None for r in a2_rows if r["day"] == 1)
    assert all(r["adapter_id"] is not None for r in a2_rows if r["day"] >= 2)

    arm_a6 = ArmConfig(
        arm_id="A6",
        decoder="constrained",
        materialize="shape_repair",
        learning=LearningConfig(targets="replay_of:A2"),
    )
    out_a6 = tmp_path / "runs" / "A6" / "seed_11"
    run_stream(
        study,
        arm_a6,
        model,
        11,
        out_a6,
        dataset_dir=ds_dir,
        shapes_dir=SHAPES_DIR,
        slm_factory=lambda _: _MockSLM(),
        enforce_prereg=False,
    )
    a6_rows = read_jsonl(out_a6 / "entities.jsonl")
    assert all(r["adapter_id"] is None for r in a6_rows if r["day"] == 1)
    assert all(
        r["adapter_id"] == a2_updates[0]["active_adapter_after"] for r in a6_rows if r["day"] >= 2
    )

    # 4. NoGate (A4_ORACLE) with isolated_qlora=True must attach promoted adapter on reloaded SLM
    monkeypatch.setattr(sched_mod, "train_qlora_isolated", fake_train)
    arm_a4_oracle = ArmConfig(
        arm_id="A4_ORACLE",
        decoder="free",
        materialize="shape_repair",
        learning=LearningConfig(
            targets="gold",
            trigger=TriggerConfig(type="repaired_failures", threshold=4),
            replay_ratio=0.20,
            lora=LoraConfig(r=4, alpha=8, dropout=0.0, learning_rate=1e-4, epochs=1),
            gate=GateConfig(type="none"),
        ),
    )
    out_a4o = tmp_path / "runs" / "A4_ORACLE" / "seed_11"
    run_stream(
        study,
        arm_a4_oracle,
        model,
        11,
        out_a4o,
        dataset_dir=ds_dir,
        shapes_dir=SHAPES_DIR,
        slm_factory=lambda _: _MockSLM(),
        isolated_qlora=True,
        enforce_prereg=False,
    )
    a4o_updates = read_jsonl(out_a4o / "updates.jsonl")
    assert len(a4o_updates) >= 1
    a4o_rows = read_jsonl(out_a4o / "entities.jsonl")
    assert all(r["adapter_id"] is None for r in a4o_rows if r["day"] == 1)
    assert all(r["adapter_id"] is not None for r in a4o_rows if r["day"] >= 2)


def test_e17_prereg_lock_fails_on_single_char_edit_and_blocks_confirmatory(tmp_path: Path) -> None:
    # Copy minimal frozen config tree into tmp_path to test 1-character mutation safely
    import shutil

    for sub in ("configs", "shapes"):
        shutil.copytree(Path(sub), tmp_path / sub)

    build_protocol(repo_root=tmp_path)
    ok, errs = check_protocol(repo_root=tmp_path, require_clean_git=False)
    assert ok is True and errs == []

    # Mutate 1 single character in a frozen config -> MUST fail!
    a2_path = tmp_path / "configs/arms/a2.yaml"
    orig = a2_path.read_text(encoding="utf-8")
    a2_path.write_text(orig.replace("threshold: 25", "threshold: 26"), encoding="utf-8")
    ok2, errs2 = check_protocol(repo_root=tmp_path, require_clean_git=False)
    assert ok2 is False
    assert any("configs/arms/a2.yaml" in e for e in errs2)

    # Stream runner must refuse to write inside confirmatory/ when prereg check fails
    study = load_yaml_config(tmp_path / "configs/study/confirmatory.yaml", StudyConfig)
    arm = load_yaml_config(tmp_path / "configs/arms/a0.yaml", ArmConfig)
    model = load_yaml_config(tmp_path / "configs/models/phi4-mini.yaml", ModelConfig)
    with pytest.raises(RuntimeError, match="prereg check"):
        run_stream(
            study,
            arm,
            model,
            11,
            tmp_path / "results/confirmatory/phi4-mini/A0/seed_11",
            repo_root=tmp_path,
            enforce_prereg=True,
        )


def test_e18_confirmatory_queue_dry_run_exact_plan() -> None:
    study = load_yaml_config(Path("configs/study/confirmatory.yaml"), StudyConfig)
    plan = build_run_plan(study)
    # 6*10 (primary phi4-mini) + 2 replication models * 3 seeds * 4 arms = 60 + 24 = 84
    assert len(plan) == 84
    # Primary model runs strictly first
    assert all(j.model_id == "phi4-mini" for j in plan[:60])
    # For every seed of primary model, A2 precedes A6
    for s in study.seeds:
        seed_arms = [j.arm_id for j in plan[:60] if j.seed == s]
        assert seed_arms.index("A2") < seed_arms.index("A6")

    dry = execute_queue(Path("configs/study/confirmatory.yaml"), dry_run=True)
    assert len(dry) == 84
    dry_no_a3 = execute_queue(
        Path("configs/study/confirmatory.yaml"), dry_run=True, exclude_arms=["A3"]
    )
    assert len(dry_no_a3) == 78
