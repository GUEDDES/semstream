"""Unit & tiny-model CPU integration tests for E10 continual learning."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import pytest

from semstream.config import GateConfig, LearningConfig, LoraConfig, TriggerConfig
from semstream.io.jsonl import read_jsonl
from semstream.learn.gate import (
    GoldGate,
    LabelFreeGate,
    NoGate,
    evaluate_candidates_offline_gold,
)
from semstream.learn.replay import stratified_sample_with_replay
from semstream.learn.scheduler import UpdateScheduler
from semstream.learn.targets import (
    GoldTargetBuilder,
    PlaceboTargetBuilder,
    ShapeRepairTargetBuilder,
    TeacherTargetBuilder,
    equalize_example_count,
    violation_signature,
)
from semstream.rdf.validate import ShaclValidator
from semstream.types import Generation, Record, RepairResult, TrainingExample, Validation, Violation

SHAPES_DIR = Path("shapes")
CONTEXT_PATH = SHAPES_DIR / "context" / "schemaorg.jsonld"


def _sample_record(eid: str = "e1", day: int = 1) -> Record:
    return Record(
        entity_id=eid,
        source="wdc",
        schema_fingerprint="fp",
        target_class="Product",
        shape_id="product",
        payload={"title": "USB Cable", "price": 12.5, "currency": "USD"},
        day=day,
        phase=1,
    )


def _valid_product() -> dict[str, Any]:
    return {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "USB Cable",
        "offers": {"@type": "Offer", "price": 12.5, "priceCurrency": "USD"},
    }


def test_target_builders_and_replay_ratio() -> None:
    rec = _sample_record()
    val_fail = Validation(
        conforms=False,
        vacuous=False,
        violations=(Violation("ClosedConstraintComponent", "extra", "x", "bad"),),
        elapsed_ms=1.0,
    )
    val_ok = Validation(conforms=True, vacuous=False, violations=(), elapsed_ms=1.0)
    gen_bad = Generation(
        jsonld={"@type": "Product", "name": "USB Cable", "extra": "x"},
        raw_text="{}",
        parse_ok=True,
        truncated=False,
        output_tokens=10,
        latency_ms=1.0,
        decoder="free",
        adapter_id=None,
    )
    gen_ok = Generation(
        jsonld=_valid_product(),
        raw_text="{}",
        parse_ok=True,
        truncated=False,
        output_tokens=10,
        latency_ms=1.0,
        decoder="free",
        adapter_id=None,
    )
    rep_ok = RepairResult(jsonld=_valid_product(), conforms=True, ops=("drop:extra",))

    assert violation_signature(val_fail) == "ClosedConstraintComponent@extra"
    assert violation_signature(val_ok) == "valid"

    ex_sr = ShapeRepairTargetBuilder().build(rec, gen_bad, val_fail, rep_ok)
    assert ex_sr is not None and ex_sr.origin == "shape_repair"
    assert ShapeRepairTargetBuilder().build(rec, gen_ok, val_ok, rep_ok) is None

    ex_pl = PlaceboTargetBuilder().build(rec, gen_ok, val_ok, rep_ok)
    assert ex_pl is not None and ex_pl.origin == "placebo"
    assert PlaceboTargetBuilder().build(rec, gen_bad, val_fail, rep_ok) is None

    ex_gd = GoldTargetBuilder({"e1": _valid_product()}).build(rec, gen_bad, val_fail, rep_ok)
    assert ex_gd is not None and ex_gd.origin == "gold"

    validator = ShaclValidator(SHAPES_DIR, CONTEXT_PATH)
    fake_teacher = type("T", (), {"correct": lambda self, r, g, v: _valid_product()})()
    ex_tc = TeacherTargetBuilder(fake_teacher, validator).build(rec, gen_bad, val_fail, rep_ok)
    assert ex_tc is not None and ex_tc.origin == "teacher"

    # Stratified replay at 20%
    fails = [
        TrainingExample(
            entity_id=f"f{i}",
            payload=rec.payload,
            target_jsonld=_valid_product(),
            origin="shape_repair",
            violation_signature="sigA" if i < 12 else "sigB",
            day=1,
        )
        for i in range(20)
    ]
    replays = [
        TrainingExample(
            entity_id=f"r{i}",
            payload=rec.payload,
            target_jsonld=_valid_product(),
            origin="valid_first_pass",
            violation_signature="valid",
            day=1,
        )
        for i in range(10)
    ]
    comb, n_rep = stratified_sample_with_replay(fails, replays, replay_ratio=0.20, seed=7)
    assert n_rep == 5  # 20 * 0.2 / 0.8 = 5
    assert len(comb) == 25
    assert len(equalize_example_count(fails, 10, seed=7)) == 10


def test_label_free_gate_never_reads_gold() -> None:
    sig = inspect.signature(LabelFreeGate.__init__)
    assert not any("gold" in name.lower() for name in sig.parameters)
    src = inspect.getsource(LabelFreeGate)
    assert "gold" not in src.lower()


def test_tiny_cpu_model_end_to_end_learning_and_gate(tmp_path: Path) -> None:
    """CPU integration test (<2 min): trigger -> LoRA train -> gate -> adapter swap -> audit."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    from semstream.generate.decode import FreeDecoder
    from semstream.generate.model import LoadedSLM

    # Build a tiny offline GPT-2 model + simple byte-level tokenizer in tmp_path (no network)
    vocab_tokens = [
        "<|endoftext|>",
        "{",
        "}",
        '"',
        ":",
        ",",
        " ",
        "\n",
        "@context",
        "@type",
        "Product",
        "Offer",
        "name",
        "offers",
        "price",
        "priceCurrency",
        "USD",
        "USB",
        "Cable",
        "12.5",
        "https://schema.org",
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "g",
        "h",
        "i",
        "j",
        "k",
        "l",
        "m",
        "n",
        "o",
        "p",
        "q",
        "r",
        "s",
        "t",
        "u",
        "v",
        "w",
        "x",
        "y",
        "z",
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        ".",
        "-",
        "_",
        "/",
        "[",
        "]",
        "<|unk|>",
    ]
    vocab = {tok: idx for idx, tok in enumerate(vocab_tokens)}
    tok_obj = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|unk|>"))
    tok_obj.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        unk_token="<|unk|>",
    )

    model_dir = tmp_path / "tiny_gpt2"
    model_dir.mkdir(parents=True)
    cfg = GPT2Config(
        vocab_size=len(vocab),
        n_positions=512,
        n_embd=32,
        n_layer=2,
        n_head=2,
        eos_token_id=0,
        bos_token_id=0,
    )
    tiny_model = GPT2LMHeadModel(cfg)
    tiny_model.save_pretrained(str(model_dir))
    hf_tok.save_pretrained(str(model_dir))

    slm = LoadedSLM(
        model_name=str(model_dir),
        load_in_4bit=False,
        max_input_tokens=256,
        device="cpu",
    )
    dec = FreeDecoder(slm, shapes_dir=SHAPES_DIR, max_new_tokens=16, batch_size=2)
    validator = ShaclValidator(SHAPES_DIR, CONTEXT_PATH)

    lcfg = LearningConfig(
        targets="shape_repair",
        trigger=TriggerConfig(type="repaired_failures", threshold=2),
        replay_ratio=0.20,
        lora=LoraConfig(r=4, alpha=8, dropout=0.0, learning_rate=1e-3, epochs=1),
        gate=GateConfig(type="label_free", tolerances={"validity": 0.0, "grounding": 0.0}),
    )
    run_dir = tmp_path / "run_e10"
    sched = UpdateScheduler(
        lcfg,
        model_name=str(model_dir),
        out_dir=run_dir,
        shapes_dir=SHAPES_DIR,
        seed=11,
        isolated=False,
        device="cpu",
        load_in_4bit=False,
        max_length=256,
    )
    for i in range(2):
        sched.add_target(
            TrainingExample(
                entity_id=f"e{i}",
                payload={"title": "USB Cable", "price": 12.5, "currency": "USD"},
                target_jsonld=_valid_product(),
                origin="shape_repair",
                violation_signature="ClosedConstraintComponent@extra",
                shape_id="product",
                target_class="Product",
                source="wdc",
                day=1,
            )
        )
    sched.add_replay(
        TrainingExample(
            entity_id="r0",
            payload={"title": "USB Cable", "price": 12.5, "currency": "USD"},
            target_jsonld=_valid_product(),
            origin="valid_first_pass",
            violation_signature="valid_first_pass",
            shape_id="product",
            target_class="Product",
            source="wdc",
            day=1,
        )
    )

    holdout = [_sample_record("h0", day=0), _sample_record("h1", day=0)]
    gate = LabelFreeGate(dec, validator, holdout, metamorphic_n=0)

    upd = sched.maybe_update(day=1, gate=gate)
    assert upd is not None
    assert upd["update_id"] == 1
    assert upd["promoted"] is True
    assert Path(upd["candidate_adapter"]).exists()
    assert slm.active_adapter == upd["candidate_adapter"]

    # Verify logs written cleanly
    updates_log = read_jsonl(run_dir / "updates.jsonl")
    gate_log = read_jsonl(run_dir / "gate.jsonl")
    assert len(updates_log) == 1
    assert len(gate_log) == 1

    # Offline GoldGate shadow audit on saved candidate adapter
    val_recs = [_sample_record("v0", day=0)]
    val_gold = {"v0": _valid_product()}
    audit = evaluate_candidates_offline_gold(gate_log, dec, validator, val_recs, val_gold)
    assert audit["n_candidates"] == 1
    assert audit["agreement_rate"] in (0.0, 1.0)

    # Also exercise GoldGate and NoGate directly
    cand = Path(upd["candidate_adapter"])
    assert NoGate().decide(cand, None).promoted is True
    assert GoldGate(dec, validator, val_recs, val_gold).decide(cand, None).gate == "gold"

    # Prequential safety assertion: future example must raise
    sched.add_target(
        TrainingExample(
            entity_id="future",
            payload={"title": "X"},
            target_jsonld=_valid_product(),
            origin="shape_repair",
            violation_signature="sig",
            day=5,
        )
    )
    sched.add_target(
        TrainingExample(
            entity_id="future2",
            payload={"title": "Y"},
            target_jsonld=_valid_product(),
            origin="shape_repair",
            violation_signature="sig",
            day=5,
        )
    )
    with pytest.raises(RuntimeError, match="Prequential"):
        sched.maybe_update(day=2, gate=NoGate())
