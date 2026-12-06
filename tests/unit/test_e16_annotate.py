"""Unit tests for E16 human annotation tools: agreement metrics & end-to-end adjudication."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from semstream.annotate import (
    adjudicate,
    cohens_kappa,
    export_annotation_sheet,
    krippendorff_alpha_nominal,
    stratified_human_sample,
)
from semstream.io.jsonl import read_jsonl


def test_cohens_kappa_and_krippendorff_alpha_hand_calculated() -> None:
    # Hand-calculated example (n = 10, 2 coders, 3 labels: correct, incorrect, not_derivable)
    # Coder A: [C, C, C, C, C, C, I, I, N, N]  -> P(C)=0.6, P(I)=0.2, P(N)=0.2
    # Coder B: [C, C, C, C, C, I, I, I, N, N]  -> P(C)=0.5, P(I)=0.3, P(N)=0.2
    # Agreements: 9 / 10 -> p_o = 0.9
    # Expected agreement p_e = 0.6*0.5 + 0.2*0.3 + 0.2*0.2 = 0.30 + 0.06 + 0.04 = 0.40
    # Cohen's kappa = (0.9 - 0.4) / (1 - 0.4) = 0.5 / 0.6 = 5/6 = 0.833333
    a = ["C", "C", "C", "C", "C", "C", "I", "I", "N", "N"]
    b = ["C", "C", "C", "C", "C", "I", "I", "I", "N", "N"]
    assert cohens_kappa(a, b) == pytest.approx(5.0 / 6.0, abs=1e-6)

    # Krippendorff's alpha (nominal) on the exact same 10 units (total_n = 20 codings):
    # Overall counts: C = 11, I = 5, N = 4
    # Within-unit disagreements: only unit 5 has (C, I) -> disagree_pairs = 2^2 - (1^2 + 1^2) = 2
    # D_o = (2 / (2 - 1)) / 20 = 2 / 20 = 0.1
    # D_e = (20^2 - (11^2 + 5^2 + 4^2)) / (20 * 19) = (400 - (121 + 25 + 16)) / 380 = 238 / 380
    # alpha = 1 - D_o / D_e = 1 - (0.1 / (238/380)) = 1 - 38/238 = 200/238 = 100/119 = 0.840336
    units = [[x, y] for x, y in zip(a, b)]
    assert krippendorff_alpha_nominal(units) == pytest.approx(100.0 / 119.0, abs=1e-6)

    # Perfect agreement -> 1.0 for both
    assert cohens_kappa(a, a) == 1.0
    assert krippendorff_alpha_nominal([[x, x] for x in a]) == 1.0

    # Missing coding (`None`) ignored cleanly in Krippendorff's alpha
    units_missing = units + [["C", None]]
    assert krippendorff_alpha_nominal(units_missing) == pytest.approx(100.0 / 119.0, abs=1e-6)


def test_full_simulated_annotation_export_agreement_and_adjudication_pipeline(
    tmp_path: Path,
) -> None:
    # Build 12 synthetic records across 3 sources/classes
    records = []
    gold_by_id = {}
    for i in range(12):
        src, cls, sid = [
            ("wdc", "Product", "product"),
            ("datacite", "Dataset", "dataset"),
            ("lever", "JobPosting", "job_posting"),
        ][i % 3]
        eid = f"{src}:{i}"
        records.append(
            {
                "entity_id": eid,
                "source": src,
                "target_class": cls,
                "shape_id": sid,
                "payload": {"title": f"Entity {i}", "extra": f"ExtraVal {i}"},
            }
        )
        gold_by_id[eid] = {
            "@context": "https://schema.org",
            "@type": cls,
            "name": f"Entity {i}",
            "description": f"Bad desc {i}",
        }

    # 1. Stratified sampling (model-free, deterministic)
    s1 = stratified_human_sample(records, sample_size=6, seed=42)
    s2 = stratified_human_sample(records, sample_size=6, seed=42)
    assert s1 == s2
    assert len(s1) == 6
    src_counts = {
        src: sum(1 for r in s1 if r["source"] == src) for src in ("wdc", "datacite", "lever")
    }
    assert src_counts == {"wdc": 2, "datacite": 2, "lever": 2}

    # 2. Export sheets for 2 independent annotators
    raw_dir = tmp_path / "raw"
    a_jsonl, a_csv = export_annotation_sheet(s1, gold_by_id, annotator_id="ann_a", out_dir=raw_dir)
    b_jsonl, b_csv = export_annotation_sheet(s1, gold_by_id, annotator_id="ann_b", out_dir=raw_dir)
    assert a_jsonl.exists() and a_csv.exists() and b_jsonl.exists() and b_csv.exists()

    # 3. Simulate completed independent annotations with 1 disagreement and 1 missing pair
    sheet_a = read_jsonl(a_jsonl)
    sheet_b = copy.deepcopy(sheet_a)
    for row in sheet_a:
        for p in row["pairs"]:
            p["label"] = "correct" if p["path"] == "name" else "not_derivable"
    for row in sheet_b:
        for p in row["pairs"]:
            p["label"] = "correct" if p["path"] == "name" else "not_derivable"

    # Inject 1 explicit disagreement on first entity's description
    dis_eid = sheet_a[0]["entity_id"]
    dis_pair = next(p for p in sheet_b[0]["pairs"] if p["path"] == "description")
    dis_pair["label"] = "incorrect"
    sheet_a[0]["missing_pairs"].append({"path": "version", "value": "1.0"})

    # 4. Adjudication without resolution MUST fail loudly
    with pytest.raises(ValueError, match="Unresolved disagreement"):
        adjudicate(sheet_a, sheet_b)

    # 5. Adjudication with resolution produces adjudicated log and gold_human.jsonl
    adj_dir = tmp_path / "adjudicated"
    res = adjudicate(
        sheet_a,
        sheet_b,
        resolutions={(dis_eid, "description", dis_pair["value"]): "incorrect"},
        out_adjudication_path=adj_dir / "adjudication.jsonl",
        out_gold_human_path=adj_dir / "gold_human.jsonl",
    )
    assert res["entities_adjudicated"] == 6
    assert res["total_provider_pairs"] == 12
    assert res["provider_incorrect_pairs"] == 1
    assert res["provider_not_derivable_pairs"] == 5
    assert res["provider_error_rate"] == 0.5
    assert res["added_missing_pairs"] == 1
    assert res["agreement"]["disagreement_count"] == 1

    gold_human = read_jsonl(adj_dir / "gold_human.jsonl")
    assert len(gold_human) == 6
    assert all(g["provenance"] == "human" and g["audited"] is True for g in gold_human)
    # Rejected descriptions pruned, missing pair `version: 1.0` added on first entity
    first_human = next(g for g in gold_human if g["entity_id"] == dis_eid)
    assert "description" not in first_human["jsonld"]
    assert first_human["jsonld"]["version"] == "1.0"
