"""Unit tests for E19 report generation, fail-fast missing files, determinism, and verify-claims."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from semstream.io.hashing import sha256_file
from semstream.io.jsonl import write_jsonl_atomic
from semstream.report import build_full_report, verify_paper_claims


def _populate_mock_study(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir(parents=True)
    stats = {
        "total_entities": 3960,
        "split_counts": {"pilot": 300, "holdout": 100, "val": 200, "stream": 3360},
        "human_sample_count": 600,
        "token_budget": {"max": 762, "p99": 690, "within_budget_ratio": 1.0},
        "by_source": {
            "wdc": {
                "target_class": "Product",
                "provenance": "programmatic",
                "total_built": 1198,
                "counts": {"stream": 1078},
                "token_budget": {"p99": 402, "max": 426},
                "normalization": {"acceptance_rate": 1.0},
            }
        },
    }
    (ds_dir / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    (ds_dir / "manifest.json").write_text(json.dumps({"disjoint_verified": True}), encoding="utf-8")

    frag_path = tmp_path / "fragment_report.json"
    frag_path.write_text(
        json.dumps(
            {
                "product": {"compiled": ["a", "b"], "approximated": ["c"], "excluded": ["d"]},
                "dataset": {"compiled": ["a"], "approximated": [], "excluded": ["d"]},
            }
        ),
        encoding="utf-8",
    )

    study_path = tmp_path / "study.yaml"
    study_path.write_text(
        """study_id: pilot_mock
dataset: semstream_pairs_v1
primary_model: phi4-mini
arms: [A0, A1]
seeds: [11]
decoding:
  strategy: greedy
  max_new_tokens: 320
  repetition_penalty: 1.0
  batch_size: 8
  backend: llguidance
""",
        encoding="utf-8",
    )

    res_dir = tmp_path / "results"
    for arm, val_r, f1, gap_v in (("A0", 0.25, 0.35, 0.90), ("A1", 0.98, 0.55, 0.95)):
        rdir = res_dir / "pilot_mock" / "phi4-mini" / arm / "seed_11"
        rdir.mkdir(parents=True)
        (rdir / "eval_summary.json").write_text(
            json.dumps(
                {
                    "first_pass": {
                        "validity": {
                            "n": 300,
                            "validity_rate": val_r,
                            "truncation_rate": 1 - val_r,
                        },
                        "fidelity": {"overall": {"macro_f1": f1, "micro_f1": f1 + 0.01}},
                        "gap": {"gap_over_valid": gap_v, "gap_over_all": val_r * gap_v},
                        "downstream_kg_queries": {"macro_f1": f1, "valid_unfaithful_fp_count": 5},
                    }
                }
            ),
            encoding="utf-8",
        )
        (rdir / "cost.json").write_text(
            json.dumps({"wall_seconds": 120.0, "peak_vram_gb": 4.5, "energy_wh": 2.1}),
            encoding="utf-8",
        )
        write_jsonl_atomic(
            rdir / "scores.jsonl",
            [
                {"day": 1, "first_pass": {"f1": f1 - 0.02}},
                {"day": 2, "first_pass": {"f1": f1 + 0.02}},
            ],
        )

    out_dir = tmp_path / "paper" / "generated"
    return study_path, res_dir, out_dir, ds_dir, frag_path


def test_e19_report_determinism_fail_fast_and_verify_claims(tmp_path: Path) -> None:
    study_path, res_dir, out_dir, ds_dir, frag_path = _populate_mock_study(tmp_path)

    s1 = build_full_report(
        study_config_path=study_path,
        results_dir=res_dir,
        out_dir=out_dir,
        configs_dir=Path("configs"),
        dataset_dir=ds_dir,
        fragment_report_path=frag_path,
    )
    assert s1["n_arms"] == 2
    assert (out_dir / "numbers.tex").exists()
    assert (out_dir / "tables" / "tab06_main_results.tex").exists()
    assert (out_dir / "figures" / "fig05_validity_vs_latency.pdf").exists()

    h_num1 = sha256_file(out_dir / "numbers.tex")
    h_tab1 = sha256_file(out_dir / "tables" / "tab06_main_results.tex")
    h_csv1 = sha256_file(out_dir / "aggregated" / "main.csv")

    # Second run must produce identical hashes without GPU
    build_full_report(
        study_config_path=study_path,
        results_dir=res_dir,
        out_dir=out_dir,
        configs_dir=Path("configs"),
        dataset_dir=ds_dir,
        fragment_report_path=frag_path,
    )
    assert sha256_file(out_dir / "numbers.tex") == h_num1
    assert sha256_file(out_dir / "tables" / "tab06_main_results.tex") == h_tab1
    assert sha256_file(out_dir / "aggregated" / "main.csv") == h_csv1

    # verify-claims passes on clean manuscript referencing only defined macros
    paper_dir = tmp_path / "paper"
    clean_tex = paper_dir / "main.tex"
    clean_tex.write_text(
        r"\documentclass{article}" + "\n"
        r"\input{generated/numbers.tex}" + "\n"
        r"\begin{document}" + "\n"
        r"Arm A1 achieves \ssArmAOneValidityPct\% validity and macro-F1 \ssArmAOneMacroFOne." + "\n"
        r"\end{document}" + "\n",
        encoding="utf-8",
    )
    assert verify_paper_claims(paper_dir) == []

    # Injecting a hardcoded result number MUST fail verify-claims
    bad_tex = paper_dir / "bad_section.tex"
    bad_tex.write_text(
        r"Arm A1 achieves 98.0\% validity and macro-F1 0.5500 with \ssUndefinedMacro." + "\n",
        encoding="utf-8",
    )
    viols = verify_paper_claims(paper_dir)
    assert len(viols) >= 3
    assert any("98.0" in v.reason for v in viols)
    assert any("0.5500" in v.reason for v in viols)
    assert any("ssUndefinedMacro" in v.reason for v in viols)
    bad_tex.unlink()

    # Fail-fast: deleting ONE result file MUST raise FileNotFoundError (no partial table!)
    (res_dir / "pilot_mock" / "phi4-mini" / "A1" / "seed_11" / "eval_summary.json").unlink()
    with pytest.raises(FileNotFoundError):
        build_full_report(
            study_config_path=study_path,
            results_dir=res_dir,
            out_dir=out_dir,
            configs_dir=Path("configs"),
            dataset_dir=ds_dir,
            fragment_report_path=frag_path,
        )
