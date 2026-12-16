"""Unit, calibration, and archived v3 regression tests for E15 statistics."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from semstream.stats import (
    archived_v3_regression_check,
    difference_in_differences,
    exact_signflip_test,
    hierarchical_bootstrap,
    holm_bonferroni,
    mixed_effects_sensitivity,
    noninferiority_test,
    paired_entity_bootstrap,
    simulate_power,
    wilson_interval,
)


def _archived_v3_scores() -> Path | None:
    env_dir = os.environ.get("NANOSEM_IMPL_DIR")
    if not env_dir:
        return None
    candidate = Path(env_dir) / "experiments" / "results_v3_scale_1008" / "per_entity_scores.jsonl"
    return candidate if candidate.exists() else None


def test_e15_archived_v3_regression_exact_match() -> None:
    """Optional E15 regression check: match archived v3 DiD within 0.01 pt & exact counts."""
    scores_path = _archived_v3_scores()
    if scores_path is None:
        pytest.skip("Set NANOSEM_IMPL_DIR to run the archived v3 DiD regression check")
    res = archived_v3_regression_check(scores_path)

    comp = res["composite_points"]
    assert abs(comp["pre_diff"] - (-0.27)) <= 0.01
    assert abs(comp["post_diff"] - 5.53) <= 0.01
    assert abs(comp["did"] - 5.80) <= 0.01
    assert comp["n_pre"] == 144 and comp["n_post"] == 864

    sv = res["shacl_validity_points"]
    assert abs(sv["pre_diff"] - (-1.39)) <= 0.01
    assert abs(sv["post_diff"] - 22.92) <= 0.01
    assert abs(sv["did"] - 24.31) <= 0.01

    counts = res["valid_imperfect_counts"]
    assert counts["nanosem_first_pass"] == {"valid": 928, "valid_imperfect": 364}
    assert counts["nanosem_materialized"] == {"valid": 984, "valid_imperfect": 385}
    assert counts["lov_rag_no_shacl"] == {"valid": 732, "valid_imperfect": 299}


def test_e15_signflip_exact_minimums_and_null_fpr() -> None:
    # 8 positive seeds -> smallest two-sided p = 2 / 2^8 = 0.0078125
    r8 = exact_signflip_test([0.05] * 8, alternative="two_sided")
    assert abs(r8["p_value"] - (2 / 256)) < 1e-8
    assert r8["exact"] is True

    # 6 positive seeds -> smallest two-sided p = 2 / 2^6 = 0.03125
    r6 = exact_signflip_test([0.05] * 6, alternative="two_sided")
    assert abs(r6["p_value"] - (2 / 64)) < 1e-8

    # Simulated null data: false-positive rate at alpha=0.05 must stay <= nominal (+MC tol)
    rng = np.random.default_rng(2026)
    n_trials = 400
    fp = 0
    for _ in range(n_trials):
        null_diffs = rng.normal(loc=0.0, scale=0.05, size=8)
        if exact_signflip_test(null_diffs, alternative="two_sided")["p_value"] <= 0.05:
            fp += 1
    fpr = fp / n_trials
    assert fpr <= 0.075  # Nominal <= 0.05 (exact discrete level for S=8 is 12/256=0.046875)


def test_e15_bootstrap_coverage_holm_ni_mixed_and_power() -> None:
    # Bootstrap CI coverage on known true effect = +0.10
    rng = np.random.default_rng(77)
    true_eff = 0.10
    covered = 0
    n_trials = 120
    for t in range(n_trials):
        a = rng.normal(loc=0.50 + true_eff, scale=0.20, size=100)
        b = rng.normal(loc=0.50, scale=0.20, size=100)
        ci = paired_entity_bootstrap(a, b, n_resamples=400, alpha=0.05, seed=t + 1)
        if ci["ci_low"] <= true_eff <= ci["ci_high"]:
            covered += 1
    cov_rate = covered / n_trials
    assert 0.88 <= cov_rate <= 1.0  # Nominal 95% coverage within finite-trial Monte Carlo band

    # Hierarchical bootstrap across 8 seeds
    seed_diffs = {s: rng.normal(loc=0.05, scale=0.10, size=50) for s in range(8)}
    hb = hierarchical_bootstrap(seed_diffs, n_resamples=500, seed=11)
    assert hb["n_seeds"] == 8
    assert hb["ci_low"] < hb["mean_diff"] < hb["ci_high"]

    # Wilson interval
    w = wilson_interval(292, 300)
    assert 0.94 < w["ci_low"] < w["rate"] < w["ci_high"] < 0.99

    # Holm-Bonferroni correction
    hb_res = holm_bonferroni({"H3a": 0.008, "H3b": 0.020, "H3c": 0.040}, alpha=0.05)
    assert hb_res["H3a"]["reject"] is True  # 0.008 <= 0.05/3
    assert hb_res["H3b"]["reject"] is True  # 0.020 <= 0.05/2
    assert hb_res["H3c"]["reject"] is True  # 0.040 <= 0.05/1

    # Non-inferiority
    assert noninferiority_test(0.0, -0.015, 0.015, margin=0.02)["non_inferior"] is True
    assert noninferiority_test(-0.01, -0.025, 0.005, margin=0.02)["non_inferior"] is False

    # DiD helper
    d = difference_in_differences([0.5] * 20, [0.7] * 20, [0.5] * 20, [0.5] * 20, n_resamples=200)
    assert abs(d["did"] - 0.2) < 1e-6

    # Mixed-effects sensitivity model
    rows = []
    for i in range(40):
        u_i = float(rng.normal(0.0, 0.1))
        src = "wdc" if i < 20 else "datacite"
        rows.append({"entity_id": f"e{i}", "arm": "A0", "source": src, "f1": 0.5 + u_i})
        rows.append({"entity_id": f"e{i}", "arm": "A1", "source": src, "f1": 0.65 + u_i})
    mx = mixed_effects_sensitivity(rows, outcome="f1", reference_arm="A0")
    assert mx["n_groups"] == 40
    a1_key = [k for k in mx["fixed_effects"] if "A1" in k][0]
    assert abs(mx["fixed_effects"][a1_key]["coef"] - 0.15) < 0.02

    # Power simulation
    pw = simulate_power(
        rng.normal(0.05, 0.20, size=300),
        n_seeds=8,
        n_entities=600,
        noninferiority_margin=0.02,
        n_sims=100,
    )
    assert pw["n_seeds"] == 8
    assert 0.0 <= pw["noninferiority_power_at_zero_diff"] <= 1.0
