"""Difference-in-Differences (DiD) and archived v3 regression verification (E15)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from semstream.io.jsonl import read_jsonl


def difference_in_differences(
    pre_treat: Sequence[float],
    post_treat: Sequence[float],
    pre_ctrl: Sequence[float],
    post_ctrl: Sequence[float],
    *,
    n_resamples: int = 5000,
    alpha: float = 0.05,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Paired Difference-in-Differences: `mean(post_t - post_c) - mean(pre_t - pre_c)`."""
    pre_d = np.asarray(pre_treat, dtype=float) - np.asarray(pre_ctrl, dtype=float)
    post_d = np.asarray(post_treat, dtype=float) - np.asarray(post_ctrl, dtype=float)
    if pre_d.size == 0 or post_d.size == 0:
        raise ValueError("Pre and post periods must both be non-empty.")

    pre_mean = float(np.mean(pre_d))
    post_mean = float(np.mean(post_d))
    did = post_mean - pre_mean

    rng = np.random.default_rng(seed)
    i_pre = rng.integers(0, pre_d.size, size=(n_resamples, pre_d.size))
    i_post = rng.integers(0, post_d.size, size=(n_resamples, post_d.size))
    boot = post_d[i_post].mean(axis=1) - pre_d[i_pre].mean(axis=1)
    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))

    return {
        "n_pre": int(pre_d.size),
        "n_post": int(post_d.size),
        "pre_diff": round(pre_mean, 6),
        "post_diff": round(post_mean, 6),
        "did": round(did, 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "alpha": alpha,
    }


def archived_v3_regression_check(per_entity_scores_path: Path) -> dict[str, Any]:
    """Reproduce E15 regression benchmarks from archived `per_entity_scores.jsonl`.

    Expected reference points (`04_plan_implementation_agent.md`, E15):
      - Composite (points): Days 1-4 = -0.27, Days 5-28 = +5.53, DiD = +5.80
      - SHACL validity (points): Days 1-4 = -1.39, Days 5-28 = +22.92, DiD = +24.31
      - Valid outputs with PMR<1 or VC<1:
          nanosem_first_pass = 364 / 928
          nanosem_materialized = 385 / 984
          lov_rag_no_shacl = 299 / 732
    """
    rows = read_jsonl(Path(per_entity_scores_path))
    arms_of_interest = ("nanosem_first_pass", "nanosem_materialized", "lov_rag_no_shacl")
    valid_imperfect: dict[str, dict[str, int]] = {
        arm: {"valid": 0, "valid_imperfect": 0} for arm in arms_of_interest
    }

    pre_comp_t, post_comp_t, pre_comp_c, post_comp_c = [], [], [], []
    pre_sv_t, post_sv_t, pre_sv_c, post_sv_c = [], [], [], []

    for r in rows:
        day = int(r["day"])
        for arm in arms_of_interest:
            sub = r.get(arm)
            if isinstance(sub, dict) and float(sub.get("sv", 0.0)) >= 1.0 - 1e-12:
                valid_imperfect[arm]["valid"] += 1
                if (
                    float(sub.get("pmr", 0.0)) < 1.0 - 1e-12
                    or float(sub.get("vc", 0.0)) < 1.0 - 1e-12
                ):
                    valid_imperfect[arm]["valid_imperfect"] += 1

        rt = r["nanosem_first_pass"]
        rc = r["lov_rag_no_shacl"]
        ct = float(rt["composite"]) * 100.0
        cc = float(rc["composite"]) * 100.0
        st = float(rt["sv"]) * 100.0
        sc = float(rc["sv"]) * 100.0
        if day <= 4:
            pre_comp_t.append(ct)
            pre_comp_c.append(cc)
            pre_sv_t.append(st)
            pre_sv_c.append(sc)
        else:
            post_comp_t.append(ct)
            post_comp_c.append(cc)
            post_sv_t.append(st)
            post_sv_c.append(sc)

    return {
        "composite_points": difference_in_differences(
            pre_comp_t, post_comp_t, pre_comp_c, post_comp_c, n_resamples=1000
        ),
        "shacl_validity_points": difference_in_differences(
            pre_sv_t, post_sv_t, pre_sv_c, post_sv_c, n_resamples=1000
        ),
        "valid_imperfect_counts": valid_imperfect,
    }
