"""Monte Carlo power simulation calibrated from pilot variance (E15)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from semstream.stats.signflip import exact_signflip_test


def simulate_power(
    pilot_diffs: Sequence[float],
    *,
    effect_sizes: Sequence[float] = (0.02, 0.03, 0.05),
    n_seeds: int = 8,
    n_entities: int = 600,
    seed_between_sd: float = 0.008,
    noninferiority_margin: float = 0.02,
    alpha: float = 0.05,
    n_sims: int = 500,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Estimate superiority (sign-flip) and non-inferiority power from pilot entity variance."""
    arr = np.asarray(pilot_diffs, dtype=float)
    if arr.size < 2:
        raise ValueError("`pilot_diffs` must contain at least 2 observations.")
    entity_sd = float(np.std(arr, ddof=1))
    entity_se = entity_sd / np.sqrt(n_entities)
    rng = np.random.default_rng(seed)

    # Superiority power across effect sizes (two-sided exact sign-flip on S seeds)
    sup_power: dict[str, float] = {}
    for eff in effect_sizes:
        rej = 0
        for _ in range(n_sims):
            s_means = rng.normal(
                loc=eff, scale=np.sqrt(seed_between_sd**2 + entity_se**2), size=n_seeds
            )
            res = exact_signflip_test(s_means, alternative="two_sided")
            if float(res["p_value"]) <= alpha:
                rej += 1
        sup_power[f"{eff:.3f}"] = round(rej / n_sims, 4)

    # Non-inferiority power when true diff = 0 (t-based conservative CI across S seeds)
    from scipy.stats import t as student_t

    t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df=max(1, n_seeds - 1)))
    ni_pass = 0
    for _ in range(n_sims):
        s_means = rng.normal(
            loc=0.0, scale=np.sqrt(seed_between_sd**2 + entity_se**2), size=n_seeds
        )
        m = float(np.mean(s_means))
        se = float(np.std(s_means, ddof=1) / np.sqrt(n_seeds))
        ci_low = m - t_crit * se
        if ci_low > -noninferiority_margin:
            ni_pass += 1

    return {
        "pilot_n": int(arr.size),
        "pilot_entity_sd": round(entity_sd, 6),
        "assumed_seed_between_sd": seed_between_sd,
        "n_seeds": n_seeds,
        "n_entities": n_entities,
        "alpha": alpha,
        "noninferiority_margin": noninferiority_margin,
        "n_sims": n_sims,
        "superiority_power_two_sided_signflip": sup_power,
        "noninferiority_power_at_zero_diff": round(ni_pass / n_sims, 4),
    }
