"""Exact seed-level paired sign-flip randomization test (E15)."""

from __future__ import annotations

import itertools
from typing import Any, Literal, Sequence

import numpy as np


def exact_signflip_test(
    seed_diffs: Sequence[float],
    *,
    alternative: Literal["two_sided", "greater", "less"] = "two_sided",
    max_exact_seeds: int = 16,
    mc_resamples: int = 50000,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Exact sign-flip permutation test at the seed level (all 2^S flips for S <= 16)."""
    diffs = np.asarray(seed_diffs, dtype=float)
    n = int(diffs.size)
    if n == 0:
        raise ValueError("`seed_diffs` must be non-empty.")
    obs = float(np.mean(diffs))
    eps = 1e-12

    if n <= max_exact_seeds:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=float)
        null_means = (signs @ diffs) / n
        exact = True
        n_perms = int(null_means.size)
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice((-1.0, 1.0), size=(mc_resamples, n))
        null_means = (signs @ diffs) / n
        exact = False
        n_perms = mc_resamples

    if alternative == "two_sided":
        extreme = int(np.sum(np.abs(null_means) >= abs(obs) - eps))
    elif alternative == "greater":
        extreme = int(np.sum(null_means >= obs - eps))
    elif alternative == "less":
        extreme = int(np.sum(null_means <= obs + eps))
    else:
        raise ValueError(f"Unknown alternative: {alternative!r}")

    p_val = extreme / n_perms if exact else (extreme + 1) / (n_perms + 1)
    min_possible = (2.0 / (2**n)) if alternative == "two_sided" else (1.0 / (2**n))
    return {
        "n_seeds": n,
        "observed_mean_diff": round(obs, 6),
        "alternative": alternative,
        "exact": exact,
        "n_permutations": n_perms,
        "extreme_count": extreme,
        "p_value": round(float(p_val), 8),
        "min_possible_p": round(float(min_possible), 8) if n <= max_exact_seeds else None,
    }
