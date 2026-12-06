"""Wilson score intervals, paired entity bootstrap, and hierarchical seed-entity bootstrap (E15)."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import norm


def wilson_interval(k: int, n: int, *, alpha: float = 0.05) -> dict[str, Any]:
    """Exact Wilson score confidence interval for binomial proportion `k / n`."""
    if n <= 0:
        return {"k": k, "n": n, "rate": 0.0, "ci_low": 0.0, "ci_high": 0.0, "alpha": alpha}
    z = float(norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return {
        "k": int(k),
        "n": int(n),
        "rate": round(p, 6),
        "ci_low": round(max(0.0, center - half), 6),
        "ci_high": round(min(1.0, center + half), 6),
        "alpha": alpha,
    }


def paired_entity_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_resamples: int = 5000,
    alpha: float = 0.05,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Paired bootstrap CI for `mean(a - b)` across matched entities."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if arr_a.shape != arr_b.shape or arr_a.size == 0:
        raise ValueError("Inputs `a` and `b` must be non-empty sequences of equal length.")
    diffs = arr_a - arr_b
    n = diffs.size
    point = float(np.mean(diffs))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    # Studentized / centered two-sided bootstrap p-value
    centered = boot_means - point
    p_val = float((np.sum(np.abs(centered) >= abs(point) - 1e-12) + 1) / (n_resamples + 1))
    return {
        "n": int(n),
        "mean_diff": round(point, 6),
        "se": round(float(np.std(boot_means, ddof=1)), 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "p_value": round(p_val, 6),
        "alpha": alpha,
        "n_resamples": n_resamples,
    }


def hierarchical_bootstrap(
    seed_diffs: Mapping[int, Sequence[float]],
    *,
    n_resamples: int = 5000,
    alpha: float = 0.05,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Two-stage hierarchical bootstrap: resample seeds with replacement, then entities."""
    if not seed_diffs:
        raise ValueError("`seed_diffs` must contain at least one seed.")
    seeds = sorted(seed_diffs.keys())
    arrays = [np.asarray(seed_diffs[s], dtype=float) for s in seeds]
    if any(arr.size == 0 for arr in arrays):
        raise ValueError("Each seed must contain at least one entity difference.")

    n_seeds = len(arrays)
    seed_means = np.array([float(np.mean(arr)) for arr in arrays], dtype=float)
    point = float(np.mean(seed_means))

    rng = np.random.default_rng(seed)
    boot = np.empty(n_resamples, dtype=float)

    # Fast vectorized path when all seeds have identical entity count (normal confirmatory case)
    lengths = {arr.size for arr in arrays}
    if len(lengths) == 1:
        mat = np.stack(arrays, axis=0)  # (S, N)
        n_ent = mat.shape[1]
        for b in range(n_resamples):
            s_idx = rng.integers(0, n_seeds, size=n_seeds)
            e_idx = rng.integers(0, n_ent, size=(n_seeds, n_ent))
            sampled = mat[s_idx[:, None], e_idx]
            boot[b] = float(sampled.mean())
    else:
        for b in range(n_resamples):
            s_idx = rng.integers(0, n_seeds, size=n_seeds)
            tot = 0.0
            for si in s_idx:
                arr = arrays[int(si)]
                e_idx = rng.integers(0, arr.size, size=arr.size)
                tot += float(arr[e_idx].mean())
            boot[b] = tot / n_seeds

    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return {
        "n_seeds": n_seeds,
        "n_entities_per_seed": sorted(lengths),
        "mean_diff": round(point, 6),
        "seed_means": {str(s): round(float(m), 6) for s, m in zip(seeds, seed_means)},
        "se": round(float(np.std(boot, ddof=1)), 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "alpha": alpha,
        "n_resamples": n_resamples,
    }
