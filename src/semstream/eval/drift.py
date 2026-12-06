"""Drift recovery and forgetting metrics across source arrival phases (E07)."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence


def recovery_days(
    daily_scores: Sequence[dict[str, Any]],
    *,
    source: str,
    arrival_day: int,
    last_week_start_day: int = 22,
    tolerance: float = 0.02,
    metric: str = "f1",
) -> dict[str, Any]:
    """Count days from `arrival_day` until daily mean `metric` reaches last-week level.

    Uses `tolerance` around the last-week mean (default 0.02 = 2 points).

    Returns `recovery_days = None` if the target level is never reached after `arrival_day`.
    """
    by_day: dict[int, list[float]] = {}
    for row in daily_scores:
        if str(row.get("source")) != source:
            continue
        day = int(row["day"])
        by_day.setdefault(day, []).append(float(row[metric]))

    last_week_vals = [v for day, vals in by_day.items() if day >= last_week_start_day for v in vals]
    if not last_week_vals:
        return {
            "source": source,
            "arrival_day": arrival_day,
            "last_week_mean": None,
            "target_threshold": None,
            "recovery_days": None,
            "recovered_on_day": None,
        }

    lw_mean = sum(last_week_vals) / len(last_week_vals)
    target = lw_mean - tolerance

    rec_day: Optional[int] = None
    for day in sorted(d for d in by_day if d >= arrival_day):
        day_mean = sum(by_day[day]) / len(by_day[day])
        if day_mean >= target - 1e-12:
            rec_day = day
            break

    return {
        "source": source,
        "arrival_day": arrival_day,
        "last_week_mean": round(lw_mean, 6),
        "target_threshold": round(target, 6),
        "recovery_days": (rec_day - arrival_day) if rec_day is not None else None,
        "recovered_on_day": rec_day,
    }


def forgetting_delta(
    val_f1_before: Mapping[str, float],
    val_f1_after: Mapping[str, float],
    seen_sources: Sequence[str],
) -> dict[str, Any]:
    """Compute F1 change (`after - before`) on previously seen sources after an update.

    Negative values indicate forgetting; positive values indicate positive backward transfer.
    """
    per_source: dict[str, float] = {}
    for src in seen_sources:
        if src in val_f1_before and src in val_f1_after:
            per_source[src] = round(float(val_f1_after[src]) - float(val_f1_before[src]), 6)

    mean_delta = sum(per_source.values()) / len(per_source) if per_source else 0.0
    worst_drop = min(per_source.values()) if per_source else 0.0
    return {
        "per_source_delta": per_source,
        "mean_delta": round(mean_delta, 6),
        "worst_delta": round(worst_drop, 6),
    }
