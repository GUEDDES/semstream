"""Linear mixed-effects sensitivity analysis via statsmodels (E15)."""

from __future__ import annotations

from typing import Any, Sequence

import pandas as pd
import statsmodels.formula.api as smf


def mixed_effects_sensitivity(
    rows: Sequence[dict[str, Any]],
    *,
    outcome: str = "f1",
    reference_arm: str = "A0",
) -> dict[str, Any]:
    """Fit `outcome ~ C(arm) + C(source)` with random intercepts per `entity_id`."""
    df = pd.DataFrame(list(rows))
    if df.empty or outcome not in df.columns:
        raise ValueError(f"Input rows empty or missing outcome column {outcome!r}.")
    df[outcome] = df[outcome].astype(float)
    formula = f"{outcome} ~ C(arm, Treatment(reference='{reference_arm}'))"
    if "source" in df.columns and df["source"].nunique() > 1:
        formula += " + C(source)"

    model = smf.mixedlm(formula, data=df, groups=df["entity_id"])
    fit = model.fit(reml=False, method="lbfgs")

    params: dict[str, dict[str, float]] = {}
    ci = fit.conf_int()
    for name in fit.fe_params.index:
        params[str(name)] = {
            "coef": round(float(fit.fe_params[name]), 6),
            "se": round(float(fit.bse_fe[name]), 6),
            "p_value": round(float(fit.pvalues[name]), 8),
            "ci_low": round(float(ci.loc[name, 0]), 6),
            "ci_high": round(float(ci.loc[name, 1]), 6),
        }

    return {
        "formula": formula,
        "n_obs": int(len(df)),
        "n_groups": int(df["entity_id"].nunique()),
        "converged": bool(fit.converged),
        "fixed_effects": params,
    }
