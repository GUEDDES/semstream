"""Pre-registered statistical inference, DiD, mixed-effects, and power analysis (E15)."""

from semstream.stats.bootstrap import (
    hierarchical_bootstrap,
    paired_entity_bootstrap,
    wilson_interval,
)
from semstream.stats.did import archived_v3_regression_check, difference_in_differences
from semstream.stats.holm import holm_bonferroni
from semstream.stats.mixed import mixed_effects_sensitivity
from semstream.stats.noninferiority import noninferiority_test
from semstream.stats.power import simulate_power
from semstream.stats.signflip import exact_signflip_test

__all__ = [
    "archived_v3_regression_check",
    "difference_in_differences",
    "exact_signflip_test",
    "hierarchical_bootstrap",
    "holm_bonferroni",
    "mixed_effects_sensitivity",
    "noninferiority_test",
    "paired_entity_bootstrap",
    "simulate_power",
    "wilson_interval",
]
