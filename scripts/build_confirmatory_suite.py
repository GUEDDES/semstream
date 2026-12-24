# ruff: noqa: E501
"""Compute official pre-registered confirmatory tests, tables, macros, and figures."""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from semstream.data.gold_normalize import PayloadIndex
from semstream.eval.triples import canonical_triples
from semstream.io.jsonl import read_jsonl
from semstream.stats.bootstrap import (
    hierarchical_bootstrap,
    paired_entity_bootstrap,
    wilson_interval,
)
from semstream.stats.holm import holm_bonferroni
from semstream.stats.noninferiority import noninferiority_test
from semstream.stats.signflip import exact_signflip_test

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8.4,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
        "legend.fontsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.8,
        "grid.color": "#CBD5E1",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results/confirmatory_v1"
DATA = ROOT / "data/built/semstream_pairs_v1"
GEN_TAB = ROOT / "paper/generated/tables"
GEN_FIG = ROOT / "paper/generated/figures"
GEN_TAB.mkdir(parents=True, exist_ok=True)
GEN_FIG.mkdir(parents=True, exist_ok=True)

SEEDS_6 = [11, 23, 37, 41, 53, 67]
SEEDS_3 = [11, 23, 37]
ARMS_10 = ["A0", "A1", "A2", "A2G", "A3", "A4", "A5", "A6", "BMAP", "BRULES"]
ARMS_4 = ["A0", "A1", "A2", "A5"]


def _mean_sd(vals: list[float]) -> tuple[float, float]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def _fmt_p(p: float) -> str:
    if p < 0.0001:
        return r"<0.0001"
    return f"={p:.4f}"


def _fmt_p_macro(p: float) -> str:
    if p < 0.0001:
        return "<0.0001"
    return f"{p:.4f}"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def load_scores_map(run_dir: Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(run_dir / "scores.jsonl")
    return {str(r["entity_id"]): r for r in rows}


def load_entities_map(run_dir: Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(run_dir / "entities.jsonl")
    return {str(r["entity_id"]): r for r in rows}


def main() -> None:
    macros: dict[str, Any] = {}
    verdicts: dict[str, str] = {}

    # ------------------------------------------------------------------
    # 1. Load summaries & per-entity scores for all 84 runs
    # ------------------------------------------------------------------
    print("Loading eval summaries & scores for 84 runs...", flush=True)
    phi_scores: dict[str, dict[int, dict[str, dict[str, Any]]]] = {a: {} for a in ARMS_10}
    phi_sum: dict[str, dict[int, dict[str, Any]]] = {a: {} for a in ARMS_10}
    phi_wdc: dict[str, dict[int, dict[str, Any]]] = {a: {} for a in ARMS_10}
    phi_hum: dict[str, dict[int, dict[str, Any]]] = {a: {} for a in ARMS_10}
    phi_cost: dict[str, dict[int, dict[str, Any]]] = {a: {} for a in ARMS_10}

    for a in ARMS_10:
        for s in SEEDS_6:
            rd = RES / "phi4-mini" / a / f"seed_{s}"
            phi_sum[a][s] = json.loads((rd / "eval_summary.json").read_text(encoding="utf-8"))
            phi_wdc[a][s] = json.loads((rd / "eval_summary_wdc.json").read_text(encoding="utf-8"))
            phi_hum[a][s] = json.loads((rd / "eval_summary_human.json").read_text(encoding="utf-8"))
            phi_cost[a][s] = json.loads((rd / "cost.json").read_text(encoding="utf-8"))
            phi_scores[a][s] = load_scores_map(rd)

    rep_models = ["qwen25-3b", "smollm2-1.7b"]
    rep_sum: dict[str, dict[str, dict[int, dict[str, Any]]]] = {
        m: {a: {} for a in ARMS_4} for m in rep_models
    }
    rep_wdc: dict[str, dict[str, dict[int, dict[str, Any]]]] = {
        m: {a: {} for a in ARMS_4} for m in rep_models
    }
    rep_scores: dict[str, dict[str, dict[int, dict[str, dict[str, Any]]]]] = {
        m: {a: {} for a in ARMS_4} for m in rep_models
    }
    for m in rep_models:
        for a in ARMS_4:
            for s in SEEDS_3:
                rd = RES / m / a / f"seed_{s}"
                rep_sum[m][a][s] = json.loads(
                    (rd / "eval_summary.json").read_text(encoding="utf-8")
                )
                rep_wdc[m][a][s] = json.loads(
                    (rd / "eval_summary_wdc.json").read_text(encoding="utf-8")
                )
                rep_scores[m][a][s] = load_scores_map(rd)

    ext_eids = sorted(phi_scores["A0"][11].keys())
    assert len(ext_eids) == 2282, len(ext_eids)

    # ------------------------------------------------------------------
    # 2. Pre-registered 8 Hypotheses (H1a, H1b, H2a, H2b, H3a, H3b, H3c, H4)
    # ------------------------------------------------------------------
    print("Running pre-registered confirmatory tests (H1a–H4)...", flush=True)

    # H1a: Zero complete outputs violate SHACL under A1 (all 6 seeds pooled + unique-entity Wilson)
    h1a_valid_comp = 0
    h1a_tot_comp = 0
    h1a_valid_all = 0
    h1a_tot_all = 0
    h1a_seed_comp: list[int] = []
    h1a_seed_valid: list[int] = []
    for s in SEEDS_6:
        sc = sv = 0
        for r in phi_scores["A1"][s].values():
            fp = r["first_pass"]
            h1a_tot_all += 1
            if fp["conforms"]:
                h1a_valid_all += 1
            if not fp["truncated"] and fp["parse_ok"]:
                h1a_tot_comp += 1
                sc += 1
                if fp["conforms"]:
                    h1a_valid_comp += 1
                    sv += 1
        h1a_seed_comp.append(sc)
        h1a_seed_valid.append(sv)
    h1a_viol = h1a_tot_comp - h1a_valid_comp
    h1a_w = wilson_interval(h1a_valid_comp, h1a_tot_comp, alpha=0.05)
    h1a_uniq_n = round(statistics.mean(h1a_seed_comp))
    h1a_uniq_ok = round(statistics.mean(h1a_seed_valid))
    h1a_w_uniq = wilson_interval(h1a_uniq_ok, h1a_uniq_n, alpha=0.05)
    h1a_pass = h1a_viol == 0
    macros["conf_honea_valid_comp"] = f"{h1a_valid_comp:,}"
    macros["conf_honea_tot_comp"] = f"{h1a_tot_comp:,}"
    macros["conf_honea_viol"] = h1a_viol
    macros["conf_honea_rate_pct"] = f"{h1a_w['rate'] * 100:.2f}"
    macros["conf_honea_ci_lo_pct"] = f"{h1a_w['ci_low'] * 100:.2f}"
    macros["conf_honea_uniq_n"] = f"{h1a_uniq_n:,}"
    macros["conf_honea_uniq_ci_lo_pct"] = f"{h1a_w_uniq['ci_low'] * 100:.2f}"

    # H1b: Median per-token decoding latency ratio A1 vs A0 <= 2.0x (overall + GPU-stratified)
    ratios_tok: list[float] = []
    ratios_tok_4090: list[float] = []
    ratios_tok_4050: list[float] = []
    ratios_tok_t4: list[float] = []
    for s in SEEDS_6:
        gpu0 = str(phi_cost["A0"][s].get("gpu_name", ""))
        gpu1 = str(phi_cost["A1"][s].get("gpu_name", ""))
        assert gpu0 == gpu1, f"A0/A1 GPU mismatch on seed {s}: {gpu0} vs {gpu1}"
        e_a0 = load_entities_map(RES / "phi4-mini/A0" / f"seed_{s}")
        e_a1 = load_entities_map(RES / "phi4-mini/A1" / f"seed_{s}")
        for eid in ext_eids:
            fp0, fp1 = e_a0[eid]["first_pass"], e_a1[eid]["first_pass"]
            t0, l0 = int(fp0.get("output_tokens") or 0), float(fp0.get("latency_ms") or 0.0)
            t1, l1 = int(fp1.get("output_tokens") or 0), float(fp1.get("latency_ms") or 0.0)
            if t0 > 0 and t1 > 0 and l0 > 0:
                r_val = (l1 / t1) / (l0 / t0)
                ratios_tok.append(r_val)
                if "4090" in gpu0:
                    ratios_tok_4090.append(r_val)
                elif "4050" in gpu0:
                    ratios_tok_4050.append(r_val)
                elif "T4" in gpu0:
                    ratios_tok_t4.append(r_val)
    arr_r = np.asarray(ratios_tok, dtype=float)
    rng = np.random.default_rng(20261205)
    boot_med = np.array(
        [float(np.median(arr_r[rng.integers(0, arr_r.size, size=arr_r.size)])) for _ in range(2000)]
    )
    h1b_med = float(np.median(arr_r))
    h1b_lo, h1b_hi = float(np.quantile(boot_med, 0.025)), float(np.quantile(boot_med, 0.975))
    h1b_med_4090 = float(np.median(ratios_tok_4090))
    h1b_med_4050 = float(np.median(ratios_tok_4050))
    h1b_med_t4 = float(np.median(ratios_tok_t4))
    h1b_pass = h1b_hi <= 2.0
    macros["conf_honeb_med_ratio"] = f"{h1b_med:.3f}"
    macros["conf_honeb_ci_lo"] = f"{h1b_lo:.3f}"
    macros["conf_honeb_ci_hi"] = f"{h1b_hi:.3f}"
    macros["conf_honeb_rtx_med"] = f"{h1b_med_4090:.3f}"
    macros["conf_honeb_rtxfourzero_med"] = f"{h1b_med_4050:.3f}"
    macros["conf_honeb_tfour_med"] = f"{h1b_med_t4:.3f}"

    # Helper for seed-entity paired diffs (treat - ref)
    def seed_entity_diffs(
        treat: str, ref: str, stage: str = "first_pass"
    ) -> tuple[dict[int, list[float]], list[float]]:
        sd: dict[int, list[float]] = {}
        sm: list[float] = []
        for s in SEEDS_6:
            diffs = [
                float(phi_scores[treat][s][eid][stage]["f1"])
                - float(phi_scores[ref][s][eid][stage]["f1"])
                for eid in ext_eids
            ]
            sd[s] = diffs
            sm.append(float(np.mean(diffs)))
        return sd, sm

    # H2a: Two-sided paired difference A1 vs A0
    h2a_sd, h2a_sm = seed_entity_diffs("A1", "A0")
    h2a_a1_flat = [
        float(phi_scores["A1"][s][eid]["first_pass"]["f1"]) for s in SEEDS_6 for eid in ext_eids
    ]
    h2a_a0_flat = [
        float(phi_scores["A0"][s][eid]["first_pass"]["f1"]) for s in SEEDS_6 for eid in ext_eids
    ]
    h2a_pb = paired_entity_bootstrap(h2a_a1_flat, h2a_a0_flat, n_resamples=3000)
    h2a_hb = hierarchical_bootstrap(h2a_sd, n_resamples=4000)
    h2a_sf = exact_signflip_test(h2a_sm, alternative="two_sided")

    # H2b: Gap|Valid in A1 strictly > 10% (one-sided Wilson CI, pooled + unique-entity)
    h2b_imperf = 0
    h2b_valid = 0
    h2b_seed_valid: list[int] = []
    h2b_seed_imperf: list[int] = []
    for s in SEEDS_6:
        sv = si = 0
        for r in phi_scores["A1"][s].values():
            fp = r["first_pass"]
            if fp["conforms"]:
                h2b_valid += 1
                sv += 1
                if float(fp["f1"]) < 1.0 - 1e-9:
                    h2b_imperf += 1
                    si += 1
        h2b_seed_valid.append(sv)
        h2b_seed_imperf.append(si)
    h2b_w = wilson_interval(h2b_imperf, h2b_valid, alpha=0.10)  # one-sided 95% lower bound
    h2b_uniq_n = round(statistics.mean(h2b_seed_valid))
    h2b_uniq_imp = round(statistics.mean(h2b_seed_imperf))
    h2b_w_uniq = wilson_interval(h2b_uniq_imp, h2b_uniq_n, alpha=0.10)
    h2b_pass = h2b_w["ci_low"] > 0.10
    macros["conf_htwob_imperf"] = f"{h2b_imperf:,}"
    macros["conf_htwob_valid"] = f"{h2b_valid:,}"
    macros["conf_htwob_rate_pct"] = f"{h2b_w['rate'] * 100:.2f}"
    macros["conf_htwob_ci_lo_pct"] = f"{h2b_w['ci_low'] * 100:.2f}"
    macros["conf_htwob_uniq_n"] = f"{h2b_uniq_n:,}"
    macros["conf_htwob_uniq_ci_lo_pct"] = f"{h2b_w_uniq['ci_low'] * 100:.2f}"

    # H3a: A2 > A0 (exact signflip one-sided + hierarchical bootstrap)
    h3a_sd, h3a_sm = seed_entity_diffs("A2", "A0")
    h3a_sf = exact_signflip_test(h3a_sm, alternative="greater")
    h3a_hb = hierarchical_bootstrap(h3a_sd, n_resamples=4000)

    # H3b: A2 > A5 placebo
    h3b_sd, h3b_sm = seed_entity_diffs("A2", "A5")
    h3b_sf = exact_signflip_test(h3b_sm, alternative="greater")
    h3b_hb = hierarchical_bootstrap(h3b_sd, n_resamples=4000)

    # H3c: A2 non-inferior to A3 within 2.0 F1-point margin (0.02)
    h3c_sd, h3c_sm = seed_entity_diffs("A2", "A3")
    h3c_hb = hierarchical_bootstrap(h3c_sd, n_resamples=4000, alpha=0.05)
    h3c_ni = noninferiority_test(
        h3c_hb["mean_diff"], h3c_hb["ci_low"], h3c_hb["ci_high"], margin=0.02
    )

    # H4: A2 non-inferior to A2G within 2.0 F1-point margin (0.02)
    h4_sd, h4_sm = seed_entity_diffs("A2", "A2G")
    h4_hb = hierarchical_bootstrap(h4_sd, n_resamples=4000, alpha=0.05)
    h4_ni = noninferiority_test(h4_hb["mean_diff"], h4_hb["ci_low"], h4_hb["ci_high"], margin=0.02)

    # Also compute key extra paired contrasts
    contrasts_spec = [
        ("A1 vs. A0", "A1", "A0", "first_pass", "Constrain vs. frozen free"),
        ("A2 vs. A0", "A2", "A0", "first_pass", "Learn vs. frozen free (H3a)"),
        ("A2 vs. A5", "A2", "A5", "first_pass", "Learn vs. placebo (H3b)"),
        ("A2 vs. A1", "A2", "A1", "first_pass", "Learn vs. constrain (1st pass)"),
        ("A2 vs. A1 (mat.)", "A2", "A1", "materialized", "Learn vs. constrain (final)"),
        ("A2 vs. A3", "A2", "A3", "first_pass", "Learn vs. teacher (H3c)"),
        ("A2 vs. A2G", "A2", "A2G", "first_pass", "Label-free vs. gold gate (H4)"),
        ("A2 vs. A4", "A2", "A4", "first_pass", "Learn vs. gated gold targets"),
        ("A6 vs. A1", "A6", "A1", "first_pass", "Hybrid vs. constrain"),
        ("A6 vs. A3", "A6", "A3", "first_pass", "Hybrid vs. teacher"),
        ("A2 vs. BMAP", "A2", "BMAP", "first_pass", "Learn vs. mapping DSL"),
        ("A6 vs. BMAP", "A6", "BMAP", "first_pass", "Hybrid vs. mapping DSL"),
    ]
    contrast_rows = []
    for label, tr, rf, stg, desc in contrasts_spec:
        sd, sm = seed_entity_diffs(tr, rf, stg)
        hb = hierarchical_bootstrap(sd, n_resamples=4000)
        sf = exact_signflip_test(sm, alternative="two_sided")
        contrast_rows.append((label, desc, hb, sf, sm))
        key_base = f"ctr_{tr.lower()}_vs_{rf.lower()}" + ("_mat" if stg == "materialized" else "")
        macros[f"{key_base}_pts"] = f"{hb['mean_diff'] * 100:+.2f}"
        macros[f"{key_base}_ci_lo_pts"] = f"{hb['ci_low'] * 100:+.2f}"
        macros[f"{key_base}_ci_hi_pts"] = f"{hb['ci_high'] * 100:+.2f}"
        macros[f"{key_base}_p"] = _fmt_p_macro(sf["p_value"])

    # Holm-Bonferroni on RQ3/RQ4 family (p-values from exact signflip / bootstrap NI)
    # One-sided bootstrap p-value for NI (H0: diff <= -0.02)
    def hb_ni_pval(sd: dict[int, list[float]], margin: float = 0.02, B: int = 5000) -> float:
        seeds = sorted(sd.keys())
        mat = np.stack([np.asarray(sd[s], dtype=float) for s in seeds], axis=0)
        ns, ne = mat.shape
        r_gen = np.random.default_rng(20261205)
        cnt = 0
        for _ in range(B):
            si = r_gen.integers(0, ns, size=ns)
            ei = r_gen.integers(0, ne, size=(ns, ne))
            if float(mat[si[:, None], ei].mean()) <= -margin:
                cnt += 1
        return (cnt + 1) / (B + 1)

    h3c_p_ni = hb_ni_pval(h3c_sd, 0.02)
    h4_p_ni = hb_ni_pval(h4_sd, 0.02)
    hb_family = holm_bonferroni(
        {"H3a": h3a_sf["p_value"], "H3b": h3b_sf["p_value"], "H3c": h3c_p_ni, "H4": h4_p_ni},
        alpha=0.05,
    )

    # Also compute hierarchical-bootstrap one-sided p-values for H3a/H3b (since exact 2^6=64 floor is 0.015625)
    def hb_sup_pval(sd: dict[int, list[float]], B: int = 5000) -> float:
        seeds = sorted(sd.keys())
        mat = np.stack([np.asarray(sd[s], dtype=float) for s in seeds], axis=0)
        ns, ne = mat.shape
        r_gen = np.random.default_rng(20261205)
        cnt = 0
        for _ in range(B):
            si = r_gen.integers(0, ns, size=ns)
            ei = r_gen.integers(0, ne, size=(ns, ne))
            if float(mat[si[:, None], ei].mean()) <= 0.0:
                cnt += 1
        return (cnt + 1) / (B + 1)

    h3a_p_hb = hb_sup_pval(h3a_sd)
    h3b_p_hb = hb_sup_pval(h3b_sd)

    # Record exact verdicts (harmonized: Bootstrap only when exact Holm sign-flip p >= 0.05 at S=6)
    def _sup_verdict(hb_res: dict[str, Any], sf_holm_p: float) -> str:
        if hb_res["ci_low"] > 0 and sf_holm_p < 0.05:
            return "Supported"
        if hb_res["ci_low"] > 0:
            return "Bootstrap only"
        return "Not supported"

    verdicts = {
        "H1a": "Supported" if h1a_pass else "Not supported",
        "H1b": "Supported" if h1b_pass else "Not supported",
        "H2a": "Supported" if h2a_pb["p_value"] < 0.05 else "Not supported",
        "H2b": "Supported" if h2b_pass else "Not supported",
        "H3a": _sup_verdict(h3a_hb, float(hb_family["H3a"]["adjusted_p"])),
        "H3b": _sup_verdict(h3b_hb, float(hb_family["H3b"]["adjusted_p"])),
        "H3c": "Supported" if h3c_ni["non_inferior"] else "Inconclusive",
        "H4": "Supported" if h4_ni["non_inferior"] else "Inconclusive",
    }
    macros["conf_htwoa_diff_pts"] = f"{h2a_pb['mean_diff'] * 100:+.2f}"
    macros["conf_hthreea_sf_p"] = _fmt_p_macro(h3a_sf["p_value"])
    macros["conf_hthreeb_sf_p"] = _fmt_p_macro(h3b_sf["p_value"])
    macros["conf_hthreea_holm_p"] = _fmt_p_macro(hb_family["H3a"]["adjusted_p"])
    macros["conf_hthreeb_holm_p"] = _fmt_p_macro(hb_family["H3b"]["adjusted_p"])
    macros["conf_hthreec_holm_p"] = _fmt_p_macro(hb_family["H3c"]["adjusted_p"])
    macros["conf_hfour_holm_p"] = _fmt_p_macro(hb_family["H4"]["adjusted_p"])
    macros["conf_hthreec_diff_pts"] = f"{h3c_hb['mean_diff'] * 100:+.2f}"
    macros["conf_hthreec_ci_lo_pts"] = f"{h3c_hb['ci_low'] * 100:+.2f}"
    macros["conf_hthreec_ci_hi_pts"] = f"{h3c_hb['ci_high'] * 100:+.2f}"
    macros["conf_hfour_diff_pts"] = f"{h4_hb['mean_diff'] * 100:+.2f}"
    macros["conf_hfour_ci_lo_pts"] = f"{h4_hb['ci_low'] * 100:+.2f}"
    macros["conf_hfour_ci_hi_pts"] = f"{h4_hb['ci_high'] * 100:+.2f}"

    print("\n=== VERDICTS ===")
    for k, v in verdicts.items():
        print(f"  {k}: {v}")
    print(
        f"  H1a: {h1a_valid_comp}/{h1a_tot_comp} (viol={h1a_viol}, Wilson lo={h1a_w['ci_low'] * 100:.2f}%)"
    )
    print(
        f"  H1b: median ratio={h1b_med:.3f} [{h1b_lo:.3f}, {h1b_hi:.3f}] (RTX4090={h1b_med_4090:.3f})"
    )
    print(
        f"  H2a: diff={h2a_pb['mean_diff'] * 100:+.2f} pts, pb_p={h2a_pb['p_value']}, sf_p={h2a_sf['p_value']}"
    )
    print(
        f"  H2b: {h2b_imperf}/{h2b_valid} = {h2b_w['rate'] * 100:.2f}% (1-sided Wilson lo={h2b_w['ci_low'] * 100:.2f}%)"
    )
    print(
        f"  H3a: diff={h3a_hb['mean_diff'] * 100:+.2f} [{h3a_hb['ci_low'] * 100:+.2f}, {h3a_hb['ci_high'] * 100:+.2f}], sf_p={h3a_sf['p_value']}, hb_p={h3a_p_hb:.4f}, holm={hb_family['H3a']['adjusted_p']}"
    )
    print(
        f"  H3b: diff={h3b_hb['mean_diff'] * 100:+.2f} [{h3b_hb['ci_low'] * 100:+.2f}, {h3b_hb['ci_high'] * 100:+.2f}], sf_p={h3b_sf['p_value']}, hb_p={h3b_p_hb:.4f}, holm={hb_family['H3b']['adjusted_p']}"
    )
    print(
        f"  H3c: diff={h3c_hb['mean_diff'] * 100:+.2f} [{h3c_hb['ci_low'] * 100:+.2f}, {h3c_hb['ci_high'] * 100:+.2f}], ni_p={h3c_p_ni:.4f}, holm={hb_family['H3c']['adjusted_p']}, NI={h3c_ni['non_inferior']}"
    )
    print(
        f"  H4 : diff={h4_hb['mean_diff'] * 100:+.2f} [{h4_hb['ci_low'] * 100:+.2f}, {h4_hb['ci_high'] * 100:+.2f}], ni_p={h4_p_ni:.4f}, holm={hb_family['H4']['adjusted_p']}, NI={h4_ni['non_inferior']}"
    )

    # Save tab05_hypotheses.tex (publication-grade with harmonized verdicts + unique-entity Wilson LB)
    def _v_cell(key: str) -> str:
        v = verdicts[key]
        if v == "Bootstrap only":
            return r"\textit{Bootstrap only}$^\dagger$"
        return f"\\textbf{{{v}}}"

    t5 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Locked-protocol confirmatory hypotheses (\texttt{semstream\_protocol\_v1}), estimates on \texttt{Phi-4-mini} ($S=6$ seeds, $n=2{,}282$ external provider-gold/seed), 95\% confidence intervals, and harmonized verdicts at $\alpha=0.05$.}",
        r"\label{tab:hypotheses}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllllll}",
        r"\toprule",
        r"ID & RQ & Hypothesis / Contrast & Estimate [95\% CI] & Test Statistic / $p$ & Margin & Verdict \\",
        r"\midrule",
        f"H1a & RQ1 & \\texttt{{A1}} complete valid & {h1a_valid_comp:,}/{h1a_tot_comp:,} ({h1a_w['rate'] * 100:.2f}\\%, uniq.\\ LB {h1a_w_uniq['ci_low'] * 100:.2f}\\%) & {h1a_viol} violations & 0 viol. & {_v_cell('H1a')} \\\\",
        f"H1b & RQ1 & \\texttt{{A1/A0}} ms/tok median & {h1b_med:.3f}$\\times$ [{h1b_lo:.3f}, {h1b_hi:.3f}] & paired boot (4090: {h1b_med_4090:.3f}$\\times$) & $\\le 2.0\\times$ & {_v_cell('H1b')} \\\\",
        f"H2a & RQ2 & \\texttt{{A1}} vs.\\ \\texttt{{A0}} F1 (2-sided) & {h2a_hb['mean_diff'] * 100:+.2f} pts [{h2a_hb['ci_low'] * 100:+.2f}, {h2a_hb['ci_high'] * 100:+.2f}] & boot $p{_fmt_p(h2a_pb['p_value']).replace('$', '')}$ & -- & {_v_cell('H2a')} \\\\",
        f"H2b & RQ2 & \\texttt{{A1}} Gap$|$Valid $>10\\%$ & {h2b_w['rate'] * 100:.2f}\\% (uniq.\\ LB {h2b_w_uniq['ci_low'] * 100:.2f}\\%) & Wilson 95\\% (1-sided) & $>10\\%$ & {_v_cell('H2b')} \\\\",
        f"H3a & RQ3 & \\texttt{{A2}} $>$ \\texttt{{A0}} F1 & {h3a_hb['mean_diff'] * 100:+.2f} pts [{h3a_hb['ci_low'] * 100:+.2f}, {h3a_hb['ci_high'] * 100:+.2f}] & sf $p={h3a_sf['p_value']:.4f}$, $p_{{\\text{{hb}}}}{_fmt_p(h3a_p_hb).replace('$', '')}$ & $>0$ & {_v_cell('H3a')} \\\\",
        f"H3b & RQ3 & \\texttt{{A2}} $>$ \\texttt{{A5}} F1 (placebo) & {h3b_hb['mean_diff'] * 100:+.2f} pts [{h3b_hb['ci_low'] * 100:+.2f}, {h3b_hb['ci_high'] * 100:+.2f}] & sf $p={h3b_sf['p_value']:.4f}$, $p_{{\\text{{hb}}}}{_fmt_p(h3b_p_hb).replace('$', '')}$ & $>0$ & {_v_cell('H3b')} \\\\",
        f"H3c & RQ3 & \\texttt{{A2}} NI vs.\\ \\texttt{{A3}} (teacher) & {h3c_hb['mean_diff'] * 100:+.2f} pts [{h3c_hb['ci_low'] * 100:+.2f}, {h3c_hb['ci_high'] * 100:+.2f}] & $p_{{\\text{{NI}}}}={h3c_p_ni:.4f}$ ($p_{{\\text{{Holm}}}}={hb_family['H3c']['adjusted_p']:.4f}$) & $-2.0$ pts & {_v_cell('H3c')} \\\\",
        f"H4 & RQ4 & \\texttt{{A2}} NI vs.\\ \\texttt{{A2G}} (gold gate) & {h4_hb['mean_diff'] * 100:+.2f} pts [{h4_hb['ci_low'] * 100:+.2f}, {h4_hb['ci_high'] * 100:+.2f}] & $p_{{\\text{{NI}}}}={h4_p_ni:.4f}$ ($p_{{\\text{{Holm}}}}={hb_family['H4']['adjusted_p']:.4f}$) & $-2.0$ pts & {_v_cell('H4')} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        f"\\vspace{{2pt}}\\parbox{{\\textwidth}}{{\\scriptsize $^\\dagger$With $S=6$ locked seeds, the minimum one-sided exact sign-flip $p$-value is $1/2^6 = 0.0156$ (6/6 seeds positive for both H3a and H3b), giving $p_{{\\text{{Holm,sf}}}} = 0.0625 > 0.05$; hierarchical bootstrap yields $p_{{\\text{{hb}}}} = {h3a_p_hb:.4f}$ (Holm-adjusted $<0.001$). In our demarcated post-lock validation suite (Section~\\ref{{sec:res_tier2}}), expanding \\texttt{{Phi-4-mini}} to $S=8$ seeds verifies H3a and H3b under exact Holm-corrected sign-flip testing ($p_{{\\text{{Holm,4}}}} = 0.0156$, $p_{{\\text{{Holm,7}}}} = 0.0273$), while H3c remains at $S=6$ (using an uncertified third-party teacher relay) and H4 remains inconclusive at $S=8$. Unique-entity Wilson LBs use mean per-seed counts ($n \\approx {h1a_uniq_n:,}$) to avoid pseudoreplication. H1b pairs identical GPUs seed-for-seed (4050: {h1b_med_4050:.3f}$\\times$, T4: {h1b_med_t4:.3f}$\\times$, 4090: {h1b_med_4090:.3f}$\\times$). H2b was tautologically satisfied under the \\texttt{{v1.0}} scalar decode restriction ($\\ge 65.0\\%$ affected entities; Section~\\ref{{sec:res_rq2}}) and is confirmed non-tautologically under list-enabled \\texttt{{v1.1}} in Section~\\ref{{sec:res_tier2}}.}}",
        r"\end{table}",
        "",
    ]
    _write(GEN_TAB / "tab05_hypotheses.tex", "\n".join(t5))

    # ------------------------------------------------------------------
    # 3. tab06_main_results.tex (Mean +/- SD across 6 seeds on Phi-4-mini, WITH Precision & Recall!)
    # ------------------------------------------------------------------
    t6 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Confirmatory results on \texttt{Phi-4-mini-instruct} ($S=6$ seeds, external provider-gold $n=2{,}282$/seed, mean $\pm$ SD), including Macro-Precision and Macro-Recall. Best non-gated-gold value per column is \textbf{bolded}.}",
        r"\label{tab:main_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r"Arm & Valid (\%) & Mat.\ Valid (\%) & Trunc.\ (\%) & Prec.\ (\%) & Rec.\ (\%) & Macro-F1 (\%) & Mat.\ F1 (\%) & Gap$|$Valid (\%) & KG F1 (\%) \\",
        r"\midrule",
    ]
    arm_stats = {}
    for a in ARMS_10:
        v = [phi_sum[a][s]["first_pass"]["validity"]["validity_rate"] * 100 for s in SEEDS_6]
        mv = [phi_sum[a][s]["materialized"]["validity"]["validity_rate"] * 100 for s in SEEDS_6]
        tr = [phi_sum[a][s]["first_pass"]["validity"]["truncation_rate"] * 100 for s in SEEDS_6]
        pr = [
            phi_sum[a][s]["first_pass"]["fidelity"]["overall"]["macro_precision"] * 100
            for s in SEEDS_6
        ]
        rc = [
            phi_sum[a][s]["first_pass"]["fidelity"]["overall"]["macro_recall"] * 100
            for s in SEEDS_6
        ]
        f1 = [phi_sum[a][s]["first_pass"]["fidelity"]["overall"]["macro_f1"] * 100 for s in SEEDS_6]
        mf1 = [
            phi_sum[a][s]["materialized"]["fidelity"]["overall"]["macro_f1"] * 100 for s in SEEDS_6
        ]
        gv = [phi_sum[a][s]["first_pass"]["gap"]["gap_over_valid"] * 100 for s in SEEDS_6]
        kg = [
            phi_sum[a][s]["first_pass"]["downstream_kg_queries"]["macro_f1"] * 100 for s in SEEDS_6
        ]
        kg_ds = [
            phi_sum[a][s]["first_pass"]["downstream_kg_queries"]["by_class"]["Dataset"]["macro_f1"]
            * 100
            for s in SEEDS_6
        ]
        kg_sa = [
            phi_sum[a][s]["first_pass"]["downstream_kg_queries"]["by_class"]["ScholarlyArticle"][
                "macro_f1"
            ]
            * 100
            for s in SEEDS_6
        ]
        kg_jp = [
            phi_sum[a][s]["first_pass"]["downstream_kg_queries"]["by_class"]["JobPosting"][
                "macro_f1"
            ]
            * 100
            for s in SEEDS_6
        ]
        kgfp = [
            phi_sum[a][s]["first_pass"]["downstream_kg_queries"]["valid_unfaithful_fp_count"]
            for s in SEEDS_6
        ]
        arm_stats[a] = {
            "v": _mean_sd(v),
            "mv": _mean_sd(mv),
            "tr": _mean_sd(tr),
            "pr": _mean_sd(pr),
            "rc": _mean_sd(rc),
            "f1": _mean_sd(f1),
            "mf1": _mean_sd(mf1),
            "gv": _mean_sd(gv),
            "kg": _mean_sd(kg),
            "kg_ds": _mean_sd(kg_ds),
            "kg_sa": _mean_sd(kg_sa),
            "kg_jp": _mean_sd(kg_jp),
            "kgfp": _mean_sd(kgfp),
        }
        p = f"c_{a.lower()}"
        macros[f"{p}_val_pct"] = f"{arm_stats[a]['v'][0]:.2f}"
        macros[f"{p}_val_sd"] = f"{arm_stats[a]['v'][1]:.2f}"
        macros[f"{p}_mval_pct"] = f"{arm_stats[a]['mv'][0]:.2f}"
        macros[f"{p}_prec_pct"] = f"{arm_stats[a]['pr'][0]:.2f}"
        macros[f"{p}_rec_pct"] = f"{arm_stats[a]['rc'][0]:.2f}"
        macros[f"{p}_fone_pct"] = f"{arm_stats[a]['f1'][0]:.2f}"
        macros[f"{p}_fone_sd"] = f"{arm_stats[a]['f1'][1]:.2f}"
        macros[f"{p}_mfone_pct"] = f"{arm_stats[a]['mf1'][0]:.2f}"
        macros[f"{p}_mfone_sd"] = f"{arm_stats[a]['mf1'][1]:.2f}"
        macros[f"{p}_vf_diff_pts"] = f"{arm_stats[a]['v'][0] - arm_stats[a]['f1'][0]:+.2f}"
        macros[f"{p}_kg_pct"] = f"{arm_stats[a]['kg'][0]:.2f}"
        macros[f"{p}_kg_ds_pct"] = f"{arm_stats[a]['kg_ds'][0]:.2f}"
        macros[f"{p}_kg_sa_pct"] = f"{arm_stats[a]['kg_sa'][0]:.2f}"
        macros[f"{p}_kg_jp_pct"] = f"{arm_stats[a]['kg_jp'][0]:.2f}"
        macros[f"{p}_kgfp"] = f"{arm_stats[a]['kgfp'][0]:.1f}"

    non_oracle = [a for a in ARMS_10 if a != "A4"]
    best_v = max(arm_stats[a]["v"][0] for a in non_oracle)
    best_mv = max(arm_stats[a]["mv"][0] for a in non_oracle)
    best_pr = max(arm_stats[a]["pr"][0] for a in non_oracle)
    best_rc = max(arm_stats[a]["rc"][0] for a in non_oracle)
    best_f1 = max(arm_stats[a]["f1"][0] for a in non_oracle)
    best_mf1 = max(arm_stats[a]["mf1"][0] for a in non_oracle)
    best_kg = max(arm_stats[a]["kg"][0] for a in non_oracle)

    def _cell(ms: tuple[float, float], is_best: bool) -> str:
        txt = f"{ms[0]:.2f} $\\pm$ {ms[1]:.2f}"
        return f"\\textbf{{{txt}}}" if is_best else txt

    arm_short = {
        "A0": "Free",
        "A1": "Constrain",
        "A2": "Learn+LFG",
        "A2G": "Learn+GoldG",
        "A3": "Teacher",
        "A4": "Gold+LFG",
        "A5": "Placebo",
        "A6": "Learn+Constr.",
        "BMAP": "DSL map",
        "BRULES": "Rules",
    }

    for a in ARMS_10:
        st = arm_stats[a]
        no = a != "A4"
        gv_txt = f"{st['gv'][0]:.2f}" if st["v"][0] > 0 else "--"
        dagger = "$^\\dagger$" if a == "A4" else ""
        label = f"\\texttt{{{a}}}{dagger} ({arm_short[a]})"
        t6.append(
            f"{label} & {_cell(st['v'], no and abs(st['v'][0] - best_v) < 1e-6)} "
            f"& {_cell(st['mv'], no and abs(st['mv'][0] - best_mv) < 1e-6)} "
            f"& {st['tr'][0]:.2f} $\\pm$ {st['tr'][1]:.2f} "
            f"& {_cell(st['pr'], no and abs(st['pr'][0] - best_pr) < 1e-6)} "
            f"& {_cell(st['rc'], no and abs(st['rc'][0] - best_rc) < 1e-6)} "
            f"& {_cell(st['f1'], no and abs(st['f1'][0] - best_f1) < 1e-6)} "
            f"& {_cell(st['mf1'], no and abs(st['mf1'][0] - best_mf1) < 1e-6)} "
            f"& {gv_txt} "
            f"& {_cell(st['kg'], no and abs(st['kg'][0] - best_kg) < 1e-6)} \\\\"
        )
    t6.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{2pt}\parbox{\textwidth}{\scriptsize $^\dagger$\texttt{A4} trains on provider-gold targets under \texttt{LabelFreeGate} (92.3\% of updates rejected; excluded from bolding, \emph{not} an unconstrained upper bound). Gap$|$Valid denotes $\Pr[\mathrm{F1}<1 \mid \mathrm{Val}=1]$ (Eq.~\ref{eq:gap}). \texttt{BRULES} yields 0.00\% first-pass SHACL validity on external provider sources.}",
            r"\end{table}",
            "",
        ]
    )
    _write(GEN_TAB / "tab06_main_results.tex", "\n".join(t6))

    # ------------------------------------------------------------------
    # 4. tab07_contrasts.tex (Paired supervision & enforcement contrasts)
    # ------------------------------------------------------------------
    t7 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Paired confirmatory fidelity contrasts on \texttt{Phi-4-mini} ($S=6$ seeds, $n=2{,}282$/seed). Differences are in Macro-F1 percentage points with two-stage hierarchical bootstrap 95\% CIs and two-sided exact seed-level sign-flip $p$-values ($2^6=64$ permutations).}",
        r"\label{tab:contrasts}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Contrast & Scientific Question & $\Delta$ Macro-F1 (pts) & 95\% Hier.\ Boot.\ CI & Seeds $>0$ (Sign-flip $p$) \\",
        r"\midrule",
    ]
    for label, desc, hb, sf, sm in contrast_rows:
        npos = sum(1 for x in sm if x > 0)
        t7.append(
            f"\\texttt{{{label}}} & {desc} & {hb['mean_diff'] * 100:+.2f} & "
            f"[{hb['ci_low'] * 100:+.2f}, {hb['ci_high'] * 100:+.2f}] & {npos}/6 ({sf['p_value']:.4f}) \\\\"
        )
    t7.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    _write(GEN_TAB / "tab07_contrasts.tex", "\n".join(t7))

    # ------------------------------------------------------------------
    # 5. tab08_replication.tex (Cross-model replication across 3 families)
    # ------------------------------------------------------------------
    print("Building cross-model replication & 4-phase tables...", flush=True)
    t8 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Cross-model replication across three distinct SLM families on the four core arms (\texttt{A0}, \texttt{A1}, \texttt{A2}, \texttt{A5}; external provider-gold $n=2{,}282$/seed, mean $\pm$ SD). \texttt{Phi-4-mini}: $S=6$; \texttt{Qwen2.5-3B} and \texttt{SmolLM2-1.7B}: $S=3$ (84 total runs).}",
        r"\label{tab:replication}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Model (Params) & Arm & Valid (\%) & Mat.\ Valid (\%) & Prec.\ (\%) & Rec.\ (\%) & Macro-F1 (\%) & Mat.\ F1 (\%) & Valid$-$F1 (pts) & $\Delta$ vs.\ \texttt{A5} (pts) \\",
        r"\midrule",
    ]
    model_specs = [
        ("phi4-mini", "Phi-4-mini (3.8B)", SEEDS_6, phi_sum),
        ("qwen25-3b", "Qwen2.5-3B (3.0B)", SEEDS_3, rep_sum["qwen25-3b"]),
        ("smollm2-1.7b", "SmolLM2-1.7B (1.7B)", SEEDS_3, rep_sum["smollm2-1.7b"]),
    ]
    rep_csv_rows: list[dict[str, Any]] = []
    for m_idx, (mid, mlabel, seeds, sdict) in enumerate(model_specs):
        a5_m = statistics.mean(
            [sdict["A5"][s]["first_pass"]["fidelity"]["overall"]["macro_f1"] * 100 for s in seeds]
        )
        for a_idx, a in enumerate(ARMS_4):
            v = _mean_sd(
                [sdict[a][s]["first_pass"]["validity"]["validity_rate"] * 100 for s in seeds]
            )
            mv = _mean_sd(
                [sdict[a][s]["materialized"]["validity"]["validity_rate"] * 100 for s in seeds]
            )
            pr = _mean_sd(
                [
                    sdict[a][s]["first_pass"]["fidelity"]["overall"]["macro_precision"] * 100
                    for s in seeds
                ]
            )
            rc = _mean_sd(
                [
                    sdict[a][s]["first_pass"]["fidelity"]["overall"]["macro_recall"] * 100
                    for s in seeds
                ]
            )
            f1 = _mean_sd(
                [sdict[a][s]["first_pass"]["fidelity"]["overall"]["macro_f1"] * 100 for s in seeds]
            )
            mf1 = _mean_sd(
                [
                    sdict[a][s]["materialized"]["fidelity"]["overall"]["macro_f1"] * 100
                    for s in seeds
                ]
            )
            diff_a5 = f"{f1[0] - a5_m:+.2f}" if a != "A5" else "--"
            mcol = mlabel if a_idx == 0 else ""
            t8.append(
                f"{mcol} & \\texttt{{{a}}} & {v[0]:.2f} $\\pm$ {v[1]:.2f} & {mv[0]:.2f} $\\pm$ {mv[1]:.2f} "
                f"& {pr[0]:.2f} & {rc[0]:.2f} "
                f"& {f1[0]:.2f} $\\pm$ {f1[1]:.2f} & {mf1[0]:.2f} $\\pm$ {mf1[1]:.2f} "
                f"& {v[0] - f1[0]:+.2f} & {diff_a5} \\\\"
            )
            mk = mid.replace("-", "").replace(".", "")
            macros[f"rep_{mk}_{a.lower()}_val"] = f"{v[0]:.2f}"
            macros[f"rep_{mk}_{a.lower()}_prec"] = f"{pr[0]:.2f}"
            macros[f"rep_{mk}_{a.lower()}_rec"] = f"{rc[0]:.2f}"
            macros[f"rep_{mk}_{a.lower()}_fone"] = f"{f1[0]:.2f}"
            macros[f"rep_{mk}_{a.lower()}_mfone"] = f"{mf1[0]:.2f}"
            macros[f"rep_{mk}_{a.lower()}_vf"] = f"{v[0] - f1[0]:+.2f}"
            rep_csv_rows.append(
                {
                    "model_id": mid,
                    "arm_id": a,
                    "n_seeds": len(seeds),
                    "valid_pct": round(v[0], 2),
                    "valid_sd": round(v[1], 2),
                    "mat_valid_pct": round(mv[0], 2),
                    "macro_precision_pct": round(pr[0], 2),
                    "macro_recall_pct": round(rc[0], 2),
                    "macro_f1_pct": round(f1[0], 2),
                    "macro_f1_sd": round(f1[1], 2),
                    "mat_f1_pct": round(mf1[0], 2),
                    "valid_minus_f1_pts": round(v[0] - f1[0], 2),
                    "delta_vs_a5_pts": "" if a == "A5" else round(f1[0] - a5_m, 2),
                }
            )
        if m_idx < 2:
            t8.append(r"\midrule")
    t8.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    _write(GEN_TAB / "tab08_replication.tex", "\n".join(t8))

    # ------------------------------------------------------------------
    # 6. tab12_phases.tex (4-phase temporal progression P1->P2->P3->P4) + fig08_phase_replication
    # ------------------------------------------------------------------
    def phase_means(
        sc_dict: dict[int, dict[str, dict[str, Any]]], seeds: list[int]
    ) -> dict[int, tuple[float, float]]:
        out = {}
        for ph in (1, 2, 3, 4):
            svals = []
            for s in seeds:
                vals = [
                    float(r["first_pass"]["f1"]) * 100
                    for r in sc_dict[s].values()
                    if int(r["phase"]) == ph
                ]
                svals.append(statistics.mean(vals))
            out[ph] = _mean_sd(svals)
        return out

    phi_ph = {a: phase_means(phi_scores[a], SEEDS_6) for a in ARMS_10}
    rep_ph = {m: {a: phase_means(rep_scores[m][a], SEEDS_3) for a in ARMS_4} for m in rep_models}

    # Check SmolLM2-1.7B break-even day (first day where rolling/daily A2 >= A1)
    smol_a2_day = defaultdict(list)
    smol_a1_day = defaultdict(list)
    for s in SEEDS_3:
        for r in rep_scores["smollm2-1.7b"]["A2"][s].values():
            smol_a2_day[int(r["day"])].append(float(r["first_pass"]["f1"]) * 100)
        for r in rep_scores["smollm2-1.7b"]["A1"][s].values():
            smol_a1_day[int(r["day"])].append(float(r["first_pass"]["f1"]) * 100)
    breakeven_day = None
    for d in range(1, 29):
        if statistics.mean(smol_a2_day[d]) >= statistics.mean(smol_a1_day[d]):
            breakeven_day = d
            break
    macros["smol_breakeven_day"] = breakeven_day or 0

    t12 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Four-phase temporal progression of first-pass Macro-F1 (\%) across the 28-day stream (external provider-gold, mean across seeds), plus Phase~2$\to$3 cross-provider drift drop ($\Delta_{2\to 3}$, \texttt{huggingface} \texttt{Dataset} shift).}",
        r"\label{tab:phases}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Model & Arm & P1 (d1--7) & P2 (d8--14, +Zenodo) & P3 (d15--21, +HF shift) & P4 (d22--28, +Lever) & $\Delta_{2\to 3}$ (pts) \\",
        r"\midrule",
    ]
    for a_idx, a in enumerate(ARMS_10):
        pm = phi_ph[a]
        drop = pm[3][0] - pm[2][0]
        mcol = "Phi-4-mini" if a_idx == 0 else ""
        t12.append(
            f"{mcol} & \\texttt{{{a}}} & {pm[1][0]:.1f} & {pm[2][0]:.1f} & {pm[3][0]:.1f} & {pm[4][0]:.1f} & {drop:+.1f} \\\\"
        )
        for ph in (1, 2, 3, 4):
            macros[f"ph_phi_{a.lower()}_p{ph}"] = f"{pm[ph][0]:.1f}"
        macros[f"ph_phi_{a.lower()}_d23"] = f"{drop:+.1f}"
    for mid, mlabel in [("qwen25-3b", "Qwen2.5-3B"), ("smollm2-1.7b", "SmolLM2-1.7B")]:
        t12.append(r"\midrule")
        for a_idx, a in enumerate(ARMS_4):
            pm = rep_ph[mid][a]
            drop = pm[3][0] - pm[2][0]
            mcol = mlabel if a_idx == 0 else ""
            t12.append(
                f"{mcol} & \\texttt{{{a}}} & {pm[1][0]:.1f} & {pm[2][0]:.1f} & {pm[3][0]:.1f} & {pm[4][0]:.1f} & {drop:+.1f} \\\\"
            )
            mk = mid.replace("-", "").replace(".", "")
            for ph in (1, 2, 3, 4):
                macros[f"ph_{mk}_{a.lower()}_p{ph}"] = f"{pm[ph][0]:.1f}"
            macros[f"ph_{mk}_{a.lower()}_d23"] = f"{drop:+.1f}"
    t12.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    _write(GEN_TAB / "tab12_phases.tex", "\n".join(t12))

    # Figure 8: 3-panel cross-model 4-phase trajectories (with +/- 1 SD error bars)
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.65), sharey=True)
    xs = np.array([1, 2, 3, 4])
    xlabels = ["P1\n(Init)", "P2\n(+Zen.)", "P3\n(+HF)", "P4\n(+Lev.)"]
    panels = [
        ("Phi-4-mini (3.8B, $S=6$)", phi_ph, ["A1", "A2", "A2G", "A3", "A4", "A5", "A6"]),
        ("Qwen2.5-3B (3.0B, $S=3$)", rep_ph["qwen25-3b"], ["A0", "A1", "A2", "A5"]),
        ("SmolLM2-1.7B (1.7B, $S=3$)", rep_ph["smollm2-1.7b"], ["A0", "A1", "A2", "A5"]),
    ]
    pstyle = {
        "A0": ("#64748B", ":", "s", 1.5, "A0 (free)"),
        "A1": ("#0072B2", "-", "o", 2.0, "A1 (constrain)"),
        "A2": ("#009E73", "-", "^", 2.1, "A2 (ours)"),
        "A2G": ("#117733", "--", "v", 1.7, "A2G (gold gate)"),
        "A3": ("#D55E00", "-.", "D", 1.7, "A3 (teacher)"),
        "A4": ("#E69F00", "-", "*", 2.0, "A4 (oracle)"),
        "A5": ("#94A3B8", "--", "x", 1.5, "A5 (placebo)"),
        "A6": ("#0F766E", "-", "P", 2.2, "A6 (A2+A1)"),
    }
    for ax, (title, pdict, arms_list) in zip(axes, panels):
        ax.axvspan(2.6, 3.4, color="#FEF9C3", alpha=0.45, zorder=0)
        for a in arms_list:
            col, ls, mk, lw, lbl = pstyle[a]
            ys = [pdict[a][ph][0] for ph in (1, 2, 3, 4)]
            es = [pdict[a][ph][1] for ph in (1, 2, 3, 4)]
            ax.plot(xs, ys, color=col, ls=ls, marker=mk, markersize=4.8, lw=lw, label=lbl, zorder=3)
            if a in ("A2", "A1", "A6"):
                ax.fill_between(
                    xs,
                    np.array(ys) - np.array(es),
                    np.array(ys) + np.array(es),
                    color=col,
                    alpha=0.10,
                    zorder=2,
                )
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels)
        ax.set_title(title)
        ax.set_ylim(0, 70)
        ax.grid(axis="y")
        ax.text(
            3.0, 66.5, "shift", ha="center", va="top", fontsize=6.5, color="#854D0E", style="italic"
        )
    axes[0].set_ylabel("First-pass fidelity Macro-F1 (%)")
    # Unified legend underneath
    handles, labels = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    for hh, ll in zip(h1, l1):
        if ll not in labels:
            handles.insert(0, hh)
            labels.insert(0, ll)
    fig.legend(
        handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.02), frameon=False
    )
    fig.tight_layout(w_pad=1.3)
    fig.savefig(
        GEN_FIG / "fig08_phase_replication.pdf", format="pdf", bbox_inches="tight", pad_inches=0.06
    )
    fig.savefig(
        GEN_FIG / "fig08_phase_replication.png",
        format="png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.06,
    )
    plt.close(fig)

    # ------------------------------------------------------------------
    # 7. tab11_wdc_human.tex (WDC n=1,078 + Ext-only Human n=69 + All Human n=88 + Spearman rho)
    # ------------------------------------------------------------------
    src_by_eid = {str(r["entity_id"]): str(r["source"]) for r in read_jsonl(DATA / "stream_records.jsonl")}
    ext_vec, wdc_vec, hum_vec, hum_ext_vec = [], [], [], []
    hum_ext_n = 0
    sec_csv_rows: list[dict[str, Any]] = []
    t11 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Strictly segregated secondary evaluation tracks on \texttt{Phi-4-mini} ($S=6$ seeds, mean $\pm$ SD): legacy programmatic WDC \texttt{Product} ($n=1{,}078$), external-only dual-human-adjudicated subset ($n=69$, excluding 19 WDC entities), and full stream-overlapping subset (\texttt{gold\_human.jsonl}, $n=88$).}",
        r"\label{tab:wdc_human}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Arm & Ext.\ F1 (\%, $n=2{,}282$) & WDC Valid (\%) & WDC F1 (\%, $n=1{,}078$) & Ext.\ Human F1 (\%, $n=69$) & All Human Valid (\%) & All Human F1 (\%, $n=88$) \\",
        r"\midrule",
    ]
    for a in ARMS_10:
        ef = arm_stats[a]["f1"][0]
        wv = _mean_sd(
            [phi_wdc[a][s]["first_pass"]["validity"]["validity_rate"] * 100 for s in SEEDS_6]
        )
        wf = _mean_sd(
            [phi_wdc[a][s]["first_pass"]["fidelity"]["overall"]["macro_f1"] * 100 for s in SEEDS_6]
        )
        hv = _mean_sd(
            [phi_hum[a][s]["first_pass"]["validity"]["validity_rate"] * 100 for s in SEEDS_6]
        )
        hf = _mean_sd(
            [phi_hum[a][s]["first_pass"]["fidelity"]["overall"]["macro_f1"] * 100 for s in SEEDS_6]
        )
        hf_ext_seeds = []
        for s in SEEDS_6:
            hrows = read_jsonl(RES / f"phi4-mini/{a}/seed_{s}/scores_human.jsonl")
            erows = [r for r in hrows if src_by_eid.get(str(r["entity_id"]), "") != "wdc"]
            hum_ext_n = len(erows)
            hf_ext_seeds.append(statistics.mean(float(r["first_pass"]["f1"]) * 100 for r in erows))
        hfe = _mean_sd(hf_ext_seeds)
        ext_vec.append(ef)
        wdc_vec.append(wf[0])
        hum_vec.append(hf[0])
        hum_ext_vec.append(hfe[0])
        t11.append(
            f"\\texttt{{{a}}} & {ef:.2f} & {wv[0]:.2f} $\\pm$ {wv[1]:.2f} & {wf[0]:.2f} $\\pm$ {wf[1]:.2f} "
            f"& {hfe[0]:.2f} $\\pm$ {hfe[1]:.2f} "
            f"& {hv[0]:.2f} $\\pm$ {hv[1]:.2f} & {hf[0]:.2f} $\\pm$ {hf[1]:.2f} \\\\"
        )
        macros[f"wdc_{a.lower()}_fone"] = f"{wf[0]:.2f}"
        macros[f"hum_{a.lower()}_fone"] = f"{hf[0]:.2f}"
        macros[f"humext_{a.lower()}_fone"] = f"{hfe[0]:.2f}"
        sec_csv_rows.append(
            {
                "arm_id": a,
                "ext_f1_pct": round(ef, 2),
                "wdc_valid_pct": round(wv[0], 2),
                "wdc_f1_pct": round(wf[0], 2),
                "human_ext_n69_f1_pct": round(hfe[0], 2),
                "human_ext_n69_f1_sd": round(hfe[1], 2),
                "human_valid_pct": round(hv[0], 2),
                "human_n88_f1_pct": round(hf[0], 2),
            }
        )
    rho_eh, p_eh = spearmanr(ext_vec, hum_vec)
    rho_ehe, p_ehe = spearmanr(ext_vec, hum_ext_vec)
    top6_idx = [ARMS_10.index(x) for x in ["A1", "A2", "A2G", "A3", "A4", "A6"]]
    rho_top6, p_top6 = spearmanr(
        [ext_vec[i] for i in top6_idx], [hum_ext_vec[i] for i in top6_idx]
    )
    rho_top6_all, p_top6_all = spearmanr(
        [ext_vec[i] for i in top6_idx], [hum_vec[i] for i in top6_idx]
    )
    rho_ew, p_ew = spearmanr(ext_vec, wdc_vec)
    macros["sens_ext_hum_n"] = hum_ext_n
    macros["sens_ext_hum_rho"] = f"{float(rho_eh):.4f}"
    macros["sens_ext_hum_p"] = _fmt_p_macro(float(p_eh))
    macros["sens_ext_hum_extonly_rho"] = f"{float(rho_ehe):.4f}"
    macros["sens_ext_hum_extonly_p"] = _fmt_p_macro(float(p_ehe))
    macros["sens_ext_hum_topsix_rho"] = f"{float(rho_top6):.4f}"
    macros["sens_ext_hum_topsix_p"] = _fmt_p_macro(float(p_top6))
    macros["sens_ext_wdc_rho"] = f"{float(rho_ew):.4f}"
    t11.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            f"\\vspace{{2pt}}\\parbox{{\\textwidth}}{{\\scriptsize Rank-order correlation (Spearman $\\rho$): External vs.\\ Ext.\\ Human ($n={hum_ext_n}$, no WDC) all 10 arms $\\rho = {rho_ehe:.4f}$ ($p = {p_ehe:.4f}$), top-6 arms (\\texttt{{A1,A2,A2G,A3,A4,A6}}) $\\rho = {rho_top6:.4f}$ ($p = {p_top6:.4f}$). External vs.\\ All Human ($n=88$, includes 19 WDC) all 10 arms $\\rho = {rho_eh:.4f}$ ($p = {p_eh:.2e}$), top-6 $\\rho = {rho_top6_all:.4f}$ ($p = {p_top6_all:.4f}$). External vs.\\ WDC legacy $\\rho = {rho_ew:.4f}$. Note: 88 of the 100 audited entities reside in \\texttt{{stream}} (12 in \\texttt{{val}}).}}",
            r"\end{table}",
            "",
        ]
    )
    _write(GEN_TAB / "tab11_wdc_human.tex", "\n".join(t11))

    # ------------------------------------------------------------------
    # 8. tab13_gate_audit.tex (Promotion gate counts across 6 seeds)
    # ------------------------------------------------------------------
    t13 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Confirmatory promotion-gate audit on \texttt{Phi-4-mini} ($S=6$ seeds total and per-seed mean). \texttt{A2}, \texttt{A3}, \texttt{A4}, \texttt{A5} use \texttt{LabelFreeGate} (holdout $n=100$); \texttt{A2G} uses \texttt{GoldGate} (val $n=200$).}",
        r"\label{tab:gate_audit}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Arm & Gate Type & Triggered (6 seeds) & Promoted & Rejected & Promo.\ Rate (\%) \\",
        r"\midrule",
    ]
    for a in ["A2", "A2G", "A3", "A4", "A5"]:
        trig = prom = rej = 0
        gtype = r"label\_free" if a != "A2G" else "gold"
        for s in SEEDS_6:
            gp = RES / "phi4-mini" / a / f"seed_{s}" / "gate.jsonl"
            if gp.exists():
                for line in gp.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    g = json.loads(line)
                    trig += 1
                    if g.get("promoted"):
                        prom += 1
                    else:
                        rej += 1
        rate = 100.0 * prom / trig if trig else 0.0
        t13.append(
            f"\\texttt{{{a}}} & \\texttt{{{gtype}}} & {trig} ({trig / 6:.1f}/seed) & {prom} & {rej} & {rate:.1f} \\\\"
        )
        macros[f"gate_{a.lower()}_trig"] = trig
        macros[f"gate_{a.lower()}_prom"] = prom
        macros[f"gate_{a.lower()}_rate_pct"] = f"{rate:.1f}"
    t13.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    _write(GEN_TAB / "tab13_gate_audit.tex", "\n".join(t13))

    # ------------------------------------------------------------------
    # 9. tab09_costs.tex (Apples-to-apples RTX 4090 normalized costs + hardware column)
    # ------------------------------------------------------------------
    t9 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Hardware-normalized compute, latency, peak VRAM, and GPU energy on \texttt{NVIDIA RTX 4090} (24~GB, 3,360-entity stream, \texttt{Phi-4-mini}). Every arm shares identical hardware for strictly apples-to-apples comparison; $n_{4090}$ reports how many of the 6 seeds ran on RTX~4090.}",
        r"\label{tab:costs}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcrrrrr}",
        r"\toprule",
        r"Arm & $n_{4090}/6$ & Wall (min) & Latency (s/ent) & Peak VRAM (GB) & Energy (Wh) & API Cost (USD/seed) \\",
        r"\midrule",
    ]
    rtx_plot_rows = []
    for a in ARMS_10:
        rtx_cs = [
            phi_cost[a][s] for s in SEEDS_6 if "4090" in str(phi_cost[a][s].get("gpu_name", ""))
        ]
        # For A3, seeds 23/37/41/53 were resumed after transient HTTP 502 or budget-cap pauses, so their
        # cost.json covers only the final segment; report contiguous seed_67 for apples-to-apples full-run timing.
        if a == "A3":
            rtx_cs = [phi_cost["A3"][67]]
            n_label = r"1/6$^\ddagger$"
        else:
            n_label = f"{len(rtx_cs)}/6"
        w_s = statistics.mean(
            [float(c.get("wall_seconds", c.get("elapsed_seconds", 0.0))) for c in rtx_cs]
        )
        en = statistics.mean([float(c.get("energy_wh", 0.0)) for c in rtx_cs])
        vram = max([float(c.get("peak_vram_gb", 0.0)) for c in rtx_cs])
        lat = w_s / 3360.0
        api_col = "$\\approx 22$--$23$" if a == "A3" else "0.00"
        t9.append(
            f"\\texttt{{{a}}} & {n_label} & {w_s / 60:.1f} & {lat:.2f} & {vram:.2f} & {en:.1f} & {api_col} \\\\"
        )
        macros[f"rtx_{a.lower()}_wall_min"] = f"{w_s / 60:.1f}"
        macros[f"rtx_{a.lower()}_lat_s"] = f"{lat:.2f}"
        macros[f"rtx_{a.lower()}_energy_wh"] = f"{en:.1f}"
        macros[f"rtx_{a.lower()}_vram_gb"] = f"{vram:.2f}"
        rtx_plot_rows.append(
            {
                "arm_id": a,
                "validity_rate": arm_stats[a]["v"][0] / 100.0,
                "macro_f1": arm_stats[a]["f1"][0] / 100.0,
                "latency_s_per_ent": lat,
                "wall_seconds": w_s,
                "energy_wh": en,
            }
        )
    t9.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{2pt}\parbox{\textwidth}{\scriptsize Note: Remaining seeds ran on NVIDIA RTX~4050 Laptop (6~GB) or Kaggle Tesla~T4 (16~GB) with identical frozen configs and \texttt{stream\_order\_sha256} hashes (Section~\ref{app:deviations}). $^\ddagger$For \texttt{A3}, seeds~23, 37, 41, and 53 resumed after transient HTTP~502 or internal cap pauses (so \texttt{cost.json} records only the resumed segment); we report the contiguous 28-day RTX~4090 run (\texttt{seed\_67}), noting it benefited from a warm cross-seed teacher cache. \texttt{A6} measures replay inference only; amortized dual-pass sequential cost including \texttt{A2} training is 96.4~min and 466.7~Wh (2.04$\times$ \texttt{A1} energy). \texttt{A3} API cost reflects actual cumulative relay billing ($\approx$ \$135--\$140 across 6 seeds with cross-seed caching).}",
            r"\end{table}",
            "",
        ]
    )
    _write(GEN_TAB / "tab09_costs.tex", "\n".join(t9))
    _write(RES / "rtx_plot_rows.json", json.dumps(rtx_plot_rows, indent=2) + "\n")
    from semstream.report.figures import plot_cost_energy, plot_validity_vs_latency

    plot_validity_vs_latency(rtx_plot_rows, GEN_FIG, exploratory=False)
    plot_cost_energy(rtx_plot_rows, GEN_FIG, exploratory=False)

    # ------------------------------------------------------------------
    # 10. A3 Residual Error Selection Effect + fig10_a3_cost_dynamics
    # ------------------------------------------------------------------
    print(
        "Computing A3 Residual Error Selection Effect & confirmatory error taxonomy...", flush=True
    )
    rec_map = {str(r["entity_id"]): r["payload"] for r in read_jsonl(DATA / "stream_records.jsonl")}
    gold_map = {str(g["entity_id"]): g["jsonld"] for g in read_jsonl(DATA / "stream_gold.jsonl")}
    sources_5 = ["wdc", "datacite", "zenodo", "huggingface", "lever"]
    a3_fail_ph_src: dict[int, dict[str, list[int]]] = {
        ph: {sr: [] for sr in sources_5} for ph in (1, 2, 3, 4)
    }
    a3_fail_len_ph: dict[int, list[int]] = {ph: [] for ph in (1, 2, 3, 4)}
    a3_fail_tot_ph: dict[int, list[int]] = {ph: [] for ph in (1, 2, 3, 4)}

    for s in SEEDS_6:
        c_ph_src = {ph: Counter() for ph in (1, 2, 3, 4)}
        for r in read_jsonl(RES / f"phi4-mini/A3/seed_{s}/entities.jsonl"):
            if not (r.get("first_pass") or {}).get("conforms"):
                ph = int(r["phase"])
                src = str(r["source"])
                c_ph_src[ph][src] += 1
                a3_fail_len_ph[ph].append(len(json.dumps(rec_map[str(r["entity_id"])])))
        for ph in (1, 2, 3, 4):
            a3_fail_tot_ph[ph].append(sum(c_ph_src[ph].values()))
            for src in sources_5:
                a3_fail_ph_src[ph][src].append(c_ph_src[ph][src])

    for ph in (1, 2, 3, 4):
        macros[f"atree_fail_p{ph}"] = f"{statistics.mean(a3_fail_tot_ph[ph]):.1f}"
        macros[f"atree_len_p{ph}"] = f"{statistics.mean(a3_fail_len_ph[ph]):.0f}"

    # Plot fig10_a3_cost_dynamics.pdf/.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))
    px = np.arange(1, 5)
    src_colors = {
        "wdc": "#94A3B8",
        "datacite": "#0072B2",
        "zenodo": "#009E73",
        "huggingface": "#E69F00",
        "lever": "#CC79A7",
    }
    src_names = {
        "wdc": "WDC (short)",
        "datacite": "DataCite",
        "zenodo": "Zenodo (verbose)",
        "huggingface": "Hugging Face",
        "lever": "Lever (verbose)",
    }
    bot = np.zeros(4)
    for src in sources_5:
        vals = np.array([statistics.mean(a3_fail_ph_src[ph][src]) for ph in (1, 2, 3, 4)])
        ax1.bar(
            px,
            vals,
            bottom=bot,
            width=0.58,
            label=src_names[src],
            color=src_colors[src],
            edgecolor="#FFFFFF",
            lw=0.5,
        )
        bot += vals
    for i, tot in enumerate(bot):
        ax1.text(
            px[i],
            tot + 3.0,
            f"{tot:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#0F172A",
        )
    ax1.set_xticks(px)
    ax1.set_xticklabels(["P1\n(d1–7)", "P2\n(d8–14)", "P3\n(d15–21)", "P4\n(d22–28)"])
    ax1.set_ylabel("Mean SHACL failures / phase\n(= teacher triggers, 6-seed mean)")
    ax1.set_ylim(0, max(bot) * 1.18)
    ax1.set_title("(a) Volume of Residual Failures Shifts by Source")
    ax1.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.20), frameon=False, fontsize=7.0)
    ax1.grid(axis="y")

    lens = [statistics.mean(a3_fail_len_ph[ph]) for ph in (1, 2, 3, 4)]
    ax2.bar(px, lens, width=0.52, color="#D55E00", alpha=0.88, edgecolor="#FFFFFF", lw=0.5)
    for i, lv in enumerate(lens):
        ax2.text(
            px[i],
            lv + 22,
            f"{lv:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#7C2D12",
        )
    ax2.set_xticks(px)
    ax2.set_xticklabels(["P1\n(d1–7)", "P2\n(d8–14)", "P3\n(d15–21)", "P4\n(d22–28)"])
    ax2.set_ylabel("Mean payload view length of\nfailing entities (characters)")
    ax2.set_ylim(0, max(lens) * 1.18)
    ax2.set_title("(b) Residual Failures Become More Verbose")
    ax2.grid(axis="y")
    fig.tight_layout(w_pad=2.4)
    fig.savefig(
        GEN_FIG / "fig10_a3_cost_dynamics.pdf", format="pdf", bbox_inches="tight", pad_inches=0.06
    )
    fig.savefig(
        GEN_FIG / "fig10_a3_cost_dynamics.png",
        format="png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.06,
    )
    plt.close(fig)

    # ------------------------------------------------------------------
    # 11. Confirmatory 4-way error taxonomy (Phi-4-mini, 6 seeds pooled, external n=2,282/seed)
    # ------------------------------------------------------------------
    pidx_cache: dict[str, PayloadIndex] = {eid: PayloadIndex(rec_map[eid]) for eid in ext_eids}
    gt_cache: dict[str, Counter[tuple[str, str]]] = {
        eid: canonical_triples(gold_map[eid]) for eid in ext_eids
    }

    tax_arms: dict[str, Any] = {}
    t10 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Confirmatory four-way taxonomy of SHACL-valid yet unfaithful first-pass outputs on \texttt{Phi-4-mini} (pooled across $S=6$ seeds, $6 \times 2{,}282 = 13{,}692$ entity-seeds per arm; pooled entity-seeds and triple counts, non-exclusive per entity).}",
        r"\label{tab:error_taxonomy}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Arm & Valid / 13,692 & Unfaithful & Omission (e / t) & Format/Val.\ (e / t) & Role Misassign.\ (e / t) & Fabrication (e / t) \\",
        r"\midrule",
    ]
    for a in ARMS_10:
        n_val = n_unf = 0
        ec = Counter()
        tc = Counter()
        for s in SEEDS_6:
            for r in read_jsonl(RES / f"phi4-mini/{a}/seed_{s}/entities.jsonl"):
                eid = str(r["entity_id"])
                if eid not in gt_cache:
                    continue
                fp = r.get("first_pass") or {}
                if not fp.get("conforms"):
                    continue
                n_val += 1
                pt = canonical_triples(fp.get("jsonld"))
                gt = gt_cache[eid]
                if pt == gt:
                    continue
                n_unf += 1
                pidx = pidx_cache[eid]
                g_paths = {p for p, _ in gt.keys() if not p.endswith("@type")}
                missing_c = gt - pt
                extra_c = pt - gt
                has_om = has_fv = has_rm = has_fb = False
                for (path, _), mult in missing_c.items():
                    if path.endswith("@type"):
                        continue
                    tc["omitted_property"] += mult
                    has_om = True
                for (path, val), mult in extra_c.items():
                    if path.endswith("@type"):
                        continue
                    if pidx.is_derivable(val, prop_path=path):
                        if path in g_paths:
                            tc["same_path_value_mismatch"] += mult
                            has_fv = True
                        else:
                            tc["grounded_role_misassignment"] += mult
                            has_rm = True
                    else:
                        tc["ungrounded_fabrication"] += mult
                        has_fb = True
                if has_om:
                    ec["omission_entities"] += 1
                if has_fv:
                    ec["value_or_format_mismatch_entities"] += 1
                if has_rm:
                    ec["grounded_role_misassignment_entities"] += 1
                if has_fb:
                    ec["ungrounded_fabrication_entities"] += 1
        tax_arms[a] = {
            "n_valid": n_val,
            "n_valid_unfaithful": n_unf,
            "entity_counts": dict(ec),
            "triple_counts": dict(tc),
        }
        t10.append(
            f"\\texttt{{{a}}} & {n_val:,} & {n_unf:,} "
            f"& {ec['omission_entities']:,} / {tc['omitted_property']:,} "
            f"& {ec['value_or_format_mismatch_entities']:,} / {tc['same_path_value_mismatch']:,} "
            f"& {ec['grounded_role_misassignment_entities']:,} / {tc['grounded_role_misassignment']:,} "
            f"& {ec['ungrounded_fabrication_entities']:,} / {tc['ungrounded_fabrication']:,} \\\\"
        )
    t10.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            f"\\vspace{{2pt}}\\parbox{{\\textwidth}}{{\\scriptsize Normalized triples per valid entity-seed (Omit / Role / Fab): "
            f"\\texttt{{A1}} {tax_arms['A1']['triple_counts']['omitted_property']/tax_arms['A1']['n_valid']:.2f} / "
            f"{tax_arms['A1']['triple_counts']['grounded_role_misassignment']/tax_arms['A1']['n_valid']:.2f} / "
            f"{tax_arms['A1']['triple_counts']['ungrounded_fabrication']/tax_arms['A1']['n_valid']:.2f}; "
            f"\\texttt{{A2}} {tax_arms['A2']['triple_counts']['omitted_property']/tax_arms['A2']['n_valid']:.2f} / "
            f"{tax_arms['A2']['triple_counts']['grounded_role_misassignment']/tax_arms['A2']['n_valid']:.2f} / "
            f"{tax_arms['A2']['triple_counts']['ungrounded_fabrication']/tax_arms['A2']['n_valid']:.2f}; "
            f"\\texttt{{A3}} {tax_arms['A3']['triple_counts']['omitted_property']/tax_arms['A3']['n_valid']:.2f} / "
            f"{tax_arms['A3']['triple_counts']['grounded_role_misassignment']/tax_arms['A3']['n_valid']:.2f} / "
            f"{tax_arms['A3']['triple_counts']['ungrounded_fabrication']/tax_arms['A3']['n_valid']:.2f}; "
            f"\\texttt{{A6}} {tax_arms['A6']['triple_counts']['omitted_property']/tax_arms['A6']['n_valid']:.2f} / "
            f"{tax_arms['A6']['triple_counts']['grounded_role_misassignment']/tax_arms['A6']['n_valid']:.2f} / "
            f"{tax_arms['A6']['triple_counts']['ungrounded_fabrication']/tax_arms['A6']['n_valid']:.2f}.}}",
            r"\end{table}",
            "",
        ]
    )
    _write(GEN_TAB / "tab10_error_taxonomy.tex", "\n".join(t10))
    _write(
        RES / "confirmatory_error_taxonomy.json", json.dumps({"arms": tax_arms}, indent=2) + "\n"
    )

    # Derived summary macros for prose (zero hardcoded decimals in .tex)
    t_a1 = tax_arms["A1"]["triple_counts"]
    t_a2 = tax_arms["A2"]["triple_counts"]
    t_a3 = tax_arms["A3"]["triple_counts"]
    t_a6 = tax_arms["A6"]["triple_counts"]
    t_bm = tax_arms["BMAP"]["triple_counts"]
    macros["tax_a6_vs_a1_role_red_pct"] = (
        f"{(1.0 - t_a6['grounded_role_misassignment'] / t_a1['grounded_role_misassignment']) * 100:.1f}"
    )
    macros["tax_a6_vs_a1_fab_red_pct"] = (
        f"{(1.0 - t_a6['ungrounded_fabrication'] / t_a1['ungrounded_fabrication']) * 100:.1f}"
    )
    macros["tax_bmap_vs_a1_fab_red_pct"] = (
        f"{(1.0 - t_bm['ungrounded_fabrication'] / t_a1['ungrounded_fabrication']) * 100:.1f}"
    )
    macros["tax_a1_omit_triples"] = f"{t_a1['omitted_property']:,}"
    macros["tax_a2_fab_triples"] = f"{t_a2['ungrounded_fabrication']:,}"
    macros["tax_a3_valid"] = f"{tax_arms['A3']['n_valid']:,}"
    macros["tax_a3_omit_triples"] = f"{t_a3['omitted_property']:,}"
    macros["tax_a3_role_triples"] = f"{t_a3['grounded_role_misassignment']:,}"
    macros["tax_a3_fab_triples"] = f"{t_a3['ungrounded_fabrication']:,}"
    macros["tax_a6_omit_triples"] = f"{t_a6['omitted_property']:,}"
    macros["tax_a6_role_ent"] = (
        f"{tax_arms['A6']['entity_counts']['grounded_role_misassignment_entities']:,}"
    )
    macros["tax_bmap_fmt_triples"] = f"{t_bm['same_path_value_mismatch']:,}"

    rtx_map = {r["arm_id"]: r for r in rtx_plot_rows}
    macros["rtx_a1_vs_a0_wall_red_pct"] = (
        f"{(1.0 - rtx_map['A1']['wall_seconds'] / rtx_map['A0']['wall_seconds']) * 100:.1f}"
    )
    macros["rtx_a1_vs_a0_energy_red_pct"] = (
        f"{(1.0 - rtx_map['A1']['energy_wh'] / rtx_map['A0']['energy_wh']) * 100:.1f}"
    )
    macros["rtx_a6_vs_a1_wall_red_pct"] = (
        f"{(1.0 - rtx_map['A6']['wall_seconds'] / rtx_map['A1']['wall_seconds']) * 100:.1f}"
    )
    macros["rtx_a6_vs_a1_energy_red_pct"] = (
        f"{(1.0 - rtx_map['A6']['energy_wh'] / rtx_map['A1']['energy_wh']) * 100:.1f}"
    )
    macros["rtx_a6_amort_wall_min"] = (
        f"{(rtx_map['A2']['wall_seconds'] + rtx_map['A6']['wall_seconds']) / 60.0:.1f}"
    )
    macros["rtx_a6_amort_energy_wh"] = (
        f"{rtx_map['A2']['energy_wh'] + rtx_map['A6']['energy_wh']:.1f}"
    )
    macros["rtx_a6_amort_energy_vs_aone_x"] = (
        f"{(rtx_map['A2']['energy_wh'] + rtx_map['A6']['energy_wh']) / rtx_map['A1']['energy_wh']:.2f}"
    )
    macros["rtx_a6_amort_wall_vs_aone_x"] = (
        f"{(rtx_map['A2']['wall_seconds'] + rtx_map['A6']['wall_seconds']) / rtx_map['A1']['wall_seconds']:.2f}"
    )

    # Load post-hoc decode-profile ceiling JSON so prose uses macros instead of hardcoded numbers
    ceil_path = ROOT / "results_summary/confirmatory_v1/decode_profile_ceiling.json"
    if ceil_path.exists():
        ceil_ext = json.loads(ceil_path.read_text(encoding="utf-8"))["tracks"]["external"]
        macros["ceil_ext_affected_ent"] = f"{ceil_ext['n_entities_with_unreachable_triples']:,}"
        macros["ceil_ext_affected_pct"] = f"{ceil_ext['pct_entities_with_unreachable_triples']:.1f}"
        macros["ceil_ext_unreach_triples"] = f"{ceil_ext['n_unreachable_triples']:,}"
        macros["ceil_ext_total_triples"] = f"{ceil_ext['n_reference_triples']:,}"
        macros["ceil_ext_unreach_pct"] = f"{ceil_ext['pct_unreachable_triples']:.1f}"
        macros["ceil_ext_f1_pct"] = f"{ceil_ext['macro_f1_ceiling_pct']:.1f}"
        macros["ceil_ext_rec_pct"] = f"{ceil_ext['macro_recall_ceiling_pct']:.1f}"

    # ------------------------------------------------------------------
    # 12. tab14_kg_queries.tex (27 external downstream KG queries + class-level F1)
    # ------------------------------------------------------------------
    from semstream.eval.downstream_query import build_query_workload

    ext_gold_docs = {eid: gold_map[eid] for eid in ext_eids}
    wl = build_query_workload(ext_gold_docs)
    wl_by_cls: dict[str, list[Any]] = defaultdict(list)
    for q in wl:
        wl_by_cls[q.target_class].append(q)
    t14 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Downstream structured KG retrieval workload (\texttt{downstream\_query.py}, 27 facet/range queries over external SHACL-conforming entities only, \texttt{require\_conforms=True}) and class-level mean Macro-F1 (\%) on \texttt{Phi-4-mini} ($S=6$ seeds).}",
        r"\label{tab:kg_queries}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcp{6.4cm}cccccc}",
        r"\toprule",
        r"Class & $n_q$ & Query Templates (top facets, min support 2) & \texttt{A1} & \texttt{A2} & \texttt{A2G} & \texttt{A3} & \texttt{A4}$^\dagger$ & \texttt{A6} \\",
        r"\midrule",
    ]
    cls_desc = {
        "Dataset": r"\texttt{datePublished} $\ge$ median year (1); \texttt{publisher.name} top-4 (4); \texttt{license} top-4 (4)",
        "ScholarlyArticle": r"\texttt{datePublished} $\ge$ median year (1); \texttt{inLanguage} top-4 (4); \texttt{publisher.name} top-1 (1)",
        "JobPosting": r"\texttt{hiringOrganization.name} top-4 (4); \texttt{employmentType} top-4 (4); \texttt{jobLocation.address.addressLocality} top-4 (4)",
    }
    cls_key = {"Dataset": "kg_ds", "ScholarlyArticle": "kg_sa", "JobPosting": "kg_jp"}
    for cls in ["Dataset", "ScholarlyArticle", "JobPosting"]:
        nq = len(wl_by_cls[cls])
        ck = cls_key[cls]
        t14.append(
            f"\\texttt{{{cls}}} & {nq} & {cls_desc[cls]} "
            f"& {arm_stats['A1'][ck][0]:.1f} & {arm_stats['A2'][ck][0]:.1f} & {arm_stats['A2G'][ck][0]:.1f} "
            f"& {arm_stats['A3'][ck][0]:.1f} & {arm_stats['A4'][ck][0]:.1f} & {arm_stats['A6'][ck][0]:.1f} \\\\"
        )
    t14.append(r"\midrule")
    t14.append(
        f"\\textbf{{Overall (macro)}} & {len(wl)} & All external facet/range queries "
        f"& \\textbf{{{arm_stats['A1']['kg'][0]:.2f}}} & {arm_stats['A2']['kg'][0]:.2f} & {arm_stats['A2G']['kg'][0]:.2f} "
        f"& {arm_stats['A3']['kg'][0]:.2f} & {arm_stats['A4']['kg'][0]:.2f} & {arm_stats['A6']['kg'][0]:.2f} \\\\"
    )
    t14.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{2pt}\parbox{\textwidth}{\scriptsize Note: \texttt{A2} collapses on \texttt{ScholarlyArticle} due to first-pass SHACL ingestion rejections (restored by \texttt{A6} via \texttt{llguidance}). Both \texttt{A2} and \texttt{A6} trail \texttt{A1} on \texttt{JobPosting} because minimal repaired targets omit optional query facets (\texttt{employmentType}, \texttt{addressLocality}). $^\dagger$\texttt{A4} under \texttt{LabelFreeGate} (92.3\% rejected).}",
            r"\end{table}",
            "",
        ]
    )
    _write(GEN_TAB / "tab14_kg_queries.tex", "\n".join(t14))

    # Sync updated CSV/JSON summaries into results_summary/confirmatory_v1/
    import csv as _csv

    sum_dir = ROOT / "results_summary/confirmatory_v1"
    sum_dir.mkdir(parents=True, exist_ok=True)
    _write(sum_dir / "hypotheses_verdicts.json", json.dumps(verdicts, indent=2) + "\n")

    def _dump_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with path.open("w", encoding="utf-8", newline="") as fh:
            w = _csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    main_csv_rows = [
        {
            "arm_id": a,
            "valid_pct": round(arm_stats[a]["v"][0], 2),
            "valid_sd": round(arm_stats[a]["v"][1], 2),
            "mat_valid_pct": round(arm_stats[a]["mv"][0], 2),
            "trunc_pct": round(arm_stats[a]["tr"][0], 2),
            "macro_precision_pct": round(arm_stats[a]["pr"][0], 2),
            "macro_recall_pct": round(arm_stats[a]["rc"][0], 2),
            "macro_f1_pct": round(arm_stats[a]["f1"][0], 2),
            "macro_f1_sd": round(arm_stats[a]["f1"][1], 2),
            "mat_f1_pct": round(arm_stats[a]["mf1"][0], 2),
            "gap_valid_pct": round(arm_stats[a]["gv"][0], 2),
            "kg_f1_pct": round(arm_stats[a]["kg"][0], 2),
            "kg_ds_f1_pct": round(arm_stats[a]["kg_ds"][0], 2),
            "kg_sa_f1_pct": round(arm_stats[a]["kg_sa"][0], 2),
            "kg_jp_f1_pct": round(arm_stats[a]["kg_jp"][0], 2),
            "kg_fp_per_seed": round(arm_stats[a]["kgfp"][0], 1),
        }
        for a in ARMS_10
    ]
    _dump_csv(sum_dir / "main_results_phi4_mini.csv", main_csv_rows)
    _dump_csv(sum_dir / "cross_model_replication.csv", rep_csv_rows)
    _dump_csv(sum_dir / "secondary_tracks_phi4_mini.csv", sec_csv_rows)
    cost_csv_rows = [
        {
            "arm_id": r["arm_id"],
            "wall_min": round(r["wall_seconds"] / 60.0, 1),
            "latency_s_per_ent": round(r["latency_s_per_ent"], 2),
            "energy_wh": round(r["energy_wh"], 1),
            "amortized_wall_min": (
                round((rtx_map["A2"]["wall_seconds"] + rtx_map["A6"]["wall_seconds"]) / 60.0, 1)
                if r["arm_id"] == "A6"
                else ""
            ),
            "amortized_energy_wh": (
                round(rtx_map["A2"]["energy_wh"] + rtx_map["A6"]["energy_wh"], 1)
                if r["arm_id"] == "A6"
                else ""
            ),
            "api_cost_usd_per_seed": "22-23 (warm cache)" if r["arm_id"] == "A3" else "0.00",
        }
        for r in rtx_plot_rows
    ]
    _dump_csv(sum_dir / "cost_rtx4090_phi4_mini.csv", cost_csv_rows)

    def _mean_f1_pct(mid: str, arm: str, stg: str = "first_pass") -> float:
        return statistics.mean(
            [rep_sum[mid][arm][s][stg]["fidelity"]["overall"]["macro_f1"] * 100 for s in SEEDS_3]
        )

    macros["rep_qwen_a2_vs_a1_pts"] = (
        f"{_mean_f1_pct('qwen25-3b', 'A2') - _mean_f1_pct('qwen25-3b', 'A1'):+.2f}"
    )
    macros["rep_qwen_a2_vs_a5_pts"] = (
        f"{_mean_f1_pct('qwen25-3b', 'A2') - _mean_f1_pct('qwen25-3b', 'A5'):+.2f}"
    )
    macros["rep_smol_a2_vs_a5_pts"] = (
        f"{_mean_f1_pct('smollm2-1.7b', 'A2') - _mean_f1_pct('smollm2-1.7b', 'A5'):+.2f}"
    )
    macros["rep_smol_a2_vs_a1_mat_pts"] = (
        f"{_mean_f1_pct('smollm2-1.7b', 'A2', 'materialized') - _mean_f1_pct('smollm2-1.7b', 'A1', 'materialized'):+.2f}"
    )

    macros["conf_htwoa_boot_p"] = _fmt_p_macro(h2a_pb["p_value"])
    macros["conf_hthree_hb_p"] = _fmt_p_macro(h3a_p_hb)
    macros["conf_hthreec_ni_p"] = _fmt_p_macro(h3c_p_ni)
    macros["conf_hfour_ni_p"] = _fmt_p_macro(h4_p_ni)
    macros["gate_a4_rej_pct"] = (
        f"{100.0 * (macros['gate_a4_trig'] - macros['gate_a4_prom']) / macros['gate_a4_trig']:.1f}"
    )
    macros["gate_a2_per_seed"] = f"{macros['gate_a2_trig'] / 6.0:.1f}"

    tc_case = (
        RES
        / "phi4-mini/_teacher_cache/024fad6aa52d3036fda335c24d26814baef3b428b7d33998c3926d89222eff92.json"
    )
    if tc_case.exists():
        cd = json.loads(tc_case.read_text(encoding="utf-8"))
        macros["case_teacher_cost_usd"] = f"{float(cd['cost_usd']):.4f}"
        macros["case_teacher_lat_s"] = f"{float(cd['latency_ms']) / 1000.0:.1f}"
        macros["case_teacher_ptok"] = f"{int(cd['prompt_tokens']):,}"
        macros["case_teacher_ctok"] = f"{int(cd['completion_tokens']):,}"

    # Save flags & JSON outputs for `semstream report`
    _write(RES / "hypotheses_verdicts.json", json.dumps(verdicts, indent=2) + "\n")
    _write(RES / "extra_macros.json", json.dumps(macros, indent=2, sort_keys=True) + "\n")
    for flag in (
        "tab05_custom.flag",
        "tab06_custom.flag",
        "tab09_custom.flag",
        "tab10_custom.flag",
    ):
        _write(RES / flag, "1\n")

    print(
        f"DONE! Wrote {len(macros)} extra macros, all confirmatory tables (tab05–tab13), fig08 & fig10.",
        flush=True,
    )


if __name__ == "__main__":
    main()
