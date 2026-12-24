# ruff: noqa: E501
"""Build reproducible Tier-2 revision suite (confirmatory_v2: v1.1 lists, S=8, A4_ORACLE, diags).

Computes strictly apples-to-apples external-only (n=2,282, excluding WDC) metrics,
first-pass & materialized 27-query downstream KG retrieval F1, strictly external dual-human
audit F1 (n=69), content-only (non-@type) RDF-set-deduplicated F1 sensitivity, v1.1 four-way
error taxonomy, exact S=8 sign-flip + step-down Holm-Bonferroni tests, one-sided H4 p_NI,
and hierarchical bootstrap + paired-t 95% CIs.

Outputs:
  - results_summary/confirmatory_v2/{tier2_summary.json, s8_core_phi4_mini.csv,
    cross_model_v11.csv, a4_oracle_phi4_mini.csv, sensitivity_v11.csv, README.md}
  - paper/generated/numbers_tier2.tex
  - paper/generated/tables/tab15_tier2_s8_v11.tex
  - paper/generated/tables/tab16_tier2_cross_model.tex
  - paper/generated/tables/tab17_tier2_sensitivity.tex
  - paper/generated/figures/fig09_tier2_unconfounded.{pdf,png}
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from scipy.stats import t as student_t

from semstream.data.gold_normalize import PayloadIndex
from semstream.eval.downstream_query import build_query_workload, evaluate_downstream_queries
from semstream.eval.fidelity import fidelity
from semstream.eval.triples import canonical_triples
from semstream.io.jsonl import read_jsonl
from semstream.stats.bootstrap import hierarchical_bootstrap, wilson_interval
from semstream.stats.holm import holm_bonferroni

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "results" / "confirmatory_v1"
V2 = ROOT / "results" / "confirmatory_v2"
DATA = ROOT / "data" / "built" / "semstream_pairs_v1"
OUT_SUM = ROOT / "results_summary" / "confirmatory_v2"
GEN = ROOT / "paper" / "generated"
GEN_TAB = GEN / "tables"
GEN_FIG = GEN / "figures"

SEEDS_6 = [11, 23, 37, 41, 53, 67]
SEEDS_8 = [11, 23, 37, 41, 53, 67, 73, 89]
SEEDS_3 = [11, 23, 37]


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_csv(path: Path, headers: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(headers)
        w.writerows(rows)


def _mean_sd(xs: list[float]) -> tuple[float, float]:
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return m, sd


def _exact_signflip_p(diffs: list[float], *, one_sided: bool = True) -> float:
    s = len(diffs)
    obs = sum(diffs) / s
    cnt = 0
    for signs in product([-1, 1], repeat=s):
        m = sum(sg * d for sg, d in zip(signs, diffs)) / s
        if one_sided:
            if m >= obs - 1e-12:
                cnt += 1
        else:
            if abs(m) >= abs(obs) - 1e-12:
                cnt += 1
    return cnt / (2**s)


def _t_crit_95(df: int) -> float:
    return float(student_t.ppf(0.975, df=df)) if df > 0 else 1.96


def _content_set_triples(jsonld: dict[str, Any] | None) -> set[tuple[str, str]]:
    """Non-@type, RDF-1.1 set-deduplicated canonical (path, value) pairs."""
    if not isinstance(jsonld, dict):
        return set()
    return {
        (path, val)
        for path, val in canonical_triples(jsonld).keys()
        if path != "@type" and not path.endswith(".@type")
    }


def _set_f1(pred: set[tuple[str, str]], gold: set[tuple[str, str]]) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    inter = len(pred & gold)
    if inter == 0:
        return 0.0
    p = inter / len(pred)
    r = inter / len(gold)
    return 2.0 * p * r / (p + r)


def _load_ext_run(
    run_dir: Path,
    *,
    ext_gold: dict[str, dict[str, Any]],
    ext_gold_cset: dict[str, set[tuple[str, str]]],
    ext_queries: list[Any],
    hum_ext_gold: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Load strictly external-only (n=2,282) metrics + FP/Mat KG F1 + Human F1 + content-set F1."""
    ents = read_jsonl(run_dir / "entities.jsonl")
    scs = read_jsonl(run_dir / "scores.jsonl")
    ext_e = [e for e in ents if e["source"] != "wdc"]
    ext_s = [r for r in scs if r["source"] != "wdc"]
    assert len(ext_e) == 2282 and len(ext_s) == 2282, (
        f"Expected 2282 external rows in {run_dir}, got e={len(ext_e)} s={len(ext_s)}"
    )

    n = len(ext_s)
    fp_val = sum(1 for r in ext_s if r["first_pass"]["conforms"])
    fp_comp = [r for r in ext_s if not r["first_pass"]["truncated"] and r["first_pass"]["parse_ok"]]
    fp_val_comp = sum(1 for r in fp_comp if r["first_pass"]["conforms"])
    fp_tr = sum(1 for r in ext_s if r["first_pass"]["truncated"])
    fp_p = statistics.mean(r["first_pass"]["precision"] for r in ext_s) * 100.0
    fp_r = statistics.mean(r["first_pass"]["recall"] for r in ext_s) * 100.0
    fp_f1 = statistics.mean(r["first_pass"]["f1"] for r in ext_s) * 100.0
    fp_ex = sum(1 for r in ext_s if r["first_pass"]["f1"] >= 1.0 - 1e-12)
    fp_imperf = sum(
        1 for r in ext_s if r["first_pass"]["conforms"] and r["first_pass"]["f1"] < 1.0 - 1e-12
    )
    fp_gap = (fp_imperf / fp_val * 100.0) if fp_val > 0 else float("nan")

    mat_val = sum(1 for r in ext_s if r["materialized"]["conforms"])
    mat_f1 = statistics.mean(r["materialized"]["f1"] for r in ext_s) * 100.0

    pred_docs: dict[str, dict[str, Any] | None] = {}
    conforms_map: dict[str, bool] = {}
    mat_docs: dict[str, dict[str, Any] | None] = {}
    mat_conforms_map: dict[str, bool] = {}
    f1_by_id: dict[str, float] = {}
    cset_fp_vals: list[float] = []
    cset_mat_vals: list[float] = []

    for e, r in zip(ext_e, ext_s):
        eid = str(e["entity_id"])
        fp_doc = e["first_pass"].get("jsonld")
        mat_block = e.get("materialized") or {}
        m_doc = mat_block.get("jsonld")
        pred_docs[eid] = fp_doc
        conforms_map[eid] = bool(r["first_pass"]["conforms"])
        mat_docs[eid] = m_doc
        mat_conforms_map[eid] = bool(r["materialized"]["conforms"])
        f1_by_id[eid] = float(r["first_pass"]["f1"])

        gset = ext_gold_cset[eid]
        if r["first_pass"]["truncated"] or not r["first_pass"]["parse_ok"]:
            cset_fp_vals.append(0.0)
        else:
            cset_fp_vals.append(_set_f1(_content_set_triples(fp_doc), gset) * 100.0)
        if not isinstance(m_doc, dict):
            cset_mat_vals.append(0.0)
        else:
            cset_mat_vals.append(_set_f1(_content_set_triples(m_doc), gset) * 100.0)

    kg_res = evaluate_downstream_queries(
        pred_docs, conforms_map, ext_gold, queries=ext_queries, require_conforms=True
    )
    kg_f1 = float(kg_res["macro_f1"]) * 100.0
    kg_fp = int(kg_res["valid_unfaithful_fp_count"])

    mat_kg_res = evaluate_downstream_queries(
        mat_docs, mat_conforms_map, ext_gold, queries=ext_queries, require_conforms=True
    )
    mat_kg_f1 = float(mat_kg_res["macro_f1"]) * 100.0

    hum_f1s = [
        float(fidelity(pred_docs.get(eid), gld)["f1"]) * 100.0
        for eid, gld in hum_ext_gold.items()
        if eid in pred_docs
    ]
    hum_f1 = statistics.mean(hum_f1s) if hum_f1s else 0.0

    mat_hum_f1s = [
        float(fidelity(mat_docs.get(eid), gld)["f1"]) * 100.0
        for eid, gld in hum_ext_gold.items()
        if eid in mat_docs
    ]
    mat_hum_f1 = statistics.mean(mat_hum_f1s) if mat_hum_f1s else 0.0

    wall_min = 0.0
    gpu_name = ""
    cost_path = run_dir / "cost.json"
    if cost_path.exists():
        cdata = json.loads(cost_path.read_text(encoding="utf-8"))
        wall_min = float(cdata.get("wall_seconds", 0.0)) / 60.0
        gpu_name = str(cdata.get("gpu_name", ""))

    return {
        "n": n,
        "val": fp_val / n * 100.0,
        "val_comp": (fp_val_comp / len(fp_comp) * 100.0) if fp_comp else 0.0,
        "n_comp": len(fp_comp),
        "n_val_comp": fp_val_comp,
        "trunc": fp_tr / n * 100.0,
        "prec": fp_p,
        "rec": fp_r,
        "f1": fp_f1,
        "cset_f1": statistics.mean(cset_fp_vals),
        "cset_mat_f1": statistics.mean(cset_mat_vals),
        "mat_val": mat_val / n * 100.0,
        "mat_f1": mat_f1,
        "exact": fp_ex,
        "n_val": fp_val,
        "gap": fp_gap,
        "kg_f1": kg_f1,
        "mat_kg_f1": mat_kg_f1,
        "kg_fp": kg_fp,
        "hum_ext_f1": hum_f1,
        "mat_hum_ext_f1": mat_hum_f1,
        "wall_min": wall_min,
        "gpu_name": gpu_name,
        "f1_by_id": f1_by_id,
    }


def _load_self_refine(
    run_dir: Path,
    *,
    ext_gold: dict[str, dict[str, Any]],
    ext_gold_cset: dict[str, set[tuple[str, str]]],
    ext_queries: list[Any],
    hum_ext_gold: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute complete offline metrics for SELF_REFINE_1T from entities.jsonl."""
    sr_sum = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    rows = read_jsonl(run_dir / "entities.jsonl")
    assert len(rows) == 2282, f"Expected 2282 SELF_REFINE_1T rows, got {len(rows)}"

    n = len(rows)
    n_val = sum(1 for r in rows if r.get("pass2_conforms"))
    n_tr = sum(1 for r in rows if r.get("truncated"))
    comp = [r for r in rows if not r.get("truncated") and r.get("parse_ok")]
    n_val_comp = sum(1 for r in comp if r.get("pass2_conforms"))

    ps, rs, f1s, cset_f1s = [], [], [], []
    pred_docs: dict[str, dict[str, Any] | None] = {}
    conforms_map: dict[str, bool] = {}

    for r in rows:
        eid = str(r["entity_id"])
        doc = r.get("jsonld") if (r.get("parse_ok") and not r.get("truncated")) else None
        pred_docs[eid] = doc
        conforms_map[eid] = bool(r.get("pass2_conforms"))
        if doc is None:
            ps.append(0.0)
            rs.append(0.0)
            f1s.append(0.0)
            cset_f1s.append(0.0)
        else:
            fd = fidelity(doc, ext_gold[eid])
            ps.append(float(fd["precision"]) * 100.0)
            rs.append(float(fd["recall"]) * 100.0)
            f1s.append(float(fd["f1"]) * 100.0)
            cset_f1s.append(_set_f1(_content_set_triples(doc), ext_gold_cset[eid]) * 100.0)

    kg_res = evaluate_downstream_queries(
        pred_docs, conforms_map, ext_gold, queries=ext_queries, require_conforms=True
    )
    hum_f1s = [
        float(fidelity(pred_docs.get(eid), gld)["f1"]) * 100.0
        for eid, gld in hum_ext_gold.items()
        if eid in pred_docs
    ]
    return {
        **sr_sum,
        "val": n_val / n * 100.0,
        "val_comp": (n_val_comp / len(comp) * 100.0) if comp else 0.0,
        "trunc": n_tr / n * 100.0,
        "prec": statistics.mean(ps),
        "rec": statistics.mean(rs),
        "f1": statistics.mean(f1s),
        "cset_f1": statistics.mean(cset_f1s),
        "kg_f1": float(kg_res["macro_f1"]) * 100.0,
        "hum_ext_f1": statistics.mean(hum_f1s) if hum_f1s else 0.0,
        "wall_min": float(sr_sum["wall_seconds"]) / 60.0,
    }


def _compute_taxonomy(
    run_dirs: list[Path],
    *,
    stage: str,
    gt_cache: dict[str, Counter[tuple[str, str]]],
    pidx_cache: dict[str, PayloadIndex],
) -> dict[str, int]:
    """Exact 4-way error taxonomy over SHACL-valid outputs (mirrors build_confirmatory_suite.py)."""
    n_val = n_unf = 0
    ec: Counter[str] = Counter()
    tc: Counter[str] = Counter()
    for rd in run_dirs:
        for r in read_jsonl(rd / "entities.jsonl"):
            eid = str(r["entity_id"])
            if eid not in gt_cache:
                continue
            blk = r.get(stage) or {}
            if not blk.get("conforms"):
                continue
            n_val += 1
            pt = canonical_triples(blk.get("jsonld"))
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
    return {
        "valid_entities": n_val,
        "unfaithful_entities": n_unf,
        "omission_entities": ec["omission_entities"],
        "omitted_triples": tc["omitted_property"],
        "format_entities": ec["value_or_format_mismatch_entities"],
        "format_triples": tc["same_path_value_mismatch"],
        "role_entities": ec["grounded_role_misassignment_entities"],
        "role_triples": tc["grounded_role_misassignment"],
        "fabrication_entities": ec["ungrounded_fabrication_entities"],
        "fabrication_triples": tc["ungrounded_fabrication"],
    }


def _agg_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"seeds": len(runs)}
    for k in (
        "val",
        "val_comp",
        "trunc",
        "prec",
        "rec",
        "f1",
        "cset_f1",
        "cset_mat_f1",
        "mat_val",
        "mat_f1",
        "gap",
        "kg_f1",
        "mat_kg_f1",
        "kg_fp",
        "hum_ext_f1",
        "mat_hum_ext_f1",
        "wall_min",
    ):
        xs = [float(r[k]) for r in runs if not math.isnan(float(r[k]))]
        m, sd = _mean_sd(xs) if xs else (float("nan"), 0.0)
        out[k] = {"mean": round(m, 4), "sd": round(sd, 4)}
    out["total_comp"] = sum(int(r["n_comp"]) for r in runs)
    out["total_val_comp"] = sum(int(r["n_val_comp"]) for r in runs)
    out["total_exact"] = sum(int(r["exact"]) for r in runs)
    out["total_val"] = sum(int(r["n_val"]) for r in runs)
    return out


def _paired_contrast(
    runs_a: dict[int, dict[str, Any]],
    runs_b: dict[int, dict[str, Any]],
    seeds: list[int],
    *,
    one_sided: bool,
    boot_seed: int,
    ni_margin: float | None = None,
) -> dict[str, Any]:
    diffs = [runs_a[s]["f1"] - runs_b[s]["f1"] for s in seeds]
    m, sd = _mean_sd(diffs)
    n_pos = sum(1 for d in diffs if d > 0)
    se = sd / math.sqrt(len(diffs))
    df = len(diffs) - 1
    tc = _t_crit_95(df)
    p_sf = _exact_signflip_p(diffs, one_sided=one_sided)

    eids = sorted(runs_a[seeds[0]]["f1_by_id"].keys())
    per_seed_diffs = {
        s: [(runs_a[s]["f1_by_id"][eid] - runs_b[s]["f1_by_id"][eid]) * 100.0 for eid in eids]
        for s in seeds
    }
    hb = hierarchical_bootstrap(per_seed_diffs, n_resamples=2000, seed=boot_seed)
    res: dict[str, Any] = {
        "n_seeds": len(seeds),
        "diff_pts": round(m, 4),
        "sd_pts": round(sd, 4),
        "n_pos": n_pos,
        "t_ci_lo": round(m - tc * se, 4),
        "t_ci_hi": round(m + tc * se, 4),
        "hb_ci_lo": round(float(hb["ci_low"]), 4),
        "hb_ci_hi": round(float(hb["ci_high"]), 4),
        "exact_sf_p": round(p_sf, 6),
    }
    if ni_margin is not None and se > 0:
        t_ni = (m - (-ni_margin)) / se
        p_ni_t = float(1.0 - student_t.cdf(t_ni, df=df))
        res["ni_margin_pts"] = ni_margin
        res["ni_t_p"] = round(p_ni_t, 4)
        res["ni_pass_t"] = bool((m - tc * se) > -ni_margin)
        res["ni_pass_hb"] = bool(float(hb["ci_low"]) > -ni_margin)
    return res


def _macro_name(key: str) -> str:
    words = key.split("_")
    digits = {
        "0": "Zero",
        "1": "One",
        "2": "Two",
        "3": "Three",
        "4": "Four",
        "5": "Five",
        "6": "Six",
        "7": "Seven",
        "8": "Eight",
        "9": "Nine",
    }
    parts = []
    for w in words:
        w2 = "".join(digits.get(ch, ch) for ch in w)
        if w2:
            parts.append(w2[0].upper() + w2[1:])
    return "ssTtwo" + "".join(parts)


def _plot_fig09(
    phi_s8: dict[str, dict[str, Any]],
    a4_oracle: dict[str, Any],
    cm: dict[str, dict[str, dict[str, Any]]],
    v1_phi: dict[str, dict[str, Any]],
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)

    arms_a = [
        ("A0\n(Free)", phi_s8["A0"]),
        ("A5\n(Placebo)", phi_s8["A5"]),
        ("A1 v1.0\n(Scalar, S=6)", v1_phi["A1"]),
        ("A1 v1.1\n(Lists)", phi_s8["A1_v11"]),
        ("A2\n(Learn)", phi_s8["A2"]),
        ("A6 v1.1\n(Learn+C)", phi_s8["A6_v11"]),
        ("A4_ORACLE\n(Free gold)", a4_oracle),
    ]
    x = np.arange(len(arms_a))
    w = 0.26
    p_vals = [d["prec"]["mean"] for _, d in arms_a]
    r_vals = [d["rec"]["mean"] for _, d in arms_a]
    f_vals = [d["f1"]["mean"] for _, d in arms_a]
    f_sds = [d["f1"]["sd"] for _, d in arms_a]

    ax1.bar(x - w, p_vals, width=w, color="#4C78A8", alpha=0.88, label="Macro-Precision")
    ax1.bar(x, r_vals, width=w, color="#F58518", alpha=0.88, label="Macro-Recall")
    bars_f = ax1.bar(
        x + w,
        f_vals,
        width=w,
        yerr=f_sds,
        capsize=2.5,
        color="#2E8B57",
        edgecolor="#1A4D2E",
        linewidth=0.7,
        label="Macro-F1 (± SD)",
    )
    for b, fv, sd in zip(bars_f, f_vals, f_sds):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            fv + sd + 1.4,
            f"{fv:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#1A4D2E",
        )
    ax1.axhline(a4_oracle["f1"]["mean"], color="#B22222", linestyle="--", linewidth=1.0, alpha=0.75)
    ax1.text(
        0.08,
        a4_oracle["f1"]["mean"] + 1.8,
        f"Free-Decode Gold Ceiling ({a4_oracle['f1']['mean']:.1f}%, S=6)",
        fontsize=8,
        color="#B22222",
        fontweight="bold",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _ in arms_a], fontsize=7.8)
    ax1.set_ylabel("External Score (%, n = 2,282)")
    ax1.set_ylim(0, 92)
    ax1.set_title("(a) Phi-4-mini Unconfounded Hierarchy (S=8) & Gold Ceiling (S=6)")
    ax1.legend(loc="upper left", frameon=True, fontsize=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    models = [
        ("Phi-4-mini\n(3.8B, S=8*)", "phi4-mini"),
        ("Qwen2.5-3B\n(3.0B, S=3)", "qwen25-3b"),
        ("SmolLM2-1.7B\n(1.7B, S=3)", "smollm2-1.7b"),
    ]
    xm = np.arange(len(models))
    wm = 0.19
    series = [
        ("A1 v1.0 (scalar)", "A1_v10", "#A6CEE3"),
        ("A1 v1.1 (lists)", "A1_v11", "#1F78B4"),
        ("A2 (Learn)", "A2", "#FF9E4A"),
        ("A6 v1.1 (Learn+Constr.)", "A6_v11", "#2E8B57"),
    ]
    for idx, (slabel, skey, scol) in enumerate(series):
        offs = (idx - 1.5) * wm
        ys = [cm[mkey][skey]["f1"]["mean"] for _, mkey in models]
        es = [cm[mkey][skey]["f1"]["sd"] for _, mkey in models]
        bars = ax2.bar(xm + offs, ys, width=wm, yerr=es, capsize=2.5, color=scol, label=slabel)
        for b, yv, sd in zip(bars, ys, es):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                yv + sd + 1.2,
                f"{yv:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if skey == "A6_v11" else "normal",
            )
    ax2.set_xticks(xm)
    ax2.set_xticklabels([mlbl for mlbl, _ in models], fontsize=8.5)
    ax2.set_ylabel("First-Pass External Macro-F1 (%)")
    ax2.set_ylim(0, 70)
    ax2.set_title("(b) Cross-Model v1.1 Unconfounded Replication (3 SLM Families)")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    GEN_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(GEN_FIG / "fig09_tier2_unconfounded.pdf", bbox_inches="tight")
    fig.savefig(GEN_FIG / "fig09_tier2_unconfounded.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("Loading gold references (external n=2,282 and human external n=69)...", flush=True)
    stream_gold = read_jsonl(DATA / "stream_gold.jsonl")
    stream_recs = read_jsonl(DATA / "stream_records.jsonl")
    src_by_id = {str(r["entity_id"]): str(r["source"]) for r in stream_recs}
    rec_by_id = {str(r["entity_id"]): r["payload"] for r in stream_recs}
    ext_gold = {
        str(g["entity_id"]): g["jsonld"]
        for g in stream_gold
        if src_by_id.get(str(g["entity_id"])) != "wdc"
    }
    assert len(ext_gold) == 2282
    ext_gold_cset = {eid: _content_set_triples(g) for eid, g in ext_gold.items()}
    ext_gold_ct = {eid: canonical_triples(g) for eid, g in ext_gold.items()}
    pidx_cache = {eid: PayloadIndex(rec_by_id[eid]) for eid in ext_gold}

    # Quantify @type share in external gold
    tot_gold_triples = sum(sum(c.values()) for c in ext_gold_ct.values())
    type_gold_triples = sum(
        v
        for c in ext_gold_ct.values()
        for (p, _), v in c.items()
        if p == "@type" or p.endswith(".@type")
    )
    type_share_pct = type_gold_triples / tot_gold_triples * 100.0

    ext_queries = build_query_workload(ext_gold)
    assert len(ext_queries) == 27

    hum_all = read_jsonl(DATA / "gold_human.jsonl")
    hum_ext_gold = {
        str(h["entity_id"]): h["jsonld"]
        for h in hum_all
        if str(h["entity_id"]) in ext_gold
    }

    def _load(p: Path) -> dict[str, Any]:
        return _load_ext_run(
            p,
            ext_gold=ext_gold,
            ext_gold_cset=ext_gold_cset,
            ext_queries=ext_queries,
            hum_ext_gold=hum_ext_gold,
        )

    # 1. Phi-4-mini core arms (v1.0 S=6 + v2 S=8 & A4_ORACLE)
    phi_runs: dict[str, dict[int, dict[str, Any]]] = {
        k: {}
        for k in (
            "A0",
            "A1_v10",
            "A1_v11",
            "A2",
            "A2G",
            "A3",
            "A4_v10",
            "A4_ORACLE",
            "A5",
            "A6_v10",
            "A6_v11",
        )
    }
    for s in SEEDS_6:
        phi_runs["A0"][s] = _load(V1 / "phi4-mini" / "A0" / f"seed_{s}")
        phi_runs["A1_v10"][s] = _load(V1 / "phi4-mini" / "A1" / f"seed_{s}")
        phi_runs["A1_v11"][s] = _load(V2 / "phi4-mini" / "A1" / f"seed_{s}")
        phi_runs["A2"][s] = _load(V1 / "phi4-mini" / "A2" / f"seed_{s}")
        phi_runs["A2G"][s] = _load(V1 / "phi4-mini" / "A2G" / f"seed_{s}")
        phi_runs["A3"][s] = _load(V1 / "phi4-mini" / "A3" / f"seed_{s}")
        phi_runs["A4_v10"][s] = _load(V1 / "phi4-mini" / "A4" / f"seed_{s}")
        phi_runs["A4_ORACLE"][s] = _load(V2 / "phi4-mini" / "A4_ORACLE" / f"seed_{s}")
        phi_runs["A5"][s] = _load(V1 / "phi4-mini" / "A5" / f"seed_{s}")
        phi_runs["A6_v10"][s] = _load(V1 / "phi4-mini" / "A6" / f"seed_{s}")
        phi_runs["A6_v11"][s] = _load(V2 / "phi4-mini" / "A6" / f"seed_{s}")

    for s in (73, 89):
        phi_runs["A0"][s] = _load(V2 / "phi4-mini" / "A0" / f"seed_{s}")
        phi_runs["A1_v11"][s] = _load(V2 / "phi4-mini" / "A1" / f"seed_{s}")
        phi_runs["A2"][s] = _load(V2 / "phi4-mini" / "A2" / f"seed_{s}")
        phi_runs["A2G"][s] = _load(V2 / "phi4-mini" / "A2G" / f"seed_{s}")
        phi_runs["A5"][s] = _load(V2 / "phi4-mini" / "A5" / f"seed_{s}")
        phi_runs["A6_v11"][s] = _load(V2 / "phi4-mini" / "A6" / f"seed_{s}")

    phi_s8 = {
        k: _agg_runs([phi_runs[k][s] for s in SEEDS_8])
        for k in ("A0", "A1_v11", "A2", "A2G", "A5", "A6_v11")
    }
    phi_s6 = {
        k: _agg_runs([phi_runs[k][s] for s in SEEDS_6])
        for k in ("A1_v10", "A1_v11", "A2", "A3", "A4_v10", "A4_ORACLE", "A6_v10", "A6_v11")
    }

    # Diagnostics
    a0_640 = _load(V2 / "phi4-mini" / "A0_DIAG640" / "seed_11")
    sr_1t = _load_self_refine(
        V2 / "phi4-mini" / "SELF_REFINE_1T" / "seed_11",
        ext_gold=ext_gold,
        ext_gold_cset=ext_gold_cset,
        ext_queries=ext_queries,
        hum_ext_gold=hum_ext_gold,
    )

    # 2. Cross-model v1.1 replication
    cm_agg: dict[str, dict[str, dict[str, Any]]] = {
        "phi4-mini": {
            "A0": phi_s8["A0"],
            "A1_v10": phi_s6["A1_v10"],
            "A1_v11": phi_s8["A1_v11"],
            "A2": phi_s8["A2"],
            "A5": phi_s8["A5"],
            "A6_v11": phi_s8["A6_v11"],
        }
    }
    for m in ("qwen25-3b", "smollm2-1.7b"):
        cm_agg[m] = {
            "A0": _agg_runs([_load(V1 / m / "A0" / f"seed_{s}") for s in SEEDS_3]),
            "A1_v10": _agg_runs([_load(V1 / m / "A1" / f"seed_{s}") for s in SEEDS_3]),
            "A1_v11": _agg_runs([_load(V2 / m / "A1" / f"seed_{s}") for s in SEEDS_3]),
            "A2": _agg_runs([_load(V1 / m / "A2" / f"seed_{s}") for s in SEEDS_3]),
            "A5": _agg_runs([_load(V1 / m / "A5" / f"seed_{s}") for s in SEEDS_3]),
            "A6_v11": _agg_runs([_load(V2 / m / "A6" / f"seed_{s}") for s in SEEDS_3]),
        }

    # 3. Exact S=8 and S=6 paired contrasts + TRUE step-down Holm-Bonferroni!
    contrasts_s8 = {
        "h2a_a1v11_vs_a0": _paired_contrast(
            phi_runs["A1_v11"], phi_runs["A0"], SEEDS_8, one_sided=False, boot_seed=101
        ),
        "h3a_a2_vs_a0": _paired_contrast(
            phi_runs["A2"], phi_runs["A0"], SEEDS_8, one_sided=True, boot_seed=102
        ),
        "h3b_a2_vs_a5": _paired_contrast(
            phi_runs["A2"], phi_runs["A5"], SEEDS_8, one_sided=True, boot_seed=103
        ),
        "a2_vs_a1v11": _paired_contrast(
            phi_runs["A2"], phi_runs["A1_v11"], SEEDS_8, one_sided=False, boot_seed=104
        ),
        "a6v11_vs_a1v11": _paired_contrast(
            phi_runs["A6_v11"], phi_runs["A1_v11"], SEEDS_8, one_sided=False, boot_seed=105
        ),
        "a6v11_vs_a2": _paired_contrast(
            phi_runs["A6_v11"], phi_runs["A2"], SEEDS_8, one_sided=False, boot_seed=106
        ),
        "h4_a2_vs_a2g": _paired_contrast(
            phi_runs["A2"],
            phi_runs["A2G"],
            SEEDS_8,
            one_sided=False,
            boot_seed=107,
            ni_margin=2.0,
        ),
    }

    # True step-down Holm across the full 7-contrast S=8 family
    holm7_p_in = {
        k: (v["ni_t_p"] if k == "h4_a2_vs_a2g" else v["exact_sf_p"])
        for k, v in contrasts_s8.items()
    }
    holm7 = holm_bonferroni(holm7_p_in, alpha=0.05)
    for k, v in contrasts_s8.items():
        v["holm7_sf_p"] = round(float(holm7[k]["adjusted_p"]), 6)
        v["holm7_reject"] = bool(holm7[k]["reject"])

    # Also compute the 4-test pre-specified verification family (H3a, H3b, H4 at S=8 + locked H3c p_NI=0.1448)
    holm4_prespec = holm_bonferroni(
        {
            "h3a_a2_vs_a0": contrasts_s8["h3a_a2_vs_a0"]["exact_sf_p"],
            "h3b_a2_vs_a5": contrasts_s8["h3b_a2_vs_a5"]["exact_sf_p"],
            "h3c_locked_s6": 0.1448,
            "h4_a2_vs_a2g": contrasts_s8["h4_a2_vs_a2g"]["ni_t_p"],
        },
        alpha=0.05,
    )
    contrasts_s8["h3a_a2_vs_a0"]["holm4_prespec_p"] = round(
        float(holm4_prespec["h3a_a2_vs_a0"]["adjusted_p"]), 6
    )
    contrasts_s8["h3b_a2_vs_a5"]["holm4_prespec_p"] = round(
        float(holm4_prespec["h3b_a2_vs_a5"]["adjusted_p"]), 6
    )

    contrasts_s6 = {
        "a4o_vs_a6v11": _paired_contrast(
            phi_runs["A4_ORACLE"], phi_runs["A6_v11"], SEEDS_6, one_sided=False, boot_seed=201
        ),
        "a4o_vs_a2": _paired_contrast(
            phi_runs["A4_ORACLE"], phi_runs["A2"], SEEDS_6, one_sided=False, boot_seed=204
        ),
        "a4o_vs_a1v11": _paired_contrast(
            phi_runs["A4_ORACLE"], phi_runs["A1_v11"], SEEDS_6, one_sided=False, boot_seed=202
        ),
        "a6v11_vs_a3": _paired_contrast(
            phi_runs["A6_v11"], phi_runs["A3"], SEEDS_6, one_sided=False, boot_seed=203
        ),
    }

    # 4. Total v1.1 complete-output soundness audit + unique-entity Wilson LB
    v11_run_blocks = [
        phi_s8["A1_v11"],
        phi_s8["A6_v11"],
        cm_agg["qwen25-3b"]["A1_v11"],
        cm_agg["qwen25-3b"]["A6_v11"],
        cm_agg["smollm2-1.7b"]["A1_v11"],
        cm_agg["smollm2-1.7b"]["A6_v11"],
    ]
    v11_total_comp = sum(b["total_comp"] for b in v11_run_blocks)
    v11_total_val_comp = sum(b["total_val_comp"] for b in v11_run_blocks)
    v11_total_exact = sum(b["total_exact"] for b in v11_run_blocks)
    v11_n_runs = sum(b["seeds"] for b in v11_run_blocks)  # 28 runs
    v11_uniq_n = round(v11_total_comp / v11_n_runs)
    v11_w_uniq = wilson_interval(v11_uniq_n, v11_uniq_n, alpha=0.05)
    assert v11_total_comp == v11_total_val_comp, "Soundness violation detected in v1.1!"

    # Strict paired S=6 ceiling ratios/diffs (A6_v11 S=6 vs A4_ORACLE S=6; A2 S=6 vs A4_ORACLE S=6)
    a6_s6 = phi_s6["A6_v11"]
    a4o_s6 = phi_s6["A4_ORACLE"]
    a2_s6 = phi_s6["A2"]
    ceiling_capture_a6_s6_pct = a6_s6["f1"]["mean"] / a4o_s6["f1"]["mean"] * 100.0
    ceiling_capture_a2_s6_pct = a2_s6["f1"]["mean"] / a4o_s6["f1"]["mean"] * 100.0

    # 5. v1.1 4-way error taxonomy (Phi-4-mini S=6 = 13,692 entity-seeds, comparable to Table 10)
    print("Computing v1.1 4-way error taxonomy (S=6 pooled)...", flush=True)
    tax_v11 = {
        "A1_v11": _compute_taxonomy(
            [V2 / "phi4-mini" / "A1" / f"seed_{s}" for s in SEEDS_6],
            stage="first_pass",
            gt_cache=ext_gold_ct,
            pidx_cache=pidx_cache,
        ),
        "A6_v11": _compute_taxonomy(
            [V2 / "phi4-mini" / "A6" / f"seed_{s}" for s in SEEDS_6],
            stage="first_pass",
            gt_cache=ext_gold_ct,
            pidx_cache=pidx_cache,
        ),
        "A4_ORACLE": _compute_taxonomy(
            [V2 / "phi4-mini" / "A4_ORACLE" / f"seed_{s}" for s in SEEDS_6],
            stage="first_pass",
            gt_cache=ext_gold_ct,
            pidx_cache=pidx_cache,
        ),
        "A0_640_mat_s11": _compute_taxonomy(
            [V2 / "phi4-mini" / "A0_DIAG640" / "seed_11"],
            stage="materialized",
            gt_cache=ext_gold_ct,
            pidx_cache=pidx_cache,
        ),
    }

    # Spearman rank correlation between standard F1 and content-only RDF-set F1 across 8 Phi-4-mini rows
    sens_rows = [
        ("A0", phi_s8["A0"], False),
        ("A5", phi_s8["A5"], False),
        ("A1_v11", phi_s8["A1_v11"], False),
        ("A2", phi_s8["A2"], False),
        ("A2G", phi_s8["A2G"], False),
        ("A6_v11", phi_s8["A6_v11"], False),
        ("A4_ORACLE", phi_s6["A4_ORACLE"], True),
    ]
    std_vec = [d["f1"]["mean"] for _, d, _ in sens_rows] + [a0_640["mat_f1"]]
    cset_vec = [d["cset_f1"]["mean"] for _, d, _ in sens_rows] + [a0_640["cset_mat_f1"]]
    cset_rho, _ = spearmanr(std_vec, cset_vec)

    # Record per-seed hardware provenance for S=8 seeds 73, 89 and A4_ORACLE
    hw_audit = {
        "seeds_73_89": {
            a: {str(s): phi_runs[a][s]["gpu_name"] for s in (73, 89)}
            for a in ("A0", "A1_v11", "A2", "A2G", "A5", "A6_v11")
        },
        "a4_oracle": {str(s): phi_runs["A4_ORACLE"][s]["gpu_name"] for s in SEEDS_6},
    }

    # 6. Save results_summary/confirmatory_v2/
    OUT_SUM.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "study_id": "confirmatory_v2",
        "n_external_per_seed": 2282,
        "n_human_external": len(hum_ext_gold),
        "gold_at_type_share_pct": round(type_share_pct, 2),
        "v11_soundness_audit": {
            "total_complete_outputs": v11_total_comp,
            "total_valid_complete": v11_total_val_comp,
            "soundness_violations": v11_total_comp - v11_total_val_comp,
            "exact_matches_total": v11_total_exact,
            "n_v11_runs": v11_n_runs,
            "unique_entity_mean_complete": v11_uniq_n,
            "unique_entity_wilson_lb_pct": round(v11_w_uniq["ci_low"] * 100.0, 2),
        },
        "phi4_mini_s8": phi_s8,
        "phi4_mini_s6_oracle_and_v10": phi_s6,
        "cross_model_v11": cm_agg,
        "contrasts_s8": contrasts_s8,
        "contrasts_s6": contrasts_s6,
        "holm7_s8": holm7,
        "holm4_prespec": holm4_prespec,
        "ceiling_capture_a6v11_s6_pct": round(ceiling_capture_a6_s6_pct, 1),
        "ceiling_capture_a2_s6_pct": round(ceiling_capture_a2_s6_pct, 1),
        "content_set_f1_spearman_rho": round(float(cset_rho), 4),
        "taxonomy_v11_s6": tax_v11,
        "hardware_provenance": hw_audit,
        "diagnostics": {
            "a0_max_tokens_640_seed11": {k: v for k, v in a0_640.items() if k != "f1_by_id"},
            "self_refine_1t_seed11": sr_1t,
        },
    }
    _write(OUT_SUM / "tier2_summary.json", json.dumps(summary_payload, indent=2) + "\n")

    # CSVs
    _write_csv(
        OUT_SUM / "s8_core_phi4_mini.csv",
        [
            "arm",
            "seeds",
            "valid_pct",
            "valid_sd",
            "mat_valid_pct",
            "valid_comp_pct",
            "trunc_pct",
            "prec_pct",
            "rec_pct",
            "macro_f1_pct",
            "macro_f1_sd",
            "cset_f1_pct",
            "mat_f1_pct",
            "gap_valid_pct",
            "kg_f1_pct",
            "mat_kg_f1_pct",
            "human_ext_f1_pct",
            "human_ext_f1_sd",
        ],
        [
            [
                a,
                d["seeds"],
                f"{d['val']['mean']:.2f}",
                f"{d['val']['sd']:.2f}",
                f"{d['mat_val']['mean']:.2f}",
                f"{d['val_comp']['mean']:.2f}",
                f"{d['trunc']['mean']:.2f}",
                f"{d['prec']['mean']:.2f}",
                f"{d['rec']['mean']:.2f}",
                f"{d['f1']['mean']:.2f}",
                f"{d['f1']['sd']:.2f}",
                f"{d['cset_f1']['mean']:.2f}",
                f"{d['mat_f1']['mean']:.2f}",
                f"{d['gap']['mean']:.2f}",
                f"{d['kg_f1']['mean']:.2f}",
                f"{d['mat_kg_f1']['mean']:.2f}",
                f"{d['hum_ext_f1']['mean']:.2f}",
                f"{d['hum_ext_f1']['sd']:.2f}",
            ]
            for a, d, _ in sens_rows
        ],
    )
    _write_csv(
        OUT_SUM / "cross_model_v11.csv",
        [
            "model",
            "arm",
            "seeds",
            "valid_pct",
            "valid_comp_pct",
            "prec_pct",
            "rec_pct",
            "macro_f1_pct",
            "macro_f1_sd",
            "exact_total",
            "kg_f1_pct",
        ],
        [
            [
                m,
                a,
                cm_agg[m][a]["seeds"],
                f"{cm_agg[m][a]['val']['mean']:.2f}",
                f"{cm_agg[m][a]['val_comp']['mean']:.2f}",
                f"{cm_agg[m][a]['prec']['mean']:.2f}",
                f"{cm_agg[m][a]['rec']['mean']:.2f}",
                f"{cm_agg[m][a]['f1']['mean']:.2f}",
                f"{cm_agg[m][a]['f1']['sd']:.2f}",
                cm_agg[m][a]["total_exact"],
                f"{cm_agg[m][a]['kg_f1']['mean']:.2f}",
            ]
            for m in ("phi4-mini", "qwen25-3b", "smollm2-1.7b")
            for a in ("A0", "A1_v10", "A1_v11", "A2", "A5", "A6_v11")
        ],
    )
    _write_csv(
        OUT_SUM / "a4_oracle_phi4_mini.csv",
        [
            "seed",
            "gpu",
            "valid_pct",
            "valid_comp_pct",
            "trunc_pct",
            "prec_pct",
            "rec_pct",
            "macro_f1_pct",
            "cset_f1_pct",
            "mat_f1_pct",
            "exact",
            "gap_valid_pct",
            "kg_f1_pct",
            "mat_kg_f1_pct",
            "human_ext_f1_pct",
        ],
        [
            [
                s,
                phi_runs["A4_ORACLE"][s]["gpu_name"],
                f"{phi_runs['A4_ORACLE'][s]['val']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['val_comp']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['trunc']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['prec']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['rec']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['f1']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['cset_f1']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['mat_f1']:.2f}",
                phi_runs["A4_ORACLE"][s]["exact"],
                f"{phi_runs['A4_ORACLE'][s]['gap']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['kg_f1']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['mat_kg_f1']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['hum_ext_f1']:.2f}",
            ]
            for s in SEEDS_6
        ],
    )
    _write_csv(
        OUT_SUM / "sensitivity_v11.csv",
        ["arm", "seeds", "std_f1_pct", "content_set_f1_pct", "mat_valid_pct", "fp_kg_f1_pct", "mat_kg_f1_pct"],
        [
            [
                a,
                d["seeds"],
                f"{d['f1']['mean']:.2f}",
                f"{d['cset_f1']['mean']:.2f}",
                f"{d['mat_val']['mean']:.2f}",
                f"{d['kg_f1']['mean']:.2f}",
                f"{d['mat_kg_f1']['mean']:.2f}",
            ]
            for a, d, _ in sens_rows
        ]
        + [
            [
                "A0_640_fp",
                1,
                f"{a0_640['f1']:.2f}",
                f"{a0_640['cset_f1']:.2f}",
                f"{a0_640['mat_val']:.2f}",
                f"{a0_640['kg_f1']:.2f}",
                f"{a0_640['mat_kg_f1']:.2f}",
            ],
            [
                "A0_640_mat",
                1,
                f"{a0_640['mat_f1']:.2f}",
                f"{a0_640['cset_mat_f1']:.2f}",
                f"{a0_640['mat_val']:.2f}",
                f"{a0_640['kg_f1']:.2f}",
                f"{a0_640['mat_kg_f1']:.2f}",
            ],
        ],
    )

    readme_v2 = f"""# Aggregated Post-Lock Tier-2 Validation Suite (`results_summary/confirmatory_v2/`)

This folder archives the reproducible post-`v1.0` validation suite (49 runs, `$0` API cost, strictly outside the 22 frozen files in `prereg/lock.json`), plus zero-GPU offline sensitivity analyses:

1. **Compiler `v1.1` list-enabled re-runs (`A1_v1.1`, `A6_v1.1` across 3 SLM families):** `{v11_total_val_comp:,}/{v11_total_comp:,}` (`100.00%`, unique-entity Wilson LB `{v11_w_uniq['ci_low']*100:.2f}%` at `n={v11_uniq_n:,}`) complete outputs SHACL-valid (`0` violations), `{v11_total_exact}` exact matches.
2. **Post-hoc `S = 8` power verification on `Phi-4-mini` (adding seeds `73, 89`; true step-down Holm across 7 `S=8` contrasts):**
   - `H3a` (`A2 - A0 = {contrasts_s8['h3a_a2_vs_a0']['diff_pts']:+.2f}` pts, 8/8): exact 1-sided $p = {contrasts_s8['h3a_a2_vs_a0']['exact_sf_p']:.4f}$, Holm-4 $p = {contrasts_s8['h3a_a2_vs_a0']['holm4_prespec_p']:.4f}$, Holm-7 $p = {contrasts_s8['h3a_a2_vs_a0']['holm7_sf_p']:.4f}$.
   - `H3b` (`A2 - A5 = {contrasts_s8['h3b_a2_vs_a5']['diff_pts']:+.2f}` pts, 8/8): exact 1-sided $p = {contrasts_s8['h3b_a2_vs_a5']['exact_sf_p']:.4f}$, Holm-4 $p = {contrasts_s8['h3b_a2_vs_a5']['holm4_prespec_p']:.4f}$, Holm-7 $p = {contrasts_s8['h3b_a2_vs_a5']['holm7_sf_p']:.4f}$.
   - `A2` vs. `A1_v1.1` ties (`{contrasts_s8['a2_vs_a1v11']['diff_pts']:+.2f}` pts, 2-sided $p = {contrasts_s8['a2_vs_a1v11']['exact_sf_p']:.4f}$).
   - `A6_v1.1` (`{phi_s8['A6_v11']['f1']['mean']:.2f}%`) beats BOTH `A1_v1.1` (`{contrasts_s8['a6v11_vs_a1v11']['diff_pts']:+.2f}` pts, 8/8, 2-sided Holm-7 $p = {contrasts_s8['a6v11_vs_a1v11']['holm7_sf_p']:.4f}$) and `A2` (`{contrasts_s8['a6v11_vs_a2']['diff_pts']:+.2f}` pts, 8/8, 2-sided Holm-7 $p = {contrasts_s8['a6v11_vs_a2']['holm7_sf_p']:.4f}$), while `A6_v1.1` vs. `A3` (`+2.50` pts at `S=6`) is non-significant ($p = {contrasts_s6['a6v11_vs_a3']['exact_sf_p']:.3f}$).
   - `H4` (`A2 - A2G = {contrasts_s8['h4_a2_vs_a2g']['diff_pts']:+.2f}` pts, paired-$t$ CI `[{contrasts_s8['h4_a2_vs_a2g']['t_ci_lo']:+.2f}, {contrasts_s8['h4_a2_vs_a2g']['t_ci_hi']:+.2f}]`, 1-sided NI $p_{{NI}} = {contrasts_s8['h4_a2_vs_a2g']['ni_t_p']:.4f}$): remains inconclusive (`A2` degraded on seeds `73, 89`).
3. **Free-decode gold-supervised ceiling `A4_ORACLE` (`Phi-4-mini`, `S = 6`, `NoGate`):** `{a4o_s6['f1']['mean']:.2f} +/- {a4o_s6['f1']['sd']:.2f}%` F1 (`{a4o_s6['val']['mean']:.2f}%` valid, `Gap|Valid = {a4o_s6['gap']['mean']:.2f}%`). On paired `S = 6`, free-decode `A2` (`{a2_s6['f1']['mean']:.2f}%`) captures `{ceiling_capture_a2_s6_pct:.1f}%` and constrained `A6_v1.1` (`{a6_s6['f1']['mean']:.2f}%`) captures `{ceiling_capture_a6_s6_pct:.1f}%` (diff `{contrasts_s6['a4o_vs_a6v11']['diff_pts']:+.2f}` pts).
4. **Pareto finding — `A0_640 + Repair` (`seed_11`):** Raising `A0` to 640 tokens eliminates truncation (`{a0_640['trunc']:.2f}%`) while keeping first-pass validity at `{a0_640['val']:.2f}%` (`{a0_640['f1']:.2f}%` F1), yet applying deterministic `shape_repair` lifts it to `{a0_640['mat_val']:.2f}%` materialized validity, `{a0_640['mat_f1']:.2f}%` materialized F1 (`{a0_640['mat_kg_f1']:.2f}%` mat. KG F1, `{a0_640['mat_hum_ext_f1']:.2f}%` mat. Human F1)—highlighting a recall-vs.-guaranteed-validity frontier.
5. **Construct sensitivity (`sensitivity_v11.csv`):** Removing `@type` (`{type_share_pct:.2f}%` of gold triples) and applying RDF 1.1 set deduplication preserves arm rankings (`Spearman rho = {cset_rho:.4f}`).
"""
    _write(OUT_SUM / "README.md", readme_v2)

    # 7. Auto-generated LaTeX macros (numbers_tier2.tex)
    qwen_vf = cm_agg["qwen25-3b"]["A1_v11"]["val"]["mean"] - cm_agg["qwen25-3b"]["A1_v11"]["f1"]["mean"]
    smol_a6_vf = cm_agg["smollm2-1.7b"]["A6_v11"]["val"]["mean"] - cm_agg["smollm2-1.7b"]["A6_v11"]["f1"]["mean"]

    macros: dict[str, str] = {
        "v11_tot_comp": f"{v11_total_comp:,}",
        "v11_tot_viol": str(v11_total_comp - v11_total_val_comp),
        "v11_tot_exact": str(v11_total_exact),
        "v11_uniq_n": f"{v11_uniq_n:,}",
        "v11_uniq_lb": f"{v11_w_uniq['ci_low'] * 100.0:.2f}",
        "gold_type_pct": f"{type_share_pct:.2f}",
        "cset_rho": f"{float(cset_rho):.4f}",
        # Phi-4-mini S=8 core
        "phi_a0_f1": f"{phi_s8['A0']['f1']['mean']:.2f}",
        "phi_a0_val": f"{phi_s8['A0']['val']['mean']:.2f}",
        "phi_a1_val": f"{phi_s8['A1_v11']['val']['mean']:.2f}",
        "phi_a1_val_sd": f"{phi_s8['A1_v11']['val']['sd']:.2f}",
        "phi_a1_p": f"{phi_s8['A1_v11']['prec']['mean']:.2f}",
        "phi_a1_r": f"{phi_s8['A1_v11']['rec']['mean']:.2f}",
        "phi_a1_f1": f"{phi_s8['A1_v11']['f1']['mean']:.2f}",
        "phi_a1_f1_sd": f"{phi_s8['A1_v11']['f1']['sd']:.2f}",
        "phi_a1_cset": f"{phi_s8['A1_v11']['cset_f1']['mean']:.2f}",
        "phi_a1_kg": f"{phi_s8['A1_v11']['kg_f1']['mean']:.2f}",
        "phi_a1_hum": f"{phi_s8['A1_v11']['hum_ext_f1']['mean']:.2f}",
        "phi_a1_vf_gap": f"{phi_s8['A1_v11']['val']['mean'] - phi_s8['A1_v11']['f1']['mean']:+.2f}",
        # Paired S=6 A1_v1.1 vs A1_v1.0 gain
        "phi_a1_gain_v10": f"{phi_s6['A1_v11']['f1']['mean'] - phi_s6['A1_v10']['f1']['mean']:+.2f}",
        "phi_a2_val": f"{phi_s8['A2']['val']['mean']:.2f}",
        "phi_a2_val_sd": f"{phi_s8['A2']['val']['sd']:.2f}",
        "phi_a2_f1": f"{phi_s8['A2']['f1']['mean']:.2f}",
        "phi_a2_f1_sd": f"{phi_s8['A2']['f1']['sd']:.2f}",
        "phi_a2_cset": f"{phi_s8['A2']['cset_f1']['mean']:.2f}",
        "phi_a2_kg": f"{phi_s8['A2']['kg_f1']['mean']:.2f}",
        "phi_a2_mat_kg": f"{phi_s8['A2']['mat_kg_f1']['mean']:.2f}",
        "phi_a2_hum": f"{phi_s8['A2']['hum_ext_f1']['mean']:.2f}",
        "phi_a2g_f1": f"{phi_s8['A2G']['f1']['mean']:.2f}",
        "phi_a2g_hum": f"{phi_s8['A2G']['hum_ext_f1']['mean']:.2f}",
        "phi_a5_f1": f"{phi_s8['A5']['f1']['mean']:.2f}",
        "phi_a6_val": f"{phi_s8['A6_v11']['val']['mean']:.2f}",
        "phi_a6_val_sd": f"{phi_s8['A6_v11']['val']['sd']:.2f}",
        "phi_a6_p": f"{phi_s8['A6_v11']['prec']['mean']:.2f}",
        "phi_a6_r": f"{phi_s8['A6_v11']['rec']['mean']:.2f}",
        "phi_a6_f1": f"{phi_s8['A6_v11']['f1']['mean']:.2f}",
        "phi_a6_f1_sd": f"{phi_s8['A6_v11']['f1']['sd']:.2f}",
        "phi_a6_cset": f"{phi_s8['A6_v11']['cset_f1']['mean']:.2f}",
        "phi_a6_kg": f"{phi_s8['A6_v11']['kg_f1']['mean']:.2f}",
        "phi_a6_hum": f"{phi_s8['A6_v11']['hum_ext_f1']['mean']:.2f}",
        "phi_a6_s6_f1": f"{a6_s6['f1']['mean']:.2f}",
        "phi_a6_s6_r": f"{a6_s6['rec']['mean']:.2f}",
        # S=8 contrasts (true step-down Holm-7 + prespec Holm-4 + H4 NI p_t)
        "h2a_diff": f"{contrasts_s8['h2a_a1v11_vs_a0']['diff_pts']:+.2f}",
        "h2a_holm": f"{contrasts_s8['h2a_a1v11_vs_a0']['holm7_sf_p']:.4f}",
        "h3a_diff": f"{contrasts_s8['h3a_a2_vs_a0']['diff_pts']:+.2f}",
        "h3a_sf_p": f"{contrasts_s8['h3a_a2_vs_a0']['exact_sf_p']:.4f}",
        "h3a_holm": f"{contrasts_s8['h3a_a2_vs_a0']['holm4_prespec_p']:.4f}",
        "h3a_holm_sev": f"{contrasts_s8['h3a_a2_vs_a0']['holm7_sf_p']:.4f}",
        "h3b_diff": f"{contrasts_s8['h3b_a2_vs_a5']['diff_pts']:+.2f}",
        "h3b_holm": f"{contrasts_s8['h3b_a2_vs_a5']['holm4_prespec_p']:.4f}",
        "h3b_holm_sev": f"{contrasts_s8['h3b_a2_vs_a5']['holm7_sf_p']:.4f}",
        "a2_vs_a1_diff": f"{contrasts_s8['a2_vs_a1v11']['diff_pts']:+.2f}",
        "a2_vs_a1_p": f"{contrasts_s8['a2_vs_a1v11']['exact_sf_p']:.3f}",
        "a6_vs_a1_diff": f"{contrasts_s8['a6v11_vs_a1v11']['diff_pts']:+.2f}",
        "a6_vs_a1_cilo": f"{contrasts_s8['a6v11_vs_a1v11']['t_ci_lo']:+.2f}",
        "a6_vs_a1_cihi": f"{contrasts_s8['a6v11_vs_a1v11']['t_ci_hi']:+.2f}",
        "a6_vs_a1_hb_lo": f"{contrasts_s8['a6v11_vs_a1v11']['hb_ci_lo']:+.2f}",
        "a6_vs_a1_hb_hi": f"{contrasts_s8['a6v11_vs_a1v11']['hb_ci_hi']:+.2f}",
        "a6_vs_a1_sf_p": f"{contrasts_s8['a6v11_vs_a1v11']['exact_sf_p']:.4f}",
        "a6_vs_a1_holm": f"{contrasts_s8['a6v11_vs_a1v11']['holm7_sf_p']:.4f}",
        "a6_vs_a2_diff": f"{contrasts_s8['a6v11_vs_a2']['diff_pts']:+.2f}",
        "a6_vs_a2_cilo": f"{contrasts_s8['a6v11_vs_a2']['t_ci_lo']:+.2f}",
        "a6_vs_a2_cihi": f"{contrasts_s8['a6v11_vs_a2']['t_ci_hi']:+.2f}",
        "a6_vs_a2_holm": f"{contrasts_s8['a6v11_vs_a2']['holm7_sf_p']:.4f}",
        "h4_diff": f"{contrasts_s8['h4_a2_vs_a2g']['diff_pts']:+.2f}",
        "h4_cilo": f"{contrasts_s8['h4_a2_vs_a2g']['t_ci_lo']:+.2f}",
        "h4_cihi": f"{contrasts_s8['h4_a2_vs_a2g']['t_ci_hi']:+.2f}",
        "h4_hb_lo": f"{contrasts_s8['h4_a2_vs_a2g']['hb_ci_lo']:+.2f}",
        "h4_hb_hi": f"{contrasts_s8['h4_a2_vs_a2g']['hb_ci_hi']:+.2f}",
        "h4_ni_p": f"{contrasts_s8['h4_a2_vs_a2g']['ni_t_p']:.3f}",
        # Strictly paired S=6 A4_ORACLE & A3 comparisons
        "a4o_val": f"{a4o_s6['val']['mean']:.2f}",
        "a4o_val_sd": f"{a4o_s6['val']['sd']:.2f}",
        "a4o_p": f"{a4o_s6['prec']['mean']:.2f}",
        "a4o_r": f"{a4o_s6['rec']['mean']:.2f}",
        "a4o_f1": f"{a4o_s6['f1']['mean']:.2f}",
        "a4o_f1_sd": f"{a4o_s6['f1']['sd']:.2f}",
        "a4o_cset": f"{a4o_s6['cset_f1']['mean']:.2f}",
        "a4o_mf1": f"{a4o_s6['mat_f1']['mean']:.2f}",
        "a4o_gap": f"{a4o_s6['gap']['mean']:.2f}",
        "a4o_kg": f"{a4o_s6['kg_f1']['mean']:.2f}",
        "a4o_mat_kg": f"{a4o_s6['mat_kg_f1']['mean']:.2f}",
        "a4o_hum": f"{a4o_s6['hum_ext_f1']['mean']:.2f}",
        "a4o_vs_a6_diff": f"{contrasts_s6['a4o_vs_a6v11']['diff_pts']:+.2f}",
        "a4o_vs_a2_diff": f"{contrasts_s6['a4o_vs_a2']['diff_pts']:+.2f}",
        "a6_vs_a3_diff": f"{contrasts_s6['a6v11_vs_a3']['diff_pts']:+.2f}",
        "a6_vs_a3_p": f"{contrasts_s6['a6v11_vs_a3']['exact_sf_p']:.3f}",
        "a6_ceil_pct": f"{ceiling_capture_a6_s6_pct:.1f}",
        "a2_ceil_pct": f"{ceiling_capture_a2_s6_pct:.1f}",
        "a6_vs_a4o_val_pts": f"{a6_s6['val']['mean'] - a4o_s6['val']['mean']:+.1f}",
        "a6_vs_a4o_p_pts": f"{a6_s6['prec']['mean'] - a4o_s6['prec']['mean']:+.1f}",
        "a4o_vs_a6_r_pts": f"{a4o_s6['rec']['mean'] - a6_s6['rec']['mean']:+.1f}",
        # Cross-model v1.1 (Qwen & SmolLM2)
        "qwen_a1_val": f"{cm_agg['qwen25-3b']['A1_v11']['val']['mean']:.2f}",
        "qwen_a1_f1": f"{cm_agg['qwen25-3b']['A1_v11']['f1']['mean']:.2f}",
        "qwen_a1_vf_gap": f"{qwen_vf:+.2f}",
        "qwen_a1_gain": f"{cm_agg['qwen25-3b']['A1_v11']['f1']['mean'] - cm_agg['qwen25-3b']['A1_v10']['f1']['mean']:+.2f}",
        "qwen_a1_kg": f"{cm_agg['qwen25-3b']['A1_v11']['kg_f1']['mean']:.2f}",
        "qwen_a2_kg": f"{cm_agg['qwen25-3b']['A2']['kg_f1']['mean']:.2f}",
        "qwen_a6_val": f"{cm_agg['qwen25-3b']['A6_v11']['val']['mean']:.2f}",
        "qwen_a6_p": f"{cm_agg['qwen25-3b']['A6_v11']['prec']['mean']:.2f}",
        "qwen_a6_r": f"{cm_agg['qwen25-3b']['A6_v11']['rec']['mean']:.2f}",
        "qwen_a6_f1": f"{cm_agg['qwen25-3b']['A6_v11']['f1']['mean']:.2f}",
        "qwen_a6_kg": f"{cm_agg['qwen25-3b']['A6_v11']['kg_f1']['mean']:.2f}",
        "qwen_a6_vs_a1_kg": f"{cm_agg['qwen25-3b']['A6_v11']['kg_f1']['mean'] - cm_agg['qwen25-3b']['A1_v11']['kg_f1']['mean']:+.1f}",
        "qwen_a6_vs_a2_kg": f"{cm_agg['qwen25-3b']['A6_v11']['kg_f1']['mean'] - cm_agg['qwen25-3b']['A2']['kg_f1']['mean']:+.2f}",
        "smol_a1_val": f"{cm_agg['smollm2-1.7b']['A1_v11']['val']['mean']:.2f}",
        "smol_a1_f1": f"{cm_agg['smollm2-1.7b']['A1_v11']['f1']['mean']:.2f}",
        "smol_a1_gain": f"{cm_agg['smollm2-1.7b']['A1_v11']['f1']['mean'] - cm_agg['smollm2-1.7b']['A1_v10']['f1']['mean']:+.2f}",
        "smol_a1_vf_gap": f"{cm_agg['smollm2-1.7b']['A1_v11']['val']['mean'] - cm_agg['smollm2-1.7b']['A1_v11']['f1']['mean']:+.2f}",
        "smol_a6_vf_gap": f"{smol_a6_vf:+.2f}",
        "smol_a6_val": f"{cm_agg['smollm2-1.7b']['A6_v11']['val']['mean']:.2f}",
        "smol_a6_f1": f"{cm_agg['smollm2-1.7b']['A6_v11']['f1']['mean']:.2f}",
        "smol_a6_f1_sd": f"{cm_agg['smollm2-1.7b']['A6_v11']['f1']['sd']:.2f}",
        "smol_a6_vs_a1": f"{cm_agg['smollm2-1.7b']['A6_v11']['f1']['mean'] - cm_agg['smollm2-1.7b']['A1_v11']['f1']['mean']:+.2f}",
        "smol_a6_vs_a2": f"{cm_agg['smollm2-1.7b']['A6_v11']['f1']['mean'] - cm_agg['smollm2-1.7b']['A2']['f1']['mean']:+.2f}",
        # Diagnostics (complete!)
        "diag_a0_trunc": f"{a0_640['trunc']:.2f}",
        "diag_a0_val": f"{a0_640['val']:.2f}",
        "diag_a0_mval": f"{a0_640['mat_val']:.2f}",
        "diag_a0_f1": f"{a0_640['f1']:.2f}",
        "diag_a0_mf1": f"{a0_640['mat_f1']:.2f}",
        "diag_a0_cset_mat": f"{a0_640['cset_mat_f1']:.2f}",
        "diag_a0_mkg": f"{a0_640['mat_kg_f1']:.2f}",
        "diag_a0_mhum": f"{a0_640['mat_hum_ext_f1']:.2f}",
        "diag_a0_min": f"{a0_640['wall_min']:.1f}",
        "sr_val_pct": f"{sr_1t['val']:.2f}",
        "sr_trunc_pct": f"{sr_1t['trunc']:.2f}",
        "sr_f1_pct": f"{sr_1t['f1']:.2f}",
        "sr_valid_n": str(sr_1t["final_valid"]),
        "sr_pass1_n": str(sr_1t["pass1_valid"]),
        "sr_fixed_n": str(sr_1t["pass2_fixed"]),
        "sr_min": f"{sr_1t['wall_min']:.1f}",
        # v1.1 taxonomy highlights
        "tax_v11_a1_omit": f"{tax_v11['A1_v11']['omitted_triples']:,}",
        "tax_v11_a1_role": f"{tax_v11['A1_v11']['role_triples']:,}",
        "tax_v11_a1_fab": f"{tax_v11['A1_v11']['fabrication_triples']:,}",
        "tax_v11_a6_omit": f"{tax_v11['A6_v11']['omitted_triples']:,}",
        "tax_v11_a6_role": f"{tax_v11['A6_v11']['role_triples']:,}",
        "tax_v11_a6_fab": f"{tax_v11['A6_v11']['fabrication_triples']:,}",
    }
    tex_lines = [
        "% Auto-generated Tier-2 revision macros (scripts/build_tier2_revision_suite.py). DO NOT EDIT."
    ]
    for k, v in sorted(macros.items()):
        tex_lines.append(f"\\newcommand{{\\{_macro_name(k)}}}{{{v}}}")
    _write(GEN / "numbers_tier2.tex", "\n".join(tex_lines) + "\n")

    # 8. Main-article Table 11 (tab15_tier2_s8_v11.tex) — now with Mat. Val, Hum +/- SD, complete SELF_REFINE_1T!
    def _fmt_ms(d: dict[str, float]) -> str:
        return f"{d['mean']:.2f} $\\pm$ {d['sd']:.2f}"

    t15 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Post-lock validation suite (\texttt{confirmatory\_v2}, external $n=2{,}282$/seed, mean $\pm$ SD): list-enabled compiler \texttt{v1.1} (\texttt{A1}, \texttt{A6}), $S=8$ power verification (\texttt{Phi-4-mini}), free-decode gold ceiling (\texttt{A4\_ORACLE}, $S=6$), and \texttt{seed\_11} diagnostics. Best non-oracle multi-seed value per column is \textbf{bolded}.}",
        r"\label{tab:tier2_s8}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccccccc}",
        r"\toprule",
        r"Arm (\texttt{Phi-4-mini}) & $S$ & Valid (\%) & Mat.\ Val & Valid$|$Comp & Trunc.\ & Prec.\ (\%) & Rec.\ (\%) & Macro-F1 (\%) & Mat.\ F1 (\%) & KG F1 (\%) & Hum.\ F1 ($n=69$) \\",
        r"\midrule",
    ]
    rows_t15 = [
        (r"\texttt{A0} (Free, 320 tok)", phi_s8["A0"], False),
        (r"\texttt{A5} (Placebo)", phi_s8["A5"], False),
        (r"\texttt{A1\_v1.1} (Constrain, lists)", phi_s8["A1_v11"], False),
        (r"\texttt{A2} (Learn+LFG)", phi_s8["A2"], False),
        (r"\texttt{A2G} (Learn+GoldG)", phi_s8["A2G"], False),
        (r"\texttt{A6\_v1.1} (Learn+Constr.)", phi_s8["A6_v11"], False),
        (r"\texttt{A4\_ORACLE}$^\ddagger$ (Free gold)", a4o_s6, True),
    ]
    non_o = [d for _, d, is_o in rows_t15 if not is_o]
    bv = max(d["val"]["mean"] for d in non_o)
    bmv = max(d["mat_val"]["mean"] for d in non_o)
    bp = max(d["prec"]["mean"] for d in non_o)
    br = max(d["rec"]["mean"] for d in non_o)
    bf = max(d["f1"]["mean"] for d in non_o)
    bm = max(d["mat_f1"]["mean"] for d in non_o)
    bk = max(d["kg_f1"]["mean"] for d in non_o)
    bh = max(d["hum_ext_f1"]["mean"] for d in non_o)

    def _b(txt: str, cond: bool) -> str:
        return f"\\textbf{{{txt}}}" if cond else txt

    for lbl, d, is_o in rows_t15:
        no = not is_o
        if is_o:
            t15.append(r"\midrule")
        mv_txt = f"{d['mat_val']['mean']:.2f}"
        t15.append(
            f"{lbl} & {d['seeds']} "
            f"& {_b(_fmt_ms(d['val']), no and abs(d['val']['mean'] - bv) < 1e-6)} "
            f"& {_b(mv_txt, no and abs(d['mat_val']['mean'] - bmv) < 1e-6)} "
            f"& {d['val_comp']['mean']:.2f}\\% "
            f"& {d['trunc']['mean']:.2f} "
            f"& {_b(_fmt_ms(d['prec']), no and abs(d['prec']['mean'] - bp) < 1e-6)} "
            f"& {_b(_fmt_ms(d['rec']), no and abs(d['rec']['mean'] - br) < 1e-6)} "
            f"& {_b(_fmt_ms(d['f1']), no and abs(d['f1']['mean'] - bf) < 1e-6)} "
            f"& {_b(_fmt_ms(d['mat_f1']), no and abs(d['mat_f1']['mean'] - bm) < 1e-6)} "
            f"& {_b(_fmt_ms(d['kg_f1']), no and abs(d['kg_f1']['mean'] - bk) < 1e-6)} "
            f"& {_b(_fmt_ms(d['hum_ext_f1']), no and abs(d['hum_ext_f1']['mean'] - bh) < 1e-6)} \\\\"
        )
    t15.extend(
        [
            r"\midrule",
            (
                f"\\texttt{{A0\\_640}} (Diag., 640 tok) & 1 & {a0_640['val']:.2f} & {a0_640['mat_val']:.2f} & {a0_640['val_comp']:.2f}\\% "
                f"& {a0_640['trunc']:.2f} & {a0_640['prec']:.2f} & {a0_640['rec']:.2f} & {a0_640['f1']:.2f} "
                f"& {a0_640['mat_f1']:.2f} & {a0_640['kg_f1']:.2f}$^\\S$ & {a0_640['hum_ext_f1']:.2f}$^\\S$ \\\\"
            ),
            (
                f"\\texttt{{SELF\\_REFINE\\_1T}} (pySHACL, $B=1$) & 1 & {sr_1t['val']:.2f} & -- & {sr_1t['val_comp']:.2f}\\% "
                f"& {sr_1t['trunc']:.2f} & {sr_1t['prec']:.2f} & {sr_1t['rec']:.2f} & {sr_1t['f1']:.2f} "
                f"& -- & {sr_1t['kg_f1']:.2f} & {sr_1t['hum_ext_f1']:.2f} \\\\"
            ),
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            (
                r"\vspace{2pt}\parbox{\textwidth}{\scriptsize $^\ddagger$\texttt{A4\_ORACLE} trains on provider-gold targets with \texttt{NoGate} under \emph{free decoding} (28/28 updates promoted; $\mathrm{Gap}_{\text{valid}}=95.70\%$; excluded from bolding). "
                f"$^\\S$After deterministic grounded repair, \\texttt{{A0\\_640}} materialized outputs reach {a0_640['mat_val']:.2f}\\% validity, {a0_640['mat_f1']:.2f}\\% Macro-F1, {a0_640['mat_kg_f1']:.2f}\\% materialized KG F1, and {a0_640['mat_hum_ext_f1']:.2f}\\% materialized Human F1 (Supplementary Table~\\ref{{tab:tier2_sensitivity}}). "
                f"\\texttt{{SELF\\_REFINE\\_1T}} ran 1 turn of \\texttt{{pySHACL}} feedback at $B=1$, 320-token cap (231.8~min; 3/2,282 pass-1 valid $\\to$ 36/2,282 pass-2 valid; pass-1 truncation prevented $\\approx 50\\%$ of records from reaching \\texttt{{pySHACL}}).}}"
            ),
            r"\end{table}",
            "",
        ]
    )
    _write(GEN_TAB / "tab15_tier2_s8_v11.tex", "\n".join(t15))

    # 9. Cross-model v1.1 replication table (tab16_tier2_cross_model.tex) — fix A1_v1.0 S=6 tag & bold Valid/F1/KG!
    t16 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Unconfounded cross-model replication under compiler \texttt{v1.1} (list-enabled \texttt{A1} and \texttt{A6}) across three SLM families (external $n=2{,}282$/seed, mean $\pm$ SD). Best Valid, Macro-F1, and KG F1 per model are \textbf{bolded}.}",
        r"\label{tab:tier2_cross_model}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Model ($S$) & Arm & Valid (\%) & Valid$|$Comp & Prec.\ (\%) & Rec.\ (\%) & Macro-F1 (\%) & Exact & KG F1 (\%) \\",
        r"\midrule",
    ]
    m_labels = [
        ("Phi-4-mini (3.8B, $S=8$)", "phi4-mini"),
        ("Qwen2.5-3B (3.0B, $S=3$)", "qwen25-3b"),
        ("SmolLM2-1.7B (1.7B, $S=3$)", "smollm2-1.7b"),
    ]
    for mi, (mlbl, mkey) in enumerate(m_labels):
        if mi > 0:
            t16.append(r"\midrule")
        keys_m = ("A0", "A1_v10", "A1_v11", "A2", "A5", "A6_v11")
        best_v_m = max(cm_agg[mkey][k]["val"]["mean"] for k in keys_m)
        best_f_m = max(cm_agg[mkey][k]["f1"]["mean"] for k in keys_m)
        best_k_m = max(cm_agg[mkey][k]["kg_f1"]["mean"] for k in keys_m)
        for ai, (albl, akey) in enumerate(
            [
                (r"\texttt{A0} (Free)", "A0"),
                (
                    r"\texttt{A1\_v1.0}$^\dagger$ (Scalar)"
                    if mkey == "phi4-mini"
                    else r"\texttt{A1\_v1.0} (Scalar)",
                    "A1_v10",
                ),
                (r"\texttt{A1\_v1.1} (Lists)", "A1_v11"),
                (r"\texttt{A2} (Learn)", "A2"),
                (r"\texttt{A5} (Placebo)", "A5"),
                (r"\texttt{A6\_v1.1} (Learn+Constr.)", "A6_v11"),
            ]
        ):
            d = cm_agg[mkey][akey]
            mcol = mlbl if ai == 0 else ""
            val_txt = _b(_fmt_ms(d["val"]), abs(d["val"]["mean"] - best_v_m) < 1e-6)
            f1_txt = _b(_fmt_ms(d["f1"]), abs(d["f1"]["mean"] - best_f_m) < 1e-6)
            kg_txt = _b(_fmt_ms(d["kg_f1"]), abs(d["kg_f1"]["mean"] - best_k_m) < 1e-6)
            t16.append(
                f"{mcol} & {albl} & {val_txt} & {d['val_comp']['mean']:.2f}\\% "
                f"& {d['prec']['mean']:.2f} & {d['rec']['mean']:.2f} & {f1_txt} "
                f"& {d['total_exact']} & {kg_txt} \\\\"
            )
    t16.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{2pt}\parbox{\textwidth}{\scriptsize $^\dagger$On \texttt{Phi-4-mini}, \texttt{A1\_v1.0} (locked scalar decode) was evaluated over $S=6$ seeds; all other \texttt{Phi-4-mini} rows span $S=8$ seeds.}",
            r"\end{table}",
            "",
        ]
    )
    _write(GEN_TAB / "tab16_tier2_cross_model.tex", "\n".join(t16))

    # 10. Supplementary Table S8 (tab17_tier2_sensitivity.tex): Content-Only RDF-Set F1, Mat KG F1, & v1.1 Error Taxonomy
    t17 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Offline construct-validity sensitivity and \texttt{v1.1} error taxonomy on \texttt{Phi-4-mini} (external $n=2{,}282$/seed). \textbf{(a)}~Content-only RDF-1.1 set-deduplicated Macro-F1 (excluding the 24.91\% schema-enforced \texttt{@type} triples and multiset duplicates) and materialized 27-query KG retrieval F1; rank correlation with standard F1 is Spearman $\rho = "
        + f"{cset_rho:.4f}"
        + r"$. \textbf{(b)}~Four-way error taxonomy over SHACL-valid \texttt{v1.1} and \texttt{A4\_ORACLE} outputs (pooled $S=6 = 13{,}692$ entity-seeds, matching Table~\ref{M-tab:error_taxonomy}; plus \texttt{A0\_640} materialized on \texttt{seed\_11}).}",
        r"\label{tab:tier2_sensitivity}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\multicolumn{7}{l}{\textbf{(a) Content-Only RDF-Set Sensitivity and Materialized KG Retrieval (\texttt{Phi-4-mini})}} \\",
        r"\midrule",
        r"Arm & $S$ & Std.\ F1 (\%) & Content-Set F1 (no \texttt{@type}, \%) & Mat.\ Valid (\%) & 1st-Pass KG F1 (\%) & Mat.\ KG F1 (\%) \\",
        r"\midrule",
    ]
    for a, d, _ in sens_rows:
        a_esc = a.replace("_", r"\_")
        t17.append(
            f"\\texttt{{{a_esc}}} & {d['seeds']} & {d['f1']['mean']:.2f} & {d['cset_f1']['mean']:.2f} "
            f"& {d['mat_val']['mean']:.2f} & {d['kg_f1']['mean']:.2f} & {d['mat_kg_f1']['mean']:.2f} \\\\"
        )
    t17.append(
        f"\\texttt{{A0\\_640}} (1st pass / Mat.) & 1 & {a0_640['f1']:.2f} / {a0_640['mat_f1']:.2f} "
        f"& {a0_640['cset_f1']:.2f} / {a0_640['cset_mat_f1']:.2f} "
        f"& {a0_640['mat_val']:.2f} & {a0_640['kg_f1']:.2f} & {a0_640['mat_kg_f1']:.2f} \\\\"
    )
    t17.extend(
        [
            r"\midrule",
            r"\multicolumn{7}{l}{\textbf{(b) Four-Way Error Taxonomy on List-Enabled \texttt{v1.1} and Ceiling Arms (Valid Outputs; e = entities, t = triples)}} \\",
            r"\midrule",
            r"Arm (Stage, Pool) & Valid & Unfaithful & Omission (e / t) & Format/Val.\ (e / t) & Role Misassign.\ (e / t) & Fabrication (e / t) \\",
            r"\midrule",
        ]
    )
    for lbl, tk in [
        (r"\texttt{A1\_v1.1} (1st pass, 13,692)", "A1_v11"),
        (r"\texttt{A6\_v1.1} (1st pass, 13,692)", "A6_v11"),
        (r"\texttt{A4\_ORACLE} (1st pass, 13,692)", "A4_ORACLE"),
        (r"\texttt{A0\_640} (Mat., 2,282)", "A0_640_mat_s11"),
    ]:
        tv = tax_v11[tk]
        t17.append(
            f"{lbl} & {tv['valid_entities']:,} & {tv['unfaithful_entities']:,} "
            f"& {tv['omission_entities']:,} / {tv['omitted_triples']:,} "
            f"& {tv['format_entities']:,} / {tv['format_triples']:,} "
            f"& {tv['role_entities']:,} / {tv['role_triples']:,} "
            f"& {tv['fabrication_entities']:,} / {tv['fabrication_triples']:,} \\\\"
        )
    t17.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    _write(GEN_TAB / "tab17_tier2_sensitivity.tex", "\n".join(t17))

    # 11. Re-plot fig09 with updated labels
    _plot_fig09(phi_s8, a4o_s6, cm_agg, {"A1": phi_s6["A1_v10"]})

    print("\n=== TIER-2 + SENSITIVITY SUITE BUILT SUCCESSFULLY ===")
    print(f"  Gold @type share: {type_share_pct:.2f}% ({type_gold_triples}/{tot_gold_triples})")
    print(f"  v1.1 complete: {v11_total_val_comp:,}/{v11_total_comp:,}, uniq n={v11_uniq_n:,}, Wilson LB={v11_w_uniq['ci_low']*100:.2f}%")
    print(f"  Content-set F1 Spearman rho vs Std F1: {cset_rho:.4f}")
    print(f"  A0_640 Mat: Val={a0_640['mat_val']:.2f}%, F1={a0_640['mat_f1']:.2f}%, CSet={a0_640['cset_mat_f1']:.2f}%, KG={a0_640['mat_kg_f1']:.2f}%, Hum={a0_640['mat_hum_ext_f1']:.2f}%")
    print(f"  SELF_REFINE_1T: Val={sr_1t['val']:.2f}%, Tr={sr_1t['trunc']:.2f}%, F1={sr_1t['f1']:.2f}%, KG={sr_1t['kg_f1']:.2f}%, Hum={sr_1t['hum_ext_f1']:.2f}%")
    print(f"  Holm-7 S=8: H3a={holm7['h3a_a2_vs_a0']['adjusted_p']:.4f}, H3b={holm7['h3b_a2_vs_a5']['adjusted_p']:.4f}, A6vsA1={holm7['a6v11_vs_a1v11']['adjusted_p']:.4f}, A6vsA2={holm7['a6v11_vs_a2']['adjusted_p']:.4f}")
    print(f"  H4 S=8 NI: diff={contrasts_s8['h4_a2_vs_a2g']['diff_pts']:+.2f}, p_NI(t)={contrasts_s8['h4_a2_vs_a2g']['ni_t_p']:.4f}")
    print(f"  A6_v1.1 vs A3 S=6: diff={contrasts_s6['a6v11_vs_a3']['diff_pts']:+.2f}, p={contrasts_s6['a6v11_vs_a3']['exact_sf_p']:.4f}")
    print(f"  Paired S=6 A6_v1.1 ({a6_s6['f1']['mean']:.2f}%) vs A4_ORACLE ({a4o_s6['f1']['mean']:.2f}%): diff={contrasts_s6['a4o_vs_a6v11']['diff_pts']:+.2f}, cap={ceiling_capture_a6_s6_pct:.1f}%")
    print(f"  Paired S=6 A2 ({a2_s6['f1']['mean']:.2f}%) vs A4_ORACLE ({a4o_s6['f1']['mean']:.2f}%): cap={ceiling_capture_a2_s6_pct:.1f}%")
    print(f"  v1.1 taxonomy: A1={tax_v11['A1_v11']}, A6={tax_v11['A6_v11']}")


if __name__ == "__main__":
    main()
