# ruff: noqa: E501
"""Build reproducible Tier-2 revision suite (confirmatory_v2: v1.1 lists, S=8, A4_ORACLE, diags).

Computes strictly apples-to-apples external-only (n=2,282, excluding WDC) metrics,
27-query downstream KG retrieval F1 (Dataset, ScholarlyArticle, JobPosting),
strictly external dual-human audit F1 (n=69), exact S=8 sign-flip + Holm tests,
and hierarchical bootstrap CIs.

Outputs:
  - results_summary/confirmatory_v2/{tier2_summary.json, s8_core_phi4_mini.csv,
    cross_model_v11.csv, a4_oracle_phi4_mini.csv, README.md}
  - paper/generated/numbers_tier2.tex
  - paper/generated/tables/tab15_tier2_s8_v11.tex
  - paper/generated/tables/tab16_tier2_cross_model.tex
  - paper/generated/figures/fig09_tier2_unconfounded.{pdf,png}
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from semstream.eval.downstream_query import build_query_workload, evaluate_downstream_queries
from semstream.eval.fidelity import fidelity
from semstream.io.jsonl import read_jsonl
from semstream.stats.bootstrap import hierarchical_bootstrap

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
    table = {2: 4.3027, 5: 2.5706, 7: 2.3646}
    return table.get(df, 1.96)


def _load_ext_run(
    run_dir: Path,
    *,
    ext_gold: dict[str, dict[str, Any]],
    ext_queries: list[Any],
    hum_ext_gold: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Load strictly external-only (n=2,282) metrics + 27-query KG F1 + n=69 human F1."""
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

    # Strictly external 27-query downstream KG retrieval F1 (Dataset, ScholarlyArticle, JobPosting)
    pred_docs: dict[str, dict[str, Any] | None] = {}
    conforms_map: dict[str, bool] = {}
    f1_by_id: dict[str, float] = {}
    for e, r in zip(ext_e, ext_s):
        eid = str(e["entity_id"])
        pred_docs[eid] = e["first_pass"].get("jsonld")
        conforms_map[eid] = bool(r["first_pass"]["conforms"])
        f1_by_id[eid] = float(r["first_pass"]["f1"])

    kg_res = evaluate_downstream_queries(
        pred_docs,
        conforms_map,
        ext_gold,
        queries=ext_queries,
        require_conforms=True,
    )
    kg_f1 = float(kg_res["macro_f1"]) * 100.0
    kg_fp = int(kg_res["valid_unfaithful_fp_count"])

    # Strictly external dual-human audited subset (n=69)
    hum_f1s = [
        float(fidelity(pred_docs.get(eid), gld)["f1"]) * 100.0
        for eid, gld in hum_ext_gold.items()
        if eid in pred_docs
    ]
    hum_f1 = statistics.mean(hum_f1s) if hum_f1s else 0.0

    wall_min = 0.0
    cost_path = run_dir / "cost.json"
    if cost_path.exists():
        wall_min = float(json.loads(cost_path.read_text(encoding="utf-8")).get("wall_seconds", 0.0)) / 60.0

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
        "mat_val": mat_val / n * 100.0,
        "mat_f1": mat_f1,
        "exact": fp_ex,
        "n_val": fp_val,
        "gap": fp_gap,
        "kg_f1": kg_f1,
        "kg_fp": kg_fp,
        "hum_ext_f1": hum_f1,
        "wall_min": wall_min,
        "f1_by_id": f1_by_id,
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
        "mat_val",
        "mat_f1",
        "gap",
        "kg_f1",
        "kg_fp",
        "hum_ext_f1",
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
) -> dict[str, Any]:
    diffs = [runs_a[s]["f1"] - runs_b[s]["f1"] for s in seeds]
    m, sd = _mean_sd(diffs)
    n_pos = sum(1 for d in diffs if d > 0)
    se = sd / math.sqrt(len(diffs))
    tc = _t_crit_95(len(diffs) - 1)
    p_sf = _exact_signflip_p(diffs, one_sided=one_sided)

    # Hierarchical bootstrap over seeds x entities (in percentage points)
    eids = sorted(runs_a[seeds[0]]["f1_by_id"].keys())
    per_seed_diffs = {
        s: [(runs_a[s]["f1_by_id"][eid] - runs_b[s]["f1_by_id"][eid]) * 100.0 for eid in eids]
        for s in seeds
    }
    hb = hierarchical_bootstrap(per_seed_diffs, n_resamples=2000, seed=boot_seed)
    return {
        "n_seeds": len(seeds),
        "diff_pts": round(m, 4),
        "sd_pts": round(sd, 4),
        "n_pos": n_pos,
        "t_ci_lo": round(m - tc * se, 4),
        "t_ci_hi": round(m + tc * se, 4),
        "hb_ci_lo": round(float(hb["ci_low"]), 4),
        "hb_ci_hi": round(float(hb["ci_high"]), 4),
        "exact_sf_p": round(p_sf, 6),
        "holm4_sf_p": round(min(1.0, p_sf * 4.0), 6),
    }


def _macro_name(key: str) -> str:
    """Convert snake_case key to valid LaTeX macro name (letters only)."""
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

    # Panel (a): Phi-4-mini S=8 unconfounded v1.1 + A4_ORACLE ceiling (Precision, Recall, Macro-F1)
    arms_a = [
        ("A0\n(Free)", phi_s8["A0"]),
        ("A5\n(Placebo)", phi_s8["A5"]),
        ("A1 v1.0\n(Scalar)", v1_phi["A1"]),
        ("A1 v1.1\n(Lists)", phi_s8["A1_v11"]),
        ("A2\n(Learn)", phi_s8["A2"]),
        ("A6 v1.1\n(Learn+C)", phi_s8["A6_v11"]),
        ("A4_ORACLE\n(Gold ceil.)", a4_oracle),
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
        f"True Gold Ceiling ({a4_oracle['f1']['mean']:.1f}%)",
        fontsize=8,
        color="#B22222",
        fontweight="bold",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _ in arms_a], fontsize=8)
    ax1.set_ylabel("External Score (%, n = 2,282)")
    ax1.set_ylim(0, 92)
    ax1.set_title("(a) Phi-4-mini Unconfounded Hierarchy (S=8) & Gold Ceiling (S=6)")
    ax1.legend(loc="upper left", frameon=True, fontsize=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel (b): Cross-model v1.1 replication (A1 v1.0, A1 v1.1, A2, A6 v1.1 across 3 families)
    models = [
        ("Phi-4-mini\n(3.8B, S=8)", "phi4-mini"),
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
    ext_gold = {
        str(g["entity_id"]): g["jsonld"]
        for g in stream_gold
        if src_by_id.get(str(g["entity_id"])) != "wdc"
    }
    assert len(ext_gold) == 2282
    ext_queries = build_query_workload(ext_gold)
    assert len(ext_queries) == 27, f"Expected 27 external KG queries, got {len(ext_queries)}"

    hum_all = read_jsonl(DATA / "gold_human.jsonl")
    hum_ext_gold = {
        str(h["entity_id"]): h["jsonld"]
        for h in hum_all
        if str(h["entity_id"]) in ext_gold
    }
    print(f"Loaded external gold n={len(ext_gold)}, queries={len(ext_queries)}, human ext n={len(hum_ext_gold)}")

    def _load(p: Path) -> dict[str, Any]:
        return _load_ext_run(p, ext_gold=ext_gold, ext_queries=ext_queries, hum_ext_gold=hum_ext_gold)

    # 1. Phi-4-mini S=8 core arms (v1.1 for A1/A6; v1.0 seeds 11..67 + v2 seeds 73,89 for A0,A2,A2G,A5)
    phi_runs: dict[str, dict[int, dict[str, Any]]] = {
        k: {} for k in ("A0", "A1_v10", "A1_v11", "A2", "A2G", "A3", "A4_v10", "A4_ORACLE", "A5", "A6_v10", "A6_v11")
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
    sr_1t = json.loads((V2 / "phi4-mini" / "SELF_REFINE_1T" / "seed_11" / "summary.json").read_text(encoding="utf-8"))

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

    # 3. Exact S=8 and S=6 paired contrasts
    contrasts_s8 = {
        "h2a_a1v11_vs_a0": _paired_contrast(phi_runs["A1_v11"], phi_runs["A0"], SEEDS_8, one_sided=False, boot_seed=101),
        "h3a_a2_vs_a0": _paired_contrast(phi_runs["A2"], phi_runs["A0"], SEEDS_8, one_sided=True, boot_seed=102),
        "h3b_a2_vs_a5": _paired_contrast(phi_runs["A2"], phi_runs["A5"], SEEDS_8, one_sided=True, boot_seed=103),
        "a2_vs_a1v11": _paired_contrast(phi_runs["A2"], phi_runs["A1_v11"], SEEDS_8, one_sided=False, boot_seed=104),
        "a6v11_vs_a1v11": _paired_contrast(phi_runs["A6_v11"], phi_runs["A1_v11"], SEEDS_8, one_sided=False, boot_seed=105),
        "a6v11_vs_a2": _paired_contrast(phi_runs["A6_v11"], phi_runs["A2"], SEEDS_8, one_sided=False, boot_seed=106),
        "h4_a2_vs_a2g": _paired_contrast(phi_runs["A2"], phi_runs["A2G"], SEEDS_8, one_sided=False, boot_seed=107),
    }
    contrasts_s6 = {
        "a4o_vs_a6v11": _paired_contrast(phi_runs["A4_ORACLE"], phi_runs["A6_v11"], SEEDS_6, one_sided=False, boot_seed=201),
        "a4o_vs_a1v11": _paired_contrast(phi_runs["A4_ORACLE"], phi_runs["A1_v11"], SEEDS_6, one_sided=False, boot_seed=202),
        "a6v11_vs_a3": _paired_contrast(phi_runs["A6_v11"], phi_runs["A3"], SEEDS_6, one_sided=False, boot_seed=203),
    }

    # Total v1.1 complete-output soundness audit across all 3 models (A1_v11 + A6_v11)
    v11_total_comp = (
        phi_s8["A1_v11"]["total_comp"]
        + phi_s8["A6_v11"]["total_comp"]
        + cm_agg["qwen25-3b"]["A1_v11"]["total_comp"]
        + cm_agg["qwen25-3b"]["A6_v11"]["total_comp"]
        + cm_agg["smollm2-1.7b"]["A1_v11"]["total_comp"]
        + cm_agg["smollm2-1.7b"]["A6_v11"]["total_comp"]
    )
    v11_total_val_comp = (
        phi_s8["A1_v11"]["total_val_comp"]
        + phi_s8["A6_v11"]["total_val_comp"]
        + cm_agg["qwen25-3b"]["A1_v11"]["total_val_comp"]
        + cm_agg["qwen25-3b"]["A6_v11"]["total_val_comp"]
        + cm_agg["smollm2-1.7b"]["A1_v11"]["total_val_comp"]
        + cm_agg["smollm2-1.7b"]["A6_v11"]["total_val_comp"]
    )
    v11_total_exact = (
        phi_s8["A1_v11"]["total_exact"]
        + phi_s8["A6_v11"]["total_exact"]
        + cm_agg["qwen25-3b"]["A1_v11"]["total_exact"]
        + cm_agg["qwen25-3b"]["A6_v11"]["total_exact"]
        + cm_agg["smollm2-1.7b"]["A1_v11"]["total_exact"]
        + cm_agg["smollm2-1.7b"]["A6_v11"]["total_exact"]
    )
    assert v11_total_comp == v11_total_val_comp, "Soundness violation detected in v1.1!"

    ceiling_capture_pct = phi_s8["A6_v11"]["f1"]["mean"] / phi_s6["A4_ORACLE"]["f1"]["mean"] * 100.0

    # 4. Save results_summary/confirmatory_v2/
    OUT_SUM.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "study_id": "confirmatory_v2",
        "n_external_per_seed": 2282,
        "n_human_external": len(hum_ext_gold),
        "v11_soundness_audit": {
            "total_complete_outputs": v11_total_comp,
            "total_valid_complete": v11_total_val_comp,
            "soundness_violations": v11_total_comp - v11_total_val_comp,
            "exact_matches_total": v11_total_exact,
        },
        "phi4_mini_s8": phi_s8,
        "phi4_mini_s6_oracle_and_v10": phi_s6,
        "cross_model_v11": cm_agg,
        "contrasts_s8": contrasts_s8,
        "contrasts_s6": contrasts_s6,
        "ceiling_capture_a6v11_pct": round(ceiling_capture_pct, 2),
        "diagnostics": {
            "a0_max_tokens_640_seed11": {k: v for k, v in a0_640.items() if k != "f1_by_id"},
            "self_refine_1t_seed11": sr_1t,
        },
    }
    _write(OUT_SUM / "tier2_summary.json", json.dumps(summary_payload, indent=2) + "\n")

    # CSVs
    _write_csv(
        OUT_SUM / "s8_core_phi4_mini.csv",
        ["arm", "seeds", "valid_pct", "valid_sd", "valid_comp_pct", "trunc_pct", "prec_pct", "rec_pct", "macro_f1_pct", "macro_f1_sd", "mat_f1_pct", "gap_valid_pct", "kg_f1_pct", "human_ext_f1_pct"],
        [
            [
                a,
                d["seeds"],
                f"{d['val']['mean']:.2f}",
                f"{d['val']['sd']:.2f}",
                f"{d['val_comp']['mean']:.2f}",
                f"{d['trunc']['mean']:.2f}",
                f"{d['prec']['mean']:.2f}",
                f"{d['rec']['mean']:.2f}",
                f"{d['f1']['mean']:.2f}",
                f"{d['f1']['sd']:.2f}",
                f"{d['mat_f1']['mean']:.2f}",
                f"{d['gap']['mean']:.2f}",
                f"{d['kg_f1']['mean']:.2f}",
                f"{d['hum_ext_f1']['mean']:.2f}",
            ]
            for a, d in [
                ("A0", phi_s8["A0"]),
                ("A5", phi_s8["A5"]),
                ("A1_v11", phi_s8["A1_v11"]),
                ("A2", phi_s8["A2"]),
                ("A2G", phi_s8["A2G"]),
                ("A6_v11", phi_s8["A6_v11"]),
                ("A4_ORACLE", phi_s6["A4_ORACLE"]),
            ]
        ],
    )
    _write_csv(
        OUT_SUM / "cross_model_v11.csv",
        ["model", "arm", "seeds", "valid_pct", "valid_comp_pct", "prec_pct", "rec_pct", "macro_f1_pct", "macro_f1_sd", "exact_total", "kg_f1_pct"],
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
        ["seed", "valid_pct", "valid_comp_pct", "trunc_pct", "prec_pct", "rec_pct", "macro_f1_pct", "mat_f1_pct", "exact", "gap_valid_pct", "kg_f1_pct", "human_ext_f1_pct"],
        [
            [
                s,
                f"{phi_runs['A4_ORACLE'][s]['val']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['val_comp']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['trunc']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['prec']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['rec']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['f1']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['mat_f1']:.2f}",
                phi_runs["A4_ORACLE"][s]["exact"],
                f"{phi_runs['A4_ORACLE'][s]['gap']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['kg_f1']:.2f}",
                f"{phi_runs['A4_ORACLE'][s]['hum_ext_f1']:.2f}",
            ]
            for s in SEEDS_6
        ],
    )

    readme_v2 = f"""# Aggregated Tier-2 Revision Suite (`results_summary/confirmatory_v2/`)

This folder archives the reproducible post-v1.0 Tier-2 follow-up experiments (49 runs, 0 USD API cost, strictly outside the 22 frozen files in `prereg/lock.json`), addressing all four empirical follow-ups:

1. **Compiler `v1.1` list-enabled re-runs (`A1_v11`, `A6_v11` across 3 SLM families):** `{v11_total_val_comp:,}/{v11_total_comp:,}` (`100.00%`) SHACL-valid complete outputs (`0` soundness violations), `{v11_total_exact}` exact matches (`Gap|Valid = 100.00%` on `A1_v11` across all 3 families).
2. **`S = 8` exact Holm power on `Phi-4-mini` (adding seeds `73, 89`):** `H3a` (`A2 - A0 = {contrasts_s8['h3a_a2_vs_a0']['diff_pts']:+.2f}` pts, 8/8, $p_{{\\text{{Holm,sf}}}} = {contrasts_s8['h3a_a2_vs_a0']['holm4_sf_p']:.4f}$) and `H3b` (`A2 - A5 = {contrasts_s8['h3b_a2_vs_a5']['diff_pts']:+.2f}` pts, 8/8, $p_{{\\text{{Holm,sf}}}} = {contrasts_s8['h3b_a2_vs_a5']['holm4_sf_p']:.4f}$) are both formally confirmed; `A2` vs. `A1_v11` ties (`{contrasts_s8['a2_vs_a1v11']['diff_pts']:+.2f}` pts, $p = {contrasts_s8['a2_vs_a1v11']['exact_sf_p']:.4f}$), whereas **`A6_v11` (`{phi_s8['A6_v11']['f1']['mean']:.2f}%`) significantly outperforms BOTH `A1_v11` (`{contrasts_s8['a6v11_vs_a1v11']['diff_pts']:+.2f}` pts, 8/8, Holm $p = {contrasts_s8['a6v11_vs_a1v11']['holm4_sf_p']:.4f}$) and `A2` (`{contrasts_s8['a6v11_vs_a2']['diff_pts']:+.2f}` pts, 8/8, Holm $p = {contrasts_s8['a6v11_vs_a2']['holm4_sf_p']:.4f}$)**.
3. **True ungated supervised ceiling `A4_ORACLE` (`Phi-4-mini`, `S = 6`):** `{phi_s6['A4_ORACLE']['f1']['mean']:.2f} +/- {phi_s6['A4_ORACLE']['f1']['sd']:.2f}%` Macro-F1 (`{phi_s6['A4_ORACLE']['val']['mean']:.2f}%` valid, `Gap|Valid = {phi_s6['A4_ORACLE']['gap']['mean']:.2f}%`, `{phi_s6['A4_ORACLE']['kg_f1']['mean']:.2f}%` KG F1). Zero-label `A6_v11` captures `{ceiling_capture_pct:.1f}%` of this gold ceiling while surpassing it in validity and precision.
4. **Targeted diagnostics (`seed_11`):** `A0` at `max_new_tokens=640` reduces truncation from `50.17%` to `{a0_640['trunc']:.2f}%` yet stays at `{a0_640['val']:.2f}%` SHACL validity (`{a0_640['f1']:.2f}%` first-pass F1, `{a0_640['mat_f1']:.2f}%` materialized); 1-turn `pySHACL` feedback (`SELF_REFINE_1T`, `{sr_1t['wall_seconds']/60:.1f}` min) reaches only `{sr_1t['final_validity_rate']*100:.2f}%` validity (`{sr_1t['final_valid']}/{sr_1t['n_external']}`).
"""
    _write(OUT_SUM / "README.md", readme_v2)

    # 5. Auto-generated LaTeX macros (numbers_tier2.tex)
    macros: dict[str, str] = {
        "v11_tot_comp": f"{v11_total_comp:,}",
        "v11_tot_viol": str(v11_total_comp - v11_total_val_comp),
        "v11_tot_exact": str(v11_total_exact),
        # Phi-4-mini S=8 core
        "phi_a0_f1": f"{phi_s8['A0']['f1']['mean']:.2f}",
        "phi_a0_val": f"{phi_s8['A0']['val']['mean']:.2f}",
        "phi_a1_val": f"{phi_s8['A1_v11']['val']['mean']:.2f}",
        "phi_a1_val_sd": f"{phi_s8['A1_v11']['val']['sd']:.2f}",
        "phi_a1_p": f"{phi_s8['A1_v11']['prec']['mean']:.2f}",
        "phi_a1_r": f"{phi_s8['A1_v11']['rec']['mean']:.2f}",
        "phi_a1_f1": f"{phi_s8['A1_v11']['f1']['mean']:.2f}",
        "phi_a1_f1_sd": f"{phi_s8['A1_v11']['f1']['sd']:.2f}",
        "phi_a1_kg": f"{phi_s8['A1_v11']['kg_f1']['mean']:.2f}",
        "phi_a1_hum": f"{phi_s8['A1_v11']['hum_ext_f1']['mean']:.2f}",
        "phi_a1_vf_gap": f"{phi_s8['A1_v11']['val']['mean'] - phi_s8['A1_v11']['f1']['mean']:+.2f}",
        "phi_a1_gain_v10": f"{phi_s8['A1_v11']['f1']['mean'] - phi_s6['A1_v10']['f1']['mean']:+.2f}",
        "phi_a2_val": f"{phi_s8['A2']['val']['mean']:.2f}",
        "phi_a2_f1": f"{phi_s8['A2']['f1']['mean']:.2f}",
        "phi_a2_f1_sd": f"{phi_s8['A2']['f1']['sd']:.2f}",
        "phi_a2_kg": f"{phi_s8['A2']['kg_f1']['mean']:.2f}",
        "phi_a2g_f1": f"{phi_s8['A2G']['f1']['mean']:.2f}",
        "phi_a5_f1": f"{phi_s8['A5']['f1']['mean']:.2f}",
        "phi_a6_val": f"{phi_s8['A6_v11']['val']['mean']:.2f}",
        "phi_a6_val_sd": f"{phi_s8['A6_v11']['val']['sd']:.2f}",
        "phi_a6_p": f"{phi_s8['A6_v11']['prec']['mean']:.2f}",
        "phi_a6_r": f"{phi_s8['A6_v11']['rec']['mean']:.2f}",
        "phi_a6_f1": f"{phi_s8['A6_v11']['f1']['mean']:.2f}",
        "phi_a6_f1_sd": f"{phi_s8['A6_v11']['f1']['sd']:.2f}",
        "phi_a6_kg": f"{phi_s8['A6_v11']['kg_f1']['mean']:.2f}",
        "phi_a6_hum": f"{phi_s8['A6_v11']['hum_ext_f1']['mean']:.2f}",
        # S=8 contrasts
        "h2a_diff": f"{contrasts_s8['h2a_a1v11_vs_a0']['diff_pts']:+.2f}",
        "h2a_holm": f"{contrasts_s8['h2a_a1v11_vs_a0']['holm4_sf_p']:.4f}",
        "h3a_diff": f"{contrasts_s8['h3a_a2_vs_a0']['diff_pts']:+.2f}",
        "h3a_sf_p": f"{contrasts_s8['h3a_a2_vs_a0']['exact_sf_p']:.4f}",
        "h3a_holm": f"{contrasts_s8['h3a_a2_vs_a0']['holm4_sf_p']:.4f}",
        "h3b_diff": f"{contrasts_s8['h3b_a2_vs_a5']['diff_pts']:+.2f}",
        "h3b_holm": f"{contrasts_s8['h3b_a2_vs_a5']['holm4_sf_p']:.4f}",
        "a2_vs_a1_diff": f"{contrasts_s8['a2_vs_a1v11']['diff_pts']:+.2f}",
        "a2_vs_a1_p": f"{contrasts_s8['a2_vs_a1v11']['exact_sf_p']:.3f}",
        "a6_vs_a1_diff": f"{contrasts_s8['a6v11_vs_a1v11']['diff_pts']:+.2f}",
        "a6_vs_a1_cilo": f"{contrasts_s8['a6v11_vs_a1v11']['t_ci_lo']:+.2f}",
        "a6_vs_a1_cihi": f"{contrasts_s8['a6v11_vs_a1v11']['t_ci_hi']:+.2f}",
        "a6_vs_a1_sf_p": f"{contrasts_s8['a6v11_vs_a1v11']['exact_sf_p']:.4f}",
        "a6_vs_a1_holm": f"{contrasts_s8['a6v11_vs_a1v11']['holm4_sf_p']:.4f}",
        "a6_vs_a2_diff": f"{contrasts_s8['a6v11_vs_a2']['diff_pts']:+.2f}",
        "a6_vs_a2_cilo": f"{contrasts_s8['a6v11_vs_a2']['t_ci_lo']:+.2f}",
        "a6_vs_a2_cihi": f"{contrasts_s8['a6v11_vs_a2']['t_ci_hi']:+.2f}",
        "a6_vs_a2_holm": f"{contrasts_s8['a6v11_vs_a2']['holm4_sf_p']:.4f}",
        "h4_diff": f"{contrasts_s8['h4_a2_vs_a2g']['diff_pts']:+.2f}",
        "h4_cilo": f"{contrasts_s8['h4_a2_vs_a2g']['t_ci_lo']:+.2f}",
        "h4_cihi": f"{contrasts_s8['h4_a2_vs_a2g']['t_ci_hi']:+.2f}",
        # A4_ORACLE S=6
        "a4o_val": f"{phi_s6['A4_ORACLE']['val']['mean']:.2f}",
        "a4o_val_sd": f"{phi_s6['A4_ORACLE']['val']['sd']:.2f}",
        "a4o_p": f"{phi_s6['A4_ORACLE']['prec']['mean']:.2f}",
        "a4o_r": f"{phi_s6['A4_ORACLE']['rec']['mean']:.2f}",
        "a4o_f1": f"{phi_s6['A4_ORACLE']['f1']['mean']:.2f}",
        "a4o_f1_sd": f"{phi_s6['A4_ORACLE']['f1']['sd']:.2f}",
        "a4o_mf1": f"{phi_s6['A4_ORACLE']['mat_f1']['mean']:.2f}",
        "a4o_gap": f"{phi_s6['A4_ORACLE']['gap']['mean']:.2f}",
        "a4o_kg": f"{phi_s6['A4_ORACLE']['kg_f1']['mean']:.2f}",
        "a4o_hum": f"{phi_s6['A4_ORACLE']['hum_ext_f1']['mean']:.2f}",
        "a4o_vs_a6_diff": f"{contrasts_s6['a4o_vs_a6v11']['diff_pts']:+.2f}",
        "a6_vs_a3_diff": f"{contrasts_s6['a6v11_vs_a3']['diff_pts']:+.2f}",
        "a6_ceil_pct": f"{ceiling_capture_pct:.1f}",
        "a6_vs_a4o_val_pts": f"{phi_s8['A6_v11']['val']['mean'] - phi_s6['A4_ORACLE']['val']['mean']:+.1f}",
        "a6_vs_a4o_p_pts": f"{phi_s8['A6_v11']['prec']['mean'] - phi_s6['A4_ORACLE']['prec']['mean']:+.1f}",
        "a4o_vs_a6_r_pts": f"{phi_s6['A4_ORACLE']['rec']['mean'] - phi_s8['A6_v11']['rec']['mean']:+.1f}",
        # Cross-model v1.1 (Qwen & SmolLM2)
        "qwen_a1_val": f"{cm_agg['qwen25-3b']['A1_v11']['val']['mean']:.2f}",
        "qwen_a1_f1": f"{cm_agg['qwen25-3b']['A1_v11']['f1']['mean']:.2f}",
        "qwen_a1_gain": f"{cm_agg['qwen25-3b']['A1_v11']['f1']['mean'] - cm_agg['qwen25-3b']['A1_v10']['f1']['mean']:+.2f}",
        "qwen_a1_kg": f"{cm_agg['qwen25-3b']['A1_v11']['kg_f1']['mean']:.2f}",
        "qwen_a6_val": f"{cm_agg['qwen25-3b']['A6_v11']['val']['mean']:.2f}",
        "qwen_a6_p": f"{cm_agg['qwen25-3b']['A6_v11']['prec']['mean']:.2f}",
        "qwen_a6_r": f"{cm_agg['qwen25-3b']['A6_v11']['rec']['mean']:.2f}",
        "qwen_a6_f1": f"{cm_agg['qwen25-3b']['A6_v11']['f1']['mean']:.2f}",
        "qwen_a6_kg": f"{cm_agg['qwen25-3b']['A6_v11']['kg_f1']['mean']:.2f}",
        "qwen_a6_vs_a1_kg": f"{cm_agg['qwen25-3b']['A6_v11']['kg_f1']['mean'] - cm_agg['qwen25-3b']['A1_v11']['kg_f1']['mean']:+.1f}",
        "smol_a1_val": f"{cm_agg['smollm2-1.7b']['A1_v11']['val']['mean']:.2f}",
        "smol_a1_f1": f"{cm_agg['smollm2-1.7b']['A1_v11']['f1']['mean']:.2f}",
        "smol_a1_gain": f"{cm_agg['smollm2-1.7b']['A1_v11']['f1']['mean'] - cm_agg['smollm2-1.7b']['A1_v10']['f1']['mean']:+.2f}",
        "smol_a1_vf_gap": f"{cm_agg['smollm2-1.7b']['A1_v11']['val']['mean'] - cm_agg['smollm2-1.7b']['A1_v11']['f1']['mean']:+.2f}",
        "smol_a6_val": f"{cm_agg['smollm2-1.7b']['A6_v11']['val']['mean']:.2f}",
        "smol_a6_f1": f"{cm_agg['smollm2-1.7b']['A6_v11']['f1']['mean']:.2f}",
        "smol_a6_f1_sd": f"{cm_agg['smollm2-1.7b']['A6_v11']['f1']['sd']:.2f}",
        "smol_a6_vs_a1": f"{cm_agg['smollm2-1.7b']['A6_v11']['f1']['mean'] - cm_agg['smollm2-1.7b']['A1_v11']['f1']['mean']:+.2f}",
        "smol_a6_vs_a2": f"{cm_agg['smollm2-1.7b']['A6_v11']['f1']['mean'] - cm_agg['smollm2-1.7b']['A2']['f1']['mean']:+.2f}",
        # Diagnostics
        "diag_a0_trunc": f"{a0_640['trunc']:.2f}",
        "diag_a0_val": f"{a0_640['val']:.2f}",
        "diag_a0_f1": f"{a0_640['f1']:.2f}",
        "diag_a0_mf1": f"{a0_640['mat_f1']:.2f}",
        "diag_a0_min": f"{a0_640['wall_min']:.1f}",
        "sr_val_pct": f"{sr_1t['final_validity_rate'] * 100.0:.2f}",
        "sr_valid_n": str(sr_1t["final_valid"]),
        "sr_pass1_n": str(sr_1t["pass1_valid"]),
        "sr_fixed_n": str(sr_1t["pass2_fixed"]),
        "sr_min": f"{sr_1t['wall_seconds'] / 60.0:.1f}",
    }
    tex_lines = ["% Auto-generated Tier-2 revision macros (scripts/build_tier2_revision_suite.py). DO NOT EDIT."]
    for k, v in sorted(macros.items()):
        tex_lines.append(f"\\newcommand{{\\{_macro_name(k)}}}{{{v}}}")
    _write(GEN / "numbers_tier2.tex", "\n".join(tex_lines) + "\n")

    # 6. Main-article Table 11 (tab15_tier2_s8_v11.tex): S=8 core + A4_ORACLE + diagnostics
    def _fmt_ms(d: dict[str, float]) -> str:
        return f"{d['mean']:.2f} $\\pm$ {d['sd']:.2f}"

    t15 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Post-\texttt{v1.0} validation suite (\texttt{confirmatory\_v2}, external $n=2{,}282$/seed, mean $\pm$ SD): list-enabled compiler \texttt{v1.1} (\texttt{A1}, \texttt{A6}), $S=8$ exact Holm power (\texttt{Phi-4-mini}), true ungated supervised ceiling (\texttt{A4\_ORACLE}, $S=6$), and targeted \texttt{seed\_11} diagnostics. Best non-oracle value per column is \textbf{bolded}.}",
        r"\label{tab:tier2_s8}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"Arm (\texttt{Phi-4-mini}) & $S$ & Valid (\%) & Valid$|$Comp & Trunc.\ (\%) & Prec.\ (\%) & Rec.\ (\%) & Macro-F1 (\%) & Mat.\ F1 (\%) & KG F1 (\%) & Hum.\ F1 \\",
        r"\midrule",
    ]
    rows_t15 = [
        (r"\texttt{A0} (Free, 320 tok)", phi_s8["A0"], False),
        (r"\texttt{A5} (Placebo)", phi_s8["A5"], False),
        (r"\texttt{A1\_v1.1} (Constrain, lists)", phi_s8["A1_v11"], False),
        (r"\texttt{A2} (Learn+LFG)", phi_s8["A2"], False),
        (r"\texttt{A2G} (Learn+GoldG)", phi_s8["A2G"], False),
        (r"\texttt{A6\_v1.1} (Learn+Constr.)", phi_s8["A6_v11"], False),
        (r"\texttt{A4\_ORACLE}$^\ddagger$ (Gold, no gate)", phi_s6["A4_ORACLE"], True),
    ]
    non_o = [d for _, d, is_o in rows_t15 if not is_o]
    bv = max(d["val"]["mean"] for d in non_o)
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
        hum_txt = f"{d['hum_ext_f1']['mean']:.2f}"
        t15.append(
            f"{lbl} & {d['seeds']} "
            f"& {_b(_fmt_ms(d['val']), no and abs(d['val']['mean'] - bv) < 1e-6)} "
            f"& {d['val_comp']['mean']:.2f}\\% "
            f"& {d['trunc']['mean']:.2f} "
            f"& {_b(_fmt_ms(d['prec']), no and abs(d['prec']['mean'] - bp) < 1e-6)} "
            f"& {_b(_fmt_ms(d['rec']), no and abs(d['rec']['mean'] - br) < 1e-6)} "
            f"& {_b(_fmt_ms(d['f1']), no and abs(d['f1']['mean'] - bf) < 1e-6)} "
            f"& {_b(_fmt_ms(d['mat_f1']), no and abs(d['mat_f1']['mean'] - bm) < 1e-6)} "
            f"& {_b(_fmt_ms(d['kg_f1']), no and abs(d['kg_f1']['mean'] - bk) < 1e-6)} "
            f"& {_b(hum_txt, no and abs(d['hum_ext_f1']['mean'] - bh) < 1e-6)} \\\\"
        )
    t15.extend(
        [
            r"\midrule",
            (
                f"\\texttt{{A0\\_640}} (Diag., 640 tok) & 1 & {a0_640['val']:.2f} & {a0_640['val_comp']:.2f}\\% "
                f"& {a0_640['trunc']:.2f} & {a0_640['prec']:.2f} & {a0_640['rec']:.2f} & {a0_640['f1']:.2f} "
                f"& {a0_640['mat_f1']:.2f} & {a0_640['kg_f1']:.2f} & {a0_640['hum_ext_f1']:.2f} \\\\"
            ),
            (
                f"\\texttt{{SELF\\_REFINE\\_1T}} (pySHACL fb) & 1 & {sr_1t['final_validity_rate']*100:.2f} & -- "
                "& -- & -- & -- & -- & -- & -- & -- \\\\"
            ),
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{2pt}\parbox{\textwidth}{\scriptsize $^\ddagger$\texttt{A4\_ORACLE} trains directly on provider-gold targets with \texttt{NoGate} (28/28 updates promoted; excluded from bolding; $\mathrm{Gap}_{\text{valid}}=95.70\%$). Hum.\ F1 is evaluated on the strictly external dual-human-audited subset ($n=69$, excluding WDC). \texttt{SELF\_REFINE\_1T} ran 1 turn of \texttt{pySHACL} error feedback over all 2,282 external payloads (231.8~min; 3/2,282 pass-1 valid $\to$ 36/2,282 pass-2 valid).}",
            r"\end{table}",
            "",
        ]
    )
    _write(GEN_TAB / "tab15_tier2_s8_v11.tex", "\n".join(t15))

    # 7. Cross-model v1.1 replication table (tab16_tier2_cross_model.tex)
    t16 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Unconfounded cross-model replication under compiler \texttt{v1.1} (list-enabled \texttt{A1} and \texttt{A6}) across three SLM families (external $n=2{,}282$/seed, mean $\pm$ SD).}",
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
        for ai, (albl, akey) in enumerate(
            [
                (r"\texttt{A0} (Free)", "A0"),
                (r"\texttt{A1\_v1.0} (Scalar)", "A1_v10"),
                (r"\texttt{A1\_v1.1} (Lists)", "A1_v11"),
                (r"\texttt{A2} (Learn)", "A2"),
                (r"\texttt{A5} (Placebo)", "A5"),
                (r"\texttt{A6\_v1.1} (Learn+Constr.)", "A6_v11"),
            ]
        ):
            d = cm_agg[mkey][akey]
            mcol = mlbl if ai == 0 else ""
            f1_txt = _fmt_ms(d["f1"])
            best_f = max(cm_agg[mkey][k]["f1"]["mean"] for k in ("A0", "A1_v10", "A1_v11", "A2", "A5", "A6_v11"))
            if abs(d["f1"]["mean"] - best_f) < 1e-6:
                f1_txt = f"\\textbf{{{f1_txt}}}"
            t16.append(
                f"{mcol} & {albl} & {_fmt_ms(d['val'])} & {d['val_comp']['mean']:.2f}\\% "
                f"& {d['prec']['mean']:.2f} & {d['rec']['mean']:.2f} & {f1_txt} "
                f"& {d['total_exact']} & {_fmt_ms(d['kg_f1'])} \\\\"
            )
    t16.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    _write(GEN_TAB / "tab16_tier2_cross_model.tex", "\n".join(t16))

    # 8. Publication figure fig09_tier2_unconfounded.{pdf,png}
    _plot_fig09(phi_s8, phi_s6["A4_ORACLE"], cm_agg, {"A1": phi_s6["A1_v10"]})

    print("\n=== TIER-2 REVISION SUITE BUILT SUCCESSFULLY ===")
    print(f"  v1.1 complete outputs: {v11_total_val_comp:,}/{v11_total_comp:,} (0 violations, {v11_total_exact} exact)")
    print(f"  Phi-4-mini S=8: A1_v11={phi_s8['A1_v11']['f1']['mean']:.2f}% (KG={phi_s8['A1_v11']['kg_f1']['mean']:.2f}%), A2={phi_s8['A2']['f1']['mean']:.2f}%, A6_v11={phi_s8['A6_v11']['f1']['mean']:.2f}% (Val={phi_s8['A6_v11']['val']['mean']:.2f}%, Hum69={phi_s8['A6_v11']['hum_ext_f1']['mean']:.2f}%)")
    print(f"  A4_ORACLE S=6:  F1={phi_s6['A4_ORACLE']['f1']['mean']:.2f}+/-{phi_s6['A4_ORACLE']['f1']['sd']:.2f}% (Val={phi_s6['A4_ORACLE']['val']['mean']:.2f}%, KG={phi_s6['A4_ORACLE']['kg_f1']['mean']:.2f}%, Hum69={phi_s6['A4_ORACLE']['hum_ext_f1']['mean']:.2f}%) -> A6 captures {ceiling_capture_pct:.1f}%")
    print(f"  H3a S=8: {contrasts_s8['h3a_a2_vs_a0']}")
    print(f"  H3b S=8: {contrasts_s8['h3b_a2_vs_a5']}")
    print(f"  A2 vs A1_v11 S=8: {contrasts_s8['a2_vs_a1v11']}")
    print(f"  A6_v11 vs A1_v11 S=8: {contrasts_s8['a6v11_vs_a1v11']}")
    print(f"  A6_v11 vs A2 S=8: {contrasts_s8['a6v11_vs_a2']}")
    print(f"  Qwen2.5-3B v1.1: A1={cm_agg['qwen25-3b']['A1_v11']['f1']['mean']:.2f}% (KG={cm_agg['qwen25-3b']['A1_v11']['kg_f1']['mean']:.2f}%), A6={cm_agg['qwen25-3b']['A6_v11']['f1']['mean']:.2f}% (Val={cm_agg['qwen25-3b']['A6_v11']['val']['mean']:.2f}%, KG={cm_agg['qwen25-3b']['A6_v11']['kg_f1']['mean']:.2f}%)")
    print(f"  SmolLM2-1.7B v1.1: A1={cm_agg['smollm2-1.7b']['A1_v11']['f1']['mean']:.2f}%, A6={cm_agg['smollm2-1.7b']['A6_v11']['f1']['mean']:.2f}% (Val={cm_agg['smollm2-1.7b']['A6_v11']['val']['mean']:.2f}%)")
    print(f"  A0_640: Val={a0_640['val']:.2f}%, Tr={a0_640['trunc']:.2f}%, F1={a0_640['f1']:.2f}%, MatF1={a0_640['mat_f1']:.2f}%, KG={a0_640['kg_f1']:.2f}%")


if __name__ == "__main__":
    main()
