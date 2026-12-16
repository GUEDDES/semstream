"""Publication-quality matplotlib vector figures (PDF + 300-DPI PNG) for KBS (E19)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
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

# 10 distinct, colorblind-friendly colors for the 10 experimental arms
ARM_STYLE: dict[str, dict[str, Any]] = {
    "A0": {"color": "#64748B", "ls": ":", "marker": "s", "lw": 1.4, "label": "A0 (frozen free)"},
    "A1": {"color": "#0072B2", "ls": "-", "marker": "o", "lw": 1.9, "label": "A1 (constrain)"},
    "A2": {
        "color": "#009E73",
        "ls": "-",
        "marker": "^",
        "lw": 2.0,
        "label": "A2 (ours, label-free)",
    },
    "A2G": {"color": "#117733", "ls": "--", "marker": "v", "lw": 1.7, "label": "A2G (gold-gated)"},
    "A3": {
        "color": "#D55E00",
        "ls": "-.",
        "marker": "D",
        "lw": 1.7,
        "label": "A3 (teacher Opus 5.5)",
    },
    "A4": {"color": "#E69F00", "ls": "-", "marker": "*", "lw": 1.9, "label": "A4 (oracle gold)"},
    "A5": {"color": "#94A3B8", "ls": "--", "marker": "x", "lw": 1.35, "label": "A5 (placebo)"},
    "A6": {"color": "#0F766E", "ls": "-", "marker": "P", "lw": 2.2, "label": "A6 (A2 + constrain)"},
    "BMAP": {
        "color": "#882255",
        "ls": "-.",
        "marker": "p",
        "lw": 1.5,
        "label": "B-map (mapping DSL)",
    },
    "BRULES": {"color": "#332288", "ls": ":", "marker": ".", "lw": 1.2, "label": "B-rules (rules)"},
}

ARM_ORDER = ["A0", "A1", "A2", "A2G", "A3", "A4", "A5", "A6", "BMAP", "BRULES"]

PALETTE = [
    "#0072B2",  # Blue
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky blue
    "#882255",  # Wine
    "#332288",  # Indigo
]


def _order_rows(arm_rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    rank = {a: i for i, a in enumerate(ARM_ORDER)}
    return sorted(
        arm_rows, key=lambda r: (rank.get(str(r["arm_id"]).upper(), 99), str(r["arm_id"]))
    )


def _save(fig: Any, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / f"{stem}.pdf"
    png = out_dir / f"{stem}.png"
    fig.savefig(pdf, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return pdf, png


def plot_fragment_coverage(fragment_report: Mapping[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Figure 3: SHACL compilable vs approximated vs excluded constraints per shape."""
    shapes_map = (
        fragment_report["shapes"]
        if isinstance(fragment_report.get("shapes"), Mapping)
        else fragment_report
    )
    shapes = sorted(k for k, v in shapes_map.items() if isinstance(v, Mapping))
    comp, approx, excl = [], [], []
    for s in shapes:
        entry = shapes_map[s]
        if isinstance(entry.get("constructs"), list):
            comp.append(
                sum(
                    int(c.get("count", 1))
                    for c in entry["constructs"]
                    if c.get("status") == "compiled"
                )
            )
            approx.append(
                sum(
                    int(c.get("count", 1))
                    for c in entry["constructs"]
                    if c.get("status") == "approximated"
                )
            )
            excl.append(
                sum(
                    int(c.get("count", 1))
                    for c in entry["constructs"]
                    if c.get("status") == "excluded"
                )
            )
        else:
            comp.append(len(entry.get("compiled", [])))
            approx.append(len(entry.get("approximated", [])))
            excl.append(len(entry.get("excluded", [])))

    x = np.arange(len(shapes))
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.bar(
        x, comp, width=0.56, label="Compiled (exact)", color="#009E73", edgecolor="#FFFFFF", lw=0.6
    )
    ax.bar(
        x,
        approx,
        bottom=comp,
        width=0.56,
        label="Approximated (sound)",
        color="#E69F00",
        edgecolor="#FFFFFF",
        lw=0.6,
    )
    ax.bar(
        x,
        excl,
        bottom=np.array(comp) + np.array(approx),
        width=0.56,
        label="Excluded (extended)",
        color="#D55E00",
        edgecolor="#FFFFFF",
        lw=0.6,
    )
    for i in range(len(shapes)):
        tot = comp[i] + approx[i] + excl[i]
        ax.text(
            x[i],
            tot + 0.8,
            str(tot),
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#0F172A",
        )
        if comp[i] >= 4:
            ax.text(
                x[i],
                comp[i] / 2,
                str(comp[i]),
                ha="center",
                va="center",
                fontsize=7.3,
                color="#FFFFFF",
                fontweight="bold",
            )
        if approx[i] >= 3:
            ax.text(
                x[i],
                comp[i] + approx[i] / 2,
                str(approx[i]),
                ha="center",
                va="center",
                fontsize=7.0,
                color="#0F172A",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", " ").title() for s in shapes])
    ax.set_ylabel("SHACL constraint instances")
    ax.set_ylim(0, max(np.array(comp) + np.array(approx) + np.array(excl)) * 1.18)
    ax.set_title("SHACL-to-JSON-Schema Fragment Coverage (Core Shapes)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    ax.grid(axis="y")
    return _save(fig, out_dir, "fig03_fragment")


def plot_drift_schedule(
    drift_schedule: Sequence[Mapping[str, Any]], out_dir: Path
) -> tuple[Path, Path]:
    """Figure 4: 28-day drift schedule across the 5 sources."""
    sources = ["wdc", "datacite", "zenodo", "huggingface", "lever"]
    src_labels = {
        "wdc": "WDC (Product, legacy)",
        "datacite": "DataCite (Dataset)",
        "zenodo": "Zenodo (Article)",
        "huggingface": "Hugging Face (Dataset)",
        "lever": "Lever (JobPosting)",
    }
    src_colors = ["#94A3B8", "#0072B2", "#009E73", "#E69F00", "#CC79A7"]
    days = list(range(1, 29))
    matrix = {s: [0] * 28 for s in sources}
    for ph in drift_schedule:
        d0, d1 = int(ph["days"][0]), int(ph["days"][1])
        per_day = ph.get("per_day", {})
        for d in range(d0, d1 + 1):
            if 1 <= d <= 28:
                for s in sources:
                    matrix[s][d - 1] = int(per_day.get(s, 0))

    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    bottom = np.zeros(28)
    for src, col in zip(sources, src_colors):
        vals = np.array(matrix[src], dtype=float)
        ax.bar(
            days,
            vals,
            bottom=bottom,
            label=src_labels[src],
            color=col,
            width=0.84,
            edgecolor="#FFFFFF",
            lw=0.4,
        )
        bottom += vals
    phase_notes = [
        (4.0, "Phase 1\n(2 sources)"),
        (11.0, "Phase 2\n(+Zenodo class)"),
        (18.0, "Phase 3\n(+HF provider shift)"),
        (25.0, "Phase 4\n(+Lever domain)"),
    ]
    for cx, txt in phase_notes:
        ax.text(
            cx,
            125.5,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color="#1E293B",
        )
    for boundary in (7.5, 14.5, 21.5):
        ax.axvline(boundary, color="#0F172A", linestyle="--", linewidth=1.0)
    ax.set_xlim(0.2, 28.8)
    ax.set_ylim(0, 146)
    ax.set_xticks([1, 4, 7, 10, 14, 18, 21, 25, 28])
    ax.set_xlabel("Stream day (1 to 28)")
    ax.set_ylabel("Entities / day")
    ax.set_title("SemStream-Pairs v1 — 28-Day Four-Phase Drift Schedule")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    return _save(fig, out_dir, "fig04_drift_schedule")


def plot_validity_vs_latency(
    arm_rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    exploratory: bool = False,
) -> tuple[Path, Path]:
    """Figure 5 (RQ1): First-pass SHACL validity vs mean fidelity Macro-F1 (Pareto) and latency."""
    rows = _order_rows(arm_rows)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85))

    # Panel (a): Pareto frontier — First-pass SHACL Validity vs First-pass Macro-F1
    for row in rows:
        aid = str(row["arm_id"]).upper()
        st = ARM_STYLE.get(aid, {"color": "#334155", "marker": "o"})
        val = float(row.get("validity_rate", 0.0)) * 100.0
        f1 = float(row.get("macro_f1", 0.0)) * 100.0
        edge = "none" if st["marker"] == "x" else "#FFFFFF"
        ax1.scatter(
            val,
            f1,
            s=105 if aid in ("A1", "A2", "A2G", "A6") else 78,
            color=st["color"],
            marker=st["marker"],
            edgecolor=edge,
            lw=0.7 if edge != "none" else 1.5,
            zorder=4,
        )
        offsets = {
            "A0": (6, 4),
            "BRULES": (6, -3),
            "A5": (6, 4),
            "A4": (-4, 7),
            "A3": (-18, 7),
            "A2": (-16, -12),
            "A2G": (4, -11),
            "BMAP": (5, -8),
            "A1": (-18, -11),
            "A6": (-18, 7),
        }
        dx, dy = offsets.get(aid, (5, 4))
        ax1.annotate(
            aid,
            (val, f1),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.6,
            fontweight="bold" if aid in ("A1", "A2", "A2G", "A6") else "normal",
            color="#0F172A",
        )
    ax1.set_xlabel("First-pass SHACL validity (%)")
    ax1.set_ylabel("First-pass fidelity Macro-F1 (%)")
    ax1.set_xlim(-5, 106)
    ax1.set_ylim(0, 62)
    ax1.set_title("(a) Validity–Fidelity Pareto Frontier")
    ax1.grid(True)

    # Panel (b): First-pass SHACL validity vs mean wall-clock latency (log x-axis or clean linear)
    for row in rows:
        aid = str(row["arm_id"]).upper()
        st = ARM_STYLE.get(aid, {"color": "#334155", "marker": "o"})
        lat = max(1e-2, float(row.get("latency_s_per_ent", 0.0)))
        val = float(row.get("validity_rate", 0.0)) * 100.0
        edge = "none" if st["marker"] == "x" else "#FFFFFF"
        ax2.scatter(
            lat,
            val,
            s=95,
            color=st["color"],
            marker=st["marker"],
            edgecolor=edge,
            lw=0.7 if edge != "none" else 1.5,
            zorder=4,
        )
        offsets2 = {
            "BRULES": (6, 4),
            "BMAP": (6, -4),
            "A0": (6, 4),
            "A1": (-18, -11),
            "A6": (6, 3),
            "A2": (-16, -12),
            "A2G": (-24, 5),
            "A4": (6, 4),
            "A5": (6, 4),
            "A3": (6, -4),
        }
        dx, dy = offsets2.get(aid, (5, 4))
        ax2.annotate(
            aid,
            (lat, val),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.5,
            color="#0F172A",
        )
    ax2.set_xscale("log")
    ax2.set_xlabel("Mean wall-clock time (s / entity, log scale)")
    ax2.set_ylabel("First-pass SHACL validity (%)")
    ax2.set_ylim(-5, 107)
    ax2.set_title("(b) Validity vs. Latency (RTX 4090)")
    ax2.grid(True, which="both", alpha=0.4)

    fig.tight_layout(w_pad=2.4)
    return _save(fig, out_dir, "fig05_validity_vs_latency")


def plot_validity_fidelity_gap(
    arm_rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    exploratory: bool = False,
) -> tuple[Path, Path]:
    """Figure 6 (RQ2): Dual-panel Validity-Fidelity Gap (outcome share + Validity vs F1)."""
    rows = _order_rows(arm_rows)
    arms = [str(r["arm_id"]) for r in rows]
    valid_faithful = np.array([float(r.get("valid_exact_rate", 0.0)) * 100.0 for r in rows])
    valid_unfaithful = np.array([float(r.get("gap_over_all", 0.0)) * 100.0 for r in rows])
    invalid = np.maximum(0.0, 100.0 - valid_faithful - valid_unfaithful)
    val_pct = np.array([float(r.get("validity_rate", 0.0)) * 100.0 for r in rows])
    f1_pct = np.array([float(r.get("macro_f1", 0.0)) * 100.0 for r in rows])
    mat_f1_pct = np.array([float(r.get("mat_macro_f1", 0.0)) * 100.0 for r in rows])

    x = np.arange(len(arms))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85))

    # Panel (a): Outcome decomposition (exact vs valid-unfaithful vs invalid)
    ax1.bar(
        x,
        valid_faithful,
        width=0.68,
        label="Valid & exact (F1 = 1)",
        color="#009E73",
        edgecolor="#FFFFFF",
        lw=0.4,
    )
    ax1.bar(
        x,
        valid_unfaithful,
        bottom=valid_faithful,
        width=0.68,
        label="Valid but unfaithful (F1 < 1)",
        color="#E69F00",
        edgecolor="#FFFFFF",
        lw=0.4,
    )
    ax1.bar(
        x,
        invalid,
        bottom=valid_faithful + valid_unfaithful,
        width=0.68,
        label="Invalid (SHACL fail / trunc.)",
        color="#D55E00",
        edgecolor="#FFFFFF",
        lw=0.4,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(arms, rotation=28, ha="right")
    ax1.set_ylabel("Share of entities (%)")
    ax1.set_ylim(0, 104)
    ax1.set_title("(a) Outcome Decomposition (First Pass)")
    ax1.legend(ncol=1, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    ax1.grid(axis="y")

    # Panel (b): Side-by-side First-pass SHACL Validity vs First-pass & Materialized Macro-F1
    w = 0.27
    ax2.bar(
        x - w,
        val_pct,
        width=w,
        label="SHACL Validity (1st pass)",
        color="#0072B2",
        edgecolor="#FFFFFF",
        lw=0.3,
    )
    ax2.bar(
        x,
        f1_pct,
        width=w,
        label="Macro-F1 (1st pass)",
        color="#009E73",
        edgecolor="#FFFFFF",
        lw=0.3,
    )
    ax2.bar(
        x + w,
        mat_f1_pct,
        width=w,
        label="Macro-F1 (materialized)",
        color="#56B4E9",
        edgecolor="#FFFFFF",
        lw=0.3,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(arms, rotation=28, ha="right")
    ax2.set_ylabel("Score (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("(b) SHACL Validity vs. Fidelity Macro-F1")
    ax2.legend(ncol=1, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    ax2.grid(axis="y")

    fig.tight_layout(w_pad=2.2)
    return _save(fig, out_dir, "fig06_validity_fidelity_gap")


def plot_daily_trajectories(
    daily_rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    exploratory: bool = False,
) -> tuple[Path, Path]:
    """Figure 7 (RQ3): Daily macro-F1 trajectories across the 28-day 4-phase drift stream."""
    by_arm: dict[str, list[tuple[int, float]]] = {}
    for r in daily_rows:
        by_arm.setdefault(str(r["arm_id"]).upper(), []).append(
            (int(r["day"]), float(r["macro_f1"]) * 100.0)
        )

    max_day = max((int(r["day"]) for r in daily_rows), default=28)
    fig, ax = plt.subplots(figsize=(8.8, 4.1))

    # Subtle alternating phase background bands
    if max_day >= 28:
        ax.axvspan(0.5, 7.5, color="#F8FAFC", zorder=0)
        ax.axvspan(7.5, 14.5, color="#F1F5F9", zorder=0)
        ax.axvspan(14.5, 21.5, color="#FEF9C3", alpha=0.32, zorder=0)
        ax.axvspan(21.5, 28.5, color="#F1F5F9", zorder=0)
        for b in (7.5, 14.5, 21.5):
            ax.axvline(b, color="#475569", ls="--", lw=0.9, zorder=1)
        for cx, txt in [
            (4, "P1: Initial"),
            (11, "P2: +Zenodo"),
            (18, "P3: +HF (shift)"),
            (25, "P4: +Lever"),
        ]:
            ax.text(
                cx,
                77.2,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color="#334155",
            )

    rank = {a: i for i, a in enumerate(ARM_ORDER)}
    for arm in sorted(by_arm, key=lambda a: rank.get(a, 99)):
        pts = sorted(by_arm[arm])
        ds = [p[0] for p in pts]
        vals = [p[1] for p in pts]
        st = ARM_STYLE.get(
            arm, {"color": "#334155", "ls": "-", "marker": "o", "lw": 1.3, "label": arm}
        )
        ax.plot(
            ds,
            vals,
            color=st["color"],
            ls=st["ls"],
            marker=st["marker"],
            markersize=3.6 if arm in ("A1", "A2", "A2G", "A6", "A4") else 2.8,
            lw=st["lw"],
            label=st["label"],
            alpha=0.93,
            zorder=3,
        )

    ax.set_xlabel("Stream day (prequential test-then-train)")
    ax.set_ylabel("First-pass fidelity Macro-F1 (%)")
    ax.set_xlim(0.5, max_day + 0.5)
    ax.set_ylim(0, 82 if max_day >= 28 else 66)
    if max_day >= 28:
        ax.set_xticks([1, 4, 7, 10, 14, 18, 21, 25, 28])
    ax.set_title(
        "RQ3: Daily First-Pass Fidelity Across 28-Day Drift Stream (Phi-4-mini, 6-Seed Mean)"
    )
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=7.2)
    ax.grid(axis="y")
    return _save(fig, out_dir, "fig07_daily_trajectories")


def plot_cost_energy(
    arm_rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    exploratory: bool = False,
) -> tuple[Path, Path]:
    """Figure 9: Mean GPU wall time (minutes) and NVML-measured energy (Wh) per arm."""
    rows = _order_rows(arm_rows)
    arms = [str(r["arm_id"]) for r in rows]
    wall_min = [float(r.get("wall_seconds", 0.0)) / 60.0 for r in rows]
    wh = [float(r.get("energy_wh", 0.0)) for r in rows]

    x = np.arange(len(arms))
    fig, ax1 = plt.subplots(figsize=(7.8, 3.6))
    ax1.bar(
        x - 0.19,
        wall_min,
        width=0.36,
        label="Wall time (min / run)",
        color="#0072B2",
        edgecolor="#FFFFFF",
        lw=0.4,
    )
    ax1.set_ylabel("Mean wall time (min / run)", color="#0072B2")
    ax1.tick_params(axis="y", labelcolor="#0072B2")
    ax1.set_xticks(x)
    ax1.set_xticklabels(arms, rotation=25, ha="right")
    ax1.grid(axis="y")

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#D55E00")
    ax2.bar(
        x + 0.19,
        wh,
        width=0.36,
        label="GPU energy (Wh / run)",
        color="#D55E00",
        alpha=0.88,
        edgecolor="#FFFFFF",
        lw=0.4,
    )
    ax2.set_ylabel("Mean GPU energy (Wh / run)", color="#D55E00")
    ax2.tick_params(axis="y", labelcolor="#D55E00")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(
        h1 + h2, l1 + l2, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.20), frameon=False
    )
    ax1.set_title("Wall-Clock Time and GPU Energy on RTX 4090 (Phi-4-mini)")
    return _save(fig, out_dir, "fig09_cost_energy")


def generate_all_figures(
    *,
    fragment_report: Mapping[str, Any],
    drift_schedule: Sequence[Mapping[str, Any]],
    arm_rows: Sequence[Mapping[str, Any]],
    daily_rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    exploratory: bool = False,
) -> list[Path]:
    """Generate all report figures into `out_dir`."""
    paths: list[Path] = []
    paths.extend(plot_fragment_coverage(fragment_report, out_dir))
    paths.extend(plot_drift_schedule(drift_schedule, out_dir))
    if arm_rows:
        paths.extend(plot_validity_vs_latency(arm_rows, out_dir, exploratory=exploratory))
        paths.extend(plot_validity_fidelity_gap(arm_rows, out_dir, exploratory=exploratory))
        paths.extend(plot_cost_energy(arm_rows, out_dir, exploratory=exploratory))
    if daily_rows:
        paths.extend(plot_daily_trajectories(daily_rows, out_dir, exploratory=exploratory))
    return paths
