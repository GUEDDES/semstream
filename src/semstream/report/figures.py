"""Publication-quality matplotlib vector figures (PDF + PNG) for Sections 4, 5, and 7 (E19)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = [
    "#0072B2",  # Blue
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky blue
    "#F0E442",  # Yellow
    "#333333",  # Dark gray
]


def _save(fig: Any, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / f"{stem}.pdf"
    png = out_dir / f"{stem}.png"
    fig.tight_layout()
    fig.savefig(pdf, format="pdf", bbox_inches="tight")
    fig.savefig(png, format="png", dpi=240, bbox_inches="tight")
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
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.bar(x, comp, label="Compiled (exact)", color=PALETTE[2])
    ax.bar(x, approx, bottom=comp, label="Approximated (sound)", color=PALETTE[4])
    ax.bar(
        x,
        excl,
        bottom=np.array(comp) + np.array(approx),
        label="Excluded (extended)",
        color=PALETTE[1],
    )
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", " ").title() for s in shapes])
    ax.set_ylabel("SHACL constraints")
    ax.set_title("SHACL-to-JSON-Schema Fragment Coverage")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    return _save(fig, out_dir, "fig03_fragment")


def plot_drift_schedule(
    drift_schedule: Sequence[Mapping[str, Any]], out_dir: Path
) -> tuple[Path, Path]:
    """Figure 4: 28-day drift schedule across the 5 sources."""
    sources = ["wdc", "datacite", "zenodo", "huggingface", "lever"]
    days = list(range(1, 29))
    matrix = {s: [0] * 28 for s in sources}
    for ph in drift_schedule:
        d0, d1 = int(ph["days"][0]), int(ph["days"][1])
        per_day = ph.get("per_day", {})
        for d in range(d0, d1 + 1):
            if 1 <= d <= 28:
                for s in sources:
                    matrix[s][d - 1] = int(per_day.get(s, 0))

    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    bottom = np.zeros(28)
    for idx, src in enumerate(sources):
        vals = np.array(matrix[src], dtype=float)
        ax.bar(days, vals, bottom=bottom, label=src, color=PALETTE[idx], width=0.82)
        bottom += vals
    for boundary in (7.5, 14.5, 21.5):
        ax.axvline(boundary, color="#222222", linestyle="--", linewidth=0.9)
    ax.set_xlabel("Stream day (1 to 28)")
    ax.set_ylabel("Entities / day")
    ax.set_title("SemStream-Pairs v1 — 28-Day Multi-Source Drift Schedule")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    return _save(fig, out_dir, "fig04_drift_schedule")


def plot_validity_vs_latency(
    arm_rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    exploratory: bool = False,
) -> tuple[Path, Path]:
    """Figure 5 (RQ1): First-pass SHACL validity vs mean latency per entity."""
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for idx, row in enumerate(arm_rows):
        lat = float(row.get("latency_s_per_ent", 0.0))
        val = float(row.get("validity_rate", 0.0)) * 100.0
        ax.scatter(lat, val, s=90, color=PALETTE[idx % len(PALETTE)], zorder=3)
        ax.annotate(
            str(row["arm_id"]),
            (lat, val),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.5,
        )
    ax.set_xlabel("Mean generation time (s / entity)")
    ax.set_ylabel("First-pass SHACL validity (%)")
    suffix = " [Exploratory Pilot]" if exploratory else ""
    ax.set_title(f"RQ1: SHACL Validity vs. Latency{suffix}")
    ax.set_ylim(-3, 106)
    ax.grid(alpha=0.25)
    return _save(fig, out_dir, "fig05_validity_vs_latency")


def plot_validity_fidelity_gap(
    arm_rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    exploratory: bool = False,
) -> tuple[Path, Path]:
    """Figure 6 (RQ2): Decomposition into valid & faithful, valid & unfaithful, and invalid."""
    arms = [str(r["arm_id"]) for r in arm_rows]
    valid_faithful = [float(r.get("valid_exact_rate", 0.0)) * 100.0 for r in arm_rows]
    valid_unfaithful = [float(r.get("gap_over_all", 0.0)) * 100.0 for r in arm_rows]
    invalid = [max(0.0, 100.0 - float(r.get("validity_rate", 0.0)) * 100.0) for r in arm_rows]

    x = np.arange(len(arms))
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.bar(x, valid_faithful, label="Valid & exact (F1 = 1)", color=PALETTE[2])
    ax.bar(
        x,
        valid_unfaithful,
        bottom=valid_faithful,
        label="Valid but unfaithful (F1 < 1)",
        color=PALETTE[4],
    )
    ax.bar(
        x,
        invalid,
        bottom=np.array(valid_faithful) + np.array(valid_unfaithful),
        label="Invalid (SHACL fail / truncated)",
        color=PALETTE[1],
    )
    ax.set_xticks(x)
    ax.set_xticklabels(arms, rotation=20, ha="right")
    ax.set_ylabel("Share of entities (%)")
    suffix = " [Exploratory Pilot]" if exploratory else ""
    ax.set_title(f"RQ2: The Validity-Fidelity Gap Across Arms{suffix}")
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25)
    return _save(fig, out_dir, "fig06_validity_fidelity_gap")


def plot_daily_trajectories(
    daily_rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    exploratory: bool = False,
) -> tuple[Path, Path]:
    """Figure 7 (RQ3): Daily macro-F1 trajectories per arm."""
    by_arm: dict[str, list[tuple[int, float]]] = {}
    for r in daily_rows:
        by_arm.setdefault(str(r["arm_id"]), []).append((int(r["day"]), float(r["macro_f1"])))

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for idx, arm in enumerate(sorted(by_arm)):
        pts = sorted(by_arm[arm])
        ds = [p[0] for p in pts]
        vals = [p[1] for p in pts]
        ax.plot(ds, vals, marker="o", markersize=3.5, label=arm, color=PALETTE[idx % len(PALETTE)])
    ax.set_xlabel("Stream day")
    ax.set_ylabel("First-pass fidelity Macro-F1")
    suffix = " [Exploratory Pilot]" if exploratory else ""
    ax.set_title(f"RQ3: Prequential Daily Fidelity Trajectories{suffix}")
    ax.legend(frameon=False, ncol=3)
    ax.grid(alpha=0.25)
    return _save(fig, out_dir, "fig07_daily_trajectories")


def plot_cost_energy(
    arm_rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    exploratory: bool = False,
) -> tuple[Path, Path]:
    """Figure 9: GPU wall time (s) and energy (Wh) per arm."""
    arms = [str(r["arm_id"]) for r in arm_rows]
    wall_s = [float(r.get("wall_seconds", 0.0)) for r in arm_rows]
    wh = [float(r.get("energy_wh", 0.0)) for r in arm_rows]

    x = np.arange(len(arms))
    fig, ax1 = plt.subplots(figsize=(7.2, 3.6))
    ax1.bar(x - 0.18, wall_s, width=0.35, label="Wall time (s)", color=PALETTE[0])
    ax1.set_ylabel("Wall time (s)", color=PALETTE[0])
    ax1.set_xticks(x)
    ax1.set_xticklabels(arms, rotation=20, ha="right")

    ax2 = ax1.twinx()
    ax2.bar(x + 0.18, wh, width=0.35, label="Energy (Wh)", color=PALETTE[1])
    ax2.set_ylabel("GPU energy (Wh)", color=PALETTE[1])
    suffix = " [Exploratory Pilot]" if exploratory else ""
    ax1.set_title(f"Compute Time and Measured GPU Energy by Arm{suffix}")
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
