# ruff: noqa: E501
"""Generate publication-grade vector architecture diagrams (PDF + 300-DPI PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8.5,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _rbox(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = "#FFFFFF",
    ec: str = "#334155",
    lw: float = 1.25,
    ls: str = "-",
    pad: float = 0.004,
    rounding: float = 0.012,
    zorder: int = 3,
    alpha: float = 1.0,
):
    patch = FancyBboxPatch(
        (x + pad, y + pad),
        w - 2 * pad,
        h - 2 * pad,
        boxstyle=f"round,pad={pad},rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
        alpha=alpha,
    )
    ax.add_patch(patch)
    return patch


def _arrow(
    ax,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = "#334155",
    lw: float = 1.4,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 5,
    ms: float = 10.5,
):
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle=f"-|>,head_length={ms * 0.50:.1f},head_width={ms * 0.29:.1f}",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(arr)
    return arr


def _ortho_arrow(
    ax,
    pts: list[tuple[float, float]],
    *,
    color: str,
    lw: float = 1.2,
    ls: str = "-",
    zorder: int = 4,
    ms: float = 9.5,
):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=zorder, solid_joinstyle="round")
    _arrow(
        ax,
        pts[-2][0],
        pts[-2][1],
        pts[-1][0],
        pts[-1][1],
        color=color,
        lw=lw,
        ls=ls,
        zorder=zorder,
        ms=ms,
    )


def _badge(ax, x: float, y: float, text: str, *, fc: str, tc: str = "#FFFFFF", fs: float = 6.5):
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold",
        color=tc,
        zorder=8,
        bbox=dict(
            boxstyle="round,pad=0.22,rounding_size=0.35", facecolor=fc, edgecolor="#FFFFFF", lw=0.7
        ),
    )


def _pill(
    ax,
    x: float,
    y: float,
    text: str,
    *,
    color: str = "#334155",
    fc: str = "#FFFFFF",
    fs: float = 6.0,
    bold: bool = False,
):
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=color,
        zorder=7,
        bbox=dict(
            boxstyle="round,pad=0.14,rounding_size=0.25", facecolor=fc, edgecolor="none", alpha=0.92
        ),
    )


def build_fig01_architecture(out_dir: Path) -> None:
    """Figure 1: End-to-end SemStream architecture and the three SHACL enforcement loci."""
    fig, ax = plt.subplots(figsize=(11.8, 5.65))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Background Zones with wide clean horizontal corridors between rows
    # Corridor 1 (top <-> mid): y = 0.665 .. 0.725
    # Corridor 2 (mid <-> bot): y = 0.310 .. 0.370
    _rbox(
        ax,
        0.015,
        0.725,
        0.97,
        0.250,
        fc="#EFF6FF",
        ec="#93C5FD",
        lw=1.0,
        ls="--",
        rounding=0.016,
        zorder=1,
    )
    ax.text(
        0.028,
        0.960,
        "SYMBOLIC SPECIFICATION  &  LOCUS 1 — CONSTRAIN",
        fontsize=7.2,
        fontweight="bold",
        color="#1E40AF",
        va="top",
    )

    _rbox(
        ax, 0.015, 0.372, 0.97, 0.292, fc="#F8FAFC", ec="#CBD5E1", lw=1.0, rounding=0.016, zorder=1
    )
    ax.text(
        0.028,
        0.649,
        "ONLINE STREAM (DAY $d$, ENTITY $t$) — PREQUENTIAL",
        fontsize=6.9,
        fontweight="bold",
        color="#334155",
        va="top",
    )

    _rbox(
        ax,
        0.015,
        0.025,
        0.235,
        0.282,
        fc="#F5F3FF",
        ec="#C4B5FD",
        lw=1.0,
        ls="--",
        rounding=0.016,
        zorder=1,
    )
    ax.text(0.028, 0.292, "BASELINES", fontsize=7.0, fontweight="bold", color="#5B21B6", va="top")

    _rbox(
        ax,
        0.275,
        0.025,
        0.710,
        0.282,
        fc="#FFF7ED",
        ec="#FDBA74",
        lw=1.0,
        ls="--",
        rounding=0.016,
        zorder=1,
    )
    ax.text(
        0.625,
        0.292,
        "LOCUS 3 — DAY-END LEARNING & GATING",
        fontsize=7.0,
        fontweight="bold",
        color="#9A3412",
        va="top",
        ha="center",
    )

    # --- TOP ZONE (y = 0.750 .. 0.922, h = 0.172) ---
    _rbox(ax, 0.035, 0.750, 0.215, 0.172, fc="#FFFFFF", ec="#0F766E", lw=1.45)
    ax.text(
        0.1425,
        0.876,
        "Pinned Spec $(S_t, K)$",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.1425,
        0.810,
        "4 closed SHACL shapes (.ttl)\nSchema.org JSON-LD 1.1\n3,103 terms (SHA-256 locked)",
        ha="center",
        va="center",
        fontsize=6.7,
        color="#475569",
        linespacing=1.35,
    )

    _rbox(ax, 0.305, 0.750, 0.295, 0.172, fc="#DBEAFE", ec="#1D4ED8", lw=1.65)
    _badge(ax, 0.352, 0.922, "LOCUS 1", fc="#1D4ED8")
    _badge(ax, 0.548, 0.922, "A1, A6", fc="#0369A1")
    ax.text(
        0.4525,
        0.876,
        "Context-Relative Compiler",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#1E3A8A",
    )
    ax.text(
        0.4525,
        0.808,
        r"$\mathrm{compile}_p(S_t, K, C_0) \rightarrow$ JSON Schema"
        + "\nProfiles: check & decode (Thm. 1)\n0 / 40,000 unsound (vs. pySHACL)",
        ha="center",
        va="center",
        fontsize=6.6,
        color="#1E40AF",
        linespacing=1.35,
    )

    _rbox(ax, 0.655, 0.750, 0.305, 0.172, fc="#FFFFFF", ec="#1D4ED8", lw=1.35)
    ax.text(
        0.8075,
        0.876,
        "Prompt & Token-Logit Mask",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.8075,
        0.808,
        "Required keys ordered first (from AST)\nllguidance bitmask (A1, A6)\nUnmasked greedy decode (A0, A2–A5)",
        ha="center",
        va="center",
        fontsize=6.6,
        color="#475569",
        linespacing=1.35,
    )

    # --- MIDDLE ZONE (y = 0.402 .. 0.592, h = 0.190) ---
    # 6 boxes with generous 0.032 gaps so arrows and labels never touch borders!
    # x: [0.032, 0.165] (w=0.133), [0.197, 0.327] (w=0.130), [0.359, 0.525] (w=0.166),
    #    [0.561, 0.695] (w=0.134), [0.731, 0.858] (w=0.127), [0.892, 0.968] (w=0.076)
    _rbox(ax, 0.032, 0.402, 0.133, 0.190, fc="#FFFFFF", ec="#475569", lw=1.35)
    ax.text(
        0.0985,
        0.548,
        "API Stream",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.0985,
        0.468,
        "DataCite · Zenodo\nHF Croissant · Lever\n(+ WDC legacy)\n28d × 120 = 3,360",
        ha="center",
        va="center",
        fontsize=6.35,
        color="#475569",
        linespacing=1.35,
    )

    _rbox(ax, 0.197, 0.402, 0.130, 0.190, fc="#FFFFFF", ec="#475569", lw=1.35)
    ax.text(
        0.262,
        0.548,
        "Payload View",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.262,
        0.468,
        "Shape-independent\nview $x_t$ ($\\leq$ 768 tok)\nHTML strip & cap\nFingerprint $h(x_t)$",
        ha="center",
        va="center",
        fontsize=6.35,
        color="#475569",
        linespacing=1.35,
    )

    _rbox(ax, 0.359, 0.402, 0.166, 0.190, fc="#E0F2FE", ec="#0284C7", lw=1.65)
    ax.text(
        0.442,
        0.548,
        "4-bit NF4 SLM",
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color="#0C4A6E",
    )
    ax.text(
        0.442,
        0.468,
        r"Active adapter $\theta_{d-1}$"
        + "\nPhi-4-mini (3.8B)\nQwen2.5-3B / SmolLM2\nGreedy, B=8, $\\leq$320 tok",
        ha="center",
        va="center",
        fontsize=6.35,
        color="#0369A1",
        linespacing=1.35,
    )

    _rbox(ax, 0.561, 0.402, 0.134, 0.190, fc="#CCFBF1", ec="#0F766E", lw=1.55)
    ax.text(
        0.628,
        0.548,
        "Offline pySHACL",
        ha="center",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color="#134E4A",
    )
    ax.text(
        0.628,
        0.468,
        r"$\mathrm{rdf}_K(y_t) \models S_t$ ?"
        + "\ninference='none'\nNon-vacuous root $C_t$\n(Def. 1; 1st pass)",
        ha="center",
        va="center",
        fontsize=6.3,
        color="#0F766E",
        linespacing=1.35,
    )

    _rbox(ax, 0.731, 0.402, 0.127, 0.190, fc="#DCFCE7", ec="#15803D", lw=1.65)
    _badge(ax, 0.7945, 0.592, "LOCUS 2", fc="#15803D")
    ax.text(
        0.7945,
        0.546,
        "Grounded Repair",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color="#14532D",
    )
    ax.text(
        0.7945,
        0.466,
        "AST operators\n0 ungrounded\ninsertions\nOutput: $\\tilde{y}_t$",
        ha="center",
        va="center",
        fontsize=6.3,
        color="#166534",
        linespacing=1.35,
    )

    _rbox(ax, 0.892, 0.402, 0.076, 0.190, fc="#0F172A", ec="#0F172A", lw=1.3)
    ax.text(
        0.930,
        0.528,
        "KG\nStore",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#FFFFFF",
        linespacing=1.2,
    )
    ax.text(
        0.930,
        0.452,
        "Eval &\nQueries",
        ha="center",
        va="center",
        fontsize=6.5,
        color="#CBD5E1",
        linespacing=1.25,
    )

    # --- BOTTOM-LEFT ZONE (y = 0.052 .. 0.252, h = 0.200) ---
    _rbox(ax, 0.032, 0.052, 0.201, 0.200, fc="#EDE9FE", ec="#6D28D9", lw=1.5)
    _badge(ax, 0.1325, 0.252, "BMAP / BRULES", fc="#6D28D9")
    ax.text(
        0.1325,
        0.202,
        "Mapping & Rules",
        ha="center",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color="#4C1D95",
    )
    ax.text(
        0.1325,
        0.126,
        "BMAP: 1× SLM synthesis\nper unseen $h(x_t)$; 10-op DSL\nreuse-if-valid (pure Python)\nBRULES: static rule floor",
        ha="center",
        va="center",
        fontsize=6.25,
        color="#5B21B6",
        linespacing=1.35,
    )

    # --- BOTTOM-RIGHT ZONE (y = 0.052 .. 0.252, h = 0.200) ---
    # 3 boxes with generous 0.044 gaps!
    # [0.295, 0.485] (w=0.190), [0.529, 0.722] (w=0.193), [0.766, 0.965] (w=0.199)
    _rbox(ax, 0.295, 0.052, 0.190, 0.200, fc="#FEF3C7", ec="#B45309", lw=1.6)
    ax.text(
        0.390,
        0.212,
        "Promotion Gate",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#78350F",
    )
    ax.text(
        0.390,
        0.182,
        r"$\mathcal{G}(\theta_{\mathrm{cand}}, \theta_{d-1})$",
        ha="center",
        va="center",
        fontsize=7.0,
        color="#92400E",
    )
    ax.text(
        0.390,
        0.116,
        "LabelFreeGate (A2–A5):\n  holdout ($n$=100, 0 labels)\n  valid + gnd + meta (3 sigs)\nGoldGate (A2G): val ($n$=200)",
        ha="center",
        va="center",
        fontsize=6.1,
        color="#92400E",
        linespacing=1.32,
    )

    _rbox(ax, 0.529, 0.052, 0.193, 0.200, fc="#FFEDD5", ec="#C2410C", lw=1.65)
    _badge(ax, 0.6255, 0.252, "LOCUS 3", fc="#C2410C")
    ax.text(
        0.6255,
        0.204,
        "Isolated QLoRA Update",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#7C2D12",
    )
    ax.text(
        0.6255,
        0.126,
        "Fresh subprocess (no OOM)\n"
        + r"$\mathcal{B}_{\mathrm{target}} \cup 20\%\,\mathcal{R}$"
        + "\n"
        + r"$r=8,\;\alpha=32,\;\mathrm{lr}=2\!\times\!10^{-4}$"
        + "\nMasked target-only loss",
        ha="center",
        va="center",
        fontsize=6.2,
        color="#9A3412",
        linespacing=1.34,
    )

    _rbox(ax, 0.766, 0.052, 0.199, 0.200, fc="#FFFFFF", ec="#C2410C", lw=1.45)
    ax.text(
        0.8655,
        0.204,
        "Target Builder & Buffer",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#7C2D12",
    )
    ax.text(
        0.8655,
        0.126,
        r"A2/A2G: repaired $\tilde{y}_t$ (USD 0)"
        + "\nA3: teacher API  |  A4: gold\nA5: valid-only placebo\n"
        + r"Trigger: $|\mathcal{B}_{\mathrm{target}}| \geq 25$",
        ha="center",
        va="center",
        fontsize=6.2,
        color="#9A3412",
        linespacing=1.34,
    )

    # --- CLEAN ORTHOGONAL / STRAIGHT ARROWS (zero text collisions!) ---
    # Top flow
    _arrow(ax, 0.251, 0.836, 0.304, 0.836, color="#0F766E")
    _arrow(ax, 0.601, 0.836, 0.654, 0.836, color="#1D4ED8")

    # Compiler -> SLM (straight down in empty corridor space)
    _arrow(ax, 0.442, 0.749, 0.442, 0.594, color="#1D4ED8", lw=1.65)
    _pill(ax, 0.442, 0.695, "token mask", color="#1D4ED8", fs=6.1, bold=True)

    # Prompt -> SLM (orthogonal via corridor)
    _ortho_arrow(
        ax,
        [(0.740, 0.749), (0.740, 0.695), (0.502, 0.695), (0.502, 0.594)],
        color="#475569",
        lw=1.1,
        ls=":",
        ms=8.5,
    )
    _pill(ax, 0.585, 0.695, "prompt", color="#475569", fs=5.8)

    # Spec -> pySHACL (orthogonal via corridor)
    _ortho_arrow(
        ax,
        [(0.1425, 0.749), (0.1425, 0.710), (0.628, 0.710), (0.628, 0.594)],
        color="#0F766E",
        lw=1.1,
        ls="--",
        ms=8.5,
    )
    _pill(ax, 0.315, 0.710, r"spec $(S_t, K)$", color="#0F766E", fs=5.8)

    # Middle flow (all in clean 0.032 gaps)
    _arrow(ax, 0.166, 0.497, 0.196, 0.497, color="#334155")
    _arrow(ax, 0.328, 0.497, 0.358, 0.497, color="#334155")
    _arrow(ax, 0.526, 0.497, 0.560, 0.497, color="#0284C7", lw=1.55)
    _pill(ax, 0.543, 0.528, "$y_t$", color="#0284C7", fc="#F8FAFC", fs=6.8, bold=True)
    _arrow(ax, 0.696, 0.485, 0.730, 0.485, color="#B91C1C", lw=1.45)
    _pill(ax, 0.713, 0.452, "fail", color="#B91C1C", fc="#F8FAFC", fs=6.1, bold=True)
    _arrow(ax, 0.859, 0.497, 0.891, 0.497, color="#15803D", lw=1.5)
    _pill(ax, 0.875, 0.465, r"$\tilde{y}_t$", color="#15803D", fc="#F8FAFC", fs=6.7, bold=True)

    # Valid bypass strictly above LOCUS 2 badge via y = 0.628 (well inside middle zone!)
    _ortho_arrow(
        ax,
        [(0.665, 0.593), (0.665, 0.628), (0.930, 0.628), (0.930, 0.594)],
        color="#0F766E",
        lw=1.25,
        ls="--",
        ms=9.0,
    )
    _pill(
        ax,
        0.795,
        0.630,
        "if valid (pass directly)",
        color="#0F766E",
        fc="#F8FAFC",
        fs=6.0,
        bold=True,
    )

    # Bottom-left baseline arrows (routed strictly in corridor y = 0.340 — ZERO box crossings!)
    _ortho_arrow(
        ax,
        [(0.235, 0.401), (0.235, 0.340), (0.1325, 0.340), (0.1325, 0.254)],
        color="#6D28D9",
        lw=1.25,
        ms=9.0,
    )
    _pill(ax, 0.182, 0.340, "$h(x_t)$", color="#6D28D9", fs=6.0, bold=True)
    _ortho_arrow(
        ax,
        [(0.205, 0.253), (0.205, 0.324), (0.595, 0.324), (0.595, 0.400)],
        color="#6D28D9",
        lw=1.05,
        ls=":",
        ms=8.5,
    )
    _pill(ax, 0.300, 0.324, "DSL output", color="#6D28D9", fs=5.6)

    # Locus 3 feed arrows (in corridor y = 0.315 .. 0.370)
    _ortho_arrow(
        ax,
        [(0.652, 0.401), (0.652, 0.342), (0.815, 0.342), (0.815, 0.254)],
        color="#0F766E",
        lw=1.15,
        ls="--",
        ms=8.5,
    )
    _pill(
        ax,
        0.725,
        0.342,
        r"valid $\rightarrow \mathcal{B}_{\mathrm{replay}}$",
        color="#0F766E",
        fs=5.8,
    )

    _arrow(ax, 0.835, 0.401, 0.895, 0.254, color="#C2410C", lw=1.45)
    _pill(ax, 0.888, 0.342, r"admitted $\hat{y}_t$", color="#C2410C", fs=6.0, bold=True)

    # Target Builder -> QLoRA -> Gate -> SLM
    _arrow(ax, 0.765, 0.152, 0.723, 0.152, color="#C2410C", lw=1.6)
    _arrow(ax, 0.528, 0.152, 0.486, 0.152, color="#B45309", lw=1.6)
    _pill(ax, 0.507, 0.180, r"$\theta_{\mathrm{cand}}$", color="#7C2D12", fc="#FFF7ED", fs=6.2, bold=True)

    _arrow(ax, 0.415, 0.253, 0.415, 0.400, color="#B45309", lw=1.7)
    _pill(ax, 0.415, 0.352, r"promote $\theta_d$ (A6 replays)", color="#92400E", fs=5.9, bold=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_dir / "fig01_architecture.pdf", format="pdf", bbox_inches="tight", pad_inches=0.05
    )
    fig.savefig(
        out_dir / "fig01_architecture.png",
        format="png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.05,
    )
    plt.close(fig)


def build_fig02_arms_gate(out_dir: Path) -> None:
    """Figure 2: Visual anatomy of the 10 experimental arms and LabelFreeGate signals."""
    fig = plt.figure(figsize=(11.4, 4.4))
    fig.patch.set_facecolor("#FFFFFF")

    # Left panel: 10-arm experimental design matrix
    ax = fig.add_axes([0.02, 0.08, 0.60, 0.84])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.0,
        0.965,
        "(a)  Ten-Arm Controlled Experimental Matrix (84 Runs: 60 Primary + 24 Replication)",
        fontsize=8.7,
        fontweight="bold",
        color="#0F172A",
        va="top",
    )

    cols = [
        ("Arm", 0.00, 0.115),
        ("Decoder", 0.12, 0.175),
        ("Training Targets", 0.30, 0.215),
        ("Gate", 0.52, 0.145),
        ("API $", 0.67, 0.085),
        ("Scientific Role", 0.76, 0.24),
    ]
    y_hdr = 0.835
    for label, cx, cw in cols:
        _rbox(
            ax,
            cx + 0.003,
            y_hdr,
            cw - 0.006,
            0.068,
            fc="#1E293B",
            ec="none",
            pad=0.002,
            rounding=0.008,
        )
        ax.text(
            cx + cw / 2,
            y_hdr + 0.034,
            label,
            ha="center",
            va="center",
            fontsize=7.0,
            fontweight="bold",
            color="#FFFFFF",
        )

    rows = [
        (
            "A0*",
            "Free (greedy)",
            "None (frozen)",
            "—",
            r"\$0",
            "Causal control",
            "#F1F5F9",
            "#334155",
        ),
        (
            "A1*",
            "llguidance mask",
            "None (frozen)",
            "—",
            r"\$0",
            "Constrain only (SOTA)",
            "#DBEAFE",
            "#1E40AF",
        ),
        (
            "A2*",
            "Free (greedy)",
            "SHACL repair",
            "Label-free",
            r"\$0",
            "Ours: self-supervised",
            "#DCFCE7",
            "#166534",
        ),
        (
            "A2G",
            "Free (greedy)",
            "SHACL repair",
            "Gold (val)",
            r"\$0",
            "Gate ablation",
            "#D1FAE5",
            "#065F46",
        ),
        (
            "A3",
            "Free (greedy)",
            "Teacher relay (Opus 5.5)",
            "Label-free",
            "Paid",
            "Teacher distillation",
            "#FEE2E2",
            "#991B1B",
        ),
        (
            "A4",
            "Free (greedy)",
            "Provider gold",
            "Label-free",
            r"\$0†",
            "Gold targets (gated)",
            "#FEF3C7",
            "#92400E",
        ),
        (
            "A5*",
            "Free (greedy)",
            "Valid-only outputs",
            "Label-free",
            r"\$0",
            "Causal placebo",
            "#F3F4F6",
            "#4B5563",
        ),
        (
            "A6",
            "llguidance mask",
            "Replay of A2 LoRA",
            "Inherited",
            r"\$0",
            "Ours: Learn + Constrain",
            "#BBF7D0",
            "#14532D",
        ),
        (
            "BMAP",
            "None (DSL)",
            "1× synthesis/schema",
            "—",
            r"\$0",
            "Declarative mapping",
            "#EDE9FE",
            "#5B21B6",
        ),
        (
            "BRULES",
            "None (rules)",
            "Static heuristics",
            "—",
            r"\$0",
            "Rule-based floor",
            "#F5F3FF",
            "#6D28D9",
        ),
    ]
    rh = 0.068
    gap = 0.009
    for i, (arm, dec, tgt, gate, cost, role, fc, tc) in enumerate(rows):
        ry = y_hdr - (i + 1) * (rh + gap)
        vals = [arm, dec, tgt, gate, cost, role]
        for j, ((_, cx, cw), val) in enumerate(zip(cols, vals)):
            cell_fc = fc if j in (0, 5) else ("#FFFFFF" if i % 2 == 0 else "#F8FAFC")
            if j == 2 and arm in ("A2*", "A2G", "A6"):
                cell_fc = "#F0FDF4"
            if j == 1 and "llguidance" in val:
                cell_fc = "#EFF6FF"
            if j == 4 and cost == "Paid":
                cell_fc = "#FEF2F2"
            _rbox(
                ax,
                cx + 0.003,
                ry,
                cw - 0.006,
                rh,
                fc=cell_fc,
                ec="#CBD5E1",
                lw=0.6,
                pad=0.001,
                rounding=0.006,
            )
            disp = val.replace(r"\$", "$")
            ax.text(
                cx + cw / 2,
                ry + rh / 2,
                disp,
                ha="center",
                va="center",
                fontsize=6.55 if j > 0 else 7.0,
                fontweight="bold" if j == 0 else "normal",
                color=tc if j == 0 else "#1E293B",
            )
    ax.text(
        0.0,
        0.012,
        "* Replicated on Qwen2.5-3B and SmolLM2-1.7B (3 seeds each); all 10 arms run on Phi-4-mini (6 seeds).  † A4 uses reference gold labels (no paid API).",
        fontsize=6.0,
        color="#64748B",
        style="italic",
    )

    # Right panel: LabelFreeGate & Prequential Decision Diagram
    ax2 = fig.add_axes([0.65, 0.08, 0.33, 0.84])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")

    ax2.text(
        0.0,
        0.965,
        "(b)  Label-Free Promotion Gate",
        fontsize=8.7,
        fontweight="bold",
        color="#0F172A",
        va="top",
    )

    _rbox(ax2, 0.04, 0.765, 0.92, 0.130, fc="#FFF7ED", ec="#C2410C", lw=1.4)
    ax2.text(
        0.50,
        0.850,
        r"Candidate $\theta_{\mathrm{cand}}$ vs. Incumbent $\theta_{d-1}$",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color="#7C2D12",
    )
    ax2.text(
        0.50,
        0.800,
        "Evaluated on unlabeled holdout ($n$=100)\nZero gold files accessed (static guard)",
        ha="center",
        va="center",
        fontsize=6.4,
        color="#9A3412",
        linespacing=1.3,
    )

    sigs = [
        (
            "SHACL Valid.",
            r"$\mathrm{Val}_{S,K}(y)=1$" + "\n" + r"$\mathrm{tol}=0.00$",
            0.04,
            "#CCFBF1",
            "#0F766E",
        ),
        (
            "Grounding",
            r"$s_{\mathrm{gnd}}(x, y)$" + "\n" + r"$\mathrm{tol}=0.02$",
            0.355,
            "#DBEAFE",
            "#1D4ED8",
        ),
        (
            "Metamorphic",
            "perm / sub / dist (n=20)\n" + r"$\mathrm{tol}=0.05$",
            0.67,
            "#FEF3C7",
            "#B45309",
        ),
    ]
    land_xs = [0.28, 0.50, 0.72]
    for (title, desc, sx, sfc, sec), lx in zip(sigs, land_xs):
        _rbox(ax2, sx, 0.515, 0.29, 0.175, fc=sfc, ec=sec, lw=1.25, pad=0.004)
        ax2.text(
            sx + 0.145,
            0.640,
            title,
            ha="center",
            va="center",
            fontsize=6.5,
            fontweight="bold",
            color="#0F172A",
        )
        ax2.text(
            sx + 0.145,
            0.568,
            desc,
            ha="center",
            va="center",
            fontsize=5.85,
            color="#334155",
            linespacing=1.35,
        )
        _arrow(ax2, sx + 0.145, 0.763, sx + 0.145, 0.692, color=sec, lw=1.15, ms=8.5)
        _arrow(ax2, sx + 0.145, 0.513, lx, 0.432, color=sec, lw=1.1, ms=8.5)

    _rbox(ax2, 0.06, 0.295, 0.88, 0.135, fc="#F8FAFC", ec="#334155", lw=1.4)
    ax2.text(
        0.50,
        0.388,
        "Conjunctive No-Regression Check",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color="#0F172A",
    )
    ax2.text(
        0.50,
        0.335,
        r"$s_k(\theta_{\mathrm{cand}}) \geq s_k(\theta_{d-1}) - \mathrm{tol}_k$"
        + "\n"
        + r"$\forall k \in \{\mathrm{val},\,\mathrm{gnd},\,\mathrm{meta}\}$",
        ha="center",
        va="center",
        fontsize=6.25,
        color="#475569",
        linespacing=1.35,
    )

    _rbox(ax2, 0.05, 0.095, 0.41, 0.120, fc="#DCFCE7", ec="#15803D", lw=1.5)
    ax2.text(
        0.255,
        0.172,
        "PROMOTE",
        ha="center",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color="#14532D",
    )
    ax2.text(
        0.255,
        0.126,
        r"$\theta_d \leftarrow \theta_{\mathrm{cand}}$",
        ha="center",
        va="center",
        fontsize=7.0,
        color="#166534",
    )

    _rbox(ax2, 0.54, 0.095, 0.41, 0.120, fc="#FEE2E2", ec="#B91C1C", lw=1.5)
    ax2.text(
        0.745,
        0.172,
        "REJECT",
        ha="center",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color="#7F1D1D",
    )
    ax2.text(
        0.745,
        0.126,
        r"retain $\theta_{d-1}$",
        ha="center",
        va="center",
        fontsize=6.7,
        color="#991B1B",
    )

    _arrow(ax2, 0.34, 0.293, 0.255, 0.217, color="#15803D", lw=1.55)
    _pill(ax2, 0.255, 0.258, "pass", color="#15803D", fs=6.2, bold=True)
    _arrow(ax2, 0.66, 0.293, 0.745, 0.217, color="#B91C1C", lw=1.55)
    _pill(ax2, 0.745, 0.258, "fail", color="#B91C1C", fs=6.2, bold=True)

    ax2.text(
        0.50,
        0.024,
        "Coverage (s_cov) was pilot diagnostic E08 only.\nA2G replaces this with GoldGate (val, n=200).",
        ha="center",
        va="center",
        fontsize=6.05,
        color="#64748B",
        style="italic",
        linespacing=1.3,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig02_arms_gate.pdf", format="pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(
        out_dir / "fig02_arms_gate.png", format="png", dpi=300, bbox_inches="tight", pad_inches=0.05
    )
    plt.close(fig)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "paper" / "figures"
    build_fig01_architecture(out)
    build_fig02_arms_gate(out)
    print("Generated refined fig01_architecture and fig02_arms_gate")
