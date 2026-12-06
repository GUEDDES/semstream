"""Fail-fast report aggregator generating all LaTeX tables, CSVs, figures, and numbers.tex (E19).

Strictly raises `FileNotFoundError` whenever any required result artifact is missing,
preventing silent generation of partial or stale tables.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from semstream.config import (
    ArmConfig,
    DatasetConfig,
    HypothesesConfig,
    StudyConfig,
    load_yaml_config,
)
from semstream.io.jsonl import read_jsonl
from semstream.report.figures import generate_all_figures
from semstream.report.numbers import write_numbers_tex


def _require_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Required report artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _esc(text: str) -> str:
    return text.replace("_", r"\_")


def _write_tex(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tex.tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def _extract_fragment_counts(frag: dict[str, Any]) -> dict[str, tuple[int, int, int]]:
    """Support both E04 `{"shapes": {s: {"constructs": [...]}}}` and simplified test dicts."""
    shapes_map = frag["shapes"] if isinstance(frag.get("shapes"), dict) else frag
    out: dict[str, tuple[int, int, int]] = {}
    for shape, entry in sorted(shapes_map.items()):
        if not isinstance(entry, dict):
            continue
        if isinstance(entry.get("constructs"), list):
            comp = sum(
                int(c.get("count", 1)) for c in entry["constructs"] if c.get("status") == "compiled"
            )
            approx = sum(
                int(c.get("count", 1))
                for c in entry["constructs"]
                if c.get("status") == "approximated"
            )
            excl = sum(
                int(c.get("count", 1)) for c in entry["constructs"] if c.get("status") == "excluded"
            )
            out[shape] = (comp, approx, excl)
        else:
            out[shape] = (
                len(entry.get("compiled", [])),
                len(entry.get("approximated", [])),
                len(entry.get("excluded", [])),
            )
    return out


def _render_tab02_fragment(frag: dict[str, Any]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{SHACL-to-JSON-Schema fragment coverage across the four target shapes.}",
        r"\label{tab:fragment}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Shape & Compiled (exact) & Approximated (sound) & Excluded (extended) \\",
        r"\midrule",
    ]
    for shape, (comp, approx, excl) in _extract_fragment_counts(frag).items():
        lines.append(f"{_esc(shape)} & {comp} & {approx} & {excl} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def _render_tab03_benchmark(stats: dict[str, Any]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{SemStream-Pairs v1 statistics by source and target Schema.org class.}",
        r"\label{tab:benchmark}",
        r"\begin{tabular}{lllrrrrr}",
        r"\toprule",
        r"Source & Class & Gold & Built & Stream & p99 tok & Max tok & Accept. (\%) \\",
        r"\midrule",
    ]
    by_src = stats["by_source"]
    for src in sorted(by_src):
        s = by_src[src]
        tb = s["token_budget"]
        norm = s["normalization"]
        lines.append(
            f"{src} & {s['target_class']} & {s['provenance']} & {s['total_built']} & "
            f"{s['counts']['stream']} & {tb['p99']} & {tb['max']} & "
            f"{norm['acceptance_rate'] * 100:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def _render_tab04_arms(arms: Sequence[ArmConfig]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Experimental arms comparing constrain, repair, learn, and mapping baselines.}",
        r"\label{tab:arms}",
        r"\begin{tabular}{llllll}",
        r"\toprule",
        r"Arm & Decoder & Materialize & Targets & Gate & Role \\",
        r"\midrule",
    ]
    roles = {
        "A0": "Frozen causal control",
        "A1": "Constrain only",
        "A2": "Learn (shape repair + label-free gate)",
        "A2G": "Learn (gold-gated ablation)",
        "A3": "Teacher-supervised reference",
        "A4": "Gold-supervised ceiling",
        "A5": "Valid-only placebo",
        "A6": "Learn then constrain (A2 replay)",
        "BMAP": "Declarative mapping synthesis",
        "BRULES": "Legacy rule-based floor",
    }
    for a in arms:
        targets = a.learning.targets if a.learning else "none"
        gate = a.learning.gate.type if (a.learning and a.learning.gate) else "none"
        lines.append(
            f"{a.arm_id} & {a.decoder} & {_esc(a.materialize)} & "
            f"{_esc(targets)} & {_esc(gate)} & "
            f"{roles.get(a.arm_id.upper(), '')} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def _render_tab05_hypotheses(hyp_cfg: HypothesesConfig, verdicts: dict[str, str]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Pre-registered hypotheses, statistical tests, margins, and verdicts.}",
        r"\label{tab:hypotheses}",
        r"\begin{tabular}{llllll}",
        r"\toprule",
        r"ID & RQ & Metric & Test & Margin & Verdict \\",
        r"\midrule",
    ]
    for h in hyp_cfg.hypotheses:
        m = f"{h.margin:.2f}" if h.margin is not None else "--"
        v = verdicts.get(h.id, "pending_confirmatory")
        lines.append(f"{h.id} & {h.rq} & {_esc(h.metric)} & {_esc(h.test)} & {m} & {_esc(v)} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def _render_tab06_main(arm_rows: Sequence[dict[str, Any]], *, exploratory: bool) -> str:
    cap = (
        "Exploratory pilot results by arm (first pass and downstream KG queries)."
        if exploratory
        else "Confirmatory first-pass validity, fidelity, gap, and downstream KG query F1 by arm."
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{cap}}}",
        r"\label{tab:main_results}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Arm & Valid (\%) & Trunc. (\%) & Macro-F1 & Micro-F1 & Gap|Valid (\%) & KG F1 \\",
        r"\midrule",
    ]
    for r in arm_rows:
        lines.append(
            f"{r['arm_id']} & {r['validity_rate'] * 100:.2f} & {r['truncation_rate'] * 100:.2f} & "
            f"{r['macro_f1']:.4f} & {r['micro_f1']:.4f} & {r['gap_over_valid'] * 100:.2f} & "
            f"{r['downstream_kg_f1']:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def _render_tab09_cost(arm_rows: Sequence[dict[str, Any]], *, exploratory: bool) -> str:
    tag = " (exploratory pilot)" if exploratory else ""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{Wall-clock time, latency, peak VRAM, and measured GPU energy{tag}.}}",
        r"\label{tab:costs}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Arm & Wall (s) & Latency (s/ent) & Peak VRAM (GB) & Energy (Wh) \\",
        r"\midrule",
    ]
    for r in arm_rows:
        lines.append(
            f"{r['arm_id']} & {r['wall_seconds']:.1f} & {r['latency_s_per_ent']:.2f} & "
            f"{r['peak_vram_gb']:.3f} & {r['energy_wh']:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def build_full_report(
    *,
    study_config_path: Path,
    results_dir: Path,
    out_dir: Path,
    configs_dir: Path = Path("configs"),
    dataset_dir: Path = Path("data/built/semstream_pairs_v1"),
    fragment_report_path: Path = Path("build/fragment_report.json"),
    pilot_signals_path: Path | None = None,
    pilot_repair_path: Path | None = None,
) -> dict[str, Any]:
    """Build all tables, CSVs, figures, and `numbers.tex` with strict fail-fast checks."""
    study = load_yaml_config(study_config_path, StudyConfig)
    ds_cfg = load_yaml_config(configs_dir / "datasets" / f"{study.dataset}.yaml", DatasetConfig)
    hyp_cfg = load_yaml_config(configs_dir / "prereg" / "hypotheses.yaml", HypothesesConfig)
    arm_cfgs = [
        load_yaml_config(configs_dir / "arms" / f"{aid.lower()}.yaml", ArmConfig)
        for aid in study.arms
    ]

    frag = _require_json(fragment_report_path)
    stats = _require_json(dataset_dir / "stats.json")
    _require_json(dataset_dir / "manifest.json")

    exploratory = "pilot" in study.study_id.lower()
    study_root = Path(results_dir) / study.study_id / study.primary_model

    # Aggregate every required arm across configured seeds (FAIL-FAST if any run is missing!)
    arm_rows: list[dict[str, Any]] = []
    daily_rows: list[dict[str, Any]] = []
    macros: dict[str, Any] = {
        "dataset_total_entities": stats["total_entities"],
        "dataset_stream_entities": stats["split_counts"]["stream"],
        "dataset_pilot_entities": stats["split_counts"]["pilot"],
        "dataset_val_entities": stats["split_counts"]["val"],
        "dataset_holdout_entities": stats["split_counts"]["holdout"],
        "dataset_human_sample": stats["human_sample_count"],
        "dataset_token_max": stats["token_budget"]["max"],
        "dataset_token_p99": stats["token_budget"]["p99"],
        "dataset_token_within_pct": f"{stats['token_budget']['within_budget_ratio'] * 100:.1f}",
        "protocol_primary_seeds": len(hyp_cfg.seeds),
        "protocol_alpha": f"{hyp_cfg.alpha:.2f}",
    }

    for aid in study.arms:
        seed_summaries: list[dict[str, Any]] = []
        seed_costs: list[dict[str, Any]] = []
        day_f1_acc: dict[int, list[float]] = defaultdict(list)

        for s in study.seeds:
            run_dir = study_root / aid / f"seed_{s}"
            ev = _require_json(run_dir / "eval_summary.json")
            cost = _require_json(run_dir / "cost.json")
            seed_summaries.append(ev)
            seed_costs.append(cost)
            scores_p = run_dir / "scores.jsonl"
            if scores_p.exists():
                for sr in read_jsonl(scores_p):
                    day_f1_acc[int(sr["day"])].append(float(sr["first_pass"]["f1"]))

        n_s = len(seed_summaries)
        val_rate = sum(x["first_pass"]["validity"]["validity_rate"] for x in seed_summaries) / n_s
        trunc_rate = (
            sum(x["first_pass"]["validity"]["truncation_rate"] for x in seed_summaries) / n_s
        )
        macro_f1 = (
            sum(x["first_pass"]["fidelity"]["overall"]["macro_f1"] for x in seed_summaries) / n_s
        )
        micro_f1 = (
            sum(x["first_pass"]["fidelity"]["overall"]["micro_f1"] for x in seed_summaries) / n_s
        )
        gap_valid = sum(x["first_pass"]["gap"]["gap_over_valid"] for x in seed_summaries) / n_s
        gap_all = sum(x["first_pass"]["gap"]["gap_over_all"] for x in seed_summaries) / n_s
        valid_exact = max(0.0, val_rate - gap_all)
        kg_f1 = (
            sum(x["first_pass"]["downstream_kg_queries"]["macro_f1"] for x in seed_summaries) / n_s
        )
        kg_fp = (
            sum(
                x["first_pass"]["downstream_kg_queries"]["valid_unfaithful_fp_count"]
                for x in seed_summaries
            )
            / n_s
        )
        n_ent = int(seed_summaries[0]["first_pass"]["validity"]["n"])
        wall_s = (
            sum(float(c.get("wall_seconds", c.get("elapsed_seconds", 0.0))) for c in seed_costs)
            / n_s
        )
        energy_wh = sum(float(c.get("energy_wh", 0.0)) for c in seed_costs) / n_s
        peak_vram = max(float(c.get("peak_vram_gb", 0.0)) for c in seed_costs)

        row = {
            "arm_id": aid,
            "n_seeds": n_s,
            "n_entities": n_ent,
            "validity_rate": round(val_rate, 6),
            "truncation_rate": round(trunc_rate, 6),
            "macro_f1": round(macro_f1, 6),
            "micro_f1": round(micro_f1, 6),
            "gap_over_valid": round(gap_valid, 6),
            "gap_over_all": round(gap_all, 6),
            "valid_exact_rate": round(valid_exact, 6),
            "downstream_kg_f1": round(kg_f1, 6),
            "downstream_kg_unfaithful_fp": round(kg_fp, 2),
            "wall_seconds": round(wall_s, 3),
            "latency_s_per_ent": round(wall_s / max(1, n_ent), 4),
            "peak_vram_gb": round(peak_vram, 4),
            "energy_wh": round(energy_wh, 4),
        }
        arm_rows.append(row)

        # Register macros for every arm metric
        prefix = f"arm_{aid.lower()}"
        macros[f"{prefix}_validity_pct"] = f"{val_rate * 100:.2f}"
        macros[f"{prefix}_truncation_pct"] = f"{trunc_rate * 100:.2f}"
        macros[f"{prefix}_macro_f1"] = f"{macro_f1:.4f}"
        macros[f"{prefix}_micro_f1"] = f"{micro_f1:.4f}"
        macros[f"{prefix}_gap_valid_pct"] = f"{gap_valid * 100:.2f}"
        macros[f"{prefix}_kg_f1"] = f"{kg_f1:.4f}"
        macros[f"{prefix}_latency_s"] = f"{row['latency_s_per_ent']:.2f}"
        macros[f"{prefix}_energy_wh"] = f"{energy_wh:.2f}"

        for d in sorted(day_f1_acc):
            vals = day_f1_acc[d]
            daily_rows.append(
                {
                    "arm_id": aid,
                    "day": d,
                    "macro_f1": round(sum(vals) / len(vals), 6),
                }
            )

    # Optional pilot E08/E09 signal & repair macros
    if pilot_signals_path is not None and pilot_signals_path.exists():
        sig = _require_json(pilot_signals_path)
        llg_val = sig["regimes"]["constrained_llguidance"]["signals"]["shacl_valid_only"]
        macros["pilot_sig_llg_cov_rho"] = f"{llg_val['coverage']['spearman_r']:.4f}"
        macros["pilot_sig_llg_gnd_rho"] = f"{llg_val['grounding']['spearman_r']:.4f}"
        macros["pilot_sig_llg_comb_auc_lt_eighty"] = (
            f"{llg_val['combined_grounding_coverage']['roc_auc_low_f1_lt_08']:.4f}"
        )
        macros["pilot_sig_llg_allthree_auc_lt_fifty"] = (
            f"{llg_val['combined_all_three']['roc_auc_low_f1_lt_05']:.4f}"
        )
        llg_reg = sig["regimes"]["constrained_llguidance"]
        macros["pilot_llg_valid_complete_pct"] = (
            f"{llg_reg['validity']['validity_among_complete'] * 100:.1f}"
        )
        macros["pilot_llg_gap_valid_pct"] = (
            f"{sig['regimes']['constrained_llguidance']['gap']['gap_over_valid'] * 100:.1f}"
        )
        macros["pilot_llg_kg_unfaithful_fp"] = sig["regimes"]["constrained_llguidance"][
            "downstream_kg_queries"
        ]["valid_unfaithful_fp_count"]

    if pilot_repair_path is not None and pilot_repair_path.exists():
        rep = _require_json(pilot_repair_path)
        ov = rep["pilot_free_failures"]["overall"]
        macros["pilot_repair_recovery_pct"] = f"{ov['generic_recovery_rate_parsed'] * 100:.2f}"
        macros["pilot_repair_ungrounded_added"] = ov["generic_ungrounded_values_added"]
        macros["pilot_repair_f1_before"] = f"{ov['mean_f1_before']:.4f}"
        macros["pilot_repair_f1_after"] = f"{ov['mean_f1_after_generic']:.4f}"
        arch = rep["archived_tier3_queue"]
        macros["archived_repair_generic_count"] = arch["generic_conforms_count"]
        macros["archived_repair_legacy_count"] = arch["legacy_conforms_count"]
        macros["archived_repair_legacy_ungrounded"] = arch["legacy_ungrounded_values_added"]

    # Write CSV aggregates
    agg_dir = out_dir / "aggregated"
    _write_csv(
        agg_dir / "main.csv",
        arm_rows,
        [
            "arm_id",
            "n_seeds",
            "n_entities",
            "validity_rate",
            "truncation_rate",
            "macro_f1",
            "micro_f1",
            "gap_over_valid",
            "gap_over_all",
            "downstream_kg_f1",
            "downstream_kg_unfaithful_fp",
        ],
    )
    _write_csv(
        agg_dir / "cost.csv",
        arm_rows,
        ["arm_id", "wall_seconds", "latency_s_per_ent", "peak_vram_gb", "energy_wh"],
    )
    if daily_rows:
        _write_csv(agg_dir / "rq3_daily.csv", daily_rows, ["arm_id", "day", "macro_f1"])

    # Write LaTeX tables
    tab_dir = out_dir / "tables"
    _write_tex(tab_dir / "tab02_shacl_fragment.tex", _render_tab02_fragment(frag))
    _write_tex(tab_dir / "tab03_benchmark_stats.tex", _render_tab03_benchmark(stats))
    _write_tex(tab_dir / "tab04_arms.tex", _render_tab04_arms(arm_cfgs))
    _write_tex(tab_dir / "tab05_hypotheses.tex", _render_tab05_hypotheses(hyp_cfg, {}))
    _write_tex(
        tab_dir / "tab06_main_results.tex", _render_tab06_main(arm_rows, exploratory=exploratory)
    )
    _write_tex(tab_dir / "tab09_costs.tex", _render_tab09_cost(arm_rows, exploratory=exploratory))

    # Write numbers.tex
    numbers_path = write_numbers_tex(macros, out_dir / "numbers.tex")

    # Generate vector figures
    fig_paths = generate_all_figures(
        fragment_report=frag,
        drift_schedule=ds_cfg.drift_schedule,
        arm_rows=arm_rows,
        daily_rows=daily_rows,
        out_dir=out_dir / "figures",
        exploratory=exploratory,
    )

    return {
        "study_id": study.study_id,
        "exploratory": exploratory,
        "n_arms": len(arm_rows),
        "n_macros": len(macros),
        "numbers_tex": str(numbers_path),
        "figures": [str(p) for p in fig_paths],
    }
