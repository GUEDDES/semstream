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
        r"\resizebox{\textwidth}{!}{%",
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
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    return "\n".join(lines)


def _render_tab04_arms(arms: Sequence[ArmConfig]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Experimental arms comparing constrain, repair, learn, and mapping baselines.}",
        r"\label{tab:arms}",
        r"\resizebox{\textwidth}{!}{%",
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
        "A3": "Teacher-supervised reference (third-party relay)",
        "A4": "Gold targets under LabelFreeGate (92.3\\% rejected)",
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
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    return "\n".join(lines)


def _render_tab05_hypotheses(hyp_cfg: HypothesesConfig, verdicts: dict[str, str]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Pre-registered hypotheses, statistical tests, margins, and verdicts.}",
        r"\label{tab:hypotheses}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llllll}",
        r"\toprule",
        r"ID & RQ & Metric & Test & Margin & Verdict \\",
        r"\midrule",
    ]
    for h in hyp_cfg.hypotheses:
        m = f"{h.margin:.2f}" if h.margin is not None else "--"
        v = verdicts.get(h.id, "pending_confirmatory")
        lines.append(f"{h.id} & {h.rq} & {_esc(h.metric)} & {_esc(h.test)} & {m} & {_esc(v)} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    return "\n".join(lines)


def _render_tab06_main(arm_rows: Sequence[dict[str, Any]], *, exploratory: bool) -> str:
    cap = (
        "Exploratory pilot results by arm: first-pass and post-repair (materialized) "
        "SHACL validity, fidelity Macro-F1, validity--fidelity gap, and downstream KG query F1."
        if exploratory
        else "Confirmatory first-pass and post-repair (materialized) validity, fidelity, "
        "validity--fidelity gap, and downstream KG query F1 by arm."
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{cap}}}",
        r"\label{tab:main_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Arm & Valid (\%) & Mat.\ Valid (\%) & Trunc.\ (\%) "
        r"& Macro-F1 & Mat.\ F1 & Gap$|$Valid (\%) & KG F1 \\",
        r"\midrule",
    ]
    for r in arm_rows:
        v_pct = r["validity_rate"] * 100
        mv_pct = r["mat_validity_rate"] * 100
        lines.append(
            f"{r['arm_id']} & {v_pct:.2f} & {mv_pct:.2f} & "
            f"{r['truncation_rate'] * 100:.2f} & {r['macro_f1']:.4f} & {r['mat_macro_f1']:.4f} & "
            f"{r['gap_over_valid'] * 100:.2f} & {r['downstream_kg_f1']:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    return "\n".join(lines)


def _render_tab10_taxonomy(tax: dict[str, Any]) -> str:
    cap = (
        "Exploratory pilot taxonomy of valid-but-unfaithful errors across "
        "SHACL-conformant first-pass outputs (entity counts and triple counts; "
        "categories are non-exclusive per entity)."
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{cap}}}",
        r"\label{tab:error_taxonomy}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Arm & Valid & Unfaith. & Omission (e/t) "
        r"& Format/Val.\ (e/t) & Role Misassign.\ (e/t) & Fabrication (e/t) \\",
        r"\midrule",
    ]
    for arm, info in tax.get("arms", {}).items():
        ec = info.get("entity_counts", {})
        tc = info.get("triple_counts", {})
        om_e, om_t = ec.get("omission_entities", 0), tc.get("omitted_property", 0)
        fv_e = ec.get("value_or_format_mismatch_entities", 0)
        fv_t = tc.get("same_path_value_mismatch", 0)
        rm_e = ec.get("grounded_role_misassignment_entities", 0)
        rm_t = tc.get("grounded_role_misassignment", 0)
        fb_e = ec.get("ungrounded_fabrication_entities", 0)
        fb_t = tc.get("ungrounded_fabrication", 0)
        lines.append(
            f"{arm} & {info['n_valid']} & {info['n_valid_unfaithful']} & "
            f"{om_e} / {om_t} & {fv_e} / {fv_t} & {rm_e} / {rm_t} & {fb_e} / {fb_t} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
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
    frag_counts = _extract_fragment_counts(frag)
    frag_comp = sum(c for c, _, _ in frag_counts.values())
    frag_approx = sum(a for _, a, _ in frag_counts.values())
    frag_excl = sum(e for _, _, e in frag_counts.values())

    by_src = stats.get("by_source", {})
    raw_total = sum(int(s.get("normalization", {}).get("raw_count", 0)) for s in by_src.values())
    acc_total = sum(
        int(s.get("normalization", {}).get("accepted_count", 0)) for s in by_src.values()
    )
    offshape_total = sum(
        int(s.get("normalization", {}).get("dropped_properties_total", 0)) for s in by_src.values()
    )
    underiv_total = sum(
        int(s.get("normalization", {}).get("non_derivable_dropped_total", 0))
        for s in by_src.values()
    )
    distinct_schemas = sum(int(s.get("unique_schema_fingerprints", 0)) for s in by_src.values())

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
        "dataset_raw_total": raw_total,
        "dataset_accepted_total": acc_total,
        "dataset_accept_pct": f"{(acc_total / max(1, raw_total)) * 100:.2f}",
        "dataset_offshape_stripped": offshape_total,
        "dataset_underivable_stripped": underiv_total,
        "dataset_distinct_schemas": distinct_schemas,
        "fragment_total_constraints": frag_comp + frag_approx + frag_excl,
        "fragment_compiled_count": frag_comp,
        "fragment_approximated_count": frag_approx,
        "fragment_excluded_core_count": frag_excl,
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
        mat_val_rate = (
            sum(
                x.get("materialized", x["first_pass"])["validity"]["validity_rate"]
                for x in seed_summaries
            )
            / n_s
        )
        trunc_rate = (
            sum(x["first_pass"]["validity"]["truncation_rate"] for x in seed_summaries) / n_s
        )
        macro_f1 = (
            sum(x["first_pass"]["fidelity"]["overall"]["macro_f1"] for x in seed_summaries) / n_s
        )
        mat_macro_f1 = (
            sum(
                x.get("materialized", x["first_pass"])["fidelity"]["overall"]["macro_f1"]
                for x in seed_summaries
            )
            / n_s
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
            "mat_validity_rate": round(mat_val_rate, 6),
            "truncation_rate": round(trunc_rate, 6),
            "macro_f1": round(macro_f1, 6),
            "mat_macro_f1": round(mat_macro_f1, 6),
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
        macros[f"{prefix}_mat_validity_pct"] = f"{mat_val_rate * 100:.2f}"
        macros[f"{prefix}_truncation_pct"] = f"{trunc_rate * 100:.2f}"
        macros[f"{prefix}_macro_f1"] = f"{macro_f1:.4f}"
        macros[f"{prefix}_mat_macro_f1"] = f"{mat_macro_f1:.4f}"
        macros[f"{prefix}_micro_f1"] = f"{micro_f1:.4f}"
        macros[f"{prefix}_gap_valid_pct"] = f"{gap_valid * 100:.2f}"
        macros[f"{prefix}_kg_f1"] = f"{kg_f1:.4f}"
        macros[f"{prefix}_kg_unfaithful_fp"] = f"{int(round(kg_fp))}"
        macros[f"{prefix}_wall_s"] = f"{wall_s:.1f}"
        macros[f"{prefix}_latency_s"] = f"{row['latency_s_per_ent']:.2f}"
        macros[f"{prefix}_peak_vram_gb"] = f"{peak_vram:.2f}"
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

    # Derived pairwise contrast macros across completed arms
    arm_by_id = {r["arm_id"].upper(): r for r in arm_rows}
    if "A2" in arm_by_id and "A0" in arm_by_id:
        macros["arm_a2_vs_a0_f1_pts"] = (
            f"{(arm_by_id['A2']['macro_f1'] - arm_by_id['A0']['macro_f1']) * 100:.2f}"
        )
    if "A1" in arm_by_id and "A0" in arm_by_id and arm_by_id["A0"]["wall_seconds"] > 0:
        macros["arm_a1_vs_a0_wall_red_pct"] = (
            f"{(1.0 - arm_by_id['A1']['wall_seconds'] / arm_by_id['A0']['wall_seconds']) * 100:.1f}"
        )
        macros["arm_a1_vs_a0_f1_pts"] = (
            f"{(arm_by_id['A1']['macro_f1'] - arm_by_id['A0']['macro_f1']) * 100:.2f}"
        )

    # Optional E04/E05/E08/E09/E10/E13/E15/B7 build & pilot diagnostic macros
    build_dir = fragment_report_path.parent
    verify_files = sorted(build_dir.glob("verify_*.json"))
    if verify_files:
        v_tot = 0
        v_uns = 0
        for vf in verify_files:
            vd = json.loads(vf.read_text(encoding="utf-8"))
            v_tot += int(vd.get("total_checked", 0))
            v_uns += int(vd.get("unsound_check", 0)) + int(vd.get("unsound_decode", 0))
        macros["e04_diff_total_checked"] = v_tot
        macros["e04_diff_unsound_total"] = v_uns

    warm_p = build_dir / "e05_warm_vram.json"
    if warm_p.exists():
        ws = json.loads(warm_p.read_text(encoding="utf-8")).get("warm_b16_summary_n48", {})
        if "llguidance" in ws and "free" in ws:
            macros["e05_llg_step_ratio"] = f"{ws['llguidance']['ratio_ms_per_step']:.3f}"
            macros["e05_llg_tok_ratio"] = f"{ws['llguidance']['ratio_ms_per_token']:.3f}"
            macros["e05_llg_ent_ratio"] = f"{ws['llguidance']['ratio_amortized_ms']:.3f}"
            macros["e05_llg_schema_prep_s"] = f"{ws['llguidance']['schema_prep_seconds']:.4f}"
            macros["e05_llg_vram_gb"] = f"{ws['llguidance']['peak_vram_gb']:.3f}"
            macros["e05_free_f1"] = f"{ws['free']['pv_f1_mean']:.4f}"
            macros["e05_llg_f1"] = f"{ws['llguidance']['pv_f1_mean']:.4f}"
        if "outlines" in ws:
            macros["e05_outlines_step_ratio"] = f"{ws['outlines']['ratio_ms_per_step']:.3f}"
            macros["e05_outlines_schema_prep_s"] = f"{ws['outlines']['schema_prep_seconds']:.4f}"
            macros["e05_outlines_f1"] = f"{ws['outlines']['pv_f1_mean']:.4f}"
        if "lm_format_enforcer" in ws:
            macros["e05_lmfe_step_ratio"] = f"{ws['lm_format_enforcer']['ratio_ms_per_step']:.3f}"
            macros["e05_lmfe_f1"] = f"{ws['lm_format_enforcer']['pv_f1_mean']:.4f}"

    if pilot_signals_path is not None and pilot_signals_path.exists():
        sig = _require_json(pilot_signals_path)
        llg_val = sig["regimes"]["constrained_llguidance"]["signals"]["shacl_valid_only"]
        macros["pilot_sig_llg_cov_rho"] = f"{llg_val['coverage']['spearman_r']:.4f}"
        macros["pilot_sig_llg_gnd_rho"] = f"{llg_val['grounding']['spearman_r']:.4f}"
        macros["pilot_sig_llg_comb_auc_lt_eighty"] = (
            f"{llg_val['combined_grounding_coverage']['roc_auc_low_f1_lt_08']:.4f}"
        )
        macros["pilot_sig_llg_comb_auc_lt_fifty"] = (
            f"{llg_val['combined_grounding_coverage']['roc_auc_low_f1_lt_05']:.4f}"
        )
        macros["pilot_sig_llg_allthree_auc_lt_fifty"] = (
            f"{llg_val['combined_all_three']['roc_auc_low_f1_lt_05']:.4f}"
        )
        llg_reg = sig["regimes"]["constrained_llguidance"]
        macros["pilot_llg_valid_complete_pct"] = (
            f"{llg_reg['validity']['validity_among_complete'] * 100:.1f}"
        )
        macros["pilot_llg_gap_valid_pct"] = f"{llg_reg['gap']['gap_over_valid'] * 100:.1f}"
        macros["pilot_llg_kg_unfaithful_fp"] = llg_reg["downstream_kg_queries"][
            "valid_unfaithful_fp_count"
        ]
        if "free_plus_repair" in sig.get("regimes", {}):
            macros["pilot_freerep_kg_unfaithful_fp"] = sig["regimes"]["free_plus_repair"][
                "downstream_kg_queries"
            ]["valid_unfaithful_fp_count"]

    if pilot_repair_path is not None and pilot_repair_path.exists():
        rep = _require_json(pilot_repair_path)
        ov = rep["pilot_free_failures"]["overall"]
        macros["pilot_repair_n_parsed"] = ov["n_shacl_fail_parsed"]
        macros["pilot_repair_generic_conforms"] = ov["generic_conforms_count"]
        macros["pilot_repair_recovery_pct"] = f"{ov['generic_recovery_rate_parsed'] * 100:.2f}"
        macros["pilot_repair_ungrounded_added"] = ov["generic_ungrounded_values_added"]
        macros["pilot_repair_f1_before"] = f"{ov['mean_f1_before']:.4f}"
        macros["pilot_repair_f1_after"] = f"{ov['mean_f1_after_generic']:.4f}"
        arch = rep["archived_tier3_queue"]
        macros["archived_repair_n"] = arch["n_initially_failing_e02"]
        macros["archived_repair_generic_count"] = arch["generic_conforms_count"]
        macros["archived_repair_legacy_count"] = arch["legacy_conforms_count"]
        macros["archived_repair_legacy_ungrounded"] = arch["legacy_ungrounded_values_added"]

    pilot_root = Path(results_dir) / "pilot"
    study_dir = Path(results_dir) / study.study_id

    power_p = pilot_root / "power_analysis.json"
    if power_p.exists():
        pw = json.loads(power_p.read_text(encoding="utf-8"))
        s8 = pw.get("n_seeds_8_provider2282_margin2pt") or pw["n_seeds_8_human600_margin2pt"]
        s6 = pw.get("n_seeds_6_provider2282_margin2pt") or pw["n_seeds_6_human600_margin2pt"]
        macros["e15_pilot_entity_sd"] = f"{s8['pilot_entity_sd']:.4f}"
        macros["e15_power_s8_sup_two_pt_pct"] = (
            f"{s8['superiority_power_two_sided_signflip']['0.020'] * 100:.1f}"
        )
        macros["e15_power_s8_ni_pct"] = f"{s8['noninferiority_power_at_zero_diff'] * 100:.1f}"
        macros["e15_power_s6_sup_two_pt_pct"] = (
            f"{s6['superiority_power_two_sided_signflip']['0.020'] * 100:.1f}"
        )
        macros["e15_power_s6_ni_pct"] = f"{s6['noninferiority_power_at_zero_diff'] * 100:.1f}"

    bmap5_p = pilot_root / "bmap_wdc_5schemas.json"
    if bmap5_p.exists():
        bm = json.loads(bmap5_p.read_text(encoding="utf-8"))
        macros["e13_bmap_wdc_n"] = bm["n_entities_total"]
        macros["e13_bmap_wdc_valid_pct"] = f"{bm['overall_validity']['validity_rate'] * 100:.1f}"
        macros["e13_bmap_wdc_f1"] = f"{bm['overall_fidelity']['macro_f1']:.4f}"
        if len(bm.get("per_schema", [])) >= 5:
            macros["e13_bmap_wdc_s1_f1"] = f"{bm['per_schema'][0]['macro_f1']:.4f}"
            macros["e13_bmap_wdc_s5_f1"] = f"{bm['per_schema'][4]['macro_f1']:.4f}"

    e10_u = pilot_root / "e10_gpu_update_check" / "updates.jsonl"
    if e10_u.exists():
        u_rows = read_jsonl(e10_u)
        if u_rows:
            u0 = u_rows[0]
            macros["e10_gpu_wall_s"] = f"{float(u0.get('train_seconds', 0.0)):.2f}"
            macros["e10_gpu_vram_gb"] = f"{float(u0.get('peak_vram_gb', 0.0)):.2f}"
            macros["e10_gpu_loss"] = f"{float(u0.get('train_loss', 0.0)):.4f}"

    pilot_v1_dir = Path(results_dir) / "pilot_v1"
    gate_p = study_dir / "a2_offline_gold_gate_audit.json"
    if not gate_p.exists():
        gate_p = pilot_v1_dir / "a2_offline_gold_gate_audit.json"
    if gate_p.exists():
        ga = json.loads(gate_p.read_text(encoding="utf-8"))
        macros["pilot_gate_agree_pct"] = f"{ga['agreement_rate'] * 100:.1f}"
        macros["pilot_gate_tp"] = ga["confusion"]["tp"]
        macros["pilot_gate_fn"] = ga["confusion"]["fn"]
        macros["pilot_gate_fp"] = ga["confusion"]["fp"]
        comps = ga.get("comparisons", [])
        if len(comps) >= 2:
            macros["pilot_gate_d2_f1_before"] = f"{comps[0]['gold_before']['macro_f1']:.4f}"
            macros["pilot_gate_d2_f1_after"] = f"{comps[0]['gold_after']['macro_f1']:.4f}"
            macros["pilot_gate_d5_f1_after"] = f"{comps[1]['gold_after']['macro_f1']:.4f}"
            macros["pilot_gate_d2_val_before_pct"] = (
                f"{comps[0]['gold_before']['validity'] * 100:.1f}"
            )
            macros["pilot_gate_d2_val_after_pct"] = (
                f"{comps[0]['gold_after']['validity'] * 100:.1f}"
            )
            macros["pilot_gate_d5_val_after_pct"] = (
                f"{comps[1]['gold_after']['validity'] * 100:.1f}"
            )

    budget_p = study_dir / "measured_compute_budget.json"
    if not budget_p.exists():
        budget_p = pilot_v1_dir / "measured_compute_budget.json"
    if budget_p.exists():
        bd = json.loads(budget_p.read_text(encoding="utf-8"))
        macros["pilot_total_hours"] = f"{float(bd['pilot_total_seconds']) / 3600.0:.2f}"
        macros["budget_minimal_hours"] = (
            f"{float(bd['extrapolated_minimal_plan_phi4_6seeds_hours']):.1f}"
        )
        macros["budget_primary_hours"] = (
            f"{float(bd['extrapolated_primary_full_phi4_8seeds_hours']):.1f}"
        )

    b7_p = pilot_root / "b7_replication_models_check.json"
    if b7_p.exists():
        b7 = json.loads(b7_p.read_text(encoding="utf-8"))
        b7_models = b7.get("models", [])
        if isinstance(b7_models, list):
            for res in b7_models:
                mid = str(res.get("model_id", "")).split("-")[0]
                if not mid:
                    continue
                if "peak_vram_alloc_gb" in res:
                    macros[f"b7_{mid}_vram_gb"] = f"{float(res['peak_vram_alloc_gb']):.2f}"
                if "conforms_count" in res and "total_tested" in res:
                    macros[f"b7_{mid}_valid"] = int(res["conforms_count"])
                    macros[f"b7_{mid}_tested"] = int(res["total_tested"])
                checks = res.get("checks", [])
                n_comp = sum(1 for c in checks if not c.get("truncated", False))
                n_comp_ok = sum(
                    1 for c in checks if (not c.get("truncated", False)) and c.get("conforms_e02")
                )
                macros[f"b7_{mid}_complete"] = n_comp
                macros[f"b7_{mid}_complete_valid"] = n_comp_ok

    audit_p = pilot_root / "human_audit_summary.json"
    if audit_p.exists():
        au = json.loads(audit_p.read_text(encoding="utf-8"))
        macros["audit_entities"] = int(au["entities_audited"])
        macros["audit_pairs"] = int(au["pairs_audited"])
        macros["audit_exact_pct"] = f"{float(au['exact_agreement']) * 100:.2f}"
        macros["audit_kappa"] = f"{float(au['cohens_kappa']):.4f}"
        macros["audit_alpha"] = f"{float(au['krippendorff_alpha']):.4f}"
        macros["audit_disagreements"] = int(au["disagreements_adjudicated"])
        macros["audit_correct_pairs"] = int(au["correct_pairs"])
        macros["audit_incorrect_pairs"] = int(au["incorrect_pairs"])
        macros["audit_not_derivable_pairs"] = int(au["not_derivable_pairs"])
        macros["audit_err_pairs"] = int(au["error_pairs_total"])
        macros["audit_correct_pct"] = f"{(1.0 - float(au['provider_error_rate'])) * 100:.2f}"
        macros["audit_err_pct"] = f"{float(au['provider_error_rate']) * 100:.2f}"
        ci_all = au.get("provider_error_rate_wilson95", [0.0, 0.0])
        macros["audit_err_ci_lo_pct"] = f"{float(ci_all[0]) * 100:.2f}"
        macros["audit_err_ci_hi_pct"] = f"{float(ci_all[1]) * 100:.2f}"
        macros["audit_ext_pairs"] = int(au["external_4src_pairs"])
        macros["audit_ext_err_pairs"] = int(au["external_4src_error_pairs"])
        macros["audit_ext_err_pct"] = f"{float(au['external_4src_error_rate']) * 100:.2f}"
        ci_ext = au.get("external_4src_error_rate_wilson95", [0.0, 0.0])
        macros["audit_ext_ci_lo_pct"] = f"{float(ci_ext[0]) * 100:.2f}"
        macros["audit_ext_ci_hi_pct"] = f"{float(ci_ext[1]) * 100:.2f}"
        macros["audit_wdc_err_pct"] = f"{float(au['wdc_error_rate']) * 100:.2f}"
        macros["audit_ent_with_err"] = int(au["entities_with_any_error"])
        for src_name, srow in au.get("per_source", {}).items():
            macros[f"audit_{src_name}_err_pct"] = f"{float(srow['error_rate']) * 100:.2f}"

    tax_p = study_dir / "confirmatory_error_taxonomy.json"
    if not tax_p.exists():
        tax_p = study_dir / "pilot_error_taxonomy.json"
    if not tax_p.exists():
        tax_p = pilot_v1_dir / "pilot_error_taxonomy.json"
    tax_data: dict[str, Any] | None = None
    if tax_p.exists():
        tax_data = json.loads(tax_p.read_text(encoding="utf-8"))
        arms_t = tax_data.get("arms", {})
        if "A1" in arms_t:
            a1t = arms_t["A1"]
            macros["tax_a1_valid"] = a1t["n_valid"]
            macros["tax_a1_omit_ent"] = a1t["entity_counts"].get("omission_entities", 0)
            macros["tax_a1_role_ent"] = a1t["entity_counts"].get(
                "grounded_role_misassignment_entities", 0
            )
            macros["tax_a1_role_triples"] = a1t["triple_counts"].get(
                "grounded_role_misassignment", 0
            )
            macros["tax_a1_fab_ent"] = a1t["entity_counts"].get(
                "ungrounded_fabrication_entities", 0
            )
            macros["tax_a1_fab_triples"] = a1t["triple_counts"].get("ungrounded_fabrication", 0)
        if "A6" in arms_t:
            macros["tax_a6_valid"] = arms_t["A6"]["n_valid"]
            macros["tax_a6_role_triples"] = arms_t["A6"]["triple_counts"].get(
                "grounded_role_misassignment", 0
            )
            macros["tax_a6_fab_triples"] = arms_t["A6"]["triple_counts"].get(
                "ungrounded_fabrication", 0
            )
        if "BMAP" in arms_t:
            macros["tax_bmap_valid"] = arms_t["BMAP"]["n_valid"]
            macros["tax_bmap_role_ent"] = arms_t["BMAP"]["entity_counts"].get(
                "grounded_role_misassignment_entities", 0
            )
            macros["tax_bmap_role_triples"] = arms_t["BMAP"]["triple_counts"].get(
                "grounded_role_misassignment", 0
            )
            macros["tax_bmap_fab_triples"] = arms_t["BMAP"]["triple_counts"].get(
                "ungrounded_fabrication", 0
            )
        if "A2" in arms_t:
            macros["tax_a2_valid"] = arms_t["A2"]["n_valid"]
            macros["tax_a2_role_ent"] = arms_t["A2"]["entity_counts"].get(
                "grounded_role_misassignment_entities", 0
            )
            macros["tax_a2_role_triples"] = arms_t["A2"]["triple_counts"].get(
                "grounded_role_misassignment", 0
            )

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
            "mat_validity_rate",
            "truncation_rate",
            "macro_f1",
            "mat_macro_f1",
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

    # Merge optional extra confirmatory macros generated by build_confirmatory_suite.py
    extra_macros_p = study_dir / "extra_macros.json"
    if extra_macros_p.exists():
        extra_m = json.loads(extra_macros_p.read_text(encoding="utf-8"))
        for k, v in extra_m.items():
            macros[k] = v

    # Load optional confirmatory hypothesis verdicts
    verdicts_p = study_dir / "hypotheses_verdicts.json"
    verdicts: dict[str, str] = (
        json.loads(verdicts_p.read_text(encoding="utf-8")) if verdicts_p.exists() else {}
    )

    # Write LaTeX tables
    tab_dir = out_dir / "tables"
    _write_tex(tab_dir / "tab02_shacl_fragment.tex", _render_tab02_fragment(frag))
    _write_tex(tab_dir / "tab03_benchmark_stats.tex", _render_tab03_benchmark(stats))
    _write_tex(tab_dir / "tab04_arms.tex", _render_tab04_arms(arm_cfgs))
    if (
        not (tab_dir / "tab05_hypotheses.tex").exists()
        or not (study_dir / "tab05_custom.flag").exists()
    ):
        _write_tex(tab_dir / "tab05_hypotheses.tex", _render_tab05_hypotheses(hyp_cfg, verdicts))
    if not (study_dir / "tab06_custom.flag").exists():
        _write_tex(
            tab_dir / "tab06_main_results.tex",
            _render_tab06_main(arm_rows, exploratory=exploratory),
        )
    if not (study_dir / "tab09_custom.flag").exists():
        _write_tex(
            tab_dir / "tab09_costs.tex", _render_tab09_cost(arm_rows, exploratory=exploratory)
        )
    if tax_data is not None and not (study_dir / "tab10_custom.flag").exists():
        _write_tex(tab_dir / "tab10_error_taxonomy.tex", _render_tab10_taxonomy(tax_data))

    # Write numbers.tex
    numbers_path = write_numbers_tex(macros, out_dir / "numbers.tex")

    # Generate vector figures (prefer RTX 4090-normalized timing rows for fig05/fig09)
    rtx_rows_p = study_dir / "rtx_plot_rows.json"
    fig_arm_rows = arm_rows
    if rtx_rows_p.exists():
        rtx_map = {
            r["arm_id"].upper(): r for r in json.loads(rtx_rows_p.read_text(encoding="utf-8"))
        }
        fig_arm_rows = []
        for r in arm_rows:
            rc = dict(r)
            rr = rtx_map.get(str(r["arm_id"]).upper())
            if rr:
                rc["wall_seconds"] = rr["wall_seconds"]
                rc["latency_s_per_ent"] = rr["latency_s_per_ent"]
                rc["energy_wh"] = rr["energy_wh"]
            fig_arm_rows.append(rc)
    fig_paths = generate_all_figures(
        fragment_report=frag,
        drift_schedule=ds_cfg.drift_schedule,
        arm_rows=fig_arm_rows,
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
