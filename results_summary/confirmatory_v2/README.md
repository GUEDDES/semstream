# Aggregated Post-Lock Tier-2 Validation Suite (`results_summary/confirmatory_v2/`)

This folder archives the reproducible post-`v1.0` validation suite (49 runs, `$0` API cost, strictly outside the 22 frozen files in `prereg/lock.json`), plus zero-GPU offline sensitivity analyses:

1. **Compiler `v1.1` list-enabled re-runs (`A1_v1.1`, `A6_v1.1` across 3 SLM families):** `61,569/61,569` (`100.00%`, unique-entity Wilson LB `99.83%` at `n=2,199`) complete outputs SHACL-valid (`0` violations), `0` exact matches.
2. **Post-hoc `S = 8` power verification on `Phi-4-mini` (adding seeds `73, 89`; true step-down Holm across 7 `S=8` contrasts):**
   - `H3a` (`A2 - A0 = +35.11` pts, 8/8): exact 1-sided $p = 0.0039$, Holm-4 $p = 0.0156$, Holm-7 $p = 0.0273$.
   - `H3b` (`A2 - A5 = +18.19` pts, 8/8): exact 1-sided $p = 0.0039$, Holm-4 $p = 0.0156$, Holm-7 $p = 0.0273$.
   - `A2` vs. `A1_v1.1` ties (`+0.70` pts, 2-sided $p = 0.3828$).
   - `A6_v1.1` (`53.60%`) beats BOTH `A1_v1.1` (`+4.63` pts, 8/8, 2-sided Holm-7 $p = 0.0391$) and `A2` (`+3.93` pts, 8/8, 2-sided Holm-7 $p = 0.0391$), while `A6_v1.1` vs. `A3` (`+2.50` pts at `S=6`) is non-significant ($p = 0.156$).
   - `H4` (`A2 - A2G = -1.80` pts, paired-$t$ CI `[-4.21, +0.61]`, 1-sided NI $p_{NI} = 0.4254$): remains inconclusive (`A2` degraded on seeds `73, 89`).
3. **Free-decode gold-supervised ceiling `A4_ORACLE` (`Phi-4-mini`, `S = 6`, `NoGate`):** `65.85 +/- 2.61%` F1 (`83.65%` valid, `Gap|Valid = 95.70%`). On paired `S = 6`, free-decode `A2` (`50.52%`) captures `76.7%` and constrained `A6_v1.1` (`53.67%`) captures `81.5%` (diff `+12.18` pts).
4. **Pareto finding — `A0_640 + Repair` (`seed_11`):** Raising `A0` to 640 tokens eliminates truncation (`0.13%`) while keeping first-pass validity at `0.26%` (`29.68%` F1), yet applying deterministic `shape_repair` lifts it to `85.14%` materialized validity, `57.14%` materialized F1 (`54.43%` mat. KG F1, `55.32%` mat. Human F1)—highlighting a recall-vs.-guaranteed-validity frontier.
5. **Construct sensitivity (`sensitivity_v11.csv`):** Removing `@type` (`24.91%` of gold triples) and applying RDF 1.1 set deduplication preserves arm rankings (`Spearman rho = 1.0000`).
