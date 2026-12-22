# Aggregated Tier-2 Revision Suite (`results_summary/confirmatory_v2/`)

This folder archives the reproducible post-v1.0 Tier-2 follow-up experiments (49 runs, 0 USD API cost, strictly outside the 22 frozen files in `prereg/lock.json`), addressing all four empirical follow-ups:

1. **Compiler `v1.1` list-enabled re-runs (`A1_v11`, `A6_v11` across 3 SLM families):** `61,569/61,569` (`100.00%`) SHACL-valid complete outputs (`0` soundness violations), `0` exact matches (`Gap|Valid = 100.00%` on `A1_v11` across all 3 families).
2. **`S = 8` exact Holm power on `Phi-4-mini` (adding seeds `73, 89`):** `H3a` (`A2 - A0 = +35.11` pts, 8/8, $p_{\text{Holm,sf}} = 0.0156$) and `H3b` (`A2 - A5 = +18.19` pts, 8/8, $p_{\text{Holm,sf}} = 0.0156$) are both formally confirmed; `A2` vs. `A1_v11` ties (`+0.70` pts, $p = 0.3828$), whereas **`A6_v11` (`53.60%`) significantly outperforms BOTH `A1_v11` (`+4.63` pts, 8/8, Holm $p = 0.0312$) and `A2` (`+3.93` pts, 8/8, Holm $p = 0.0312$)**.
3. **True ungated supervised ceiling `A4_ORACLE` (`Phi-4-mini`, `S = 6`):** `65.85 +/- 2.61%` Macro-F1 (`83.65%` valid, `Gap|Valid = 95.70%`, `62.45%` KG F1). Zero-label `A6_v11` captures `81.4%` of this gold ceiling while surpassing it in validity and precision.
4. **Targeted diagnostics (`seed_11`):** `A0` at `max_new_tokens=640` reduces truncation from `50.17%` to `0.13%` yet stays at `0.26%` SHACL validity (`29.68%` first-pass F1, `57.14%` materialized); 1-turn `pySHACL` feedback (`SELF_REFINE_1T`, `231.8` min) reaches only `1.58%` validity (`36/2282`).
