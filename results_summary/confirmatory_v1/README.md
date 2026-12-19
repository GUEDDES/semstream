# Confirmatory Aggregated Results (`confirmatory_v1`)

This directory contains strictly aggregated, license-safe quantitative summaries for all **84 confirmatory runs** (`282,240` entity-seeds) of `semstream_protocol_v1` (locked at tag `prereg-v1.0`, commit `a75825b`). No raw third-party API payloads, private credentials, or unpublished manuscript files are included.

## Files

| File | Scope | Description |
| :--- | :--- | :--- |
| `hypotheses_verdicts.json` | `Phi-4-mini` (`S = 6`) | Official locked-protocol hypothesis summaries (`H1a`–`H4`): 4 `Supported` (`H1a`, `H1b`, `H2a`, `H2b`), 2 `Bootstrap only` (`H3a`, `H3b`, `p_Holm,sf = 0.0625`), and 2 `Inconclusive` (`H3c`, `H4`). |
| `decode_profile_ceiling.json` | Stream references only | Post-hoc reference-only analysis (`scripts/decode_profile_ceiling.py`, legacy `v1.0` scalar mode) measuring triples unreachable under `v1.0`: `1,484 / 2,282` (`65.03%`) external entities affected, `6,110 / 28,878` (`21.16%`) triples unreachable, `89.42%` Macro-F1 ceiling (`100.0%` on WDC and `100.0%` under compiler `v1.1` `--v11`). |
| `main_results_phi4_mini.csv` | `Phi-4-mini` (`S = 6`, 10 arms) | Mean ± SD for SHACL validity, truncation, **Macro-Precision, Macro-Recall**, Macro-F1, `Gap\|Valid`, and 27-query KG F1 (overall + `Dataset`/`ScholarlyArticle`/`JobPosting` breakdown). |
| `cross_model_replication.csv` | 3 SLM families (4 core arms) | Replication across `Phi-4-mini` (`S = 6`), `Qwen2.5-3B` (`S = 3`), and `SmolLM2-1.7B` (`S = 3`) on `A0`, `A1`, `A2`, and `A5`, including Macro-Precision and Macro-Recall. |
| `secondary_tracks_phi4_mini.csv` | `Phi-4-mini` (`S = 6`, 10 arms) | Strictly segregated secondary tracks: legacy programmatic WDC `Product` (`n = 1,078`), **external-only dual-human subset (`n = 69`, no WDC)**, and full stream overlap (`n = 88`). |
| `cost_rtx4090_phi4_mini.csv` | `Phi-4-mini` (RTX 4090) | Hardware-normalized wall-clock minutes, per-entity latency (`n = 3,360` stream), NVML GPU energy (Wh), and amortized dual-pass `A6` cost (`96.4 min`, `466.7 Wh`). |
| `gate_audit_phi4_mini.csv` | `Phi-4-mini` (`S = 6`, learning arms) | Total candidate adapter updates triggered, promoted, and rejected across 6 seeds (`LabelFreeGate` on `n = 100` unlabeled holdout vs. `GoldGate` on `n = 200` validation). |
| `error_taxonomy_phi4_mini.json` | `Phi-4-mini` (`6 × 2,282 = 13,692`) | Pooled four-way taxonomy of SHACL-valid yet unfaithful first-pass outputs (omission, format/value mismatch, grounded role misassignment, ungrounded fabrication). |
| `daily_trajectories_phi4_mini.csv` | `Phi-4-mini` (`S = 6`, 28 days) | Mean daily first-pass Macro-F1 across the four-phase distribution-drift stream (`P1`–`P4`). |

## Regeneration

Given the raw per-run logs under `results/confirmatory_v1/<model>/<arm>/seed_<seed>/` (obtained by running the study or downloading the archival Zenodo bundle upon publication) and the rebuilt `SemStream-Pairs v1` dataset (`data/built/semstream_pairs_v1/`):

```bash
uv run python scripts/build_confirmatory_suite.py
uv run python scripts/decode_profile_ceiling.py --out results_summary/confirmatory_v1/decode_profile_ceiling.json
uv run semstream report --study configs/study/confirmatory.yaml --out paper/generated
```
