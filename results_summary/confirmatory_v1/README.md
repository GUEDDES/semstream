# Confirmatory Aggregated Results (`confirmatory_v1`)

This directory contains strictly aggregated, license-safe quantitative summaries for all **84 confirmatory runs** (`282,240` entity-seeds) of `semstream_protocol_v1` (locked at tag `prereg-v1.0`, commit `a75825b`). No raw third-party API payloads, private credentials, or unpublished manuscript files are included.

## Files

| File | Scope | Description |
| :--- | :--- | :--- |
| `hypotheses_verdicts.json` | `Phi-4-mini` (`S = 6`) | Official verdicts for all eight pre-registered hypotheses (`H1a`–`H4`) on the primary external provider-gold track (`n = 2,282`/seed). |
| `main_results_phi4_mini.csv` | `Phi-4-mini` (`S = 6`, 10 arms) | Mean ± SD for first-pass and materialized SHACL validity, truncation rate, canonical-triple Macro-F1, `Gap\|Valid`, downstream KG query F1, and valid-unfaithful false positives per seed. |
| `cross_model_replication.csv` | 3 SLM families (4 core arms) | Replication across `Phi-4-mini` (`S = 6`), `Qwen2.5-3B` (`S = 3`), and `SmolLM2-1.7B` (`S = 3`) on `A0`, `A1`, `A2`, and `A5`. |
| `secondary_tracks_phi4_mini.csv` | `Phi-4-mini` (`S = 6`, 10 arms) | Strictly segregated secondary tracks: legacy programmatic WDC `Product` (`n = 1,078`) and dual-human-adjudicated stream overlap (`n = 88`, Spearman `rho = 0.9394` vs. external provider gold). |
| `cost_rtx4090_phi4_mini.csv` | `Phi-4-mini` (RTX 4090) | Hardware-normalized wall-clock minutes, per-entity latency (`n = 3,360` stream), peak VRAM (GB), and NVML GPU energy (Wh) on NVIDIA RTX 4090. |
| `gate_audit_phi4_mini.csv` | `Phi-4-mini` (`S = 6`, learning arms) | Total candidate adapter updates triggered, promoted, and rejected across 6 seeds (`LabelFreeGate` on `n = 100` unlabeled holdout vs. `GoldGate` on `n = 200` validation). |
| `error_taxonomy_phi4_mini.json` | `Phi-4-mini` (`6 × 2,282 = 13,692`) | Pooled four-way taxonomy of SHACL-valid yet unfaithful first-pass outputs (omission, format/value mismatch, grounded role misassignment, ungrounded fabrication). |
| `daily_trajectories_phi4_mini.csv` | `Phi-4-mini` (`S = 6`, 28 days) | Mean daily first-pass Macro-F1 across the four-phase distribution-drift stream (`P1`–`P4`). |

## Regeneration

Given the raw per-run logs under `results/confirmatory_v1/<model>/<arm>/seed_<seed>/` (obtained by running the study or downloading the archival Zenodo bundle upon publication) and the rebuilt `SemStream-Pairs v1` dataset (`data/built/semstream_pairs_v1/`):

```bash
uv run python scripts/build_confirmatory_suite.py
uv run semstream report --study configs/study/confirmatory.yaml --out paper/generated
```
