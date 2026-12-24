# SemStream — *Valid Is Not Faithful*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](pyproject.toml)
[![Protocol Lock](https://img.shields.io/badge/Protocol-prereg--v1.0-009E73.svg)](prereg/protocol.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25384379.svg)](https://doi.org/10.5281/zenodo.25384379)

Official source code, SHACL shapes, pinned JSON-LD 1.1 context, benchmark tooling, cryptographically locked pre-registration protocol, and aggregated confirmatory results for:

> **Valid Is Not Faithful: Constraining, Repairing, or Learning SHACL Conformance for Reliable Knowledge Graph Construction from API Streams**  
> Abdelweheb Gueddes, Borhen Louhichi, and Mohamed Ali Mahjoub

> **Manuscript status:** The accompanying manuscript is currently under preparation/review. Unpublished manuscript sources (`.tex`, `.pdf`, cover letter, bibliography, and internal working notes) are intentionally excluded from this repository (`.gitignore`) until publication.

---

## Overview

Automated knowledge graph (KG) construction from heterogeneous JSON API streams requires outputs that are both **structurally valid** under W3C SHACL constraints and **factually faithful** to the incoming API payload. **SemStream** studies whether enforcing SHACL conformance on compact open-weight language models (1.7B–3.8B parameters, 4-bit NF4) closes or exposes a persistent **validity–fidelity gap** ($\mathrm{Gap}_{\text{valid}} = \Pr[\mathrm{F1} < 1 \mid \mathrm{Val} = 1]$).

The repository implements and compares **three SHACL enforcement loci** plus two baselines across **10 controlled experimental arms**:

1. **Constrain (decoding time) — `A1`:** A context-relative SHACL-to-JSON-Schema compiler (`compile_check` / `compile_decode`) verified with **0 soundness violations across 40,000 differential tests** against offline `pySHACL`, enforced via `llguidance` token-logit masks.
2. **Repair (post-generation) — materialized outputs of `A0`–`A4`:** Deterministic, shape-derived repair operators guaranteeing **zero ungrounded value insertions** relative to the input payload.
3. **Learn (training time) — `A2`, `A2G`, `A3`, `A4`, `A5`, `A6`:** Prequential, day-end isolated QLoRA (`r=8, alpha=32, dropout=0.1, lr=2e-4, epochs=2, M=25`, 20% source-stratified replay, masked target-only cross-entropy loss) governed by a **three-signal conjunctive label-free promotion gate** (`LabelFreeGate`: SHACL validity `tol=0.00`, payload grounding `tol=0.02`, and three metamorphic relations `tol=0.05` on `n = 20` of the unlabeled `n = 100` holdout; `coverage` was pilot diagnostic `E08` only) or `GoldGate` (`A2G`, `n = 200` labeled validation).
4. **Baselines:** Frozen unconstrained decoding (`A0`), valid-only causal placebo (`A5`), teacher distillation via third-party relay (`A3`, `claude-opus-5-5`), gold-supervised targets under `LabelFreeGate` (`A4`, 92.3% updates rejected; not an unconstrained upper bound), learn-then-constrain replay (`A6`: `A2` LoRA adapters under `llguidance`), declarative mapping synthesis (`BMAP`), and legacy e-commerce rules (`BRULES`).

### Benchmark: `SemStream-Pairs v1`
- **3,960 deduplicated entities** across 5 sources and 4 closed Schema.org classes (`Dataset`, `ScholarlyArticle`, `JobPosting`, `Product`), organized into disjoint splits: `pilot` (300), `holdout` (100, unlabeled), `val` (200), and `stream` (3,360 = 28 days × 120 entities/day across 4 distribution-drift phases `P1`–`P4`).
- **Primary confirmatory track (`n = 2,282` stream entities/seed):** 4 external sources with provider-published Schema.org JSON-LD (`DataCite`, `Zenodo`, `Hugging Face Croissant`, `Lever`).
- **Segregated secondary tracks:** Legacy programmatic `WDC Product` (`n = 1,078`) and a stratified dual-human-adjudicated construct-validity audit (`n = 100` entities, 822 pairs, `97.45%` exact agreement, Cohen's `κ = 0.7434`, Krippendorff's `α = 0.7431`, empirical provider error rate `5.35%`; 88 entities overlap `stream`).

---

## Key Confirmatory Results (84 Runs, 282,240 Entity-Seeds)

All 84 confirmatory runs (`Phi-4-mini`: 10 arms × `S = 6` seeds; `Qwen2.5-3B` and `SmolLM2-1.7B`: 4 core arms × `S = 3` seeds) completed with `3,360/3,360` unique entities per run and verified `stream_order_sha256` digests. Full aggregated CSV/JSON tables live in [`results_summary/confirmatory_v1/`](results_summary/confirmatory_v1/).

### Pre-Specified Hypotheses (`Phi-4-mini`, `S = 6`, `n = 2,282`/seed)

Of eight pre-specified hypotheses under the locked `S = 6` protocol, **four are supported** (`H1a`, `H1b`, `H2a`, `H2b`), **two pass hierarchical bootstrap and all six seeds but not the Holm-corrected exact sign-flip test** (`H3a`, `H3b`; verified under exact step-down Holm in our demarcated `S = 8` post-lock suite below), and **two strict 2.0-point non-inferiority tests are inconclusive** (`H3c`, `H4`):

| ID | RQ | Contrast / Criterion | Estimate [95% CI] | Margin | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `H1a` | RQ1 | `A1` complete outputs SHACL-valid | `13,034 / 13,034` (`100.00%`, LB `99.97%`) | `0` viol. | **Supported** |
| `H1b` | RQ1 | `A1 / A0` median ms/token ratio | `1.364×` `[1.354, 1.375]` (RTX 4090: `1.549×`) | `≤ 2.0×` | **Supported** |
| `H2a` | RQ2 | `A1` vs. `A0` Macro-F1 (two-sided) | `+33.12 pts` `[+32.72, +33.55]` (`p = 0.0003`) | — | **Supported** |
| `H2b` | RQ2 | `A1` `Gap\|Valid > 10%` | `100.00%` (1-sided Wilson LB `99.98%`) | `> 10%` | **Supported** |
| `H3a` | RQ3 | `A2 > A0` Macro-F1 | `+35.99 pts` `[+34.52, +37.10]` (`6/6` seeds) | `> 0` | **Bootstrap only**† |
| `H3b` | RQ3 | `A2 > A5` placebo Macro-F1 | `+19.26 pts` `[+15.42, +23.37]` (`6/6` seeds) | `> 0` | **Bootstrap only**† |
| `H3c` | RQ3 | `A2` non-inferior to `A3` (teacher) | `-0.65 pts` `[-3.21, +1.90]` | `-2.0 pts` | **Inconclusive** |
| `H4` | RQ4 | `A2` non-inferior to `A2G` (gold gate) | `-0.94 pts` `[-3.12, +0.94]` | `-2.0 pts` | **Inconclusive** |

<sub>† Built-in protocol limitation: with `S = 6` seeds, the minimum one-sided exact sign-flip `p`-value is `1/2^6 = 0.0156`, which multiplied by the worst-case Holm rank factor of 4 gives `p_Holm,sf = 0.0625 > 0.05` regardless of effect size. Paired two-stage hierarchical bootstrap yields `p_hb = 0.0002` (`p_Holm < 0.001`) with 6/6 seeds positive for both `H3a` and `H3b`. Readers requiring both procedures to clear `α = 0.05` should treat `H3a`/`H3b` as not formally confirmed.</sub>

### Primary Model Summary (`Phi-4-mini-instruct`, `S = 6`, External `n = 2,282`/seed)

| Arm | Valid (%) | Mat. Valid (%) | Macro-F1 (%) | Mat. F1 (%) | KG F1 (%) | RTX 4090 Wall (min) | Energy (Wh) | API Cost |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `A0` (free) | 0.15 ± 0.06 | 45.46 | 14.53 ± 0.08 | 25.50 | 0.00 | 66.1 | 329.8 | $0 |
| `A1` (constrain) | 95.19 ± 0.11 | 95.19 | 47.65 ± 0.06 | 47.65 | **58.99** | 56.3 | 229.0 | $0 |
| `A2` (learn, label-free) | 74.96 ± 0.82 | 93.43 | 50.52 ± 1.69 | 52.71 | 40.31 | 65.9 | 321.8 | $0 |
| `A2G` (learn, gold gate) | 82.84 ± 5.79 | 94.60 | 51.46 ± 1.63 | **52.93** | 40.51 | 59.2 | 293.2 | $0 |
| `A3` (teacher) | 74.46 ± 11.54 | 89.02 | 51.17 ± 2.35 | 52.88 | 48.51 | 89.2‡ | 396.4‡ | ~$22–23/seed |
| `A4` (gold, gated)* | 58.00 ± 4.31 | 82.71 | 53.40 ± 2.02 | 56.13 | 44.48 | 120.3 | 586.5 | $0 |
| `A5` (placebo) | 25.07 ± 14.07 | 76.02 | 31.26 ± 4.38 | 45.01 | 15.43 | 120.6 | 581.5 | $0 |
| `A6` (`A2` + `A1`) | **98.70 ± 1.95** | **98.70** | **51.57 ± 1.66** | 51.57 | 52.41 | 30.4§ | 144.9§ | $0 |
| `BMAP` (mapping DSL) | 78.05 ± 10.58 | 80.51 | 43.55 ± 8.28 | 44.29 | 9.80 | 13.3 | 19.9 | $0 |
| `BRULES` (rules) | 0.00 ± 0.00 | 0.00 | 7.93 ± 0.00 | 7.93 | 0.00 | 0.1 | 0.0 | $0 |

<sub>* `A4` trains on provider-gold targets under `LabelFreeGate` (`92.3%` updates rejected; excluded from bolding, not an unconstrained upper bound). ‡ Contiguous warm-cached `seed_67` on RTX 4090. § Replay inference only; online dual-pass shadow deployment including `A2` training costs **96.4 min** and **466.7 Wh** (`2.04×` `A1` energy). Strictly external human-audited subset (`n = 69`, excluding 19 WDC entities): **`A6` ranks #1 (`48.77%`)**, all-10 Spearman `ρ = 0.7697` (`p = 0.0092`), top-6 `ρ = -0.0857` (`p = 0.8717`). Full 88-entity stream overlap (incl. 19 WDC): `ρ = 0.9394`.</sub>

### Cross-Model Replication (`A0`, `A1`, `A2`, `A5`, External `n = 2,282`/seed)

- **`Qwen2.5-3B` (`S = 3`):** `A1` `97.91%` valid / `46.80%` F1 (`+51.11 pt` gap); `A2` `91.16%` valid / `49.70%` F1 (`50.13%` mat.), beating `A1` (`+2.90 pts`) and placebo `A5` (`47.71%`, `+1.99 pts`).
- **`SmolLM2-1.7B` (`S = 3`):** `A1` `87.72%` valid / `36.34%` F1 (`+51.38 pt` gap); `A2` `65.88%` valid / `34.39%` F1 (`36.22%` mat.), beating placebo `A5` (`25.26%`, `+9.13 pts`) and overtaking `A1` on **Day 6** after cold start.

### Post-Lock Validation Suite (`results_summary/confirmatory_v2/`, 49 Runs, `$0` API Cost)

Strictly outside the 22 frozen files in `prereg/lock.json`, we executed 49 demarcated follow-up runs plus zero-GPU offline construct sensitivity analyses (full tables and JSON in [`results_summary/confirmatory_v2/`](results_summary/confirmatory_v2/)):

1. **List-enabled compiler `v1.1` (`A1_v1.1`, `A6_v1.1` across 3 SLM families):** **`61,569 / 61,569` (`100.00%`, unique-entity 95% Wilson LB `99.83%` at `n = 2,199`)** complete outputs SHACL-valid (`0` violations), **`0` exact matches** (validity minus Macro-F1 spans `+44.74` to `+54.43` pts across arms/families). Lifting the `v1.0` scalar restriction raises `A1` by `+1.30` pts on paired `S = 6` `Phi-4-mini` (`48.97%` at `S = 8`), `+1.86` pts on `Qwen2.5-3B` (`48.67%`, above placebo `A5` `47.71%`), and `+2.34` pts on `SmolLM2-1.7B` (`38.68%`), confirming `H2b` non-tautologically.
2. **Post-hoc `S = 8` power verification & unconfounded synergy (`Phi-4-mini`, seeds `11..89`; true step-down Holm across all 7 `S = 8` contrasts):** Adding seeds `73, 89` verifies **`H3a`** (`A2 - A0 = +35.11` pts, 8/8, Holm-4 `p = 0.0156`, Holm-7 `p = 0.0273`) and **`H3b`** (`A2 - A5 = +18.19` pts, 8/8, Holm-4 `p = 0.0156`, Holm-7 `p = 0.0273`); `H3c` remained at `S = 6` (third-party relay), and `A2` degraded on seeds `73, 89` (widening `H4` `A2 - A2G` to `-1.80` pts, paired-`t` CI `[-4.21, +0.61]`, `p_NI = 0.425`, inconclusive). Unconfounded `A2` (`49.67%`) and `A1_v1.1` (`48.97%`) tie (`+0.70` pts, `p = 0.383`), whereas **`A6_v1.1` (`53.60 ± 1.72%` F1, `98.58%` valid, `76.11%` Precision, `51.12%` external human F1) beats BOTH `A1_v1.1` (`+4.63` pts) and `A2` (`+3.93` pts) on 8/8 seeds (two-sided Holm-7 `p = 0.0391`)** (`A6_v1.1` vs. `A3` `+2.50` pts at `S = 6` is non-significant, `p = 0.156`). Standalone `A1_v1.1` retains the 27-query KG retrieval lead (`58.93%`).
3. **Cross-model `v1.1` boundary (`S = 3`):** On `SmolLM2-1.7B`, `A6_v1.1` reaches **`43.49 ± 1.56%`** F1 (`97.93%` valid, `+4.82` pts vs. `A1_v1.1`, `+9.11` pts vs. `A2`). On `Qwen2.5-3B`, `A6_v1.1` peaks in validity (`99.77%`) and Precision (`59.71%`), yet regresses below both `A2` (`49.70%`) and `A1_v1.1` (`48.67%`) in Macro-F1 (`48.17%`) and drops `-9.18` pts in KG F1 vs. `A2` (`54.48% -> 45.30%`) due to key-order mismatch with `llguidance`.
4. **Free-decode gold ceiling `A4_ORACLE` (`Phi-4-mini`, paired `S = 6`, `NoGate`):** **`65.85 ± 2.61%`** Macro-F1 (`83.65%` valid, `Gap|Valid = 95.70%`, `62.45%` first-pass / `65.76%` mat. KG F1). On exact paired `S = 6`, locus-matched free-decode `A2` captures **`76.7%`** and constrained `A6_v1.1` (`53.67%`) captures **`81.5%`** (gap `+12.18` pts, driven by `+23.0` pts optional-field Recall).
5. **Pareto repair frontier & construct sensitivity (`sensitivity_v11.csv`):** Doubling `A0` to 640 tokens (`A0_640`, `seed_11`, `92.1` min) eliminates truncation (`0.13%`) while keeping first-pass validity at `0.26%`, yet deterministic `shape_repair` lifts it to **`85.14%` materialized validity, `57.14%` Macro-F1, `54.43%` materialized KG F1, and `55.32%` materialized Human F1**—highlighting a recall-vs.-guaranteed-validity frontier. `SELF_REFINE_1T` (`seed_11`, `B = 1`, 320-tok cap, `231.8` min) reaches `1.58%` validity (`2.76%` F1). Stripping the `24.91%` schema-enforced `@type` triples and applying RDF 1.1 set deduplication lowers absolute F1 by 5–10 pts while preserving all arm rankings identically (`Spearman rho = 1.0000`).

### Key Caveats

- **Binary gap saturation & remaining limits:** `Gap|Valid` is saturated (`95.70%` even for `A4_ORACLE`); continuous Precision, Recall, Macro-F1, and error-triple counts remain the informative metrics. Online `A6` requires a dual-pass shadow `A2` loop; `A3` used a third-party relay (illustrative cost reference); the dual-human audit measures reference *precision*, not completeness; and the protocol freeze is a self-administered public git tag (`prereg-v1.0`, commit `a75825b`).

---

## Repository Structure

```text
semstream/
├── configs/                 # Frozen YAML specs for 10 arms, 3 models, dataset, study, hypotheses
├── shapes/                  # 4 closed SHACL shapes, extended shapes, pinned Schema.org JSON-LD context & examples
├── prereg/                  # Locked protocol (protocol.md, lock.json SHA-256 manifest, deviations.md)
├── src/semstream/           # Core Python package (compile, rdf, data, generate, repair, learn, runner, eval, stats, report)
├── scripts/                 # Evaluation, reporting, figure generation, and utility scripts
├── tests/                   # CPU unit, regression, and optional GPU integration tests
├── results_summary/         # Aggregated, license-safe confirmatory_v1 (84 runs) & confirmatory_v2 (49 runs) outputs
├── annotation/              # Dual-human construct-validity annotation guideline
├── docs/                    # Reproduction guide, data card, soundness proof, validation profile, literature search log
├── .env.example             # Generic configuration template for optional Arm A3 teacher endpoint
├── pyproject.toml           # Dependencies, ruff & pytest configuration (managed via uv)
└── CITATION.cff             # Software citation metadata
```

---

## Installation & Quickstart

Requires **Python 3.11** and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/GUEDDES/semstream.git
cd semstream

# Full environment (CUDA GPU + stats + dev tools)
uv sync --all-extras --python 3.11

# CPU-only environment (verification, tests, offline evaluation & stats)
uv sync --extra dev --extra stats --python 3.11
```

### Offline Verification (CPU Only)

```bash
uv run ruff check .
uv run pytest -m "not gpu" -q
uv run semstream shapes check
uv run semstream compile verify --shape dataset --n 10000
uv run semstream prereg check
```

### Rebuilding the Benchmark & Running Experiments

See [`docs/REPRODUCE.md`](docs/REPRODUCE.md) for the complete end-to-end guide:

```bash
# 1. Fetch public API metadata and build SemStream-Pairs v1 deterministically
uv run semstream data fetch --source all
uv run semstream data build --config configs/datasets/semstream_pairs_v1.yaml

# 2. Preview the 84-run confirmatory queue
uv run semstream queue --study configs/study/confirmatory.yaml --dry-run

# 3. Optional: configure Arm A3 teacher endpoint (all other 9 arms require no API key)
cp .env.example .env

# 4. Run a single stream or the resumable queue (6 GB+ CUDA GPU; 16–24 GB recommended)
uv run semstream run --study configs/study/confirmatory.yaml --model phi4-mini --arm A2 --seed 11

# 5. Recompute confirmatory statistical tables, post-hoc ceiling, & figures from raw logs
uv run python scripts/build_confirmatory_suite.py
uv run python scripts/decode_profile_ceiling.py --out results_summary/confirmatory_v1/decode_profile_ceiling.json
uv run python scripts/decode_profile_ceiling.py --v11   # verify 100.0% ceiling under v1.1 compiler
uv run semstream report --study configs/study/confirmatory.yaml --out paper/generated

# 6. Post-v1.0 Tier-2 validation suite (49 runs, 0 USD API; writes to results/confirmatory_v2/)
uv run python scripts/run_tier2_revision_rtx4090.py --phase all
uv run python scripts/build_tier2_revision_suite.py   # rebuild results_summary/confirmatory_v2/ & Tier-2 tables/fig09
```

---

## Pre-Registration & Reproducibility

All 22 configuration and SHACL shape files are cryptographically locked in [`prereg/lock.json`](prereg/lock.json) and tagged at **`prereg-v1.0`** (commit `a75825b`) prior to launching confirmatory execution. `semstream run` automatically aborts if any locked SHA-256 hash differs. Every operational incident or adjustment encountered during the 84 runs (including masked target-only QLoRA loss, transient HTTP 502 retry, multi-GPU dispatch with RTX 4090 `A2`/`A6` pairing, integrity-gate re-run of `qwen25-3b/A2/seed_11`, and the `A3` internal budget cap increase) is logged with UTC timestamps in [`prereg/deviations.md`](prereg/deviations.md). A persistent Zenodo archive containing the code snapshot, the locked `prereg-v1.0` configuration bundle, all 84 locked confirmatory run summaries (`confirmatory_v1`), all 49 post-lock validation summaries (`confirmatory_v2`), and the dual-human-adjudicated subset (`gold_human.jsonl`) is deposited at [doi:10.5281/zenodo.25384379](https://doi.org/10.5281/zenodo.25384379) (`v1.1.0`: [doi:10.5281/zenodo.25604159](https://doi.org/10.5281/zenodo.25604159)).

## Data Licensing & Ethics

Per [`docs/DATA_CARD.md`](docs/DATA_CARD.md), all external API records were collected from public unauthenticated endpoints under polite rate limits. Zenodo email addresses excluded from CC0 metadata waivers are stripped at ingest. Raw payloads from sources without open redistribution waivers (`Hugging Face`, `Lever`, `WDC`) are never redistributed in Git; `semstream data fetch` reconstructs them deterministically from canonical IDs and SHA-256 digests.

## Citation & License

Code, shapes, and documentation are released under the **Apache-2.0** license ([`LICENSE`](LICENSE)). If you use this codebase, compiler, or benchmark tooling, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@software{gueddes2026semstream,
  author    = {Gueddes, Abdelweheb and Louhichi, Borhen and Mahjoub, Mohamed Ali},
  title     = {{semstream-study}: Valid Is Not Faithful --- Constraining, Repairing, or Learning {SHACL} Conformance for Reliable Knowledge Graph Construction from {API} Streams},
  year      = {2026},
  version   = {1.1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25384379},
  url       = {https://github.com/GUEDDES/semstream},
  license   = {Apache-2.0}
}
```
