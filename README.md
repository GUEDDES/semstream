# SemStream — *Valid Is Not Faithful*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](pyproject.toml)
[![Protocol Lock](https://img.shields.io/badge/Protocol-prereg--v1.0-009E73.svg)](prereg/protocol.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25384380.svg)](https://doi.org/10.5281/zenodo.25384380)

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

Of eight pre-specified hypotheses, **four are supported** (`H1a`, `H1b`, `H2a`, `H2b`), **two pass the hierarchical bootstrap and all six seeds but not the Holm-corrected exact sign-flip test** (`H3a`, `H3b`), and **two strict 2.0-point non-inferiority tests are inconclusive** (`H3c`, `H4`):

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

### Key Caveats & Post-Hoc Decode-Profile Ceiling

- **Binary gap saturation & omissions:** `Gap|Valid` is saturated (`96.49%`–`100%` across neural arms) and dominated by omitted triples (`82,248` for `A1` vs. `37,293` across format, role, and fabrication combined); Macro-F1 and triple error counts are the informative metrics.
- **Decode-profile ceiling & `v1.1` compiler fix (`scripts/decode_profile_ceiling.py`, [`decode_profile_ceiling.json`](results_summary/confirmatory_v1/decode_profile_ceiling.json)):** In the locked `v1.0` run, `compile_decode` narrowed multi-valued properties (`sh:minCount <= 1`) to a single value, making `6,110 / 28,878` (`21.16%`) external reference triples unreachable on `1,484 / 2,282` (`65.03%`) entities (Macro-F1 ceiling `89.42%`; `100.0%` on single-valued WDC). Under RDF set semantics, `uniqueItems` is unnecessary when `sh:minCount <= 1` or on `sh:node` properties: **compiler `v1.1` lifts this restriction (`legacy_scalar_decode=False`), adds explicit `sh:node` acyclicity checking, reaches `100.0%` reference ceiling (`--v11`), and passes `0 / 40,000` differential soundness violations against `pySHACL`.** Zero-API-cost RTX 4090 re-execution scripts (`list-enabled A1/A6`, cross-model `A6`, ungated `A4_ORACLE`, `S=8` seeds `73, 89`, `A0` `max_new_tokens=640`, and 1-turn `pySHACL`-feedback baseline) are packaged in `configs/revision/` and `scripts/run_tier2_revision_rtx4090.py` (`results/confirmatory_v2/`, keeping `prereg/lock.json` untouched).
- **Model dependence & ceiling caveats:** `A0` truncates `50.17%` of outputs on `Phi-4-mini`, inflating gains over `A0`; on `Qwen2.5-3B` (stronger free baseline), `A2` exceeds placebo `A5` by `+1.99 pts` across 3 descriptive seeds. `A4` had `92.3%` (`132/143`) of its updates rejected by `LabelFreeGate` and is therefore not an unconstrained upper bound. The dual-human audit measures reference *precision*, not completeness, and the protocol freeze is a self-administered public git tag (`prereg-v1.0`, commit `a75825b`). Absolute fidelity remains moderate (~50% Macro-F1 for the best non-gated-gold arms).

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
├── results_summary/         # Aggregated, license-safe confirmatory CSV/JSON outputs (84 runs)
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

# 6. Optional Tier-2 RTX 4090 revision package (0 USD API; writes to results/confirmatory_v2/)
uv run python scripts/run_tier2_revision_rtx4090.py --phase 1   # list-enabled v1.1 A1 & A6
uv run python scripts/run_tier2_revision_rtx4090.py --phase 2   # A6 on Qwen2.5-3B & SmolLM2-1.7B
uv run python scripts/run_tier2_revision_rtx4090.py --phase 3   # ungated A4_ORACLE (6 seeds)
uv run python scripts/run_tier2_revision_rtx4090.py --phase 4   # S=8 seeds (73,89) + A0-640 + self-refine
```

---

## Pre-Registration & Reproducibility

All 22 configuration and SHACL shape files are cryptographically locked in [`prereg/lock.json`](prereg/lock.json) and tagged at **`prereg-v1.0`** (commit `a75825b`) prior to launching confirmatory execution. `semstream run` automatically aborts if any locked SHA-256 hash differs. Every operational incident or adjustment encountered during the 84 runs (including masked target-only QLoRA loss, transient HTTP 502 retry, multi-GPU dispatch with RTX 4090 `A2`/`A6` pairing, integrity-gate re-run of `qwen25-3b/A2/seed_11`, and the `A3` internal budget cap increase) is logged with UTC timestamps in [`prereg/deviations.md`](prereg/deviations.md). A persistent Zenodo archive containing the code snapshot, the locked `prereg-v1.0` configuration bundle, all 84 confirmatory run summaries (`eval_summary*.json`, `cost.json`, `manifest.json`), and the dual-human-adjudicated subset (`gold_human.jsonl`) is deposited at [doi:10.5281/zenodo.25384380](https://doi.org/10.5281/zenodo.25384380).

## Data Licensing & Ethics

Per [`docs/DATA_CARD.md`](docs/DATA_CARD.md), all external API records were collected from public unauthenticated endpoints under polite rate limits. Zenodo email addresses excluded from CC0 metadata waivers are stripped at ingest. Raw payloads from sources without open redistribution waivers (`Hugging Face`, `Lever`, `WDC`) are never redistributed in Git; `semstream data fetch` reconstructs them deterministically from canonical IDs and SHA-256 digests.

## Citation & License

Code, shapes, and documentation are released under the **Apache-2.0** license ([`LICENSE`](LICENSE)). If you use this codebase, compiler, or benchmark tooling, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@software{gueddes2026semstream,
  author    = {Gueddes, Abdelweheb and Louhichi, Borhen and Mahjoub, Mohamed Ali},
  title     = {{semstream-study}: Valid Is Not Faithful --- Constraining, Repairing, or Learning {SHACL} Conformance for Reliable Knowledge Graph Construction from {API} Streams},
  year      = {2026},
  version   = {1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25384380},
  url       = {https://github.com/GUEDDES/semstream},
  license   = {Apache-2.0}
}
```
