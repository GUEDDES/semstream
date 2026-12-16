# Reproduction Guide — `semstream-study` (E20)

This guide reproduces all validation checks, dataset construction, statistical regression checks,
and manuscript tables/figures from a fresh clone of `https://github.com/GUEDDES/semstream`.

## 1. Environment Setup (Windows / Linux, Python 3.11, `uv`)

```bash
git clone https://github.com/GUEDDES/semstream.git
cd semstream
uv sync --all-extras --python 3.11
```

Verify the CPU test suite and code style (no GPU required):

```bash
uv run ruff check .
uv run pytest -m "not gpu" -q
```

## 2. Offline Verification of Shapes, Compiler, and Protocol Lock (CPU only)

```bash
uv run semstream shapes check
uv run semstream compile report
uv run semstream compile verify --shape product --n 10000
uv run semstream prereg check
```

## 3. Rebuilding `SemStream-Pairs v1`

Per `docs/DATA_CARD.md` (Decision B10), third-party raw payloads (Hugging Face, Lever, WDC)
are not redistributed in git; fetch them politely and rebuild deterministically:

```bash
uv run semstream data fetch --source all
uv run semstream data build --config configs/datasets/semstream_pairs_v1.yaml
```

Verify every SHA-256 hash in `data/built/semstream_pairs_v1/manifest.json` against `docs/DATA_CARD.md`.

## 4. Human Double-Annotation Workflow (E16)

1. Review and freeze `annotation/guide.md`.
2. Export independent sheets for both annotators (stored under gitignored `data/annotation_sheets/`).
3. Compute inter-annotator agreement (`semstream.annotate.agreement`: nominal Krippendorff's $\alpha$
   and Cohen's $\kappa$) and adjudicate every disagreement into `annotation/adjudicated/gold_human.jsonl`.

## 5. Pilot & Confirmatory Execution (Single 6 GB+ CUDA GPU)

Preview the sequential single-GPU confirmatory queue without executing:

```bash
uv run semstream queue --study configs/study/confirmatory.yaml --dry-run
```

> **Protocol lock guard:** `semstream run` and `semstream queue` refuse to write into
> `results/confirmatory/` unless `semstream prereg check` passes on a clean git tree and
> the protocol has been archived by the authors (e.g. OSF + git release tag).

## 6. Offline Table, Figure, and Claim Reproduction (No GPU)

Once raw result directories (`results/confirmatory_v1/<model>/<arm>/seed_<seed>/`) are present
(either executed locally or downloaded from the archival results bundle), rebuild all statistical
summaries, tables, and figures via:

```bash
uv run python scripts/build_confirmatory_suite.py
uv run semstream report --study configs/study/confirmatory.yaml --out paper/generated
```

Pre-computed, license-safe aggregated CSV/JSON outputs for all 84 confirmatory runs are already
included in `results_summary/confirmatory_v1/`. Note that unpublished manuscript files under
`paper/` are excluded from Git (`.gitignore`) until publication; when compiling a local copy of
the manuscript, run `uv run semstream verify-claims paper` to verify zero hardcoded empirical
numbers or undefined macros.
