# Reading Note: `zhou2026lgmt`

- **Title:** LGMT: Logic-Grounded Metamorphic Testing for Evaluating the Reasoning Reliability of LLMs
- **Authors:** Zenghui Zhou, Man Li, Xiaoke Fang, Xinyi Zhou, Weibin Lin, Zheng Zheng
- **Year:** 2026
- **Venue / Comment:** Zheng Zheng is the corresponding author
- **DOI:** 10.1016/j.knosys.2026.116324
- **arXiv ID:** 2605.23965
- **Verified URL:** https://arxiv.org/abs/2605.23965
- **Verification Source:** arXiv API (search_arxiv.py) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.5

## Grounded Abstract / Scope
Large Language Models (LLMs) achieve strong performance on logical reasoning benchmarks, yet their reliability remains uncertain. Existing evaluations rely on static benchmarks, which fail to assess robustness under logically equivalent transformations and often overestimate reasoning capability. We propose LGMT (Logic-Grounded Metamorphic Testing), an oracle-free framework that leverages first-order logic (FOL) to evaluate LLM reasoning. By deriving metamorphic relations from formal logical equivalences, LGMT constructs semantically invariant test cases and detects reasoning defects through cross-case consistency checking. Experiments on six state-of-the-art LLMs show that LGMT exposes substantial hidden defects missed by traditional reference-based evaluations. We further find that models are particularly sensitive to symbol-level and conclusion-level variations, and that advanced prompting such as Few-shot CoT only partially mitigates these issues. These results suggest that LLM evaluation should move beyond isolated correctness toward robustness under logical invariance. LGMT provides a principled and scalable approach for diagnosing reasoning failures.

## Distinction From Our Study
Applies logic-grounded metamorphic testing to evaluate LLM reasoning reliability in Knowledge-Based Systems; we extend metamorphic verification to SHACL-constrained KG construction from API streams.
