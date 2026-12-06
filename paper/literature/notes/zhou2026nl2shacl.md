# Reading Note: `zhou2026nl2shacl`

- **Title:** NL2SHACL-Bench: A Benchmark Suite for Natural Language to SHACL Translation
- **Authors:** Yuchen Zhou, Niels Bobet, Maribel Acosta
- **Year:** 2026
- **Venue / Comment:** Accepted at ISWC 2026; 18 pages, 8 figures, 2 tables
- **DOI:** N/A
- **arXiv ID:** 2608.07530
- **Verified URL:** https://arxiv.org/abs/2608.07530
- **Verification Source:** arXiv API (search_arxiv.py) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.2

## Grounded Abstract / Scope
SHACL is a core technology for validating the conformance of RDF knowledge graphs (KGs). Yet, authoring SHACL shapes requires technical expertise that most domain experts lack. Translating natural language requirements into SHACL (NL2SHACL) would lower this barrier. However, there is no dedicated benchmark for NL2SHACL, and evaluating generated shapes requires methods beyond string comparison, as semantically equivalent shapes can differ in serialisation and structure. To tackle these challenges, we present NL2SHACL-Bench, a benchmark suite for natural language to SHACL translation. Using NL2SHACL-Bench, we evaluate four state-of-the-art large language models (LLMs) for this task. Our results show that current LLMs are highly capable of generating syntactically valid SHACL, but still struggle to produce semantically equivalent constraints for complex logical and structural patterns. This indicates that NL2SHACL-Bench provides a meaningful basis for measuring advances in the NL2SHACL state of the art.

## Distinction From Our Study
Translates natural-language requirements into SHACL shapes (NL2SHACL-Bench) and highlights syntactic-vs-semantic divergence; we study the analogous validity-fidelity divergence when generating data graphs against fixed SHACL shapes.
