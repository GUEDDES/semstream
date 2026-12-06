# Reading Note: `publio2025xpshacl`

- **Title:** xpSHACL: Explainable SHACL Validation using Retrieval-Augmented Generation and Large Language Models
- **Authors:** Gustavo Correa Publio, José Emilio Labra Gayo
- **Year:** 2025
- **Venue / Comment:** Accepted for publication in the 2nd LLM+Graph Workshop, colocated at VLDB'25
- **DOI:** N/A
- **arXiv ID:** 2507.08432
- **Verified URL:** https://arxiv.org/abs/2507.08432
- **Verification Source:** arXiv API (search_arxiv.py) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.2

## Grounded Abstract / Scope
Shapes Constraint Language (SHACL) is a powerful language for validating RDF data. Given the recent industry attention to Knowledge Graphs (KGs), more users need to validate linked data properly. However, traditional SHACL validation engines often provide terse reports in English that are difficult for non-technical users to interpret and act upon. This paper presents xpSHACL, an explainable SHACL validation system that addresses this issue by combining rule-based justification trees with retrieval-augmented generation (RAG) and large language models (LLMs) to produce detailed, multilanguage, human-readable explanations for constraint violations. A key feature of xpSHACL is its usage of a Violation KG to cache and reuse explanations, improving efficiency and consistency.

## Distinction From Our Study
Uses LLMs and RAG to explain SHACL violations to humans rather than repairing or supervising JSON-LD generation directly from SHACL reports.
