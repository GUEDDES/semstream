# Reading Note: `willard2023outlines`

- **Title:** Efficient Guided Generation for Large Language Models
- **Authors:** Brandon T. Willard, Rémi Louf
- **Year:** 2023
- **Venue / Comment:** arXiv preprint
- **DOI:** N/A
- **arXiv ID:** 2307.09702
- **Verified URL:** https://arxiv.org/abs/2307.09702
- **Verification Source:** arXiv API (search_arxiv.py) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.3

## Grounded Abstract / Scope
In this article we show how the problem of neural text generation can be constructively reformulated in terms of transitions between the states of a finite-state machine. This framework leads to an efficient approach to guiding text generation with regular expressions and context-free grammars by allowing the construction of an index over a language model's vocabulary. The approach is model agnostic, allows one to enforce domain-specific knowledge and constraints, and enables the construction of reliable interfaces by guaranteeing the structure of the generated text. It adds little overhead to the token sequence generation process and significantly outperforms existing solutions. An implementation is provided in the open source Python library Outlines

## Distinction From Our Study
Introduces finite-state machine indexing (Outlines) for regex/JSON-Schema guided generation; we benchmark Outlines alongside llguidance and lm-format-enforcer on compiled SHACL shapes.
