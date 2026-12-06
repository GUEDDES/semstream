# Reading Note: `dang2025llm4schema`

- **Title:** LLM4Schema.org: Generating Schema.org Markups With Large Language Models
- **Authors:** Minh-Hoang Dang, Thi Hoang Thi Pham, Pascal Molli, Hala Skaf‐Molli, Alban Gaignard
- **Year:** 2025
- **Venue / Comment:** Semantic Web
- **DOI:** 10.1177/22104968251382172
- **arXiv ID:** N/A
- **Verified URL:** https://doi.org/10.1177/22104968251382172
- **Verification Source:** OpenAlex API (openalex_cli.py, oa_get_dang2025.json) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.1

## Grounded Abstract / Scope
Integrating Schema.org markup into web pages has resulted in the generation of billions of RDF triples. However, around 75% of web pages still lack this critical markup. Large language models (LLMs) present a promising solution by automatically generating the missing Schema.org markup. Despite this potential, there is currently no benchmark to evaluate the markup quality produced by LLMs. This article introduces LLM4Schema.org, an innovative approach for assessing the performance of LLMs in generating Schema.org markup. Unlike traditional methods, LLM4Schema.org does not require a predefined ground truth. Instead, it compares the quality of LLM-generated markup against human-generated markup. Our findings reveal that 40%–50% of the markup produced by GPT-3.5 and GPT-4 is invalid, non-factual, or non-compliant with the Schema.org ontology. These errors underscore the limitations of LLMs in adhering strictly to structured ontologies like Schema.org without additional filtering and validation mechanisms. We demonstrate that specialized LLM-powered agents can effectively identify and eliminate these errors. After applying such filtering for both human and LLM-generated markup, GPT-4 shows notable improvements in quality and outperforms humans. LLM4Schema.org highlights both the potential and the challenges of leveraging LLMs for semantic annotations, emphasizing the critical role of careful curation and validation to achieve reliable results.

## Distinction From Our Study
Generates Schema.org markup from unstructured web pages using large LLMs without SHACL-compiled constrained decoding, continual LoRA adaptation, or provider-paired API streams.
