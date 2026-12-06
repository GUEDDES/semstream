# Reading Note: `freund2025mappingexample`

- **Title:** Mapping by Example: Towards an RML Mapping Reverse Engineering Pipeline
- **Authors:** Michael Freund, Rene Dorsch, Sebastian Schmid, Andreas Hart
- **Year:** 2025
- **Venue / Comment:** CEUR Workshop Proceedings
- **DOI:** N/A
- **arXiv ID:** N/A
- **Verified URL:** https://ceur-ws.org/Vol-3999/paper5.pdf
- **Verification Source:** OpenAlex API (openalex_cli.py, oa_get_freund2025.json) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.6

## Grounded Abstract / Scope
We introduce a reverse engineering pipeline to generate an RML mapping document from a given non-RDF source and an expected RDF graph. We present and discuss the core algorithms required to implement the reverse engineering pipeline, and demonstrate the algorithms in a prototypical implementation called ReMap. The proposed reverse engineering approach enables users to convert non-RDF data into RDF by example. Users provide an example RDF output graph based on non-RDF input, and the pipeline automatically generates an RML mapping document that transforms the non-RDF input into the desired RDF graph. The ReMap tool is evaluated for conformance to the specification using the RML core test cases and compared to a similar approach using a Large Language Model (LLM) for RML mapping document generation. Additionally we evaluated the performance in terms of execution time and memory consumption using a benchmark dataset. The results show that the ReMap tool conforms to all applicable test cases, while an LLM-based approach performs 31% worse. The performance results show that the ReMap tool exhibits a time complexity of 𝒪((𝑛 ⋅ 𝑞) 2 ) resulting from the quadratic join detection step, where 𝑛 represents the total number of non-RDF input elements and 𝑞 denotes the total number of RDF terms in the target RDF graph.

## Distinction From Our Study
Reverse-engineers RML mappings from input-output examples; our B-map baseline synthesizes mappings label-free using only SHACL validation feedback and characterizes where per-schema mapping succeeds vs. fails under schema heterogeneity.
