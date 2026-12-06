# Reading Note: `castedo2026blinkg`

- **Title:** BLINKG: A Benchmark for LLM-Integrated Knowledge Graph Generation
- **Authors:** Carla Castedo, Enrique Iglesias, Manuel Lama, Alberto Bugarin-Diz, Maria-Esther Vidal, David Chaves-Fraga
- **Year:** 2026
- **Venue / Comment:** Transactions on Graph Data and Knowledge (Vol. 4, No. 2, Article 9)
- **DOI:** 10.4230/tgdk.4.2.9
- **arXiv ID:** 2605.19518
- **Verified URL:** https://arxiv.org/abs/2605.19518
- **Verification Source:** arXiv API (`q11_rml_mapping_lm.json`) + OpenAlex (`oa_hofer_rml.json`, `W7162045147`) (retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.1, 3.6

## Grounded Abstract / Scope
Generating Knowledge Graphs (KGs) remains time-consuming for knowledge engineers who must identify semantic equivalences between input data sources and ontology terms. BLINKG benchmarks LLM-integrated KG generation pipelines combining declarative solutions (e.g., RML) and ontology alignment.

## Distinction From Our Study
Benchmarks LLM-integrated declarative KG generation pipelines, whereas we compare both entity-by-entity SLM decoding/continual learning and constrained declarative mapping synthesis (B-map) on a shared streaming API benchmark under SHACL constraints.
