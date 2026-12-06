# Reading Note: `hofer2024rml`

- **Title:** Towards self-configuring Knowledge Graph Construction Pipelines using LLMs - A Case Study with RML
- **Authors:** Marvin Hofer, Johannes Frey, Erhard Rahm
- **Year:** 2024
- **Venue / Comment:** CEUR Workshop Proceedings (KGCW 2024)
- **DOI:** N/A
- **arXiv ID:** N/A
- **Verified URL:** https://ceur-ws.org/Vol-3718/paper6.pdf
- **Verification Source:** OpenAlex API (openalex_cli.py, oa_get_hofer2024.json) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.6

## Grounded Abstract / Scope
This paper explores using large language models (LLMs) to generate RDF mapping language (RML) files in the RDF turtle format as a key step towards self-configuring RDF knowledge graph construction pipelines. Our case study involves mapping a subset of the Internet Movie Database (IMDB) in JSON format given a target Movie ontology (selection of DBpedia Ontology OWL statements). We define and compute several scores to assess both the generated mapping files and the resulting graph using a manually created reference. Our findings demonstrate the promising potential of the state-of-the-art commercial LLMs in a zero-shot scenario.

## Distinction From Our Study
Studies LLM-generated RML mapping pipelines; we include a constrained declarative mapping synthesizer (B-map) as a first-class experimental baseline against entity-level SLM decoding and learning.
