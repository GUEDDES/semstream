# Reading Note: `feng2024ontologykgc`

- **Title:** Ontology-grounded Automatic Knowledge Graph Construction by LLM under Wikidata schema
- **Authors:** Xiaohan Feng, Xixin Wu, Helen Meng
- **Year:** 2024
- **Venue / Comment:** Presented at HI-AI@KDD, Human-Interpretable AI Workshop at the KDD 2024, 26th of August 2024, Barcelona, Spain
- **DOI:** N/A
- **arXiv ID:** 2412.20942
- **Verified URL:** https://arxiv.org/abs/2412.20942
- **Verification Source:** arXiv API (search_arxiv.py) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.1

## Grounded Abstract / Scope
We propose an ontology-grounded approach to Knowledge Graph (KG) construction using Large Language Models (LLMs) on a knowledge base. An ontology is authored by generating Competency Questions (CQ) on knowledge base to discover knowledge scope, extracting relations from CQs, and attempt to replace equivalent relations by their counterpart in Wikidata. To ensure consistency and interpretability in the resulting KG, we ground generation of KG with the authored ontology based on extracted relations. Evaluation on benchmark datasets demonstrates competitive performance in knowledge graph construction task. Our work presents a promising direction for scalable KG construction pipeline with minimal human intervention, that yields high quality and human-interpretable KGs, which are interoperable with Wikidata semantics for potential knowledge base expansion.

## Distinction From Our Study
Focuses on ontology-grounded KG construction from text under Wikidata via competency questions rather than streaming JSON-LD conformance and small-LM adaptation.
