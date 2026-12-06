# Reading Note: `naveen2026nef`

- **Title:** A Neuro-Symbolic Framework for Knowledge Graph Construction from Text
- **Authors:** Gandharva Naveen, Abdulsobur Oyewale, Ronit Banerjee, Aakash Thatte, Ananya Ananya, Ziwei Xu, Diego Moussallem, Yogesh Kulkarni, Tommaso Soru
- **Year:** 2026
- **Venue / Comment:** Best Paper Award at KGSWC 2026
- **DOI:** N/A
- **arXiv ID:** 2612.04731
- **Verified URL:** https://arxiv.org/abs/2612.04731
- **Verification Source:** arXiv API (search_arxiv.py) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.1

## Grounded Abstract / Scope
Large Language Models have recently shown to be able to generate fluent and consistent triples from text. However, the Knowledge Graph Construction task remains challenging with an underlying ontology and knowledge graph. In this paper, we present the Neural Extraction Framework (NEF), a hybrid neuro-symbolic pipeline for extracting grounded RDF triples from unstructured text. NEF decomposes the task into four stages: LLM-based triple extraction, deterministic entity linking through a surface-form index, embedding-based predicate retrieval over the ontology, and an ontology-aware disambiguation step that selects the final grounded triple from validated candidates. We evaluate NEF on the DBpedia-WebNLG task from the Text2KGBench benchmark, where it achieves a macro F1 of 0.628, outperforming the matched GPT-4o six-shot baseline as well as all the other systems considered in our comparison. By combining relevant few-shot retrieval, symbolic grounding, and bounded self-correction, our approach yields a practical and reproducible architecture for knowledge graph augmentation.

## Distinction From Our Study
Combines LLMs and symbolic ontologies for text-to-KG extraction (NEF), without compiling SHACL into constrained decoders or dissecting valid-yet-unfaithful errors.
