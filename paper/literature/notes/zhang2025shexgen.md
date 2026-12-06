# Reading Note: `zhang2025shexgen`

- **Title:** Schema Generation for Large Knowledge Graphs Using Large Language Models
- **Authors:** Bohui Zhang, Yuan He, Lydia Pintscher, Albert Meroño Peñuela, Elena Simperl
- **Year:** 2025
- **Venue / Comment:** EMNLP 2025 Findings
- **DOI:** N/A
- **arXiv ID:** 2506.04512
- **Verified URL:** https://arxiv.org/abs/2506.04512
- **Verification Source:** arXiv API (search_arxiv.py) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.2

## Grounded Abstract / Scope
Schemas play a vital role in ensuring data quality and supporting usability in the Semantic Web and natural language processing. Traditionally, their creation demands substantial involvement from knowledge engineers and domain experts. Leveraging the impressive capabilities of large language models (LLMs) in tasks like ontology engineering, we explore schema generation using LLMs. To bridge the resource gap, we introduce two datasets: YAGO Schema and Wikidata EntitySchema, along with novel evaluation metrics. The LLM-based pipelines utilize local and global information from knowledge graphs (KGs) to generate schemas in Shape Expressions (ShEx). Experiments demonstrate LLMs' strong potential in producing high-quality ShEx schemas, paving the way for scalable, automated schema generation for large KGs. Furthermore, our benchmark introduces a new challenge for structured generation, pushing the limits of LLMs on syntactically rich formalisms.

## Distinction From Our Study
Generates ShEx/SHACL schemas from KG data, the inverse direction of our task (generating SHACL-conformant JSON-LD instances from raw API payloads).
