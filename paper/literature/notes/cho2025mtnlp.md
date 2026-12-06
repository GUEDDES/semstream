# Reading Note: `cho2025mtnlp`

- **Title:** Metamorphic Testing of Large Language Models for Natural Language Processing
- **Authors:** Steven Cho, Stefano Ruberto, Valerio Terragni
- **Year:** 2025
- **Venue / Comment:** arXiv preprint
- **DOI:** 10.1109/ICSME64153.2025.00025
- **arXiv ID:** 2511.02108
- **Verified URL:** https://arxiv.org/abs/2511.02108
- **Verification Source:** arXiv API (search_arxiv.py) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.5

## Grounded Abstract / Scope
Using large language models (LLMs) to perform natural language processing (NLP) tasks has become increasingly pervasive in recent times. The versatile nature of LLMs makes them applicable to a wide range of such tasks. While the performance of recent LLMs is generally outstanding, several studies have shown that they can often produce incorrect results. Automatically identifying these faulty behaviors is extremely useful for improving the effectiveness of LLMs. One obstacle to this is the limited availability of labeled datasets, which necessitates an oracle to determine the correctness of LLM behaviors. Metamorphic testing (MT) is a popular testing approach that alleviates this oracle problem. At the core of MT are metamorphic relations (MRs), which define relationships between the outputs of related inputs. MT can expose faulty behaviors without the need for explicit oracles (e.g., labeled datasets). This paper presents the most comprehensive study of MT for LLMs to date. We conducted a literature review and collected 191 MRs for NLP tasks. We implemented a representative subset (36 MRs) to conduct a series of experiments with three popular LLMs, running approximately 560,000 metamorphic tests. The results shed light on the capabilities and opportunities of MT for LLMs, as well as its limitations.

## Distinction From Our Study
Evaluates metamorphic testing of LLMs on NLP tasks; we validate our three JSON-payload metamorphic relations quantitatively against ground-truth RDF triple F1.
