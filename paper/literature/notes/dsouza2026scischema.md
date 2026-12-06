# Reading Note: `dsouza2026scischema`

- **Title:** SciSchema.org: A Multidisciplinary Collection of Schemas for Structured Scientific Process Descriptions
- **Authors:** Jennifer D'Souza, Sameer Sadruddin, Anisa Rula, Ana Bossler, Andrés Fullana, Enric Bas, Syed Ather, Defne Circi, Anlan Chen, L. Catherine Brinson, Alyssa Columbus, George Demetriou, Dongjun Jeong, Tarun Kumar, Frank Krüger, Sascha Genehr, Kai Budde-Sagert, Anamaria Leonescu, Francesco Lodola, Chiara Florindi, Gagana Balasubramanya Murthy, Samson Oluwapelumi Olagbile, Nazia Riasat, Yan Sha, Kevin Shen, Shaokai Yang
- **Year:** 2026
- **Venue / Comment:** 25 pages, 9 figures, Submitted for peer review to Nature Scientific Data
- **DOI:** N/A
- **arXiv ID:** 2607.27955
- **Verified URL:** https://arxiv.org/abs/2607.27955
- **Verification Source:** arXiv API (search_arxiv.py) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.1

## Grounded Abstract / Scope
Scientific processes are often described in heterogeneous article discourse, with details needed for comparison, reproducibility, reuse, and automation dispersed across prose, tables, figures, protocols, and supplementary files. We present the first release of SciSchema.org, a multidisciplinary collection of 16 expert-annotated schemas spanning Biology & Biotechnology, Materials & Chemistry, Imaging & Measurement, Physics, and Psychology. Each schema defines reusable fields for describing process instances, including inputs, outputs, materials, instruments or software, parameters, conditions, procedural steps, measurements, and provenance-related information. The schemas were created through a human-in-the-loop schema-mining workflow in which large language models generated candidate structures from process specifications, scientific articles, and expert feedback, followed by domain-expert construction of final master schemas. The dataset contains final schemas in JSON Schema and SHACL formats, intermediate model-generated schemas, expert-feedback records, source-paper metadata, community-development materials, and analysis scripts. Technical validation assessed schema structure, development provenance, expert review, and syntactic conformance. The collection supports structured annotation, metadata enrichment, scientific knowledge graphs, information extraction, semantic publishing, and cross-study comparison.

## Distinction From Our Study
Curates Schema.org extensions for scientific process descriptions, whereas we benchmark streaming API-to-Schema.org generation across heterogeneous classes under SHACL constraints.
