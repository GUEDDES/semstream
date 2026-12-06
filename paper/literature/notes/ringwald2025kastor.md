# Reading Note: `ringwald2025kastor`

- **Title:** Kastor: Fine-tuned Small Language Models for Shape-based Active Relation Extraction
- **Authors:** Célian Ringwald, Fabien Gandon, Catherine Faron, Franck Michel, Hanna Abi Akl
- **Year:** 2025
- **Venue / Comment:** Accepted at ESWC 2025
- **DOI:** 10.1007/978-3-031-94575-5_6
- **arXiv ID:** 2511.03466
- **Verified URL:** https://arxiv.org/abs/2511.03466
- **Verification Source:** arXiv API (search_arxiv.py) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.2

## Grounded Abstract / Scope
RDF pattern-based extraction is a compelling approach for fine-tuning small language models (SLMs) by focusing a relation extraction task on a specified SHACL shape. This technique enables the development of efficient models trained on limited text and RDF data. In this article, we introduce Kastor, a framework that advances this approach to meet the demands for completing and refining knowledge bases in specialized domains. Kastor reformulates the traditional validation task, shifting from single SHACL shape validation to evaluating all possible combinations of properties derived from the shape. By selecting the optimal combination for each training example, the framework significantly enhances model generalization and performance. Additionally, Kastor employs an iterative learning process to refine noisy knowledge bases, enabling the creation of robust models capable of uncovering new, relevant facts

## Distinction From Our Study
Closest prior work: fine-tunes SLMs for SHACL-guided active relation extraction from text using labeled RDF supervision, whereas we operate on streaming JSON APIs without labels, compile SHACL into constrained decoding, and isolate the validity-fidelity gap.
