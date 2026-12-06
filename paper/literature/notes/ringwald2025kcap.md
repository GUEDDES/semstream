# Reading Note: `ringwald2025kcap`

- **Title:** Overcoming the Generalization Limits of SLM Finetuning for Shape-Based Extraction of Datatype and Object Properties
- **Authors:** Célian Ringwald, Fabien Gandon, Catherine Faron, Franck Michel, Hanna Abi Akl
- **Year:** 2025
- **Venue / Comment:** Accepted at KCAP 2025
- **DOI:** 10.1145/3731443.3771342
- **arXiv ID:** 2511.03407
- **Verified URL:** https://arxiv.org/abs/2511.03407
- **Verification Source:** arXiv API (search_arxiv.py) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.2

## Grounded Abstract / Scope
Small language models (SLMs) have shown promises for relation extraction (RE) when extracting RDF triples guided by SHACL shapes focused on common datatype properties. This paper investigates how SLMs handle both datatype and object properties for a complete RDF graph extraction. We show that the key bottleneck is related to long-tail distribution of rare properties. To solve this issue, we evaluate several strategies: stratified sampling, weighted loss, dataset scaling, and template-based synthetic data augmentation. We show that the best strategy to perform equally well over unbalanced target properties is to build a training set where the number of occurrences of each property exceeds a given threshold. To enable reproducibility, we publicly released our datasets, experimental results and code. Our findings offer practical guidance for training shape-aware SLMs and highlight promising directions for future work in semantic RE.

## Distinction From Our Study
Analyzes long-tail generalization of supervised SLM fine-tuning for SHACL-guided extraction, whereas our study compares label-free validator supervision against decoding constraints and deterministic repair under stream drift.
