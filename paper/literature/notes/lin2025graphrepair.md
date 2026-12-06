# Reading Note: `lin2025graphrepair`

- **Title:** A Formal Diagnostic Framework for Graph Repair Systems
- **Authors:** Tung-Wei Lin, Gabe Fierro, Han Li, Tianzhen Hong, Pierluigi Nuzzo, Alberto Sangiovanni-Vinentelli
- **Year:** 2025
- **Venue / Comment:** arXiv preprint
- **DOI:** N/A
- **arXiv ID:** 2507.22419
- **Verified URL:** https://arxiv.org/abs/2507.22419
- **Verification Source:** arXiv API (search_arxiv.py) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.2

## Grounded Abstract / Scope
Graph-based data representations excel at capturing relations among entities, e.g., for semantic web, artificial intelligence, or database applications, and their utility depends critically on their quality, usually enforced via graph schemas. These schemas are often violated, e.g., during data ingestion, calling for repair actions to achieve compliance. This paper presents a formal diagnostic framework for graph repair methods. Current methods often lack rigor and generality, since they rely on ad hoc test datasets. Our method starts, instead, from a compliant graph and uses an abstract rewriting system to systematically introduce schema violations while ensuring provable coverage of the constraints in the schema. We apply the framework to several repair methods, including those based on large language models, and assess their performance across multiple metrics. Results show that our framework effectively differentiates the performance of different methods across various constraints, highlighting the importance of fine-grained, systematic tools for graph repair.

## Distinction From Our Study
Formalizes diagnostics for symbolic graph repair systems; we integrate shape-derived grounded repair as both a post-generation mechanism and a label-free continual-learning target builder.
