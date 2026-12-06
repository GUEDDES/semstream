# Reading Note: `cho2025llmorph`

- **Title:** LLMORPH: Automated Metamorphic Testing of Large Language Models
- **Authors:** Steven Cho, Stefano Ruberto, Valerio Terragni
- **Year:** 2025
- **Venue / Comment:** Accepted for publication in the 40th IEEE/ACM International Conference on Automated Software Engineering (ASE 2025). This arXiv version is the authors' accepted manuscript. DOI: 10.1109/ASE63991.2025.00385 Code: github.com/steven-b-cho/llmorph
- **DOI:** 10.1109/ASE63991.2025.00385
- **arXiv ID:** 2603.23611
- **Verified URL:** https://arxiv.org/abs/2603.23611
- **Verification Source:** arXiv API (search_arxiv.py) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.5

## Grounded Abstract / Scope
Automated testing is essential for evaluating and improving the reliability of Large Language Models (LLMs), yet the lack of automated oracles for verifying output correctness remains a key challenge. We present LLMORPH, an automated testing tool specifically designed for LLMs performing NLP tasks, which leverages Metamorphic Testing (MT) to uncover faulty behaviors without relying on human-labeled data. MT uses Metamorphic Relations (MRs) to generate follow-up inputs from source test input, enabling detection of inconsistencies in model outputs without the need of expensive labelled data. LLMORPH is aimed at researchers and developers who want to evaluate the robustness of LLM-based NLP systems. In this paper, we detail the design, implementation, and practical usage of LLMORPH, demonstrating how it can be easily extended to any LLM, NLP task, and set of MRs. In our evaluation, we applied 36 MRs across four NLP benchmarks, testing three state-of-the-art LLMs: GPT-4, LLAMA3, and HERMES 2. This produced over 561,000 test executions. Results demonstrate LLMORPH's effectiveness in automatically exposing inconsistencies.

## Distinction From Our Study
Automates metamorphic testing of NLP LLMs (LLMORPH); we combine metamorphic checks with payload grounding and coverage inside an online QLoRA promotion gate.
