# Reading Note: `tam2024letmespeak`

- **Title:** Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models
- **Authors:** Zhi Rui Tam, Cheng-Kuang Wu, Yi-Lin Tsai, Chieh-Yen Lin, Hung-yi Lee, Yun-Nung Chen
- **Year:** 2024
- **Venue / Comment:** 18 pages
- **DOI:** N/A
- **arXiv ID:** 2408.02442
- **Verified URL:** https://arxiv.org/abs/2408.02442
- **Verification Source:** arXiv API (search_arxiv.py) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.3

## Grounded Abstract / Scope
Structured generation, the process of producing content in standardized formats like JSON and XML, is widely utilized in real-world applications to extract key output information from large language models (LLMs). This study investigates whether such constraints on generation space impact LLMs abilities, including reasoning and domain knowledge comprehension. Specifically, we evaluate LLMs performance when restricted to adhere to structured formats versus generating free-form responses across various common tasks. Surprisingly, we observe a significant decline in LLMs reasoning abilities under format restrictions. Furthermore, we find that stricter format constraints generally lead to greater performance degradation in reasoning tasks.

## Distinction From Our Study
Measures how format restrictions impact LLM reasoning accuracy on general benchmarks; we dissect how SHACL-derived JSON-Schema constraints alter factual triple precision, recall, and hallucination rates on API streams.
