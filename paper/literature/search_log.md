# Systematic Literature Search Log (`paper/literature/search_log.md`)

- **Date:** 2026-12-06
- **Tools used:** `literature-search-arxiv` (`scripts/search_arxiv.py`, rate-limited at 1 req / 3 s via `polite-http`), `literature-search-openalex` (`scripts/openalex_cli.py`), and official W3C specification pages (`w3.org`).
- **Inclusion criteria (pre-specified, protocol R2):** Direct match on (i) LLM/SLM generation of Schema.org, RDF, or ontology-grounded KGs, (ii) SHACL/ShEx validation, repair, or schema-guided fine-tuning, (iii) grammar/JSON-Schema constrained decoding and output quality, (iv) verifier-selected self-training, continual LoRA, or distillation, (v) metamorphic testing of LLMs, (vi) LLM-assisted declarative mapping synthesis (RML), or (vii) deployed Schema.org data quality, Goodhart's law, prequential stream evaluation, and multiple-testing methodology.
- **Exclusion criteria:** Domain-specific clinical/UAV/5G/cyberbullying/RTL/Fourier-operator applications with no transferable methodological contribution to general API-to-KG construction, or off-topic homonym matches (e.g., Runtime Monitoring Language vs. RDF Mapping Language).

## 1. Systematic arXiv Queries (`05_protocole_redaction_skill.md`, Section 4)

| Query File | Database | Results | Status | Notes |
|---|---|---:|---|---|
| `q01_shacl_lm.json` | arXiv | 10 | success | Raw JSON archived |
| `q02_shacl_constrained.json` | arXiv | 0 | success | Raw JSON archived |
| `q03_rdf_grammar_constrained.json` | arXiv | 0 | success | Raw JSON archived |
| `q04_jsonld_lm.json` | arXiv | 2 | success | Raw JSON archived |
| `q05_schemaorg_lm.json` | arXiv | 0 | success | Raw JSON archived |
| `q06_constrained_quality.json` | arXiv | 6 | success | Raw JSON archived |
| `q07_jsonschema_constrained.json` | arXiv | 6 | success | Raw JSON archived |
| `q08_selftrain_verifier_lora.json` | arXiv | 3 | success | Raw JSON archived |
| `q09_kg_val_slm.json` | arXiv | 1 | success | Raw JSON archived |
| `q10_metamorphic_llm.json` | arXiv | 10 | success | Raw JSON archived |
| `q11_rml_mapping_lm.json` | arXiv | 2 | success | Raw JSON archived |
| `q12_kgc_ontology_constrained.json` | arXiv | 3 | success | Raw JSON archived |
| `q13_goodhart_llm_eval.json` | arXiv | 7 | success | Raw JSON archived |
| `q14_continual_lora_shift.json` | arXiv | 5 | success | Raw JSON archived |
| `ids_batch1.json` | arXiv (`--id_list`) | 15 | success | Exact ID metadata verification |
| `ids_batch2.json` | arXiv (`--id_list`) | 15 | success | Exact ID metadata verification |
| `ids_batch3.json` | arXiv (`--id_list`) | 2 | success | Exact ID metadata verification |

## 2. OpenAlex Searches and Exact Work Lookups

| Query File | Database | Records | Notes |
|---|---|---:|---|
| `oa_campbell_law.json` | OpenAlex | 5 | Raw JSON archived |
| `oa_chen_metamorphic.json` | OpenAlex | 5 | Raw JSON archived |
| `oa_dang_llm4schema.json` | OpenAlex | 1 | Raw JSON archived |
| `oa_gama_prequential.json` | OpenAlex | 5 | Raw JSON archived |
| `oa_get_campbell.json` | OpenAlex | 1 | Raw JSON archived |
| `oa_get_chen2018.json` | OpenAlex | 1 | Raw JSON archived |
| `oa_get_dang2025.json` | OpenAlex | 1 | Raw JSON archived |
| `oa_get_freund2025.json` | OpenAlex | 1 | Raw JSON archived |
| `oa_get_gama2013.json` | OpenAlex | 1 | Raw JSON archived |
| `oa_get_hofer2024.json` | OpenAlex | 1 | Raw JSON archived |
| `oa_get_hogan2021.json` | OpenAlex | 1 | Raw JSON archived |
| `oa_get_holm1979.json` | OpenAlex | 1 | Raw JSON archived |
| `oa_get_meusel2015.json` | OpenAlex | 1 | Raw JSON archived |
| `oa_get_segura2016.json` | OpenAlex | 1 | Raw JSON archived |
| `oa_get_strathern1997.json` | OpenAlex | 1 | Raw JSON archived |
| `oa_get_strathern_search.json` | OpenAlex | 3 | Raw JSON archived |
| `oa_goodhart_strathern.json` | OpenAlex | 5 | Raw JSON archived |
| `oa_hofer_rml.json` | OpenAlex | 5 | Raw JSON archived |
| `oa_holm1979.json` | OpenAlex | 5 | Raw JSON archived |
| `oa_jsonld_w3c.json` | OpenAlex | 5 | Raw JSON archived |
| `oa_mapping_example_rml.json` | OpenAlex | 5 | Raw JSON archived |
| `oa_meusel_paulheim.json` | OpenAlex | 5 | Raw JSON archived |
| `oa_outlines_willard.json` | OpenAlex | 5 | Raw JSON archived |
| `oa_rml_llm.json` | OpenAlex | 10 | Raw JSON archived |
| `oa_schemaorg_wdc.json` | OpenAlex | 5 | Raw JSON archived |
| `oa_segura_metamorphic.json` | OpenAlex | 5 | Raw JSON archived |
| `oa_shacl_llm.json` | OpenAlex | 10 | Raw JSON archived |
| `oa_shacl_w3c.json` | OpenAlex | 5 | Raw JSON archived |

## 3. Retained & Verified References (50 entries in `paper/refs.bib`)

| Key | Year | Section | Verification Source | URL |
|---|---:|---|---|---|
| `knublauch2017shacl` | 2017 | 2, 4.1 | W3C Recommendation (w3.org) | https://www.w3.org/TR/shacl/ |
| `kellogg2020jsonld11` | 2020 | 2, 4.1 | W3C Recommendation (w3.org) | https://www.w3.org/TR/json-ld11/ |
| `hogan2021kg` | 2021 | 1, 3.1 | OpenAlex API (openalex_cli.py, oa_get_hogan2021.json) | https://doi.org/10.1145/3447772 |
| `dang2025llm4schema` | 2025 | 3.1 | OpenAlex API (openalex_cli.py, oa_get_dang2025.json) | https://doi.org/10.1177/22104968251382172 |
| `mihindukulasooriya2023text2kgbench` | 2023 | 3.1 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2308.02357 |
| `caufield2024spires` | 2024 | 3.1 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2304.02711 |
| `feng2024ontologykgc` | 2024 | 3.1 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2412.20942 |
| `dsouza2026scischema` | 2026 | 3.1 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2607.27955 |
| `naveen2026nef` | 2026 | 3.1 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2612.04731 |
| `castedo2026blinkg` | 2026 | 3.1, 3.6 | arXiv + OpenAlex (`W7162045147`) | https://arxiv.org/abs/2605.19518 |
| `ringwald2025kastor` | 2025 | 3.2 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2511.03466 |
| `ringwald2025kcap` | 2025 | 3.2 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2511.03407 |
| `meyer2025llmkgbench3` | 2025 | 3.2 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2505.13098 |
| `zhang2025shexgen` | 2025 | 3.2 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2506.04512 |
| `publio2025xpshacl` | 2025 | 3.2 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2507.08432 |
| `lin2025graphrepair` | 2025 | 3.2 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2507.22419 |
| `zhou2026nl2shacl` | 2026 | 3.2 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2608.07530 |
| `geng2023gcd` | 2023 | 3.3 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2305.13971 |
| `willard2023outlines` | 2023 | 3.3 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2307.09702 |
| `dong2024xgrammar` | 2024 | 3.3 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2411.15100 |
| `park2024gad` | 2024 | 3.3 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2405.21047 |
| `tam2024letmespeak` | 2024 | 3.3 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2408.02442 |
| `geng2025jsonschemabench` | 2025 | 3.3 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2501.10868 |
| `galeone2026whencorrect` | 2026 | 3.3 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2605.02363 |
| `neubauer2026converters` | 2026 | 3.3, 4.1 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2606.26180 |
| `hu2021lora` | 2021 | 3.4, 4.3 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2106.09685 |
| `dettmers2023qlora` | 2023 | 3.4, 4.3 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2305.14314 |
| `shinn2023reflexion` | 2023 | 3.4 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2303.11366 |
| `madaan2023selfrefine` | 2023 | 3.4 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2303.17651 |
| `wei2025onlinelora` | 2025 | 3.4 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2411.05663 |
| `emanuilov2025licensing` | 2025 | 3.4 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2511.06073 |
| `strozzi2026teacherfree` | 2026 | 3.4 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2606.07856 |
| `chaganti2026sub1b` | 2026 | 3.4 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2607.08268 |
| `salas2026governance` | 2026 | 3.4 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2608.18324 |
| `segura2016mtsurvey` | 2016 | 3.5 | OpenAlex API (openalex_cli.py, oa_get_segura2016.json) | https://doi.org/10.1109/tse.2016.2532875 |
| `chen2018mtreview` | 2018 | 3.5 | OpenAlex API (openalex_cli.py, oa_get_chen2018.json) | https://doi.org/10.1145/3143561 |
| `li2024drowzee` | 2024 | 3.5 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2405.00648 |
| `cho2025mtnlp` | 2025 | 3.5 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2511.02108 |
| `cho2025llmorph` | 2025 | 3.5 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2603.23611 |
| `zhou2026lgmt` | 2026 | 3.5 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2605.23965 |
| `hofer2024rml` | 2024 | 3.6 | OpenAlex API (openalex_cli.py, oa_get_hofer2024.json) | https://ceur-ws.org/Vol-3718/paper6.pdf |
| `freund2025mappingexample` | 2025 | 3.6 | OpenAlex API (openalex_cli.py, oa_get_freund2025.json) | https://ceur-ws.org/Vol-3999/paper5.pdf |
| `meusel2015schemaerrors` | 2015 | 3.7, 5 | OpenAlex API (openalex_cli.py, oa_get_meusel2015.json) | https://doi.org/10.1007/978-3-319-18818-8_10 |
| `peeters2024wdcproducts` | 2024 | 3.7, 5.8 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2301.09521 |
| `strathern1997goodhart` | 1997 | 2.4 | OpenAlex API (openalex_cli.py, oa_get_strathern1997.json) | https://doi.org/10.1017/s1062798700002660 |
| `campbell2011social` | 2011 | 2.4 | OpenAlex API (openalex_cli.py, oa_get_campbell.json) | https://doi.org/10.56645/jmde.v7i15.297 |
| `zhao2026goodhart` | 2026 | 2.4, 3.3 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2606.07805 |
| `gama2013prequential` | 2013 | 2.5, 6 | OpenAlex API (openalex_cli.py, oa_get_gama2013.json) | https://doi.org/10.1007/s10994-012-5320-9 |
| `holm1979multiple` | 1979 | 6.5 | OpenAlex API (openalex_cli.py, oa_get_holm1979.json) | https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf |
| `kotte2026conformal` | 2026 | 8, 10 | arXiv API (search_arxiv.py) | https://arxiv.org/abs/2606.29054 |

## 4. Note on Novelty Claims

Queries `q02_shacl_constrained` (`all:SHACL AND all:constrained AND all:decoding`), `q03_rdf_grammar_constrained`, and `q05_schemaorg_lm` returned 0 hits on arXiv on 2026-12-06. In accordance with Section 7 of `05_protocole_redaction_skill.md` and Rule 6 of `02_architecture_article.md`, we do **not** claim priority ('the first') from narrow keyword queries alone; instead we explicitly cite closest works in each neighboring line (`ringwald2025kastor`, `neubauer2026converters`, `dang2025llm4schema`, `salas2026governance`, `hofer2024rml`, `geng2025jsonschemabench`) and delineate exact methodological differences.
