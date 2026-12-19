# Systematic Literature Search Log (`docs/literature_search_log.md`)

- **Date:** 2026-12-06
- **Sources queried:** arXiv API (rate-limited at 1 req / 3 s), OpenAlex API, and official W3C specification pages (`w3.org`).
- **Inclusion criteria:** Direct relevance to (i) LLM/SLM generation of Schema.org, RDF, or ontology-grounded KGs, (ii) SHACL/ShEx validation, repair, or schema-guided fine-tuning, (iii) grammar/JSON-Schema constrained decoding and output quality, (iv) verifier-selected self-training, continual LoRA, or distillation, (v) metamorphic testing of LLMs, (vi) LLM-assisted declarative mapping synthesis (RML), or (vii) deployed Schema.org data quality, Goodhart's law, prequential stream evaluation, and multiple-testing methodology.
- **Exclusion criteria:** Domain-specific clinical/UAV/5G/cyberbullying/RTL/Fourier-operator applications with no transferable methodological contribution to general API-to-KG construction, or off-topic homonym matches (e.g., Runtime Monitoring Language vs. RDF Mapping Language).

## 1. Systematic arXiv Queries

| Query ID | Database | Results | Status | Notes |
|---|---|---:|---|---|
| `q01_shacl_lm` | arXiv | 10 | success | SHACL + language models |
| `q02_shacl_constrained` | arXiv | 0 | success | Narrow SHACL + constrained decoding query |
| `q03_rdf_grammar_constrained` | arXiv | 0 | success | Narrow RDF + grammar-constrained decoding query |
| `q04_jsonld_lm` | arXiv | 2 | success | JSON-LD + language models |
| `q05_schemaorg_lm` | arXiv | 0 | success | Narrow Schema.org + language models query |
| `q06_constrained_quality` | arXiv | 6 | success | Constrained decoding output quality |
| `q07_jsonschema_constrained` | arXiv | 6 | success | JSON Schema constrained decoding |
| `q08_selftrain_verifier_lora` | arXiv | 3 | success | Verifier-selected self-training / LoRA |
| `q09_kg_val_slm` | arXiv | 1 | success | KG validation with SLMs |
| `q10_metamorphic_llm` | arXiv | 10 | success | Metamorphic testing for LLMs |
| `q11_rml_mapping_lm` | arXiv | 2 | success | RML mapping synthesis with LMs |
| `q12_kgc_ontology_constrained` | arXiv | 3 | success | Ontology-constrained KGC |
| `q13_goodhart_llm_eval` | arXiv | 7 | success | Goodhart's law in LLM evaluation |
| `q14_continual_lora_shift` | arXiv | 5 | success | Continual LoRA under distribution shift |
| `ids_batch1` | arXiv (`--id_list`) | 15 | success | Exact ID metadata verification |
| `ids_batch2` | arXiv (`--id_list`) | 15 | success | Exact ID metadata verification |
| `ids_batch3` | arXiv (`--id_list`) | 2 | success | Exact ID metadata verification |

## 2. OpenAlex Searches and Exact Work Lookups

| Query ID | Database | Records | Notes |
|---|---|---:|---|
| `oa_campbell_law` / `oa_get_campbell` | OpenAlex | 5 / 1 | Campbell's law |
| `oa_chen_metamorphic` / `oa_get_chen2018` | OpenAlex | 5 / 1 | Metamorphic testing review |
| `oa_dang_llm4schema` / `oa_get_dang2025` | OpenAlex | 1 / 1 | LLM4Schema.org |
| `oa_gama_prequential` / `oa_get_gama2013` | OpenAlex | 5 / 1 | Prequential stream evaluation |
| `oa_get_freund2025` / `oa_mapping_example_rml` | OpenAlex | 1 / 5 | Mapping by Example (RML) |
| `oa_get_hofer2024` / `oa_hofer_rml` / `oa_rml_llm` | OpenAlex | 1 / 5 / 10 | LLM-assisted RML pipelines |
| `oa_get_hogan2021` | OpenAlex | 1 | Knowledge Graphs survey |
| `oa_get_holm1979` / `oa_holm1979` | OpenAlex | 1 / 5 | Holm–Bonferroni correction |
| `oa_get_meusel2015` / `oa_meusel_paulheim` | OpenAlex | 1 / 5 | Deployed Schema.org errors |
| `oa_get_segura2016` / `oa_segura_metamorphic` | OpenAlex | 1 / 5 | Metamorphic testing survey |
| `oa_get_strathern1997` / `oa_goodhart_strathern` | OpenAlex | 1 / 5 | Goodhart's principle |
| `oa_jsonld_w3c` / `oa_shacl_w3c` / `oa_shacl_llm` | OpenAlex | 5 / 5 / 10 | W3C JSON-LD, SHACL & LLMs |
| `oa_outlines_willard` / `oa_schemaorg_wdc` | OpenAlex | 5 / 5 | Outlines & WDC Schema.org |

## 3. Retained & Verified References (62 entries)

| Key | Year | Topic Section | Verification Source | URL |
|---|---:|---|---|---|
| `knublauch2017shacl` | 2017 | 2, 4.1 | W3C Recommendation (`w3.org`) | https://www.w3.org/TR/shacl/ |
| `kellogg2020jsonld11` | 2020 | 2, 4.1 | W3C Recommendation (`w3.org`) | https://www.w3.org/TR/json-ld11/ |
| `hogan2021kg` | 2021 | 1, 3.1 | OpenAlex API | https://doi.org/10.1145/3447772 |
| `dang2025llm4schema` | 2025 | 3.1 | OpenAlex API | https://doi.org/10.1177/22104968251382172 |
| `mihindukulasooriya2023text2kgbench` | 2023 | 3.1 | arXiv API | https://arxiv.org/abs/2308.02357 |
| `caufield2024spires` | 2024 | 3.1 | arXiv API | https://arxiv.org/abs/2304.02711 |
| `feng2024ontologykgc` | 2024 | 3.1 | arXiv API | https://arxiv.org/abs/2412.20942 |
| `dsouza2026scischema` | 2026 | 3.1 | arXiv API | https://arxiv.org/abs/2607.27955 |
| `naveen2026nef` | 2026 | 3.1 | arXiv API | https://arxiv.org/abs/2612.04731 |
| `castedo2026blinkg` | 2026 | 3.5 | arXiv + OpenAlex (`W7162045147`) | https://arxiv.org/abs/2605.19518 |
| `ringwald2025kastor` | 2025 | 3.2 | arXiv API | https://arxiv.org/abs/2511.03466 |
| `ringwald2025kcap` | 2025 | 3.2 | arXiv API | https://arxiv.org/abs/2511.03407 |
| `meyer2025llmkgbench3` | 2025 | 3.2 | arXiv API | https://arxiv.org/abs/2505.13098 |
| `zhang2025shexgen` | 2025 | 3.2 | arXiv API | https://arxiv.org/abs/2506.04512 |
| `publio2025xpshacl` | 2025 | 3.2 | arXiv API | https://arxiv.org/abs/2507.08432 |
| `lin2025graphrepair` | 2025 | 3.2 | arXiv API | https://arxiv.org/abs/2507.22419 |
| `zhou2026nl2shacl` | 2026 | 3.2 | arXiv API | https://arxiv.org/abs/2608.07530 |
| `geng2023gcd` | 2023 | 3.3 | arXiv API | https://arxiv.org/abs/2305.13971 |
| `willard2023outlines` | 2023 | 3.3 | arXiv API | https://arxiv.org/abs/2307.09702 |
| `dong2024xgrammar` | 2024 | 3.3 | arXiv API | https://arxiv.org/abs/2411.15100 |
| `park2024gad` | 2024 | 3.3 | arXiv API | https://arxiv.org/abs/2405.21047 |
| `tam2024letmespeak` | 2024 | 3.3 | arXiv API | https://arxiv.org/abs/2408.02442 |
| `geng2025jsonschemabench` | 2025 | 3.3 | arXiv API | https://arxiv.org/abs/2501.10868 |
| `galeone2026whencorrect` | 2026 | 3.3 | arXiv API | https://arxiv.org/abs/2605.02363 |
| `neubauer2026converters` | 2026 | 3.3, 4.1 | arXiv API | https://arxiv.org/abs/2606.26180 |
| `hu2021lora` | 2021 | 3.4, 4.3 | arXiv API | https://arxiv.org/abs/2106.09685 |
| `dettmers2023qlora` | 2023 | 3.4, 4.3 | arXiv API | https://arxiv.org/abs/2305.14314 |
| `shinn2023reflexion` | 2023 | 3.4 | arXiv API | https://arxiv.org/abs/2303.11366 |
| `madaan2023selfrefine` | 2023 | 3.4 | arXiv API | https://arxiv.org/abs/2303.17651 |
| `wei2025onlinelora` | 2025 | 3.4 | arXiv API | https://arxiv.org/abs/2411.05663 |
| `emanuilov2025licensing` | 2025 | 3.4 | arXiv API | https://arxiv.org/abs/2511.06073 |
| `strozzi2026teacherfree` | 2026 | 3.4 | arXiv API | https://arxiv.org/abs/2606.07856 |
| `chaganti2026sub1b` | 2026 | 3.4 | arXiv API | https://arxiv.org/abs/2607.08268 |
| `salas2026governance` | 2026 | 3.4 | arXiv API | https://arxiv.org/abs/2608.18324 |
| `segura2016mtsurvey` | 2016 | 3.5 | OpenAlex API | https://doi.org/10.1109/tse.2016.2532875 |
| `chen2018mtreview` | 2018 | 3.5 | OpenAlex API | https://doi.org/10.1145/3143561 |
| `li2024drowzee` | 2024 | 3.5 | arXiv API | https://arxiv.org/abs/2405.00648 |
| `cho2025mtnlp` | 2025 | 3.5 | arXiv API | https://arxiv.org/abs/2511.02108 |
| `cho2025llmorph` | 2025 | 3.5 | arXiv API | https://arxiv.org/abs/2603.23611 |
| `zhou2026lgmt` | 2026 | 3.5 | CrossRef API (KBS 2026) | https://doi.org/10.1016/j.knosys.2026.116324 |
| `hofer2024rml` | 2024 | 3.5 | OpenAlex API | https://ceur-ws.org/Vol-3718/paper6.pdf |
| `freund2025mappingexample` | 2025 | 3.5 | OpenAlex API | https://ceur-ws.org/Vol-3999/paper5.pdf |
| `meusel2015schemaerrors` | 2015 | 3.5, 5 | OpenAlex API | https://doi.org/10.1007/978-3-319-18818-8_10 |
| `peeters2024wdcproducts` | 2024 | 3.5, 5.3 | arXiv API | https://arxiv.org/abs/2301.09521 |
| `strathern1997goodhart` | 1997 | 2.2 | OpenAlex API | https://doi.org/10.1017/s1062798700002660 |
| `campbell2011social` | 2011 | 2.2 | OpenAlex API | https://doi.org/10.56645/jmde.v7i15.297 |
| `zhao2026goodhart` | 2026 | 2.2, 3.3 | arXiv API | https://arxiv.org/abs/2606.07805 |
| `gama2013prequential` | 2013 | 2.2, 6 | OpenAlex API | https://doi.org/10.1007/s10994-012-5320-9 |
| `holm1979multiple` | 1979 | 6.2 | OpenAlex API | https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf |
| `kotte2026conformal` | 2026 | 8, 10 | arXiv API | https://arxiv.org/abs/2606.29054 |
| `corman2018shacl` | 2018 | 2.1, 3.2 | CrossRef API | https://doi.org/10.1007/978-3-030-00671-6_19 |
| `dimou2014rml` | 2014 | 3.5 | CEUR-WS Vol. 1184 | https://ceur-ws.org/Vol-1184/ |
| `vanassche2023declarative` | 2023 | 3.5 | CrossRef API | https://doi.org/10.1016/j.websem.2022.100753 |
| `labragayo2018validating` | 2018 | 2.1, 3.2 | CrossRef API | https://doi.org/10.1007/978-3-031-79478-0 |
| `cyganiak2014rdf11` | 2014 | 2.1 | W3C Recommendation | https://www.w3.org/TR/rdf11-concepts/ |
| `harris2013sparql11` | 2013 | 2.2 | W3C Recommendation | https://www.w3.org/TR/sparql11-query/ |
| `yang2025llmkgbsurvey` | 2025 | 1, 3.1 | CrossRef API | https://doi.org/10.1016/j.knosys.2025.113503 |
| `ciatto2025llmoracles` | 2025 | 3.1 | CrossRef API | https://doi.org/10.1016/j.knosys.2024.112940 |
| `fadda2026newsclaims` | 2026 | 3.1 | CrossRef API | https://doi.org/10.1016/j.knosys.2026.116890 |
| `gueddes2026dynagraph` | 2026 | 3.1 | CrossRef API | https://doi.org/10.1007/s10586-026-06436-8 |
| `li2026llmontology` | 2026 | 3.2 | CrossRef API | https://doi.org/10.1177/22104968261465514 |
| `rao2026distillation` | 2026 | 3.4 | CrossRef API | https://doi.org/10.1016/j.knosys.2026.115382 |

## 4. Note on Novelty Claims

Queries `q02_shacl_constrained` (`all:SHACL AND all:constrained AND all:decoding`), `q03_rdf_grammar_constrained`, and `q05_schemaorg_lm` returned 0 hits on arXiv on 2026-12-06. We do **not** claim priority ("the first") from narrow keyword queries alone; instead we explicitly cite the closest work in every neighboring line (`ringwald2025kastor`, `neubauer2026converters`, `dang2025llm4schema`, `salas2026governance`, `hofer2024rml`, `geng2025jsonschemabench`) and delineate exact methodological differences.
