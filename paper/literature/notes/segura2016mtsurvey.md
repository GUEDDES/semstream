# Reading Note: `segura2016mtsurvey`

- **Title:** A Survey on Metamorphic Testing
- **Authors:** Sergio Segura, Gordon Fraser, Ana B. Sánchez, Antonio Ruiz–Cortés
- **Year:** 2016
- **Venue / Comment:** IEEE Transactions on Software Engineering
- **DOI:** 10.1109/tse.2016.2532875
- **arXiv ID:** N/A
- **Verified URL:** https://doi.org/10.1109/tse.2016.2532875
- **Verification Source:** OpenAlex API (openalex_cli.py, oa_get_segura2016.json) (metadata & abstract retrieved 2026-12-06)
- **Target Manuscript Section(s):** 3.5

## Grounded Abstract / Scope
A test oracle determines whether a test execution reveals a fault, often by comparing the observed program output to the expected output. This is not always practical, for example when a program's input-output relation is complex and difficult to capture formally. Metamorphic testing provides an alternative, where correctness is not determined by checking an individual concrete output, but by applying a transformation to a test input and observing how the program output “morphs” into a different one as a result. Since the introduction of such metamorphic relations in 1998, many contributions on metamorphic testing have been made, and the technique has seen successful applications in a variety of domains, ranging from web services to computer graphics. This article provides a comprehensive survey on metamorphic testing: It summarises the research results and application areas, and analyses common practice in empirical studies of metamorphic testing as well as the main open challenges.

## Distinction From Our Study
Foundational survey of metamorphic testing in software engineering; we adapt metamorphic relations (key permutation, value substitution, distractor insertion) as a label-free fidelity signal for LLM-based KG construction.
