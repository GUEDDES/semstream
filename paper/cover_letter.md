# Cover Letter — *Knowledge-Based Systems* (Elsevier)

**Date:** [Insert submission date after Phase P5 confirmatory completion]  
**To:** The Editors-in-Chief, *Knowledge-Based Systems* (Elsevier)  
**Subject:** Original Research Manuscript Submission — *"Valid Is Not Faithful: Constraining, Repairing, or Learning SHACL Conformance for Reliable Knowledge Graph Construction from API Streams"*

---

Dear Editors-in-Chief,

We are pleased to submit our original research manuscript entitled **"Valid Is Not Faithful: Constraining, Repairing, or Learning SHACL Conformance for Reliable Knowledge Graph Construction from API Streams"** for consideration for publication in *Knowledge-Based Systems*.

### Scientific Contribution and Relevance to *Knowledge-Based Systems*

Streaming knowledge graph (KG) construction from heterogeneous JSON APIs is a core building block of modern knowledge-based systems, yet compact open-weight language models frequently emit malformed JSON-LD or violate target Shapes Constraint Language (SHACL) schemas. Existing pipelines routinely assume that enforcing SHACL validity suffices to guarantee reliable KGs. Our study rigorously challenges that assumption across three architectural enforcement loci—decoding-time constrained generation (**Constrain**), deterministic shape-derived grounded post-generation repair (**Repair**), and prequential validator-supervised continual QLoRA adaptation (**Learn**)—benchmarked against declarative mapping synthesis (**B-map**) and rule-based baselines.

Specifically, the manuscript makes five concrete contributions directly aligned with the scope of *Knowledge-Based Systems*:

1. **Formal Context-Relative SHACL Compilation with Verified Soundness:** We define a compilable closed SHACL fragment $\mathcal{F}$ and a dual-profile compiler (`check` / `decode`) verified with zero soundness violations across 40,000 differential tests against offline `pySHACL`, eliminating silent JSON-LD 1.1 context hazards.
2. **Quantification and Taxonomy of the Validity–Fidelity Gap:** We demonstrate that 100% SHACL validity on complete outputs does not prevent factual unfaithfulness—including schema-role misassignments, omissions, and ungrounded fabrications—and measure its downstream operational impact through structured KG filter queries.
3. **Label-Free Continual QLoRA Adaptation & Validated Fidelity Signals:** We design a zero-label promotion gate combining payload grounding, coverage, and metamorphic consistency signals, evaluated against both a valid-only causal placebo (`A5`) and a gold-gated oracle (`A2G`).
4. **Open Multi-Source Streaming Benchmark (`SemStream-Pairs v1`):** We release reproducible fetch, normalization, and drift-scheduling tooling covering 3,960 entities across five sources (`DataCite`, `Zenodo`, `Hugging Face`, `Lever`, and `WDC`) and four Schema.org classes, anchored on provider-published Schema.org JSON-LD (`n = 2,282` external stream entities, WDC legacy track strictly separated) accompanied by a stratified dual-human construct-validity audit (`gold_human.jsonl`, `n = 100`) with documented licensing compliance.
5. **Pre-Registered, Fully Reproducible Evaluation Protocol:** All 10 experimental arms, cross-architecture replications (`Phi-4-mini`, `Qwen2.5-3B`, `SmolLM2-1.7B`), statistical hypotheses with Holm–Bonferroni correction, and code/configurations are cryptographically locked (`prereg/lock.json`), archived on OSF prior to confirmatory execution (`[INSERT OSF DOI]`), and openly available at `https://github.com/GUEDDES/semstream` (Zenodo archive: `[INSERT ZENODO DOI]`).

### Relation to Prior Work & Declarations

- **Originality and non-duplication:** This manuscript has not been published previously and is not under consideration for publication elsewhere. A companion systems paper currently under review at *Cluster Computing* presents the overarching *Nano-Sem* distributed streaming systems architecture on e-commerce products; by contrast, the present submission addresses an independent scientific question (the validity–fidelity gap across three SHACL enforcement loci), introduces a new formal context-relative SHACL compiler, grounded shape-derived repair, label-free continual gating, a new multi-source 4-class benchmark, and an independent pre-registered multi-model empirical study with strictly segregated legacy controls.
- **Authorship & Ethics:** All authors have reviewed and approved the final manuscript. The authors declare no competing financial or personal interests. All external datasets were collected strictly from public unauthenticated endpoints under respectful rate limits, with email PII removed and third-party raw payloads excluded from redistribution.

Thank you for your time and consideration. We look forward to the reviewers' constructive feedback.

Sincerely,

**Abdelweheb Gueddes** *(Corresponding Author)*  
IsitCom & LATIS Laboratory of Advanced Technology and Intelligent Systems,  
National School of Engineers of Sousse, Sousse University, 4023 Sousse, Tunisia  
Email: `abdelwaheb.gueddes@isitc.u-sousse.tn`

**On behalf of the co-authors:**  
**Borhen Louhichi** — Deanship of Scientific Research, Imam Mohammad Ibn Saud Islamic University (IMSIU), Riyadh 11432, Saudi Arabia (`blouhichi@imamu.edu.sa`)  
**Mohamed Ali Mahjoub** — LATIS Laboratory, National School of Engineers of Sousse, Sousse University, 4023 Sousse, Tunisia (`mohamedali.mahjoub@eniso.rnu.tn`)
