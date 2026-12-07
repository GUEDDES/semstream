# Pre-Registered Experimental Protocol — `semstream_protocol_v1`

Generated strictly from `configs/prereg/hypotheses.yaml` by `semstream prereg build`.
Public archival (e.g. OSF) and git release tagging are performed by the study author before any confirmatory run is launched.

## 1. Primary Criterion and Replication
- **Primary metric:** `first_pass_fidelity_f1_provider_gold`
- **Significance level:** `alpha = 0.05` (Holm-Bonferroni corrected)
- **Primary seeds (`S = 6`):** `[11, 23, 37, 41, 53, 67]`

## 2. Pre-Registered Hypotheses

| ID | RQ | Statement | Metric | Test | Direction | Margin |
|---|---|---|---|---|---|---|
| `H1a` | RQ1 | Under constrained decoding (A1), zero complete outputs violate SHACL on the compilable fragment. | `first_pass_shacl_validity_among_complete` | `exact_count_and_wilson_ci` | `greater` | — |
| `H1b` | RQ1 | Median per-token decoding latency overhead of constrained decoding (A1) vs free (A0) remains at or below 2.0x. | `decoding_latency_ratio_ms_per_token` | `paired_entity_bootstrap` | `less` | 2.0000 |
| `H2a` | RQ2 | First-pass fidelity F1 differs between constrained decoding (A1) and free decoding (A0) on identical entities (two-sided). | `first_pass_fidelity_f1_provider_gold` | `paired_entity_bootstrap_two_sided` | `two_sided` | — |
| `H2b` | RQ2 | Even under full SHACL conformance in A1, the validity-fidelity gap among valid outputs remains strictly above 10 percentage points. | `validity_fidelity_gap_among_valid` | `wilson_ci_one_sided` | `greater` | 0.1000 |
| `H3a` | RQ3 | Validator-supervised learning (A2) achieves higher first-pass fidelity F1 than frozen free decoding (A0). | `first_pass_fidelity_f1_provider_gold` | `exact_signflip_and_hierarchical_bootstrap_holm` | `greater` | — |
| `H3b` | RQ3 | Validator-supervised learning (A2) achieves higher first-pass fidelity F1 than the valid-only placebo arm (A5). | `first_pass_fidelity_f1_provider_gold` | `exact_signflip_and_hierarchical_bootstrap_holm` | `greater` | — |
| `H3c` | RQ3 | Validator-supervised learning (A2) is non-inferior in first-pass fidelity F1 to teacher-supervised learning (A3) within a 2.0 F1-point margin (power 96.9% NI and 88.7% superiority at +2pt on n=2,282 external provider-gold stream at S=6). | `first_pass_fidelity_f1_provider_gold` | `hierarchical_bootstrap_noninferiority_holm` | `non_inferior` | 0.0200 |
| `H4` | RQ4 | Label-free promotion gating (A2) is non-inferior in first-pass fidelity F1 to gold-supervised promotion gating (A2G) within a 2.0 F1-point margin. | `first_pass_fidelity_f1_provider_gold` | `hierarchical_bootstrap_noninferiority_holm` | `non_inferior` | 0.0200 |

## 3. Exclusion and Deviation Rules

- Entities from the pilot (n=300) and unlabeled holdout (n=100) partitions never enter confirmatory statistical tests.
- Truncated generations (max_new_tokens reached before balanced JSON closure) are retained and scored as invalid (conforms=False, F1=0.0) rather than dropped.
- The primary confirmatory endpoint is first-pass canonical-triple fidelity Macro-F1 on the four external provider-published JSON-LD sources in stream (n=2,282; DataCite, Zenodo, Hugging Face, Lever); the legacy programmatic WDC Product track (n=1,078) is reported strictly separately, and a stratified dual-human audit (gold_human.jsonl, n=100, 20/source) quantifies the empirical provider error rate, inter-annotator agreement (Cohen's kappa, Krippendorff's alpha), and rank-order sensitivity.
- Any hardware incident, retry, or protocol deviation during confirmatory execution is appended with UTC timestamp to prereg/deviations.md.

## 4. Frozen Configuration Fingerprints (SHA-256)

| File | SHA-256 |
|---|---|
| `configs/arms/a0.yaml` | `43a69f73d4723fc1dcd382f19319d26fe96671f4e8ec1b492f739fb37c0877a2` |
| `configs/arms/a1.yaml` | `06e14a9078b334dd5abab755f416e9798dee3cee1298906ed3996e29cd6bd9fb` |
| `configs/arms/a2.yaml` | `2fe9d0e7b9a39cc1cbce595b8b33c08bbb574ec51a9e1c1954dfcc94fcd96c68` |
| `configs/arms/a2g.yaml` | `7cd366114a3aab726da92e761428fdaf2f947b94430315e12fd358b85dfc9096` |
| `configs/arms/a3.yaml` | `0f991913cbcda24cfa713cc50d51cd8163c7adcd4cd6daa130f4718fb4079ec9` |
| `configs/arms/a4.yaml` | `3a2c4ef016f3ea0c7e8cda9af18e17ae6217346bcf0728c0e92ab13b7143c4cf` |
| `configs/arms/a5.yaml` | `8db4dafceefaf915a7456b62062c04ccfac72becf2769fd78294d684a28a89f1` |
| `configs/arms/a6.yaml` | `f4e5c53cb894cb1a71fa6badef735585fa8a7086c5900bc7bc34b8af083d51a7` |
| `configs/arms/bmap.yaml` | `bfa39d9065ebff9f7215159c0bff246aefaf6300ca57b7cfa9f6bc56dee0d4f0` |
| `configs/arms/brules.yaml` | `1735b25cf5529c3a460a6e9867622e7ea26754256bcded04e5d911eaf0a536a2` |
| `configs/datasets/semstream_pairs_v1.yaml` | `27645fee2a77fde1c6d5492eb0b24ac05c7281f44273d6b40750ab24548b208f` |
| `configs/models/phi4-mini.yaml` | `15a3b97ee99bccb146aff395e991081701f80772f21ff02dfaf3057b4de0e979` |
| `configs/models/qwen25-3b.yaml` | `80c119d2a75041fde4c2d54d433178cc06760dbb08382875822484cefd0d783f` |
| `configs/models/smollm2-1.7b.yaml` | `42491de998292498aad0eec9dfb673157a0ea7e3dce39ed11b4f05f6969afaac` |
| `configs/prereg/hypotheses.yaml` | `154ffebb1a80af78da40debe76f212f7a8f5a5252f315667575b3d9d37cd8b63` |
| `configs/study/confirmatory.yaml` | `fb03beed817c068234f766420bea1fb44aceadedf766eb13bebe3e5100609448` |
| `shapes/context/schemaorg.sha256` | `c27887675af091a6816c02dee9ddf759b4560da1e7ae66cb5454872e48aedb51` |
| `shapes/dataset.ttl` | `865a2f20e6c0b4e5e4658c80e31840b2eff0bd62f7932792ef70daabf85198b7` |
| `shapes/job_posting.ttl` | `ea45b3f5bca8465dc8dac9fee7cccbb88bc61db0f3321d1a921821130f72d568` |
| `shapes/product.ttl` | `f86a540433a40b92c250765af939557db80c0d98fc61f95710a17fbd7d9c9d3f` |
| `shapes/registry.yaml` | `f3faaea52db818037b89512fd80bfa0a87cf89f323bc628afcd2571051a3b727` |
| `shapes/scholarly_article.ttl` | `1e6ff95261ff1b4a0ade96e37e83cffef17653fc20da175869eb7adf85f146a5` |
