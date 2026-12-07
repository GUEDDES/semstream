# Journal d'implémentation — `semstream-study`

Chaque étape consigne : ce qui a été fait, les commandes lancées, leurs sorties utiles et tout écart éventuel au plan `suite_nanosem/04_plan_implementation_agent.md`.

---

## E00 — Amorcer le dépôt (5 décembre 2026)

- **Réalisé :** création du dépôt hors OneDrive dans `C:/Users/youss/dev/semstream-study`, initialisation git (`main`), `pyproject.toml` avec dépendances bornées et extras `gpu` (index PyTorch CUDA 12.6), `dev` et `stats`, `uv.lock`, `.gitignore`, `LICENSE` (Apache-2.0, décision B4), `README.md`, squelette CLI `typer` (`src/semstream/cli.py`), tests smoke (`tests/unit/test_smoke.py`), CI CPU (`.github/workflows/ci.yml`).
- **Commandes et sorties :**
  - `uv sync --all-extras --python 3.11` → `Resolved 116 packages`, `Installed 98 packages` (`torch==2.8.0+cu126`, `transformers==4.57.6`, `peft==0.19.1`, `bitsandbytes==0.49.2`, `lm-format-enforcer==0.11.3`, `pyshacl==0.31.0`, `rdflib==7.6.0`, `hypothesis==6.170.29`, `hypothesis-jsonschema==0.23.2`, `statsmodels==0.15.0`, `ruff==0.17.6`, `pytest==9.2.0`).
  - `uv run pytest -q` → `2 passed in 2.17s`.
  - `uv run ruff check .` → `All checks passed!`.
  - `uv run python -c "import torch; assert torch.cuda.is_available(); print('CUDA OK:', torch.__version__, torch.cuda.get_device_name(0))"` → `CUDA OK: 2.8.0+cu126 NVIDIA GeForce RTX 4050 Laptop GPU`.
  - `uv run semstream --help` → affiche `data`, `shapes`, `compile`, `run`, `queue`, `eval`, `stats`, `report`, `verify-claims`, `prereg`.
- **Écarts au plan :** aucun. `lm-format-enforcer` et `nvidia-ml-py` ont été ajoutés dès E00 à l'extra `gpu` conformément à `03_architecture_solution.md`, section 13.

---

## E01 — Types, entrées-sorties, graines, manifeste (5 décembre 2026)

- **Réalisé :** `src/semstream/types.py` (classes gelées conformes à `03_architecture_solution.md`, section 4 ; `Record` sans champ de référence), `src/semstream/config.py` (modèles Pydantic v2 avec `extra="forbid"`), `src/semstream/io/jsonl.py` (écriture atomique + ajout ligne à ligne UTF-8), `src/semstream/io/hashing.py` (SHA-256 fichier et JSON canonique à clés triées), `src/semstream/seeding.py` (`set_global_seed`, `stream_order` déterministe préservant les phases), `src/semstream/io/manifest.py` (`RunManifest`, état git, versions des paquets, GPU), `tests/unit/test_e01_core.py`.
- **Commandes et sorties :**
  - `uv run ruff check .` → `All checks passed!`.
  - `uv run pytest -v` → `9 passed` (dont aller-retour JSONL non ASCII, invariance d'empreinte à l'ordre des clés, refus de clé inconnue, ordre du flux déterministe et sensible à la graine, manifeste).
- **Écarts au plan :** aucun.

---

## E02 — Couche RDF fidèle au contexte (5 décembre 2026)

- **Réalisé :**
  - Épinglage du contexte officiel courant Schema.org (`https://schema.org/docs/jsonldcontext.jsonld` = `version/latest/schemaorgcontext.jsonld`, 210 636 B, 3 103 termes, SHA-256 `65d0c5d17def9b171b7697bb0929eed17aa32f19af539e15302b6c20479b8930`) dans `shapes/context/schemaorg.jsonld` et `shapes/context/schemaorg.sha256`.
  - Implémentation de `src/semstream/rdf/jsonld.py`, `report.py`, `validate.py` et migration de `shapes/product.ttl` dans `http://schema.org/`.
  - Rédaction de `docs/validation_profile.md` et des tests `tests/unit/test_e02_rdf.py` et `tests/regression/test_validator_migration.py`.
- **Commandes et sorties :**
  - Comparaison contexte archivé (`96f2902f...`, 3 063 termes, 80 coercitions `@id` + 46 `Date`) contre officiel courant (`65d0c5d1...`, 3 103 termes, 0 coercition `@type`, alias `type`/`id` et `@vocab = http://schema.org/` conservés).
  - Test de migration sur 1 007 documents archivés (`984` `stored_valid` + `23` `tier3_failed`) : `0` divergence de verdict (`984` True/True, `23` False/False), `300/984` docs valides et `17/23` échecs avec clés `null`.
  - Divergences reproductibles prouvées par tests entre ancien et nouveau validateur sur 3 classes (alias `type` imbriqué, `@context` dict, cible uniquement imbriquée / conformité vide).
  - `uv run ruff check .` et `uv run pytest -v` → tous les tests passent (dont le test hors ligne avec `socket.socket` bloqué).
- **Écarts / constats signalés au plan (règle 10) :** le contexte officiel courant de Schema.org a supprimé les 126 coercitions `@type` (`@id` et `Date`) présentes dans l'ancienne copie `nano-sem-impl/data/schema_org_context.json`. Ce constat est documenté dans `docs/validation_profile.md` ; les formes E03 tiendront compte du contexte courant épinglé (`65d0c5d1...`) tout en gardant le compilateur E04 générique face aux contextes avec coercitions.

---

## E03 — Formes SHACL des quatre classes (5 décembre 2026)

- **Réalisé :**
  - Collecte de fréquences et de dérivabilité par `scripts/property_frequency.py --n 500` (cache local dans `data/raw/e03_freq/`) : DataCite `n = 500`, Zenodo `n = 500`, Hugging Face `n = 500`, Lever `n = 485` (4 tableaux publics).
  - Rédaction de `shapes/dataset.ttl` (12 propriétés + `Person`, `Organization`), `shapes/scholarly_article.ttl` (12 propriétés + `Person`, `Organization`), `shapes/job_posting.ttl` (7 propriétés + `Organization`, `Place`, `PostalAddress`), en complément de `shapes/product.ttl` (`Product` + `Offer`).
  - Ajout d'une contrainte hors fragment compilable par classe dans `shapes/extended/*.ttl` (`sh:disjoint` pour `product` et `job_posting`, `sh:lessThanOrEquals` pour `dataset` et `scholarly_article`).
  - Registre `shapes/registry.yaml`, documentation des comptes empiriques dans `shapes/DESIGN.md`, suite d'exemples dans `shapes/examples/<forme>/`, vérificateur `src/semstream/rdf/shapes_check.py`, sous-commande CLI `semstream shapes check` et tests `tests/unit/test_e03_shapes.py`.
- **Commandes et sorties :**
  - `uv run python scripts/property_frequency.py --n 500` → résumé sauvegardé dans `data/raw/e03_freq/property_frequency_summary.json`.
  - `uv run semstream shapes check` →
    - `[OK] product            valid=1 invalid=40 extended=1 coverage=40/40`
    - `[OK] dataset            valid=1 invalid=47 extended=1 coverage=47/47`
    - `[OK] scholarly_article  valid=1 invalid=52 extended=1 coverage=52/52`
    - `[OK] job_posting        valid=1 invalid=51 extended=1 coverage=51/51`
  - `uv run ruff check .` et `uv run pytest -m "not gpu" -q` → tout passe.
- **Écarts au plan :** sur Lever, 4 tableaux publics ont donné `n = 485` offres (Spotify ne comportait que 110 offres actives sur les 125 ciblées) ; le plafond de 12 propriétés par nouvelle classe et la couverture 100 % des contraintes sont respectés.

---

## E04 — Compilateur SHACL vers JSON Schema (5 décembre 2026)

- **Réalisé :**
  - `src/semstream/compile/fragment.py` (`UnsupportedConstraint`, `FragmentReport`, `write_fragment_report_all`).
  - `src/semstream/compile/shacl2schema.py` (`compile_shape`, `compile_shape_graph`, `fragment_report`, profils `check` et `decode` relatifs au couple `(forme, contexte)`).
  - `src/semstream/compile/differential.py` (`verify_shape` : exemples E03, corpus archivé, `hypothesis-jsonschema`, échantillonnage rapide guidé par schéma, 37 opérateurs de mutation, chaînes de mutations aléatoires, parallélisé sur CPU).
  - Optimisation de `src/semstream/rdf/jsonld.py` : mise en cache du `Context` rdflib compilé et passage à `rdflib.Dataset` (`12,5×` plus rapide, graphes isomorphes vérifiés, zéro avertissement `ConjunctiveGraph`).
  - Preuve et approximations dans `docs/soundness.md` ; commandes CLI `semstream compile schema`, `semstream compile report`, `semstream compile verify`.
  - Tests `tests/unit/test_compile_fragment.py` (incluant compatibilité `lm-format-enforcer` sur les 4 formes), `tests/unit/test_compile_pitfalls.py` (les 8 pièges E04.4) et `tests/property/test_soundness.py`.
- **Commandes et sorties :**
  - `uv run semstream compile report` → `Wrote fragment report -> build\fragment_report.json`.
  - `uv run semstream compile verify --shape product --n 10000 --workers 6` → `checked=10000 agree=9325 incomplete=675 unsound_check=0 unsound_decode=0 elapsed=289.8s`.
  - `uv run semstream compile verify --shape dataset --n 10000 --workers 6` → `checked=10000 agree=9470 incomplete=530 unsound_check=0 unsound_decode=0 elapsed=153.5s`.
  - `uv run semstream compile verify --shape scholarly_article --n 10000 --workers 6` → `checked=10000 agree=9550 incomplete=450 unsound_check=0 unsound_decode=0 elapsed=164.8s`.
  - `uv run semstream compile verify --shape job_posting --n 10000 --workers 6` → `checked=10000 agree=9679 incomplete=321 unsound_check=0 unsound_decode=0 elapsed=168.6s`.
  - `uv run ruff check .` et `uv run pytest -q` → tout passe (0 violation de solidité sur 40 000 documents testés).
- **Écarts au plan :** aucun. La comparaison facultative avec `shacl-bridge` (E04 point 7, marquée facultative) n'a pas été exécutée.

---

## E05 — Génération libre et contrainte (5 décembre 2026)

- **Réalisé :**
  - Ajout de `llguidance>=1.0,<2.0` (`1.9.1`) et `outlines>=1.0,<2.0` (`1.3.3`, `outlines-core==0.2.14`) dans l'extra `gpu` de `pyproject.toml` et resynchronisation `uv.lock`.
  - Implémentation de `src/semstream/generate/model.py` (`LoadedSLM` 4 bits NF4 avec gestion d'adaptateurs PEFT LoRA, points d'entrée `logits_processor` / `prefix_allowed_tokens_fn` / `stopping_criteria`, libération cache CUDA si `reserved > 4,8 Go`, imports `torch`/`transformers` paresseux pour la CI CPU), `src/semstream/generate/prompts.py` (`ShapePromptBuilder` dérivée uniquement des `.ttl` et `shapes/examples/<forme>/valid_01.json`, aucune règle propre à un jeu de données), `src/semstream/generate/decode.py` (`FreeDecoder`, `ConstrainedDecoder` supportant `llguidance`, `lm_format_enforcer` et `outlines`, `LLGuidanceBatchProcessor` avec décompression binaire PyTorch GPU sans Triton).
  - Alignement de l'ordre des propriétés dans `src/semstream/compile/shacl2schema.py` (clés requises `sh:minCount >= 1` avant les optionnelles, en miroir de `ShapePromptBuilder`) et `JsonCompiler(whitespace_flexible=True)` pour `llguidance`, corrigeant la perte de fidélité observée lorsque `name` venait après 11 propriétés optionnelles triées alphabétiquement.
  - Scripts de mesure exploratoire `scripts/e05_benchmark_backends.py` (`build/e05_benchmark.json`) et `scripts/e05_verify_warm_and_vram.py` (`build/e05_warm_vram.json`).
  - Rapport `docs/decoding_backends.md`, tests unitaires CPU `tests/unit/test_e05_prompts_decode.py` + `test_decode_schema_accepted_by_llguidance` dans `tests/unit/test_compile_fragment.py`, et test d'intégration GPU `tests/integration/test_decode_gpu.py`.
- **Commandes et sorties (toutes mesures GPU exploratoires) :**
  - `uv run python scripts/e05_benchmark_backends.py` → `build/e05_benchmark.json` :
    - `n=50`, `B=16` : `free` `21/49` SHACL E02 (`1` tronquée), `llguidance` `50/50`, `lm_format_enforcer` `50/50`, `outlines` `50/50` (`0` troncature).
    - Multi-classes `llguidance` : `dataset` `8/8`, `scholarly_article` `8/8`, `job_posting` `8/8` conformes E02.
    - Déterminisme (`n=16`, `B=16`) : `free_identical=True` (`4f878217...`), `llg_identical=True` (`1b3a594f...`).
    - Invariance à la taille de lot (`B=1` vs `B=16`, `n=50`) : `free` `39/50` texte exact (`44/50` JSON), `llguidance` `43/50` texte/JSON exact (`50/50` SHACL aux deux tailles, `82,58` vs `86,93 ms/jeton` à `B=1`).
    - Rejeu prototype (`n=32`, `B=16`, invite héritée `lov_rag`, `rep_pen=1.05`) : `free` `31/32` complètes, `24/31` SHACL E02, `5` exactes, `F1=0,8110` ; `lm_format_enforcer` `31/32` complètes, `31/31` SHACL E02, `11` exactes, `F1=0,8524` (reproduction exacte au dix-millième de `pilot_batched_n32_t320_b16.json`).
  - `uv run python scripts/e05_verify_warm_and_vram.py` (puis mesure `job_posting` `B=4` assemblée dans `build/e05_warm_vram.json`) :
    - Passe contrebalancée à chaud (`n=48`, 3 lots `B=16`) : `free` `187,69 ms/pas` (`22,01 ms/jeton`, `2 862,3 ms/ent.`, `21/47` SHACL, `F1=0,5983`, `4,517 Go`) ; `llguidance` **`188,93 ms/pas` (`1,007×`)**, `19,54 ms/jeton` (`0,888×`), `1 889,3 ms/ent.` (`0,660×`), `48/48` SHACL, `F1=0,6671`, `4,338 Go` ; `outlines` `201,12 ms/pas` (`1,072×`), `48/48` SHACL, `F1=0,6462` ; `lm_format_enforcer` `336,60 ms/pas` (`1,793×`), `48/48` SHACL, `F1=0,6764`.
    - Rejeu `llguidance` mis à jour (`req-first` + `whitespace_flexible=True`, `n=32`) : `31/32` complètes, `31/31` SHACL E02, `6` exactes, `F1=0,7580` (`201,51 ms/pas`, `3 066,7 ms/ent.`).
    - Enveloppe VRAM `< 6 Go` (`max_input_tokens=1024`) : `dataset B=8` dépasse (`6,549 Go`, pagination WDDM `270,6 s`) tandis que `dataset B=4` tient à `4,726 Go` (`71,2 s`, `8/8` SHACL) ; `scholarly_article B=8` (`L=908`) tient à `4,616 Go` (`8/8`) et `B=4` à `3,781 Go` (`8/8`) ; `job_posting B=4` tient à `4,726 Go` (`8/8`).
  - `uv run pytest tests/integration/test_decode_gpu.py -v` → `1 passed in 159.42s` (déterminisme, `4/4` conformes `check` et E02 sur `product` + `dataset`, pic VRAM `< 6,0 Go`).
  - `uv run ruff check .` → `All checks passed!`.
  - `uv run pytest -m "not gpu" -q` → `80 passed, 1 deselected in 88.27s`.
- **Écarts / décisions consignées :**
  1. Les 50 entités `Product` proviennent de `wdc_val_100.jsonl` (la partition pilote `SemStream-Pairs` est construite en E06).
  2. L'invariance stricte `B=1` vs `B=16` n'étant pas vérifiée (`43/50` JSON identiques en `llguidance`, `44/50` en `free`), `batch_size` devra être figé dans la configuration de l'étude (E05 point 7).
  3. Le dépassement VRAM observé à `B=8, L=1024` (`6,549 Go`) fixe le budget d'entrée cible pour `payload_view.py` en E06 (`B × L <= ~7 200` jetons pour rester strictement sous `6 Go`).

---

## E06 — Données et référence (`SemStream-Pairs v1`, 5–6 décembre 2026)

- **Réalisé :**
  - Connecteurs polis avec cache brut horodaté (URL, code HTTP, reprise) : `src/semstream/data/sources/{common,datacite,zenodo,huggingface,lever,wdc}.py`. Suppression systématique des adresses électroniques sur Zenodo (`strip_emails`, exigence CC0 Zenodo). Échantillonnage diversifié : DataCite `random=true` plafonné à 40 par éditeur (**213 éditeurs distincts**), Zenodo `sort=mostviewed` sur 12 requêtes disciplinaires, Lever équilibré sur 4 tableaux publics (`palantir`, `spotify`, `zoox`, `veeva`).
  - Vue de charge utile indépendante des formes (`src/semstream/data/payload_view.py` : NFKC, `html.unescape` + retrait HTML, suppression des clés nulles/vides/télémétrie, `max_str_len=220`, `max_list_len=4`, `max_depth=4`, `max_payload_chars=1200`), normalisation de référence (`src/semstream/data/gold_normalize.py` : 9 règles déclarées de dérivabilité, comptage des propriétés hors forme et des valeurs non dérivables retirées, validation SHACL E02), partitions strictement disjointes et calendrier de dérive 28 jours (`src/semstream/data/splits.py`, `stream.py`).
  - Configuration `configs/datasets/semstream_pairs_v1.yaml`, mise à jour `src/semstream/config.py` (`DatasetConfig`, `DecodingConfig.backend="llguidance"`), câblage CLI `semstream data fetch` / `semstream data build`, correction d'ancrage `.gitignore` (`/data/`, `/results/`, `/build/`), carte de données `docs/DATA_CARD.md` (incluant le tableau des licences B10 à valider par l'utilisateur), tests unitaires `tests/unit/test_e06_data.py`.
- **Commandes et sorties :**
  - `uv run semstream data fetch --source all` → `wdc` `1 400/1 400`, `datacite` `1 291` (213 éditeurs), `zenodo` `1 050/1 050`, `huggingface` `750/750`, `lever` `420/420` (`4 911` paires brutes, `0` erreur HTTP 429/403).
  - `uv run semstream data build --config configs/datasets/semstream_pairs_v1.yaml` (exécuté deux fois) →
    - `splits={'pilot': 300, 'holdout': 100, 'val': 200, 'stream': 3360}`, `human_sample=600` (`120` par source dans `stream ∪ val`, `0` dans `pilot ∪ holdout`).
    - Budget de jetons (`tokenizer:unsloth/Phi-4-mini-instruct-bnb-4bit`) : **`3 960 / 3 960` (`100,0 %`, `passed=True`)** sous `768` jetons (`p50=553`, `p95=656`, `p99=690`, `max=762`).
    - Ré-assemblage déterministe : `DETERMINISM_OK: 100% identical SHA-256 across all 9 built files`.
    - Vérification de disjonction : `DISJOINTNESS_OK: {'pilot': 300, 'holdout': 100, 'val': 200, 'stream': 3360} human_sample= 600`.
    - Normalisation : `4 804 / 4 911` acceptés (`97,82 %`), `20 526` propriétés hors forme retirées, `36 585` valeurs non dérivables retirées.
- **Écarts au plan :** aucun. Le tableau des licences dans `docs/DATA_CARD.md` attend la validation explicite de l'utilisateur (décision B10) avant toute publication externe.

---

## E07 — Mesures et évaluation en aval sur graphe de connaissances (5–6 décembre 2026)

- **Réalisé :**
  - `src/semstream/eval/{triples,fidelity,validity,gap,drift,cost,legacy,downstream_query,runner}.py`, câblage CLI `semstream eval`, tests unitaires `tests/unit/test_e07_eval.py`.
  - Implémentation de l'évaluation secondaire **hors ligne et sans GPU** sur une tâche en aval de requêtage structuré sur le graphe de connaissances filtré par conformité SHACL (`downstream_query.py` : précision/rappel/F1 macro/micro par classe et décompte des faux positifs valides mais infidèles `valid_unfaithful_fp_count`), décidée au jalon J1 pour renforcer le positionnement *KBS* tout en conservant *ESWA*/*IP&M* comme replis crédibles sans modifier le protocole principal ni les bras.
- **Commandes et sorties :**
  - `uv run pytest tests/unit/test_e07_eval.py -v` → `18 passed` (incluant insensibilité à l'ordre des clés, `20` vs `20.0`, dates ISO, NFKC, multiensemble, écart validité-fidélité, jours de récupération, oubli, intégration de puissance GPU, métriques héritées ELP/PMR/VC/OG/composite, requêtes KG aval et reproductibilité bit-à-bit hors GPU de `evaluate_run_dir`).
- **Écarts au plan :** ajout de `downstream_query.py` (strictement secondaire, 0 coût GPU, conformément à la révision B2 / décision J1).

---

## E08 — Signaux sans étiquettes et validation pilote GPU (5–6 décembre 2026)

- **Réalisé :**
  - `src/semstream/signals/{grounding,coverage,metamorphic}.py` (incluant `metamorphic_batch` pour exécution par lots homogènes et garantie statique vérifiée par test qu'aucune fonction de signal ne lit la référence), tests unitaires `tests/unit/test_e08_signals.py`.
  - Script de validation pilote GPU unique avec cache par étape (`scripts/e08_e09_pilot_eval.py`) évaluant `FreeDecoder` et `ConstrainedDecoder(llguidance)` sur les `300` entités pilotes (`batch_size=8`, `max_input_tokens=768`, `max_new_tokens=320`, `100` entités stratifiées × 3 relations métamorphiques, graine `20261205`).
- **Commandes et sorties (mesures pilotes strictement exploratoires) :**
  - `uv run python scripts/e08_e09_pilot_eval.py --batch-size 8 --max-input-tokens 768 --max-new-tokens 320 --metamorphic-n 100 --resume` → `results/pilot/signals_vs_fidelity.json` :
    - Coût matériel (1 passe GPU complète, `1 200` appels) : `5 549,6 s`, `peak_vram_alloc = 3,979 Go`, `peak_vram_nvml = 4,850 Go` (`< 6 Go`), énergie `246 662,2 J` (`68,52 Wh`, moyenne `44,43 W`).
    - Vitesse pilote : `llguidance` `1 382,8 s` (`4,61 s/ent.`), **`20,4 %` plus rapide** que `free` (`1 738,5 s`, `5,79 s/ent.`).
    - Régime `constrained_llguidance` (`n = 300`, `292/292` complètes conformes E02 = `100,0 %`, `8/300` tronquées = `2,67 %`, `macro_f1 = 0,5227`, `micro_f1 = 0,5351`, `gap_over_valid = 1,000` [`292/292` valides avec `F1 < 1`]) :
      - Parmi les entités **SHACL-valides** (`n = 292`) :
        - `coverage` : Spearman `ρ = 0,3898` (`p = 4,95e-12`), `ROC-AUC(F1 < 0,80) = 0,7724`, `ROC-AUC(F1 < 0,50) = 0,6449`.
        - `grounding` : Spearman `ρ = 0,1532` (`p = 0,0087`), `ROC-AUC(F1 < 0,80) = 0,7152`, `ROC-AUC(F1 < 0,50) = 0,5977` (quasi identique à `grounding_fuzzy` : `ρ = 0,1500`).
        - `combined_grounding_coverage` (sans coût GPU supplémentaire) : Spearman `ρ = 0,3840` (`p = 1,07e-11`), **`ROC-AUC(F1 < 0,80) = 0,8697`** (`0,8734` sur les 300).
        - `metamorphic_mean` (`n = 97` valides) : `ρ = 0,0925` (`p = 0,368`), `ROC-AUC(F1 < 0,50) = 0,6442` (`key_permutation` passe dans seulement `3,1 %` des cas, `value_substitution` `32,0 %`, `parasite_field` `39,2 %`) ; combiné aux 3 signaux : `ROC-AUC(F1 < 0,50) = 0,7325` (`0,7593` sur les 100).
    - Régime `free` (`n = 300`, `validity_rate = 8,67 %` [`26/300`], `truncation_rate = 40,0 %`, `macro_f1 = 0,2490`) :
      - Sur les 300 entités : `coverage` `ρ = 0,8652` (`p = 2,53e-91`), `ROC-AUC(F1 < 1) = 0,9850`, `ROC-AUC(F1 < 0,50) = 0,8863` ; `grounding` `ρ = 0,7374` (`p = 1,04e-52`) ; `combined_grounding_coverage` `ρ = 0,8229`, `ROC-AUC(F1 < 1) = 1,0000`, `ROC-AUC(F1 < 0,80) = 0,8730` ; `metamorphic_mean` (`n = 100`) `ρ = 0,3747` (`p = 1,23e-4`), `ROC-AUC(F1 < 0,80) = 0,8586`.
- **Écarts au plan :** la passe métamorphique pilote a porté sur une strate équilibrée de `100` entités (`20` par source, `300` appels perturbés par régime) pour maîtriser le budget GPU tout en couvrant les 5 sources ; `grounding` et `coverage` couvrent `100 %` des `300` entités pilotes.

---

## E09 — Réparation dérivée des formes et rapport comparatif (5–6 décembre 2026)

- **Réalisé :**
  - `src/semstream/repair/shape_repair.py` (opérateurs dérivés des formes SHACL jusqu'à 3 tours avec revalidation systématique et invariant strict d'ancrage ; correction du dépaquetage de dictionnaires pour les propriétés non typées telles que `schema:brand`), reprise verbatim sans modification de `tier1_heuristic_repair` dans `src/semstream/repair/product_heuristics.py`, tests unitaires et test de propriété Hypothesis `tests/unit/test_e09_repair.py`.
  - Rapport comparatif sauvegardé dans `results/pilot/repair_comparison.json` (exploratoire).
- **Commandes et sorties :**
  - `uv run pytest tests/unit/test_e09_repair.py -v` → `4 passed in 3.84s` (dont le test de propriété Hypothesis vérifiant `0` valeur non ancrée introduite).
  - **File archivée (`nano-sem-impl/.../tier3_human_queue.jsonl`, `23` objets JSON en échec E02 sur 24 lignes) :**
    - Réparation générique `repair()` : **`14/23` (`60,87 %`)** conformes E02, **`0` valeur non ancrée ajoutée**. Les 9 refus proviennent de l'invariant strict d'ancrage (8 cas sans candidat unique pour `name` parmi plusieurs champs texte ; 1 cas `wdc_8328` où le modèle a halluciné `price = 799` au lieu de `"usd 79 99"`).
    - Heuristique produit héritée `tier1_heuristic_repair()` : `21/23` (`91,30 %`) conformes, mais **`8` valeurs non ancrées ajoutées** (dont validation silencieuse du prix halluciné `799` sur `wdc_8328`).
  - **Échecs du décodeur libre sur le pilote (`n = 300`, `274` échecs dont `120` non analysables/tronqués et `154` objets analysés non conformes SHACL) :**
    - Réparation générique sur les `154` objets analysés (4 classes, 5 sources) : **`144/154` (`93,51 %`)** récupérés conformes E02, **`0` valeur non ancrée ajoutée**, F1 moyenne **`0,3515` → `0,5112`** (`+15,96` pts) : `datacite` `30/30` (`100 %`, F1 `0,2554 → 0,6179`), `huggingface` `59/59` (`100 %`, F1 `0,1883 → 0,2385`), `lever` `20/20` (`100 %`, F1 `0,5535 → 0,7427`), `zenodo` `4/11` (`36,36 %`, F1 `0,4617 → 0,6573`), `wdc` `31/34` (`91,18 %`, F1 `0,5651 → 0,7066`, grounding `0,7964`).
    - Comparaison directe sur `wdc` (`n = 34`, seule classe où l'heuristique héritée s'applique) : `tier1_heuristic_repair` obtient `32/34` (`94,12 %`), mais une **F1 inférieure (`0,6724` contre `0,7066`)** et un **ancrage inférieur (`0,7686` contre `0,7964`)**.
    - Effet bout-en-bout sur le pilote (`n = 300`) : `free_raw` (validité `8,67 %`, macro-F1 `0,2490`, KG aval macro-F1 `0,1301`, `0` FP valide-infidèle) → `free + generic_repair` (validité `56,67 %`, `94,44 %` sur sorties complètes, macro-F1 `0,3244`, KG aval macro-F1 `0,4298`, `6` FP valides-infidèles) vs `constrained_llguidance` (validité `97,33 %`, `100,0 %` sur complètes, macro-F1 `0,5227`, KG aval macro-F1 `0,6214`, mais **`24` FP valides-infidèles**).
- **Écarts au plan :** aucun.

---

## E16 — Outils d'annotation humaine (5–6 décembre 2026)

- **Réalisé :**
  - `src/semstream/annotate/{sampler,export,agreement,adjudicate}.py` (tirage stratifié indépendant de toute sortie modèle, export JSONL + CSV par annotateur, calcul exact de $\kappa$ de Cohen et $\alpha$ nominal de Krippendorff, arbitrage explicite et génération de `gold_human.jsonl` avec `provenance="human"`, `audited=True`), brouillon `annotation/guide.md`, tests unitaires `tests/unit/test_e16_annotate.py`.
- **Commandes et sorties :**
  - `uv run pytest tests/unit/test_e16_annotate.py -v` → `2 passed` (vérification exacte sur exemple calculé à la main : $\kappa = 5/6$, $\alpha = 100/119$, plus chaîne complète simulée double-annotation → erreur sur désaccord non arbitré → arbitrage → `gold_human.jsonl`).
  - Essai d'export sur l'échantillon humain réel de `SemStream-Pairs v1` (`600` entités, `120` par source) → `E16_PREVIEW_OK 600 entities, 4928 pairs, avg= 8.21`.
  - Suite CPU complète & lint final : `uv run ruff check .` → `All checks passed!`, `uv run pytest -m "not gpu" -q` → `112 passed, 1 deselected`.
- **Écarts au plan :** aucun. `annotation/guide.md` attend la relecture et validation des auteurs avant le lancement de la double annotation indépendante (décision B5). Feuilles prêtes à annoter exportées localement (hors git, règle B10) dans `data/annotation_sheets/calibration_20/` et `data/annotation_sheets/main_600/` pour `annotator_1` et `annotator_2`.

---

## E10 — Apprentissage : cibles, QLoRA, barrières et ordonnanceur (6 décembre 2026)

- **Réalisé :** `src/semstream/learn/{targets,replay,qlora,gate,scheduler}.py`, extension rétro-compatible de `TrainingExample` (`shape_id`, `target_class`, `source`, `day`), tests unitaires et test d'intégration CPU modèle minuscule `tests/unit/test_e10_learn.py`, script de vérification GPU `scripts/e10_verify_gpu_update.py`.
- **Commandes et sorties :**
  - `uv run pytest tests/unit/test_e10_learn.py -v` → `3 passed in 22.29s` (4 constructeurs de cibles, rejeu 20 %, preuve statique que `LabelFreeGate` ne lit jamais la référence, boucle complète CPU GPT-2 minuscule déclenchement → LoRA → barrière → permutation adaptateur → audit hors ligne `GoldGate`, assertion de garde préquentielle).
  - `uv run python scripts/e10_verify_gpu_update.py` → `E10_GPU_UPDATE_OK` : mise à jour QLoRA isolée réelle en sous-processus sur `25` échecs réparés du pilote + `6` rejeux valides (`31` exemples, 2 époques), `train_loss = 0,10608`, durée **`73,89 s`**, pic VRAM **`5,3525 Go < 6 Go`** consigné dans `results/pilot/e10_gpu_update_check/updates.jsonl`.
- **Écarts au plan :** ajout d'un cache interne du score de l'adaptateur sortant dans `LabelFreeGate` et `GoldGate` (sorties strictement identiques, évite les réévaluations redondantes sur GPU).

---

## E11, E12, E13, E14 — Exécuteur préquentiel, enseignant, B-map et baselines (6 décembre 2026)

- **Réalisé :**
  - **E12 (`src/semstream/generate/teacher.py`) :** client compatible OpenAI à cache indexé par SHA-256, journal des coûts USD, plafond strict `TeacherBudgetExceeded`, rejeu hors ligne `offline_only=True`, zéro fuite de clé API.
  - **E13 (`src/semstream/mapping/{dsl,functions,execute,synthesize}.py`) :** langage JSON déclaratif, bibliothèque fermée de 10 fonctions pures Python, exécuteur sans modèle, synthétiseur contraint par JSON Schema (`llguidance`) sur 5 charges utiles avec 3 essais max guidés par SHACL + ancrage + couverture, réutilisation sans étiquette si un mapping en cache passe déjà SHACL + ancrage ≥ 0,90 sur une empreinte compatible.
  - **E14 (`src/semstream/baselines/{rule_based,large_llm}.py`) :** reprise de `RuleBasedAnnotator` et baseline optionnelle grand modèle en cache écrivant exactement le même format `entities.jsonl`.
  - **E11 (`src/semstream/runner/{arm,stream_runner,queue}.py`, `configs/models/*.yaml`, `configs/arms/*.yaml`, `configs/study/{pilot,confirmatory}.yaml`, `scripts/run_pilot_study.py`) :** boucle préquentielle reprenable par jour, marqueur `DONE`, rejeu A6 des adaptateurs de A2, même `stream_order_sha256` pour tous les bras d'une graine, garde E17 refusant toute écriture dans `results/confirmatory/` hors protocole gelé.
- **Commandes et sorties :**
  - `uv run pytest tests/unit/test_e12_e13_e14.py -v` → `4 passed in 1.64s` (cache enseignant + zéro secret + plafond coût, 10 fonctions B-map, exécuteur multi-classes, dérive d'empreinte, baselines).
  - `uv run pytest tests/unit/test_e11_e17_e18_runner.py -v` → `3 passed in 10.45s` (reprise après coupure bit-à-bit identique, même `stream_order_sha256`, A2 préquentiel + rejeu A6, blocage `prereg check`, file confirmatoire de 128 runs).
- **Écarts au plan :** le bras A3 (enseignant API) est prêt et testé hors ligne mais non lancé dans le pilote local sans clé API externe (en attente de la précision B6).

---

## E15 — Analyse statistique, régression v3 et puissance (6 décembre 2026)

- **Réalisé :** `src/semstream/stats/{bootstrap,signflip,holm,noninferiority,did,mixed,power}.py`, tests unitaires et de calibration `tests/unit/test_e15_stats.py`.
- **Commandes et sorties :**
  - `uv run pytest tests/unit/test_e15_stats.py -v` → `3 passed in 3.28s` :
    - **Régression archivée (`per_entity_scores.jsonl`) :** composite J1–4 `−0,27`, J5–28 `+5,53`, DiD `+5,80` ; validité SHACL J1–4 `−1,39`, J5–28 `+22,92`, DiD `+24,31` (tous retrouvés à `≤ 0,01` pt) ; comptes exacts `364/928` (`nanosem_first_pass`), `385/984` (`nanosem_materialized`), `299/732` (`lov_rag_no_shacl`).
    - Calibration null du test exact par inversion de signes ($S=8 \Rightarrow p_{\min} = 2/256 = 0{,}0078125$ ; taux de faux positifs au niveau nominal) et couverture de l'intervalle bootstrap vérifiées.
  - **Simulation de puissance sur variance réelle du pilote (`pilot_entity_sd = 0,272253`, `results/pilot/power_analysis.json`) :** pour `S = 8` graines sur `n = 600` entités vérifiées par des humains (marge de non-infériorité `0,02` = 2 pts F1, `seed_between_sd = 0,008`), puissance de supériorité = **`94,5 %`** à `+2` pts (`99,9 %` à `+3` pts) et puissance de non-infériorité = **`94,4 %`** (confirmant le choix de `8` graines et de la marge de `2` points F1).
- **Écarts au plan :** aucun.

---

## E17, E18, E19, E20 — Gel du protocole, file confirmatoire, rapports et paquet de reproduction (6 décembre 2026)

- **Réalisé :**
  - **E17 (`configs/prereg/hypotheses.yaml`, `src/semstream/prereg/protocol.py`, `prereg/protocol.md`, `prereg/lock.json`, `prereg/deviations.md`) :** génération des empreintes des 22 fichiers gelés et contrôle `semstream prereg check`.
  - **E18 (`src/semstream/runner/queue.py`, CLI `semstream queue`) :** file séquentielle sur un GPU (`phi4-mini` d'abord, A2 avant A6), reprise auto, journalisation d'incidents dans `prereg/deviations.md`.
  - **E19 (`src/semstream/report/{numbers,tables,figures,verify_claims}.py`, CLI `semstream report` & `semstream verify-claims`, squelette manuscrit *KBS* `paper/main.tex` et `paper/refs.bib`) :** génération atomique de `numbers.tex`, tableaux LaTeX, agrégats CSV et figures vectorielles PDF/PNG ; échec strict (`FileNotFoundError`) si un fichier de résultats manque ; vérificateur `verify-claims` rejetant tout chiffre de résultat écrit en dur ou macro non définie.
  - **E20 (`docs/REPRODUCE.md`, `CITATION.cff`, configuration du dépôt distant `https://github.com/GUEDDES/semstream.git`) :** guide de reproduction hors GPU et métadonnées de citation.
- **Commandes et sorties :**
  - `uv run semstream prereg build` → `Built protocol semstream_protocol_v1 covering 22 frozen files -> prereg/protocol.md`.
  - `uv run semstream queue --study configs/study/confirmatory.yaml --dry-run` → liste exactement `128` runs (`8×10` `phi4-mini` + `2×6×4` modèles de réplication `qwen25-3b`, `smollm2-1.7b`).
  - `uv run pytest tests/unit/test_e19_report.py -v` → `1 passed` (déterminisme SHA-256, `verify-claims` passant puis rejetant nombres en dur, échec strict sur fichier manquant).
- **Écarts au plan :** conformément à E17.4 et à la règle 4, aucun run confirmatoire (`results/confirmatory/`) n'est lancé avant le dépôt public du protocole (OSF), la pose de l'étiquette git par l'utilisateur et la double annotation humaine réelle (`gold_human.jsonl`).

---

## Validation bout-en-bout sur GPU — Étude pilote complète (9 bras locaux, 6 décembre 2026)

- **Commande :** `uv run python scripts/run_pilot_study.py --arms BRULES BMAP A0 A1 A2 A6 A5 A4 A2G --seed 11 --gate-metamorphic-n 10` (toutes mesures **exploratoires**, partition pilote `n = 300`, 7 jours, `Phi-4-mini` 4 bits, `batch_size = 8`, durée cumulée `26 288,63 s` = `7,30 h`, empreinte d'ordre de flux identique sur les 9 bras : `4bd948fc47387340...`).
- **Résultats pilotes mesurés (`results/pilot_v1/measured_compute_budget.json`, strictement exploratoires) :**
  - `BRULES` : `1,44 s`, `0,22 Wh`, validité 1er passage `3,67 %`, macro-F1 `0,1146`, KG aval `0,0844`.
  - `A0` (témoin gelé) : `2 115,47 s`, `26,12 Wh`, validité `8,67 %` (mat. `58,00 %`), macro-F1 `0,2514` (mat. `0,3345`), gap\|valides `96,15 %`, KG aval `0,1301`.
  - `A5` (placebo valides seuls) : `3 529,66 s`, `43,22 Wh`, 1 mise à jour déclenchée en fin de jour 7 (`loss=0,0722`, `5,347 Go`), validité `8,67 %`, macro-F1 `0,2514`.
  - `A2` (réparation + `LabelFreeGate`) : `3 589,55 s`, `43,12 Wh`, 2 mises à jour (`J2` promue `loss=0,1216`, `J5` rejetée `loss=0,0555`), validité **`49,00 %`** (mat. `81,67 %`), macro-F1 **`0,4220`** (`+17,06` pts vs `A0`/`A5`, mat. `0,4664`), KG aval `0,3184`.
  - `A2G` (réparation + `GoldGate`) : `5 170,60 s`, `59,79 Wh`, 2 mises à jour promues (`J2`, `J5`), validité `54,00 %`, macro-F1 `0,4174` (mat. `0,4517`), KG aval `0,3802`.
  - `A4` (plafond gold + `LabelFreeGate`) : `4 933,73 s`, `59,01 Wh`, 3 mises à jour (`J1` promue, `J3` rejetée, `J5` promue), validité `55,00 %`, macro-F1 `0,4240` (mat. `0,4601`), KG aval `0,4585`.
  - `A1` (contraint `llguidance` seul) : `1 552,46 s` (`−26,6 %` vs `A0`), `18,45 Wh`, validité **`97,33 %`** (`100 %` sur complètes), macro-F1 **`0,5221`**, gap\|valides **`100,0 %`**, KG aval **`0,6214`**.
  - `A6` (adaptateur `A2` + contraint `llguidance`) : **`1 296,58 s`**, `15,22 Wh`, validité **`97,67 %`**, macro-F1 **`0,5258`**, gap\|valides `100,0 %`, KG aval `0,5364`.
  - `BMAP` (synthèse de mappings) : `1 331,01 s`, **`11,01 Wh`**, validité `61,33 %` (mat. `79,00 %`), macro-F1 **`0,5611`** (mat. **`0,5786`**), KG aval `0,4509`.
- **Évaluation B-map sur les 5 principaux schémas WDC (`results/pilot/bmap_wdc_5schemas.json`, E13) :** `n = 50`, validité globale `38,00 %`, macro-F1 `0,6338` (`2/5` schémas à `100 %` validité et F1 `0,7778–0,8000` ; `3/5` schémas en échec de conformité après 3 essais).
- **Audit hors ligne `GoldGate` sur les adaptateurs candidats de A2 (`results/pilot_v1/a2_offline_gold_gate_audit.json`, E10) :** accord `1/2` (`50 %`, `TP=1`, `FP=0`, `TN=0`, `FN=1`) ; mise à jour 1 `val F1: 0,2475 → 0,4740` (`validité 9 % → 60 %`, promue par les deux), mise à jour 2 `val F1: 0,4740 → 0,5214` (`validité 60 % → 89 %`, rejetée prudemment par `LabelFreeGate` mais promue par `GoldGate`).
- **Génération E19 & vérification des chiffres (`paper/generated/` + `paper/main.tex`) :** `9` bras, `97` macros dans `paper/generated/numbers.tex`, `12` figures PDF/PNG, déterminisme SHA-256 vérifié sur `10/10` fichiers `.tex`/`.csv`, `uv run semstream verify-claims paper` → **`OK: 0 hardcoded result numbers or undefined macros in paper`**.
- **Vérification clone neuf E20 :** ajout de `.gitattributes` (fin de ligne LF + contexte épinglé binaire) et poussée vers `https://github.com/GUEDDES/semstream.git` ; un `git clone` neuf passe `semstream prereg check` (`PREREG CHECK OK`) et `semstream shapes check` (`4/4` formes, `190/190` contraintes couvertes).
- **Constats matériels honnêtes (règle 10 & décision B8) :**
  1. Sur des exemples multi-classes longs (`zenodo`/`lever`, `max_length = 1024`), l'allocation pic PyTorch pendant la rétropropagation QLoRA a atteint `6,02–6,57 Go` (pagination WDDM sur le GPU portable 6 Go, contre `5,35 Go` en E10 sur WDC). Réduire `max_length` à `928` ou exécuter la phase confirmatoire P5 sur un GPU loué `16–24 Go` élimine toute pagination.
  2. Budget de calcul extrapolé depuis le pilote réel (`results/pilot_v1/measured_compute_budget.json`) : `A0 = 6,58 h`, `A1 = 4,83 h`, `A2 ≤ 11,17 h` pour `3 360` entités → plan minimal `phi4-mini` 6 graines `≈ 212,4 h` (`8,9 j` sur RTX 4050) et plan principal 8 graines `≈ 496,7 h` (`20,7 j` sur RTX 4050), justifiant l'arbitrage GPU loué en P5 (décision B8).


---

## Vérification GPU B7 & Phase D (R1–R8) — Recherche systématique, manuscrit *KBS*, PDF & Audit des citations (6 décembre 2026)

- **Vérification matérielle B7 des modèles de réplication (`results/pilot/b7_replication_models_check.json`) :**
  - `HuggingFaceTB/SmolLM2-1.7B-Instruct` (Apache-2.0) : pic VRAM **`1,5938 Go < 6 Go`**, **`4/4`** formes conformes SHACL E02 sous `llguidance` (`0` troncature, `0` défaut de solidité).
  - `Qwen/Qwen2.5-3B-Instruct` (Apache-2.0) : pic VRAM **`2,0823 Go < 6 Go`**, **`3/3`** conformes SHACL E02 sur sorties complètes (`1` troncature sur le budget court de test `220` jetons contre `320` en étude, `0` défaut de solidité).
- **Recherche bibliographique systématique (R1–R5) :**
  - Exécution des 14 requêtes arXiv de `05_protocole_redaction_skill.md` (`search_arxiv.py`, 1 req / 3 s), 3 lots `--id_list` et 24 requêtes/résolutions OpenAlex (`openalex_cli.py`) + spécifications officielles W3C SHACL (2017) et JSON-LD 1.1 (2020).
  - Création de `paper/literature/search_log.md`, `paper/literature/verified_urls.md`, `50` fiches de lecture ancrées dans `paper/literature/notes/*.md` et `paper/refs.bib` généré uniquement depuis les sorties JSON vérifiées (`50` entrées pure ASCII).
- **Taxonomie exploratoire des erreurs valides mais infidèles (`results/pilot_v1/pilot_error_taxonomy.json` + `tab10_error_taxonomy.tex`) :**
  - `A1` (`292` valides) : `233` omissions (`1 090` triplets), `203` écarts format/valeur (`543`), `217` confusions de rôle ancrées (`406`), `138` fabrications non ancrées (`179`).
  - `A6` (`293` valides) : réduit les confusions de rôle à `258` triplets (`−36,5 %`) et les fabrications à `148`.
  - `BMAP` (`184` valides) : **`0` fabrication non ancrée** (`0` triplet), mais `166/184` entités valides présentent une confusion de rôle (`309` triplets).
- **Rédaction complète & compilation *Knowledge-Based Systems* (R6, R8) :**
  - Manuscrit Elsevier natif (`elsarticle`, `3p`, `elsarticle-num-names`) dans `paper/main.tex` + `paper/sections/01_introduction.tex`..`11_appendices.tex` (10 sections + Déclarations + 6 annexes dont preuve complète de solidité par récurrence structurelle, diagramme TikZ Figure 1, exemple réel CC0 `datacite:10.7910/dvn/4ajdvo/uoh87x` Figure 2, Algorithme 1, Tableau 1 comparatif).
  - `uv run semstream report --study build/pilot_9arms.yaml --results-dir results --out paper/generated` → **`225` macros** dans `paper/generated/numbers.tex` et tous tableaux/figures vectorielles.
  - `uv run semstream verify-claims paper` → **`OK: 0 hardcoded result numbers or undefined macros in paper`**.
  - Compilation `pdflatex` + `bibtex` + `pdflatex` ×2 → `paper/main.pdf` (**37 pages**, `798 842` octets, `0` erreur LaTeX, `0` citation/référence indéfinie).
- **Audit complet par `citation-checker` & `citation-check-viewer` (R7, archivé dans `paper/literature/citation_audit/`) :**
  - Passe 1 : détection et correction immédiate de 3 écarts bibliographiques (`castedo2026blinkg` qui pointait vers un doublon Hofer, coquille de nom sur `lin2025graphrepair`, année ICLR 2022 sur `hu2021lora`) + resserrement de 14 formulations d'affirmations au vu des 46 PDF plein texte téléchargés via `paper-finder`.
  - Passe finale validée par schéma (`extraction.json`, `verification.json`, `fact_check.json`) : **`46/50` `CORRECT`**, **`4/50` `MINOR_INCONSISTENCY`** (prépublication vs actes ou édition W3C), **`0` `MAJOR_INCONSISTENCY`**, **`0` référence fabriquée**, **`46/48`** articles récupérés en PDF plein texte (`sim = 1,000`), **`142/152` (`93,4 %`)** affirmations avec plein texte **`SUPPORTED`** (`10` `INCONCLUSIVE` mineures de formulation en cellule de tableau, `16` `NO_FULLTEXT` sur spécifications W3C / articles classiques fermés 1979 & 1997), chargé dans le Citations Viewer (`load_audit`).

---

## Préparation pré-soumission — Auteurs, validation B10, compatibilité LM Studio, atelier d'annotation humaine & outils P5 (6 décembre 2026)

- **Métadonnées auteurs et validation B10 :**
  - Alignement exact des auteurs, courriels et affiliations sur `revision_cluster_computing/main_springer_revised.tex` dans `paper/main.tex`, `paper/sections/10_conclusion.tex` (déclaration CRediT complète) et `CITATION.cff` : **Abdelweheb Gueddes** (IsitCom & LATIS Lab, ENISo, Université de Sousse, auteur correspondant), **Borhen Louhichi** (IMSIU, Riyad) et **Mohamed Ali Mahjoub** (LATIS Lab, ENISo, Université de Sousse).
  - Enregistrement de la validation explicite de la décision **B10** (licences et non-redistribution des charges brutes HF/Lever/WDC) dans `docs/DATA_CARD.md`.
  - Alignement des 3 écarts mineurs prose/YAML dans `paper/sections/{04_methods,06_protocol,09_threats}.tex` : rang LoRA `r=8`, taille de lot `B=8`, et matrice de réplication confirmatoire (`4` bras `[A0, A1, A2, A5]` × `6` graines × `2` modèles = `48` + `80` = `128` runs).
- **Support natif LM Studio (`google/gemma-4-12b`) pour le bras `A3` :**
  - Mise à niveau de `src/semstream/generate/teacher.py` (`TeacherClient.from_env()`, lecture sécurisée de `.env` sans fuite, coût local `$0.00` par défaut sur `localhost`, désactivation par défaut de `response_format: json_object` en local + repli automatique HTTP 400) et branchement automatique dans `src/semstream/runner/stream_runner.py`.
  - Ajout de `.env.example`, du script de diagnostic local `scripts/test_lmstudio_teacher.py` et des tests unitaires dédiés dans `tests/unit/test_e12_e13_e14.py`.
  - Diagnostic matériel sur RTX 4050 6 Go : `google/gemma-4-12b` (`7,56 Go`, `Parallel 4`) saturait déjà `5 809 / 6 141 MiB` VRAM seul — documentation explicite du réglage `Parallel = 1` + `GPU Offload = 0` (CPU-only) si co-exécuté avec `Phi-4-mini` sur 6 Go, ou exécution conjointe sur GPU cloud `24 Go`.
- **Atelier hors ligne de double annotation humaine réelle & CLI `semstream annotate` :**
  - Respect strict de l'intégrité scientifique : aucune annotation humaine n'est fabriquée ou simulée par IA.
  - Création de `scripts/build_annotation_workbench.py` générant 4 interfaces HTML autonomes hors ligne (surlignage automatique dans le payload, raccourcis `1/2/3/A/←/→`, sauvegarde `localStorage`, export JSONL direct) dans `data/annotation_sheets/{calibration_20,main_600}/sheet_annotator_{1,2}.html`.
  - Ajout des sous-commandes CLI `semstream annotate agreement` et `semstream annotate adjudicate` dans `src/semstream/cli.py`.
- **Livrables de soumission et cloud GPU :**
  - Rédaction de `paper/cover_letter.md` (lettre d'accompagnement *Knowledge-Based Systems* signée par Abdelweheb Gueddes au nom des co-auteurs).
  - Création de `scripts/setup_cloud_gpu.sh` pour l'amorçage et le lancement reprenable de la file confirmatoire P5 (128 runs) sur GPU cloud Linux 24 Go.

---

## Révision pré-OSF du protocole d'audit humain — Méthode 1 (7 décembre 2026)

- **Décision validée avant dépôt OSF :** passage au critère confirmatoire principal sur la piste complète à référence fournisseur externe (`first_pass_fidelity_f1_provider_gold`, $n = 2\,282$ entités `DataCite`/`Zenodo`/`Hugging Face`/`Lever` dans `stream`, piste héritée WDC $n = 1\,078$ rapportée séparément) accompagné d'un **audit de validité de construit en double annotation humaine stratifiée de $n = 100$ entités** (`20` par source, `823` paires dont `719` verbatim et seulement `104` non littérales).
- **Puissance recalculée (1 000 essais Monte Carlo, $\sigma_{\text{ent}} = 0{,}272253$, marge 2 pts F1) :** pour $S = 8$ graines sur $n = 2\,282$, puissance de supériorité (`+2 pts`) = **`99,8 %`**, non-infériorité (`2 pts`) = **`99,6 %`** (contre `88,7 %` / `96,9 %` à $S = 6$).
- **Intégrité bit-à-bit des partitions :** `semstream data build` conserve des empreintes SHA-256 **strictement identiques** pour `pilot`, `holdout`, `val` et `stream` ; seuls `human_sample_ids.jsonl` (`31249102...`, `n = 100`) et `stats.json` (`de078e22...`) sont mis à jour.
- **Atelier HTML en mode Triage rapide (`scripts/build_annotation_workbench.py`) :** export de `data/annotation_sheets/audit_100/sheet_annotator_{1,2}.html` (`254 KiB` chacun, paires non littérales `⚠ à vérifier` affichées en tête, filtre « Priorité : paires non littérales », raccourcis `1/2/3/A/←/→`).
- **Protocole & manuscrit synchronisés :** `semstream prereg build` (22 fichiers verrouillés), `semstream report` (`225` macros), `semstream verify-claims paper`, recompilation `paper/main.pdf`.

---

## E16 — Double annotation humaine réelle et adjudication terminées (`gold_human.jsonl`, 7 décembre 2026)

- **Feuilles complétées et arbitrées :** `100/100` entités (`20` par source), `822` paires uniques comparées, `0` paire manquante, `0` étiquette invalide.
- **Accord inter-annotateurs (`build/agreement_audit100.json`) :** accord exact = **`97,45 %`** (`801/822`), **$\kappa$ de Cohen = `0,7434`**, **$\alpha$ nominal de Krippendorff = `0,7431`**, `21` désaccords arbitrés explicitement (`9` `correct`, `5` `incorrect`, `7` `not_derivable`).
- **Taux d'erreur empirique du `provider_gold` (`results/pilot/human_audit_summary.json`, `gold_human.jsonl` SHA-256 `67d9e7b4...`) :**
  - Global 5 sources : **`5,35 %`** (`44/822`, IC Wilson 95 % `[4,01 %, 7,11 %]`, `25` `incorrect` + `19` `not_derivable`, `26/100` entités).
  - 4 sources externes (piste principale) : **`5,85 %`** (`41/701`, IC Wilson 95 % `[4,34 %, 7,84 %]` — DataCite `6,04 %`, Zenodo `6,84 %`, Hugging Face `4,41 %`, Lever `5,00 %`), contre `2,48 %` sur WDC.
- **Intégration automatique dans le manuscrit :** ajout des macros `\ssAudit*` dans `src/semstream/report/tables.py`, régénération `semstream report`, mise à jour des sections `main.tex`, `05`, `07`, `08`, `09`, `10`, `11`, vérification `semstream verify-claims paper`, recompilation `paper/main.pdf`.

---

## Gel final `prereg-v1.0` & lancement local Phase P5 sur RTX 4050 (7 décembre 2026)

- **Calibration finale pré-tag (avant toute exécution confirmatoire) :**
  - `configs/study/confirmatory.yaml` & `configs/prereg/hypotheses.yaml` : `S = 6` graines principales (`[11, 23, 37, 41, 53, 67]`, puissance `88,7 %` supériorité `+2 pts` / `99,4 %` à `+3 pts` / `96,9 %` non-infériorité sur $n = 2\,282$) + `3` graines de réplication (`[11, 23, 37]`) sur `[A0, A1, A2, A5]` × `2` modèles (`Qwen2.5-3B`, `SmolLM2-1.7B`) = **`84` runs** (`60 + 24`).
  - Plafond QLoRA `max_length = min(928, ...)` dans `src/semstream/runner/stream_runner.py` pour éviter la pagination WDDM sur 6 Go VRAM.
  - Ajout de `--exclude-arm` / `--only-arm` et logs de progression en temps réel dans `src/semstream/runner/queue.py` et `src/semstream/cli.py`.
- **Verrouillage et tag :** régénération `semstream prereg build`, `semstream report`, vérifications (`ruff`, `pytest`, `verify-claims`, `prereg check`), pose et poussée du tag git **`prereg-v1.0`**.
- **Lancement local RTX 4050 :** exécution reprenable de la file confirmatoire locale (`78` runs sans `A3`, `--exclude-arm A3`), le bras `A3` (6 runs) étant prévu ensuite via LM Studio depuis PowerShell Windows.
