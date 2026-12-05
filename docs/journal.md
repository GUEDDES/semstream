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
