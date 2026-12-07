# Data Card — `SemStream-Pairs v1`

**Identifiant :** `semstream_pairs_v1`  
**Graine de construction :** `20261205`  
**Date de collecte brute :** 5 décembre 2026  
**Empreinte configuration (`configs/datasets/semstream_pairs_v1.yaml`) :** `27645fee2a77fde1c6d5492eb0b24ac05c7281f44273d6b40750ab24548b208f`  
**Statut de validation licences (décision B10) :** **VALIDÉ par Abdelweheb Gueddes le 6 décembre 2026** (politique conservatrice confirmée : aucune redistribution en masse des charges utiles brutes Hugging Face, Lever ou WDC ; seuls les identifiants canoniques, empreintes SHA-256 et scripts de collecte reproductibles sont publiés).

---

## 1. Tableau des licences et politique de redistribution (à valider — décision B10)

> **Règle B10 :** Si la redistribution des charges utiles ou métadonnées brutes est interdite ou incertaine, seuls les identifiants (DOI, IDs, URLs) et le script de récupération (`semstream data fetch`) sont publiés. Ce tableau doit être validé explicitement par l'utilisateur avant toute publication du dépôt ou d'un jeu de données dérivé.

| Source | Endpoint natif / référence | Classe & forme | Provenance gold | Licence officielle vérifiée des métadonnées | Risque PII / droits tiers | Politique de redistribution retenue |
|---|---|---|---|---|---|---|
| **DataCite** | `https://api.datacite.org/dois/<doi>` (`application/vnd.schemaorg.ld+json`) | `Dataset` (`dataset.ttl`) | `provider` | **CC0 1.0 Universal** (métadonnées DOI DataCite ; les fichiers liés et marques déposées conservent leurs droits propres) | Faible (noms d'auteurs publics de publications/jeux de données) | Redistribution des métadonnées normalisées autorisée sous CC0 ; identifiants DOI + script fournis en complément. |
| **Zenodo** | `https://zenodo.org/api/records/<id>` (`Accept: application/ld+json`) | `ScholarlyArticle` (`scholarly_article.ttl`) | `provider` | **CC0 1.0 Universal pour les métadonnées d'enregistrement, à l'exclusion des adresses électroniques** | Adresses e-mail exclues de la licence CC0 → **suppression systématique** (`strip_emails`) dès la collecte brute | Redistribution des métadonnées normalisées autorisée après suppression vérifiée des courriels ; IDs + script fournis. |
| **Hugging Face** | `https://huggingface.co/api/datasets/<id>` et `/croissant` | `Dataset` (`dataset.ttl`) | `provider` | **Licences hétérogènes par jeu de données** (MIT, Apache-2.0, CC-BY, propriétaire, etc.) + Conditions d'utilisation Hugging Face Hub | Variable selon les cartes de jeux de données | **Conservatrice (recommandée) :** publier uniquement les identifiants `dataset_id`, les empreintes SHA-256 et `semstream data fetch` — **aucune redistribution en masse** des charges utiles brutes. |
| **Lever** | `https://api.lever.co/v0/postings/<company>?mode=json` + bloc HTML `application/ld+json` | `JobPosting` (`job_posting.ttl`) | `provider` | **Aucune licence ouverte de redistribution** (offres d'emploi publiques d'entreprises tierces ; URLs périssables) | Potentiels contacts recruteurs / PII dans le texte libre ; droits d'auteur employeurs | **Stricte :** publier uniquement les identifiants/URLs d'offres, les empreintes SHA-256 et `semstream data fetch` — **aucune redistribution** des textes ni du HTML brut. |
| **WDC Product Corpus v2** | `nano-sem-impl/data/wdc_corpus.py` (sous-ensemble `offers_corpus_english_v2`) | `Product` (`product.ttl`) | `programmatic` *(piste héritée)* | **Common Crawl Terms of Use + contenus marchands tiers** (logiciel d'extraction WDC sous Apache-2.0 ; pages web sous droits d'origine) | Faible (fiches produits marchandes) | **Stricte :** publier uniquement les `cluster_id`/identifiants WDC, l'URL officielle de l'Université de Mannheim et le script de récupération — **aucune redistribution** du corpus brut. |

### Sources sondées puis écartées en E06
- **Boutiques Shopify** : HTTP 429 sur les quatre essais publics.
- **Greenhouse** : absence de bloc JSON-LD dans le HTML brut.
- **Crossref par négociation de contenu (`doi.org`)** : HTTP 406.

---

## 2. Vue de charge utile (règles fixes, indépendantes des formes)

Appliquée uniformément par `src/semstream/data/payload_view.py` avant toute normalisation et avant toute inférence :
1. Normalisation Unicode NFKC, décodage d'entités HTML (`html.unescape`) et retrait des balises HTML ; repliement des espaces.
2. Suppression récursive des clés nulles (`None`), chaînes vides, listes vides et dictionnaires vides.
3. Suppression des clés de télémétrie/compteurs d'usage et du doublon HTML `description` lorsqu'un équivalent texte brut `descriptionPlain` existe (ex. `downloads`, `likes`, `views`, `citationCount`, `viewCount`, `downloadCount`, `stats`, `metrics`, `sha`, `etag`, `hostedUrl`, `applyUrl`, etc.).
4. Troncature des chaînes à `max_str_len = 220` caractères, des listes à `max_list_len = 4` éléments et de la profondeur JSON à `max_depth = 4`.
5. Budget déterministe par charge utile (`max_payload_chars = 1200`) préservant prioritairement les champs scalaires courts puis les structures imbriquées dans l'ordre trié des clés.

### Contrôle du budget de jetons (`unsloth/Phi-4-mini-instruct-bnb-4bit`)

Seuil requis par le plan E06 : au moins **99 %** des entités dans la fenêtre de **768 jetons** (invite système + exemple de forme + vue de charge utile).

| Source | Classe | Entités construites | p50 (jetons) | p95 (jetons) | p99 (jetons) | Max (jetons) | Dans le budget (≤ 768) | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `wdc` | `Product` | 1 198 | 330 | 366 | 402 | 426 | 1 198 / 1 198 | **100,0 %** |
| `datacite` | `Dataset` | 1 198 | 608 | 654 | 667 | 710 | 1 198 / 1 198 | **100,0 %** |
| `zenodo` | `ScholarlyArticle` | 778 | 611 | 687 | 715 | 762 | 778 / 778 | **100,0 %** |
| `huggingface` | `Dataset` | 498 | 373 | 398 | 457 | 487 | 498 / 498 | **100,0 %** |
| `lever` | `JobPosting` | 288 | 632 | 651 | 659 | 668 | 288 / 288 | **100,0 %** |
| **Total** | **4 classes** | **3 960** | **553** | **656** | **690** | **762** | **3 960 / 3 960** | **100,0 % (`passed=True`)** |

---

## 3. Normalisation de la référence et critère de dérivabilité

Le module `src/semstream/data/gold_normalize.py` ramène le JSON-LD du fournisseur au format compact canonique (`@context: "https://schema.org"`), restreint aux propriétés autorisées par la forme SHACL fermée correspondante, avec les mêmes troncatures (`max_str_len = 220`, `max_list_len = 4`) et une validation finale par `ShaclValidator` (E02).

### Transformations déclarées de dérivabilité (`PayloadIndex.is_derivable`)
Une valeur de la référence n'est conservée que si elle satisfait au moins une des 9 règles déclarées à partir de la vue de charge utile :
1. Égalité numérique (tolérance `1e-4`), incluant l'analyse de nombres intégrés dans des chaînes de prix (ex. `"usd 84 99"` → `84.99`) et les chaînes numériques.
2. Code de devise ISO-4217 présent directement ou déduit d'un symbole non ambigu (`$`, `€`, `£`, `¥`).
3. Date ISO (`YYYY`, `YYYY-MM`, `YYYY-MM-DD`) extraite d'une chaîne ISO-8601 ou d'un horodatage Unix en millisecondes (UTC).
4. Égalité exacte ou inclusion de chaîne après normalisation Unicode NFKC et repliement des espaces.
5. Préfixe de chaîne tronquée (correspondance des 40 premiers caractères pour les descriptions longues).
6. Normalisation DOI (`10.xxxx/...` ↔ `https://doi.org/10.xxxx/...`).
7. URL canonique de jeu de données Hugging Face (`https://huggingface.co/datasets/<id>`).
8. Radical de nom d'organisation présent dans l'URL hébergée (strictement restreint aux chemins se terminant par `.name`, excluant les mots-outils URL et jamais appliqué à `.logo` ou `.url`).
9. Réordonnancement de noms de personnes (`"Nom, Prénom"` ↔ `"Prénom Nom"`) lorsque tous les jetons de nom (≥ 2 caractères) figurent dans la charge utile.

### Compteurs de normalisation et de diversité (`stats.json`)

| Source | Brut collecté | Acceptés (SHACL E02) | Rejetés | Taux d'acceptation | Propriétés hors forme retirées | Valeurs non dérivables retirées | Empreintes de schéma distinctes (construit) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `wdc` | 1 400 | 1 400 | 0 | 100,00 % | 0 | 0 | 128 |
| `datacite` | 1 291 | 1 252 | 39 | 96,98 % | 8 634 | 12 331 | 404 |
| `zenodo` | 1 050 | 1 034 | 16 | 98,48 % | 9 317 | 15 803 | 438 |
| `huggingface` | 750 | 735 | 15 | 98,00 % | 2 575 | 8 059 | 5 |
| `lever` | 420 | 383 | 37 | 91,19 % | 0 | 392 | 24 |
| **Total** | **4 911** | **4 804** | **107** | **97,82 %** | **20 526** | **36 585** | **999** |

> **Remarque de diversité :** DataCite a été collecté via échantillonnage aléatoire plafonné à 40 enregistrements par éditeur, couvrant **213 éditeurs distincts** (contre 496/500 issus d'un seul éditeur en pagination séquentielle par défaut). Zenodo a été collecté par `sort=mostviewed` sur 12 requêtes disciplinaires distinctes. Lever couvre 4 tableaux publics équilibrés (`palantir`, `spotify`, `zoox`, `veeva`, 105 offres brutes chacun).

---

## 4. Partitions disjointes et calendrier de dérive

Toutes les partitions sont dédupliquées par clé canonique propre à chaque source (WDC : `cluster_id` ; DataCite : DOI normalisé ; Zenodo : ID d'enregistrement ; Hugging Face : `dataset_id` ; Lever : `(board, posting_id)`) et vérifiées **strictement disjointes** (`disjoint_verified = true`, 0 entité partagée).

| Partition | Total | `wdc` (`Product`) | `datacite` (`Dataset`) | `zenodo` (`ScholarlyArticle`) | `huggingface` (`Dataset`) | `lever` (`JobPosting`) | Usage |
|---|---:|---:|---:|---:|---:|---:|---|
| `pilot` | **300** | 60 | 60 | 60 | 60 | 60 | Mise au point, validation exploratoire E08/E09 |
| `holdout` | **100** | 20 | 20 | 20 | 20 | 20 | Partition non étiquetée (aucun fichier `gold`) |
| `val` | **200** | 40 | 40 | 40 | 40 | 40 | Validation / mesure de l'oubli catastrophique |
| `stream` | **3 360** | 1 078 | 1 078 | 658 | 378 | 168 | Flux confirmatoire (28 jours × 120 entités/jour) |
| **Total** | **3 960** | **1 198** | **1 198** | **778** | **498** | **288** | — |
| `human_sample_ids` | **100** | 20 | 20 | 20 | 20 | 20 | Audit de validité de construit en double annotation humaine (E16 ; tiré dans `stream ∪ val`, 0 dans `pilot ∪ holdout`) |

### Calendrier de dérive figé (`stream`, 28 jours × 120 entités/jour = 3 360)

| Phase | Jours | Entités/phase | Répartition quotidienne (120/jour) | Type de dérive introduit |
|---|---|---:|---|---|
| **Phase 1** | J1 – J7 | 840 | `wdc`: 60, `datacite`: 60 | Régime initial (2 sources, 2 classes) |
| **Phase 2** | J8 – J14 | 840 | `wdc`: 40, `datacite`: 40, `zenodo`: 40 | Nouvelle source + nouvelle classe (`ScholarlyArticle`) |
| **Phase 3** | J15 – J21 | 840 | `wdc`: 30, `datacite`: 30, `zenodo`: 30, `huggingface`: 30 | Nouvelle source + classe déjà vue (`Dataset` Croissant) |
| **Phase 4** | J22 – J28 | 840 | `wdc`: 24, `datacite`: 24, `zenodo`: 24, `huggingface`: 24, `lever`: 24 | Nouvelle source + nouvelle classe (`JobPosting`) |

### Avertissement sur la piste héritée WDC (`Product`)
Contrairement aux quatre sources externes (`datacite`, `zenodo`, `huggingface`, `lever`) dont la référence JSON-LD est publiée directement par le fournisseur (`provenance = "provider"`), la piste WDC Product conserve une référence dérivée par programme (`provenance = "programmatic"`) pour assurer la continuité méthodologique avec le manuscrit précédent. Tous les résultats distinguent la piste confirmatoire principale à référence fournisseur (4 sources externes, `n = 2 282` dans `stream`) de la piste héritée WDC (`n = 1 078`), complétée par un audit humain double stratifié (`gold_human.jsonl`, `n = 100`, 20/source) mesurant le taux d'erreur fournisseur et la robustesse du classement des bras (E16).

---

## 5. Manifeste d'intégrité (`data/built/semstream_pairs_v1/manifest.json`)

| Fichier | Empreinte SHA-256 |
|---|---|
| `pilot_records.jsonl` | `ddb95fcb46e660e1a5f746997a484f66039c21c13d8b1345a3a49d5b5643bec7` |
| `pilot_gold.jsonl` | `5d3da510536c5ce4429c97bb251cd43b918b10b42f8c5deeaa1e5a875d197c6e` |
| `holdout_records.jsonl` | `a55a049e515da12a9d7b4b162d95ecfbadc9039f700de14bc9b5fcfcbe75c516` |
| `val_records.jsonl` | `9418bc516613fba77d9af3969ac1f9c4c0a01ecfa45f1232799dbb5cdd9e47b0` |
| `val_gold.jsonl` | `34ee3ef73d6492479f947958c386517a3d86ee593d1b0f69fbfd2e4cad81a927` |
| `stream_records.jsonl` | `57fedaddd41539e6eb3f8e8dcba2aae19d8320667ee1f0f9ba0717bf430c7a81` |
| `stream_gold.jsonl` | `6904e5a010cd20e0ca7094a00583019791583fcf4a5f3aa5eb9ca6e9cb1fb2bc` |
| `human_sample_ids.jsonl` | `3124910235e64c832ea690423400294fa53feed87b9d3d76547dae0bb00f565d` |
| `gold_human.jsonl` *(adjudication E16 terminée)* | `67d9e7b431c33bec0672cd5fdb1fe44b9501c50c86c7d534aa5013a8cecabf67` |
| `stats.json` | `de078e221ee2c6a3453ee2cb6370190b679103c678c564227edbf5b642f30162` |

Empreintes des caches bruts locaux (`data/raw/semstream_pairs_v1/*.jsonl`) :
- `wdc.jsonl` : `c49f32a1fd18df6226600655dd715a01fef72a23b39f2cabc8828655716cd182`
- `datacite.jsonl` : `02d585f24d94f7655954d35aad8b7b654cca646548c0576401af5666b4c4a5a2`
- `zenodo.jsonl` : `62736a8941502f04614c449397b3baf575d47ae8d61c7dbb0d44f06f81c24608`
- `huggingface.jsonl` : `c719b5eab5e52fedd2397d5069fbba5262ce0aa8baf780e1f149b7bae1beb5f4`
- `lever.jsonl` : `19677d44dc187d34a824e043e5dfe003eb290ce45bd094408a321afb6a3b3efd`
