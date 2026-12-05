# Conception des formes SHACL (`shapes/DESIGN.md`)

Établi le 5 décembre 2026 (étape E03). Toutes les formes utilisent l'espace de noms `http://schema.org/` (aligné sur le contexte officiel épinglé `shapes/context/schemaorg.jsonld`, SHA-256 `65d0c5d17def9b171b7697bb0929eed17aa32f19af539e15302b6c20479b8930`, 3 103 termes, `@vocab = http://schema.org/`).

> **Note sur les dates et URL (constat E02) :** dans le contexte officiel courant Schema.org (`65d0c5d1...`), les 126 coercitions `@type` (`@id` et `Date`) ont été retirées par Schema.org. Les propriétés `datePublished`, `dateCreated`, `dateModified`, `datePosted`, `url` et `logo` s'expansent donc comme des littéraux `xsd:string` et sont contraintes par `sh:datatype xsd:string` + `sh:pattern` (`^[0-9]{4}-[0-9]{2}-[0-9]{2}` ou `^[0-9]{4}(-[0-9]{2}(-[0-9]{2})?)?`, et `^https?://.+`).

## 1. Méthode de sélection par les données (`scripts/property_frequency.py`)

Exécution du 5 décembre 2026 (`uv run python scripts/property_frequency.py --n 500`, cache local dans `data/raw/e03_freq/property_frequency_summary.json`). Règles appliquées pour les trois nouvelles classes :
- Compter la présence dans le JSON-LD publié par le fournisseur et la dérivabilité depuis la charge utile JSON native.
- Conserver **au plus 12 propriétés** sur la forme racine de chaque nouvelle classe.
- Formes fermées (`sh:closed true ; sh:ignoredProperties ( rdf:type )`), types de données explicites partout où c'est possible, formes imbriquées typées (`Offer`, `Person`, `Organization`, `Place`, `PostalAddress`).
- Une contrainte hors fragment compilable par classe dans `shapes/extended/` (réservée à l'analyse exploratoire de validité résiduelle).

## 2. Comptes empiriques par source et choix retenus

### 2.1 `product.ttl` — Classe `Product` (piste héritée WDC)

Migrée sans changement de contraintes depuis `nano-sem-impl/data/shapes/product.ttl` (commit `7b1e0fc`) vers `http://schema.org/` : `ProductShape` (18 propriétés) + `OfferShape` imbriqué (6 propriétés).
- **Contrainte étendue (`shapes/extended/product.ttl`) :** `sh:disjoint` entre `schema:name` et `schema:sku`.

### 2.2 `dataset.ttl` — Classe `Dataset` (DataCite `n = 500` + Hugging Face `n = 500`)

| Propriété | DataCite présence (dérivable) | Hugging Face présence (dérivable) | Retenue ? | Type / forme imbriquée |
|---|---|---|---|---|
| `name` | 500 / 500 = 100,0 % (100,0 %) | 500 / 500 = 100,0 % (97,8 %) | **Oui** (oblig.) | `xsd:string`, `minCount 1`, `maxCount 1`, `minLength 1` |
| `description` | 500 / 500 = 100,0 % (100,0 %) | 500 / 500 = 100,0 % (75,0 %) | **Oui** | `xsd:string`, `maxCount 1` |
| `url` | 500 / 500 = 100,0 % (100,0 %) | 500 / 500 = 100,0 % (66,8 %) | **Oui** | `xsd:string`, `pattern "^https?://.+"`, `maxCount 1` |
| `identifier` | présent (DOI) | 15 / 500 = 3,0 % (3,0 %) | **Oui** | `xsd:string`, `maxCount 1` |
| `alternateName` | 0 % | 500 / 500 = 100,0 % (100,0 %) | **Oui** | `xsd:string`, `maxCount 5` |
| `author` | 500 / 500 = 100,0 % (100,0 %, 997 `Person`) | — (`creator` : 100,0 %, 32,6 % dér.) | **Oui** | `sh:node schema:PersonShape`, `maxCount 10` |
| `publisher` | 500 / 500 = 100,0 % (100,0 %, 500 `Organization`) | — | **Oui** | `sh:node schema:OrganizationShape`, `maxCount 1` |
| `license` | 500 / 500 = 100,0 % (100,0 %) | 325 / 500 = 65,0 % (0,0 % dér. directe) | **Oui** | `xsd:string`, `maxCount 5` |
| `keywords` | 500 / 500 = 100,0 % (0,0 % dér. chaîne concat.) | 500 / 500 = 100,0 % (85,2 %) | **Oui** | `xsd:string`, `maxCount 15` |
| `datePublished` | 500 / 500 = 100,0 % (100,0 %) | — | **Oui** | `xsd:string`, `pattern "^[0-9]{4}(-[0-9]{2}(-[0-9]{2})?)?"`, `maxCount 1` |
| `dateCreated` | 500 / 500 = 100,0 % (100,0 %) | — | **Oui** | `xsd:string`, `pattern "^[0-9]{4}-[0-9]{2}-[0-9]{2}"`, `maxCount 1` |
| `version` | 499 / 500 = 99,8 % (99,8 %) | — | **Oui** | `xsd:string`, `maxCount 1` |
| `distribution` / `recordSet` | — | 87,0 % / 63,6 % (types `cr:*` Croissant) | Non | Hors vocabulaire Schema.org pur |
| `schemaVersion`, `additionalType`, `provider`, `editor`, `spatialCoverage`, `funder` | 99,2 %–100,0 % | 0 % | Non | Plafond de 12 propriétés atteint ; spécifiques à DataCite |

- **Total retenu :** **12 propriétés** sur `DatasetShape` + formes imbriquées `PersonShape` (`name`, `givenName`, `familyName`) et `OrganizationShape` (`name`, `url`).
- **Contrainte étendue (`shapes/extended/dataset.ttl`) :** `sh:lessThanOrEquals` (`dateCreated <= datePublished`).

### 2.3 `scholarly_article.ttl` — Classe `ScholarlyArticle` (Zenodo `n = 500`)

| Propriété | Zenodo présence | Zenodo dérivable | Retenue ? | Type / forme imbriquée |
|---|---|---|---|---|
| `name` | 500 / 500 = 100,0 % | 480 / 500 = 96,0 % | **Oui** (oblig.) | `xsd:string`, `minCount 1`, `maxCount 1`, `minLength 1` |
| `identifier` | 500 / 500 = 100,0 % | 479 / 500 = 95,8 % | **Oui** (oblig.) | `xsd:string`, `minCount 1`, `maxCount 1`, `minLength 1` |
| `author` | 500 / 500 = 100,0 % | 484 / 500 = 96,8 % (685 `Person`) | **Oui** (oblig.) | `sh:node schema:PersonShape`, `minCount 1`, `maxCount 10` |
| `datePublished` | 500 / 500 = 100,0 % | 494 / 500 = 98,8 % | **Oui** (oblig.) | `xsd:string`, `pattern "^[0-9]{4}(-[0-9]{2}(-[0-9]{2})?)?"`, `minCount 1`, `maxCount 1` |
| `description` | 486 / 500 = 97,2 % | 470 / 500 = 94,0 % | **Oui** | `xsd:string`, `maxCount 1` |
| `publisher` | 500 / 500 = 100,0 % | 401 / 500 = 80,2 % (500 `Organization`) | **Oui** | `sh:node schema:OrganizationShape`, `maxCount 1` |
| `dateCreated` | 500 / 500 = 100,0 % | 446 / 500 = 89,2 % | **Oui** | `xsd:string`, `pattern "^[0-9]{4}-[0-9]{2}-[0-9]{2}"`, `maxCount 1` |
| `dateModified` | 500 / 500 = 100,0 % | 446 / 500 = 89,2 % | **Oui** | `xsd:string`, `pattern "^[0-9]{4}-[0-9]{2}-[0-9]{2}"`, `maxCount 1` |
| `license` | 491 / 500 = 98,2 % | 256 / 500 = 51,2 % | **Oui** | `xsd:string`, `maxCount 1` |
| `inLanguage` | 407 / 500 = 81,4 % | 403 / 500 = 80,6 % | **Oui** | `xsd:string`, `maxLength 35`, `maxCount 1` |
| `version` | 289 / 500 = 57,8 % | 282 / 500 = 56,4 % | **Oui** | `xsd:string`, `maxCount 1` |
| `keywords` | 429 / 500 = 85,8 % | 28 / 500 = 5,6 % (chaîne concat.) | **Oui** | `xsd:string`, `maxCount 15` |
| `creator` | 100,0 % | 96,8 % | Non | Doublon exact d'`author` chez Zenodo |
| `url`, `contentSize`, `size` | 99,0 %–100,0 % | 0,0 % (absents de `metadata`) | Non | Non dérivables de la charge utile `metadata` |

- **Total retenu :** **12 propriétés** sur `ScholarlyArticleShape` + formes imbriquées `PersonShape` et `OrganizationShape`.
- **Contrainte étendue (`shapes/extended/scholarly_article.ttl`) :** `sh:lessThanOrEquals` (`dateCreated <= dateModified`).

### 2.4 `job_posting.ttl` — Classe `JobPosting` (Lever `n = 485` sur 4 organisations)

Échantillon collecté sur 4 tableaux publics Lever (`palantir`: 125, `spotify`: 110 — total disponible sur ce tableau, `zoox`: 125, `veeva`: 125 ; total `n = 485`).

| Propriété | Lever présence | Lever dérivable | Retenue ? | Type / forme imbriquée |
|---|---|---|---|---|
| `title` | 485 / 485 = 100,0 % | 451 / 485 = 93,0 % | **Oui** (oblig.) | `xsd:string`, `minCount 1`, `maxCount 1`, `minLength 1` |
| `description` | 485 / 485 = 100,0 % | 481 / 485 = 99,2 % | **Oui** (oblig.) | `xsd:string`, `minCount 1`, `maxCount 1`, `minLength 1` |
| `datePosted` | 485 / 485 = 100,0 % | 485 / 485 = 100,0 % | **Oui** (oblig.) | `xsd:string`, `pattern "^[0-9]{4}-[0-9]{2}-[0-9]{2}"`, `minCount 1`, `maxCount 1` |
| `employmentType` | 476 / 485 = 98,1 % | 476 / 485 = 98,1 % | **Oui** | `xsd:string`, `maxCount 3` |
| `hiringOrganization` | 485 / 485 = 100,0 % | 413 / 485 = 85,2 % (485 `Organization`) | **Oui** (oblig.) | `sh:node schema:OrganizationShape`, `minCount 1`, `maxCount 1` |
| `jobLocation` | 485 / 485 = 100,0 % | 485 / 485 = 100,0 % (548 `Place`) | **Oui** (oblig.) | `sh:node schema:PlaceShape`, `minCount 1`, `maxCount 5` |
| `url` | — (champ `hostedUrl` présent dans 100 % des charges utiles) | 100 % dérivable | **Oui** (opt.) | `xsd:string`, `pattern "^https?://.+"`, `maxCount 1` |

- **Total retenu :** **7 propriétés** (≤ 12) sur `JobPostingShape` + formes imbriquées `OrganizationShape` (`name`, `logo`, `url`), `PlaceShape` (`address`) et `PostalAddressShape` (`addressLocality`, `addressRegion`, `addressCountry`, `postalCode`).
- **Contrainte étendue (`shapes/extended/job_posting.ttl`) :** `sh:disjoint` entre `schema:title` et `schema:description`.
