# Profil de validation RDF / SHACL (`semstream-study`)

Établi le 5 décembre 2026 (étape E02). Ce document fige le profil JSON-LD, l'espace de noms, la garde contre la conformité vide, le traitement des clés à valeur `null`, et consigne la migration depuis le validateur hérité de `nano-sem-impl` (commit `7b1e0fc`).

## 1. Contexte JSON-LD épinglé et écart constaté avec `nano-sem-impl`

| Attribut | Copie archivée (`nano-sem-impl/data/schema_org_context.json`) | Contexte officiel courant épinglé (`shapes/context/schemaorg.jsonld`) |
|---|---|---|
| Source | Dépôt `nano-sem-impl` (commit `7b1e0fc`) | `https://schema.org/docs/jsonldcontext.jsonld` (= `version/latest/schemaorgcontext.jsonld`), récupéré le 5 décembre 2026 |
| Taille | 219 391 octets | 210 636 octets |
| Empreinte SHA-256 | `96f2902f7217b0777f5ffdab9c83a722a33abd9791a9253f742767242e7f7be4` | `65d0c5d17def9b171b7697bb0929eed17aa32f19af539e15302b6c20479b8930` |
| `@vocab` | `http://schema.org/` | `http://schema.org/` |
| Nombre de termes | 3 063 | 3 103 (+42 nouveaux, −2 supprimés : `dcmitype`, `dcterms`) |
| Alias de mots-clés | `type` → `@type`, `id` → `@id` | `type` → `@type`, `id` → `@id` |
| Coercitions `@type` | **126** (`80` vers `@id`, `46` vers `Date`) | **0** (toutes supprimées par Schema.org) |

> **Différence signalée par rapport aux hypothèses initiales (règle 10) :** `02_architecture_article.md` (section 2.2) et `04_plan_implementation_agent.md` (E03) mentionnaient la coercition de `url`/`image`/`sameAs`/`license` en `@id` et de `datePublished`/`datePosted` en `schema:Date`, qui provenait de l'ancienne copie `nano-sem-impl/data/schema_org_context.json`. Dans le contexte officiel courant de Schema.org (5 décembre 2026, `65d0c5d1...`), Schema.org a supprimé ces 126 coercitions `@type` : les valeurs chaînes de `url`, `image`, `datePublished` et `datePosted` s'expansent désormais comme des littéraux `xsd:string` (sauf écriture explicite `{"@id": ...}` ou `{"@value": ..., "@type": ...}`). En revanche, les alias `type` → `@type` et `id` → `@id` ainsi que l'espace de noms `http://schema.org/` restent actifs. Le compilateur SHACL vers JSON Schema (E04) reste conçu pour être paramétré par le fichier de contexte épinglé et testé aussi sur des contextes comportant des coercitions `@type`.

## 2. Profil d'expansion hors ligne (`src/semstream/rdf/jsonld.py`)

1. **Valeurs autorisées pour `@context` racine :** exactement l'une des quatre chaînes `"http://schema.org"`, `"https://schema.org"`, `"http://schema.org/"`, `"https://schema.org/"`. Toute autre valeur (absence, objet, liste, autre URL) lève `ContextProfileError`.
2. **Remplacement en mémoire sans réseau :** la chaîne `@context` est remplacée en mémoire par le dictionnaire épinglé de `shapes/context/schemaorg.jsonld` (vérifié contre `shapes/context/schemaorg.sha256`). Toute URL `@context` imbriquée hors de ces quatre chaînes lève également `ContextProfileError`. Aucun accès réseau n'est possible pendant l'expansion ni la validation (vérifié par test unitaire avec `socket.socket` désactivé).
3. **Espace de noms des formes :** le contexte officiel produit des IRI dans `http://schema.org/`. Toutes les nouvelles formes SHACL de `semstream-study` (`shapes/*.ttl`) utilisent donc `@prefix schema: <http://schema.org/> .` (contrairement à `nano-sem-impl` qui utilisait `https://schema.org/` avec une substitution `@vocab` artificielle dans `src/validator.py:37-51`).

## 3. Validation pySHACL et garde contre la conformité vide (`src/semstream/rdf/validate.py`)

- **Moteur :** `pyshacl.validate(..., inference="none", abort_on_first=False, meta_shacl=False)`.
- **Garde contre la conformité vide :** le **nœud racine** du document JSON-LD doit porter le triplet `(root_node, rdf:type, primary_target_class)`. Si un nœud imbriqué porte la classe visée mais pas la racine, le document est rejeté avec `conforms=False, vacuous=True`.
- **Violations structurées (`src/semstream/rdf/report.py`) :** chaque `sh:ValidationResult` est converti en `Violation(component, path, value, message)` où `path` est reconstruit depuis le nœud racine (ex. `offers.priceCurrency`, `brand.price`, `unknownRootProp`).

## 4. Clés à valeur `null`

Les clés JSON associées à `null` (`None`) sont ignorées par l'expansion JSON-LD et ne déclenchent aucune violation SHACL. Elles sont interdites dans le profil canonique de sortie du compilateur (E04) et comptées séparément par `find_null_keys()` / `count_null_keys()`.

Sur le corpus archivé de `nano-sem-impl/experiments/results_v3_scale_1008/` (1 007 documents) :
- `stored_valid` (`benchmark_shadow_store.db`, table `semantic_metadata`, n = 984) : **300 documents** contiennent au moins une clé `null` (**712** clés nulles au total).
- `tier3_failed` (`tier3_human_queue.jsonl`, objets JSON non nuls, n = 23) : **17 documents** contiennent au moins une clé `null` (**43** clés nulles au total).

## 5. Test de migration sur les 1 007 documents archivés et classes de différences

### 5.1 Résultat sur le corpus archivé (`n = 1 007`)

Comparaison exécutée le 5 décembre 2026 (`tests/regression/test_validator_migration.py`) entre l'ancien validateur (`nano-sem-impl/src/validator.py`, `product.ttl` en `https://schema.org/`) et le nouveau validateur (`semstream.rdf.validate.ShaclValidator`, `shapes/product.ttl` en `http://schema.org/`) :

| Sous-ensemble | Ancien validateur | Nouveau (`65d0c5d1`, officiel courant) | Nouveau (`96f2902f`, copie archivée) | Nombre |
|---|---|---|---|---|
| `stored_valid` (984) | Conforme (`True`) | Conforme (`True`) | Conforme (`True`) | **984** |
| `tier3_failed` (23) | Non conforme (`False`) | Non conforme (`False`) | Non conforme (`False`) | **23** |
| **Divergences de verdict** | — | **0** | **0** | **0 / 1 007** |

Principales violations structurées relevées par le nouveau validateur sur les 23 échecs `tier3_failed` (`0` vacuous) : `MinCountConstraintComponent@name` (8), `ClosedConstraintComponent@manufacturer` (4), `ClosedConstraintComponent@priceCurrency` (3), `ClosedConstraintComponent@department` (2), `ClosedConstraintComponent@price` (2), `ClosedConstraintComponent@vendorBrand` (2), `OrConstraintComponent@offers.price` (2).

### 5.2 Classes de différences entre l'ancien et le nouveau validateur (vérifiées par tests de régression)

Même si le corpus archivé WDC `Product` ne contient aucun cas déclencheur, les deux validateurs divergent de manière reproductible sur quatre classes de documents, toutes couvertes par `tests/regression/test_validator_migration.py` :

| Classe de différence | Exemple minimal | Ancien validateur (`nano-sem-impl`) | Nouveau validateur (`semstream`) | Cause |
|---|---|---|---|---|
| 1. Alias de mot-clé `type` sur un nœud imbriqué | `Product` valide + `"brand": {"type": "Offer"}` | **Accepte** (`True`) | **Rejette** (`False`, violations `brand.price`, `brand.priceCurrency`) | Le contexte officiel définit `"type": "@type"` ; l'ancien `@vocab` le traitait comme une propriété ordinaire `schema:type` |
| 2. `@context` sous forme d'objet dictionnaire | `{"@context": {"@vocab": "https://schema.org/"}, ...}` | **Accepte** (`True`) | **Rejette** (`False`, `ContextProfileError`) | Le profil strict n'accepte que les quatre URL chaînes de Schema.org |
| 3. Conformité vide avec cible uniquement imbriquée | Racine `@type: "Thing"` contenant `"review": {Product valide}` | **Accepte** (`True`) | **Rejette** (`False`, `vacuous=True`) | L'ancien garde cherchait `rdf:type Product` n'importe où dans le graphe ; le nouveau l'exige sur le nœud racine |
| 4. Suppression des coercitions `@type` dans Schema.org courant (`65d0c5d1` vs `96f2902f`) | `"url": "https://ex.org"`, `"datePublished": "2026-01-01"` | `xsd:string` (car `@vocab` nu) | `xsd:string` sous `65d0c5d1` (alors que `96f2902f` produisait IRI / `schema:Date`) | Évolution officielle du contexte Schema.org (126 coercitions retirées) |
