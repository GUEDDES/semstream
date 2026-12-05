# Énoncé de solidité du compilateur SHACL vers JSON Schema (`docs/soundness.md`)

Établi le 5 décembre 2026 (étape E04).

## 1. Cadre et notations

Soient :
- $K$ un contexte JSON-LD épinglé (`shapes/context/schemaorg.jsonld`, SHA-256 `65d0c5d17def9b171b7697bb0929eed17aa32f19af539e15302b6c20479b8930`, `@vocab = http://schema.org/`).
- $S$ un graphe SHACL appartenant au fragment compilable $\mathcal{F}$ (défini dans `src/semstream/compile/fragment.py`), contenant une forme racine $S_0$ ciblant la classe $C_0$ et un ensemble fini de formes de nœuds fermées $\{S_0, S_1, \dots, S_m\}$ ciblant les classes $\{C_0, C_1, \dots, C_m\}$.
- $\mathrm{rdf}_K(y)$ le graphe RDF obtenu par expansion hors ligne du document JSON $y$ sous le contexte épinglé $K$ (`src/semstream/rdf/jsonld.py`), et $r(y)$ son nœud racine.
- $\mathrm{compile}_{\text{check}}(S, K, C_0)$ et $\mathrm{compile}_{\text{decode}}(S, K, C_0)$ les schémas JSON Draft 2020-12 produits par `src/semstream/compile/shacl2schema.py`.

## 2. Hypothèses explicites

1. **Fragment compilable $\mathcal{F}$ :** chaque forme $S_i$ est fermée (`sh:closed true`), ignore au plus `rdf:type`, ne porte que des chemins réduits à un prédicat (`sh:path` IRI dans l'espace de noms de $K$) et des contraintes dans `{sh:targetClass, sh:closed, sh:ignoredProperties, sh:property, sh:datatype, sh:minCount, sh:maxCount, sh:minLength, sh:maxLength, sh:pattern, sh:in, sh:hasValue, sh:minInclusive, sh:maxInclusive, sh:node, sh:or (types de données nus), sh:nodeKind (sh:IRI sur terme coercé @id)}`. Toute construction hors $\mathcal{F}$ lève `UnsupportedConstraint`.
2. **Absence d'inférence :** pySHACL est exécuté avec `inference="none"`.
3. **Forme canonique JSON-LD :** aucun `null`, aucun `@id` ni alias `id`, aucun `@context` imbriqué, aucun mot-clé de cadrage (`@reverse`, `@graph`, `@set`, `@list`, `@value`), aucun tableau imbriqué, et `@context = "https://schema.org"` à la racine.
4. **Compatibilité des nombres JSON :** en expansion JSON-LD 1.1 (rdflib), un entier JSON s'expanse en `xsd:integer` et un flottant en `xsd:double`. Le type JSON Schema `integer` est émis pour `{xsd:integer}` ; le type `number` n'est émis que si `sh:or` admet à la fois `xsd:integer` et `xsd:double`.
5. **Compatibilité regex :** les expressions régulières de `sh:pattern` appartiennent au sous-ensemble commun à Python `re` (utilisé par pySHACL et `jsonschema`) et aux moteurs de décodage contraint (sans rétro-références ni lookarounds).

## 3. Énoncé de solidité

> **Théorème (Solidité).** Pour tout couple $(S, K)$ vérifiant les hypothèses ci-dessus, tout profil $p \in \{\text{check}, \text{decode}\}$, et tout document JSON $y$ :
> $$\text{si } y \models \mathrm{compile}_p(S, K, C_0), \text{ alors } (r(y), \mathrm{rdf:type}, C_0) \in \mathrm{rdf}_K(y) \text{ et } \mathrm{rdf}_K(y) \models_{\text{pySHACL}} S.$$

La complétude (réciproque) n'est **pas** revendiquée : le schéma rejette volontairement des sérialisations JSON-LD valides mais non canoniques (clés `null`, `@id`, tableaux de `@type`, nœuds imbriqués non typés, etc.).

## 4. Esquisse de preuve par récurrence structurelle

1. **Inclusion de profils :** par construction, tout document accepté par $\mathrm{compile}_{\text{decode}}(S, K, C_0)$ est accepté par $\mathrm{compile}_{\text{check}}(S, K, C_0)$ (chaque règle `decode` est soit identique à `check`, soit une restriction stricte : cardinalité réduite à 1 lorsque `minCount <= 1`, propriétés non typées restreintes à `string`). Il suffit donc d'établir la solidité pour `check`.
2. **Absence de fusion de nœuds et garde de conformité vide :** l'interdiction d'`@id` et de tout alias d'`@id` (dans $S_i$ par `additionalProperties: false` et dans `_any_node` par `"id": false` + `propertyNames`) garantit que chaque objet JSON de l'arbre s'expanse en un nœud anonyme distinct (arbre RDF sans cycles ni fusions). Le champ racine requis `"@type": {"const": C_0}` garantit $(r(y), \mathrm{rdf:type}, C_0) \in \mathrm{rdf}_K(y)$.
3. **Disjonction des cibles dans `_any_node` :** pour toute propriété non contrainte par `sh:node`, `_any_node` interdit toute clé hors `^[A-Za-z][A-Za-z0-9_]*$` (sauf `@type`), interdit `@id`/alias, et applique `_safe_type` à `@type` et à tous ses alias de $K$ (dont `type`). `_safe_type` rejette tout nom de classe ciblée $\{C_0, \dots, C_m\}$ ainsi que toute IRI complète ou CURIE. Aucun nœud non contraint ne peut donc déclencher par inadvertance une forme $S_i$ via `sh:targetClass`.
4. **Cas de base (feuilles littérales et IRI) :**
   - `sh:datatype` : vérifié contre les coercitions `@type` de $K$. Pour `xsd:string`/`xsd:boolean`/`xsd:integer` et l'union `{xsd:integer, xsd:double}`, l'expansion JSON-LD produit exactement un littéral du type requis ; les facettes `minLength`, `maxLength`, `pattern`, `minimum`, `maximum`, `enum` et `const` impliquent les contraintes SHACL homologues.
   - `sh:nodeKind sh:IRI` : n'est compilé que lorsque $K$ coerce la clé en `@id`, avec `pattern` d'IRI valide (`SAFE_IRI_PATTERN`).
5. **Pas d'induction (forme de nœud $S_i$) :**
   - `sh:closed true` : `additionalProperties: false` n'autorise que les clés correspondant aux `sh:path` déclarés et `@type` (plus `@context` à la racine) ; aucun prédicat hors forme n'apparaît sur le nœud dans $\mathrm{rdf}_K(y)$.
   - `sh:minCount` / `sh:maxCount` : en l'absence de `null`, d'objets vides et de tableaux imbriqués, un scalaire produit 1 triplet et un tableau à `uniqueItems: true` de longueur $k$ produit $k$ valeurs RDF distinctes (pour des littéraux distincts comme pour des nœuds anonymes distincts), d'où $\text{minItems} \ge \text{minCount}$ et $\text{maxItems} \le \text{maxCount}$.
   - `sh:node S_j` : par hypothèse de récurrence, chaque sous-objet validé par `$defs[C_j]` satisfait $S_j$ (et porte `@type = C_j`).

## 5. Liste des approximations conservatrices

1. Interdiction de toutes les valeurs `null`.
2. Interdiction d'`@id`, `id`, `@context` imbriqué, `@reverse`, `@graph`, `@set`, `@list`, `@value`.
3. `@type` exigé comme chaîne unique sur la racine et sur chaque nœud imbriqué contraint par `sh:node`.
4. En profil `decode`, toute propriété multi-valuée avec `minCount <= 1` est restreinte à une valeur unique (car les moteurs de décodage contraint ne peuvent imposer `uniqueItems` sur un tableau).
5. En profil `decode`, toute propriété sans `sh:datatype` ni `sh:node` est restreinte à `{"type": "string"}`.
6. Les formes étendues (`shapes/extended/*.ttl`) contenant `sh:disjoint` ou `sh:lessThanOrEquals` sont explicitement exclues de la compilation et rapportées dans `build/fragment_report.json`.
