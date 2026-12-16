# Context-Relative Soundness of SHACL-to-JSON-Schema Compilation (`docs/soundness.md`)

## 1. Setup and Notation

Let:
- $K$ be the pinned offline JSON-LD 1.1 context (`shapes/context/schemaorg.jsonld`, SHA-256 `65d0c5d17def9b171b7697bb0929eed17aa32f19af539e15302b6c20479b8930`, `@vocab = http://schema.org/`).
- $S$ be a SHACL shapes graph in the compilable fragment $\mathcal{F}$ (defined in `src/semstream/compile/fragment.py`), containing a root shape $S_0$ targeting class $C_0$ and a finite set of closed node shapes $\{S_0, S_1, \dots, S_m\}$ targeting distinct classes $\{C_0, C_1, \dots, C_m\}$.
- $\mathrm{rdf}_K(y)$ be the RDF graph produced by offline JSON-LD expansion of JSON document $y$ under the pinned context $K$ (`src/semstream/rdf/jsonld.py`), and $r(y)$ its root node.
- $\mathrm{compile}_{\text{check}}(S, K, C_0)$ and $\mathrm{compile}_{\text{decode}}(S, K, C_0)$ be the Draft 2020-12 JSON Schemas emitted by `src/semstream/compile/shacl2schema.py`.

## 2. Explicit Hypotheses

1. **Compilable fragment $\mathcal{F}$:** Each shape $S_i$ is closed (`sh:closed true`), ignores at most `rdf:type`, uses only single-predicate IRI paths inside $K$'s namespace, and uses only constraints in `{sh:targetClass, sh:closed, sh:ignoredProperties, sh:property, sh:datatype, sh:minCount, sh:maxCount, sh:minLength, sh:maxLength, sh:pattern, sh:in, sh:hasValue, sh:minInclusive, sh:maxInclusive, sh:node, sh:or (bare datatypes), sh:nodeKind (sh:IRI on @id-coerced terms)}`. Any construct outside $\mathcal{F}$ raises `UnsupportedConstraint`.
2. **Zero inference:** `pySHACL` executes with `inference="none"`.
3. **Canonical JSON-LD form:** No `null`, no `@id` or alias `id`, no nested `@context`, no framing keywords (`@reverse`, `@graph`, `@set`, `@list`, `@value`), no nested arrays, and root `@context = "https://schema.org"`.
4. **JSON numeric alignment:** Under `rdflib` JSON-LD 1.1 expansion, JSON integers map to `xsd:integer` and JSON floats map to `xsd:double`. JSON Schema `integer` is emitted for `{xsd:integer}`; `number` is emitted only when `sh:or` permits both `xsd:integer` and `xsd:double`.
5. **Regex compatibility:** Every `sh:pattern` expression lies in the common regular-expression subset of Python `re` (used by `pySHACL` and `jsonschema`) and constrained-decoding engines (no backreferences or lookarounds).

## 3. Soundness Statement

> **Theorem (Context-Relative Soundness).** For every pair $(S, K)$ satisfying the hypotheses above, every profile $p \in \{\text{check}, \text{decode}\}$, and every JSON document $y$:
> $$\text{if } y \models \mathrm{compile}_p(S, K, C_0), \text{ then } (r(y), \mathrm{rdf:type}, C_0) \in \mathrm{rdf}_K(y) \text{ and } \mathrm{rdf}_K(y) \models_{\text{pySHACL}} S.$$

Completeness (the converse) is explicitly **not** claimed: the schema conservatively rejects non-canonical valid JSON-LD serializations (e.g., `null` keys, explicit `@id`, multi-type arrays, or untyped nested nodes colliding with target classes).

## 4. Structural-Induction Proof Sketch

1. **Profile inclusion:** By construction, every document accepted by $\mathrm{compile}_{\text{decode}}(S, K, C_0)$ is accepted by $\mathrm{compile}_{\text{check}}(S, K, C_0)$ (every `decode` rule is either identical to `check` or a strict restriction: narrowing multi-valued fields with `minCount <= 1` to scalars, and untyped properties without `sh:node` to `string`). It therefore suffices to establish soundness for `check`.
2. **No node merging and non-vacuous root typing:** Forbidding `@id` and all aliases of `@id` (in $S_i$ via `additionalProperties: false`, and in `_any_node` via `"id": false` plus `propertyNames`) guarantees that every JSON object expands to a distinct blank node (an acyclic RDF tree with no cross-node merging). The required root field `"@type": {"const": C_0}` guarantees $(r(y), \mathrm{rdf:type}, C_0) \in \mathrm{rdf}_K(y)$.
3. **Target-class disjointness in `_any_node`:** For properties lacking `sh:node`, `_any_node` rejects keys outside `^[A-Za-z][A-Za-z0-9_]*$` (except `@type`), forbids `@id`/aliases, and constrains `@type` and all context aliases (including `type`) via `_safe_type`, which rejects every target class in $\{C_0, \dots, C_m\}$ as well as full IRIs and CURIEs. No unconstrained sub-node can inadvertently trigger any shape $S_i$ via `sh:targetClass`.
4. **Base cases (literals and IRIs):**
   - `sh:datatype`: checked against $K$'s `@type` coercions. For `xsd:string`, `xsd:boolean`, `xsd:integer`, and `{xsd:integer, xsd:double}`, JSON-LD expansion yields a literal of the exact expected datatype; JSON Schema facets (`minLength`, `maxLength`, `pattern`, `minimum`, `maximum`, `enum`, `const`) directly entail the corresponding SHACL constraints.
   - `sh:nodeKind sh:IRI`: compiled only when $K$ coerces the key to `@id`, paired with `SAFE_IRI_PATTERN`.
5. **Inductive step (node shape $S_i$):**
   - `sh:closed true`: `additionalProperties: false` permits only keys matching declared `sh:path` predicates and `@type` (plus `@context` at root); no off-shape predicate appears in $\mathrm{rdf}_K(y)$.
   - `sh:minCount` / `sh:maxCount`: without `null`, empty objects, or nested arrays, a scalar yields 1 triple and an array with `uniqueItems: true` of length $k$ yields $k$ distinct RDF objects (for both distinct literals and distinct blank nodes), so `minItems >= minCount` and `maxItems <= maxCount`.
   - `sh:node S_j`: by the induction hypothesis, every sub-object validated by `$defs[C_j]` satisfies $S_j$ with `@type = C_j`.

## 5. Conservative Approximations

1. Disallows all `null` values.
2. Disallows `@id`, `id`, nested `@context`, `@reverse`, `@graph`, `@set`, `@list`, and `@value`.
3. Requires `@type` to be a single string at the root and on every nested node constrained by `sh:node`.
4. Under `decode`, narrows multi-valued properties with `minCount <= 1` to single values (since finite-state/pushdown token-masking engines cannot enforce `uniqueItems` dynamically).
5. Under `decode`, restricts properties lacking both `sh:datatype` and `sh:node` to `{"type": "string"}`.
6. Extended shapes (`shapes/extended/*.ttl`) containing `sh:disjoint` or `sh:lessThanOrEquals` are explicitly excluded from compilation and reported in `build/fragment_report.json`.
