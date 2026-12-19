# Context-Relative Soundness of SHACL-to-JSON-Schema Compilation (`docs/soundness.md`, v1.1)

## 1. Setup and Notation

Let:
- $K$ be the pinned offline JSON-LD 1.1 context (`shapes/context/schemaorg.jsonld`, SHA-256 `65d0c5d17def9b171b7697bb0929eed17aa32f19af539e15302b6c20479b8930`, 3,103 term definitions, `@vocab = http://schema.org/`). Notably, this pinned Schema.org context defines **zero `@type: "@id"` or date coercions**; context-coercion compilation rules are verified via dedicated unit tests.
- $S$ be a SHACL shapes graph in the compilable fragment $\mathcal{F}$ (defined in `src/semstream/compile/fragment.py`), containing a root shape $S_0$ targeting class $C_0$ and a finite set of closed node shapes $\{S_0, S_1, \dots, S_m\}$ targeting distinct classes $\{C_0, C_1, \dots, C_m\}$.
- $\mathrm{rdf}_K(y)$ be the RDF graph produced by offline JSON-LD expansion of JSON document $y$ under the pinned context $K$ (`src/semstream/rdf/jsonld.py`), and $r(y)$ its root node.
- $\mathrm{compile}_{\text{check}}(S, K, C_0)$ and $\mathrm{compile}_{\text{decode}}(S, K, C_0)$ be the Draft 2020-12 JSON Schemas emitted by `src/semstream/compile/shacl2schema.py`.

## 2. Explicit Hypotheses

1. **Acyclic compilable fragment $\mathcal{F}$:** Each shape $S_i$ is closed (`sh:closed true`), ignores at most `rdf:type`, uses only single-predicate IRI paths inside $K$'s namespace, and uses only constraints in `{sh:targetClass, sh:closed, sh:ignoredProperties, sh:property, sh:datatype, sh:minCount, sh:maxCount, sh:minLength, sh:maxLength, sh:pattern, sh:in, sh:hasValue, sh:minInclusive, sh:maxInclusive, sh:node, sh:or (bare datatypes), sh:nodeKind (sh:IRI on @id-coerced terms)}`. The `sh:node` dependency graph over $\{S_0, \dots, S_m\}$ is **acyclic** (enforced via DFS before emission; cycles raise `UnsupportedConstraint`). In `decode` profile, non-object (`not sh:node`) properties with `sh:minCount >= 2` are rejected because dynamic `uniqueItems` cannot be enforced by finite-state/pushdown token maskers.
2. **Zero inference:** `pySHACL` executes with `inference="none"`.
3. **Canonical JSON-LD form (guaranteed by compiled schema):** No `null`, no `@id` or alias `id`, no nested `@context`, no JSON-LD 1.1 framing/graph/container keywords (`@reverse`, `@graph`, `@set`, `@list`, `@value`, `@included`, `@nest`, `@index`, `@json`, `@direction`, `@language`, `@import`), no nested arrays, and root `@context = "https://schema.org"`. Formally, on closed shape objects this is enforced by `additionalProperties: false`; on untyped nested objects (`_any_node`), it is enforced by:
   - `PLAIN_KEY_PATTERN = "^[A-Za-z][A-Za-z0-9_]*$"`
   - `propertyNames: {anyOf: [{const: "@type"}, {pattern: PLAIN_KEY_PATTERN}]}` (rejecting every other `@`-prefixed JSON-LD keyword recursively)
   - `_safe_type`: string or non-empty array of strings matching `PLAIN_KEY_PATTERN` and `not {enum: targeted}` (excluding every targeted class name, full IRI, and CURIE)
   - `SAFE_IRI_PATTERN = "^https?://[^\\s\"'<>]+$"` (excluding CURIEs and whitespace/delimiters on `@id`-coerced properties; note RFC 3986 normalization equivalences such as host case or default port remain distinct strings unless normalized prior to expansion)
   - Recursive definitions: `_any_single = {string, number, boolean, $ref:#/$defs/_any_node}`, `_any_value = _any_single ∪ array(items=_any_single, minItems=1, uniqueItems=true)`.
4. **Canonical JSON numeric serialization:** Under `rdflib` JSON-LD 1.1 expansion, Python `int` maps to `xsd:integer` and Python `float` maps to `xsd:double`. Because JSON Schema Draft 2020-12 `{"type": "integer"}` admits fractional/exponent forms (`1.0`, `1e2`) that `json.loads` decodes as `float` (`xsd:double`), soundness for bare `xsd:integer` additionally requires canonical lexical integer tokens (matching `^-?(0|[1-9][0-9]*)$`, no decimal point or exponent). `{"type": "number"}` is emitted only when `sh:or` admits both `xsd:integer` and `xsd:double`.
5. **Regex compatibility:** Every `sh:pattern` expression lies in the common regular-expression subset of XSD/XPath, Python `re` (note `\Z` vs `$` before trailing newline `\n`), and constrained-decoding engines (ECMA-262 / Rust `llguidance`, no backreferences or lookarounds).

## 3. Soundness Statement

> **Theorem (Context-Relative Soundness).** For every acyclic pair $(S, K)$ satisfying Hypotheses 1–5, every profile $p \in \{\text{check}, \text{decode}\}$, and every JSON document $y$ whose `xsd:integer`-typed fields use canonical lexical integer tokens:
> $$\text{if } y \models \mathrm{compile}_p(S, K, C_0), \text{ then } (r(y), \mathrm{rdf:type}, C_0) \in \mathrm{rdf}_K(y) \text{ and } \mathrm{rdf}_K(y) \models_{\text{pySHACL}} S.$$

Completeness (the converse) is explicitly **not** claimed: the schema conservatively rejects non-canonical valid JSON-LD serializations (e.g., `null` keys, explicit `@id`, multi-type arrays, or untyped nested nodes colliding with target classes).

## 4. Structural-Induction Proof Sketch

1. **Profile inclusion (`decode` ⊆ `check` modulo RDF set deduplication):** Every `decode` property rule is either identical to `check` or strictly more restrictive (untyped properties without `sh:node` narrowed to `string`), except that `uniqueItems: true` is omitted on non-object arrays with `sh:minCount <= 1` (and on `sh:node` arrays). Soundness is preserved directly by RDF set semantics (Step 5).
2. **No node merging and non-vacuous root typing:** Forbidding `@id` and all context aliases of `@id` guarantees that every JSON object expands to a fresh blank node (an acyclic RDF tree with zero cross-node merging). The required root field `"@type": {"const": C_0}` guarantees $(r(y), \mathrm{rdf:type}, C_0) \in \mathrm{rdf}_K(y)$.
3. **Target-class disjointness in `_any_node`:** By recursion on JSON tree depth, every untyped nested object satisfies `propertyNames` (no `@`-keyword other than `@type`), forbids `@id`/aliases, and constrains `@type` and all context aliases of `@type` via `_safe_type` (which rejects every targeted class in $\{C_0, \dots, C_m\}$). Hence no unconstrained sub-node can trigger any shape $S_i$ via `sh:targetClass`.
4. **Base cases (literals and IRIs):**
   - `sh:datatype`: checked against $K$'s `@type` coercions. Under Hypothesis 4, JSON-LD expansion yields a literal of the exact expected datatype; JSON Schema facets (`minLength`, `maxLength`, `pattern`, `minimum`, `maximum`, `enum`, `const`) entail the corresponding SHACL constraints.
   - `sh:nodeKind sh:IRI`: compiled only when $K$ coerces the key to `@id`, paired with `SAFE_IRI_PATTERN`. (Distinct RFC 3986-equivalent strings can still collapse to the same IRI, so `uniqueItems` alone does not guarantee cardinality $\ge 2$ on `@id`-coerced properties.)
5. **Inductive step (node shape $S_i$, well-founded by `sh:node` acyclicity in Hypothesis 1):**
   - `sh:closed true`: `additionalProperties: false` permits only keys matching declared `sh:path` predicates and `@type` (plus `@context` at root); no off-shape predicate appears in $\mathrm{rdf}_K(y)$.
   - `sh:minCount` / `sh:maxCount`: without `null`, empty objects, or nested arrays:
     - A scalar produces exactly $1$ triple.
     - A JSON array $[v_1, \dots, v_k]$ with $m \le k \le M$ produces $k'$ distinct RDF objects. For `sh:node` properties, every element creates a fresh blank node, so $k' = k \in [m, M]$ regardless of `uniqueItems`. For non-object properties with $m = \mathrm{sh:minCount} \le 1$, RDF set deduplication yields $1 \le k' \le k \le M$ whenever $k \ge 1$ (and $0 \le k' \le M$ when $m = 0$), satisfying both `sh:minCount` and `sh:maxCount` **without requiring `uniqueItems: true`**. Only non-object properties with $m \ge 2$ require `uniqueItems: true` (supported in `check`, rejected in `decode` — none exist in the four benchmark shapes).
   - `sh:node S_j`: by the induction hypothesis (well-founded on the acyclic `sh:node` DAG), every sub-object validated by `$defs[C_j]` satisfies $S_j$ with `@type = C_j`.

## 5. v1.0 vs. v1.1 Note and Conservative Approximations

- **v1.0 over-restriction (fixed in v1.1):** The frozen confirmatory `v1.0` run used an overly conservative rule (`if max_c == 1 or (profile == "decode" and min_c <= 1)`) that narrowed all `sh:minCount <= 1` multi-valued properties to single values in `decode` mode (`legacy_scalar_decode=True`), making 6,110/28,878 (21.16%) external reference triples unreachable on 1,484/2,282 (65.03%) entities. Lifting this unnecessary restriction in `v1.1` passes 40,000/40,000 differential tests against `pySHACL` with 0 soundness violations.
- Disallows all `null` values, `@id`/`id`, nested `@context`, and framing/graph/container keywords.
- Requires `@type` to be a single string at the root and on every nested node constrained by `sh:node`.
- Under `decode`, restricts properties lacking both `sh:datatype` and `sh:node` to `{"type": "string"}`.
- Extended shapes (`shapes/extended/*.ttl`) containing `sh:disjoint` or `sh:lessThanOrEquals` are explicitly excluded from compilation and reported in `build/fragment_report.json`.
