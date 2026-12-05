# Comparaison des moteurs de décodage contraint (`docs/decoding_backends.md`)

**Statut des mesures : exploratoire** (étape E05, 5 décembre 2026).  
Les 50 entités `Product` proviennent de la piste héritée `nano-sem-impl/data/wdc/wdc_val_100.jsonl` (la partition pilote `SemStream-Pairs` étant construite en E06), et les tests multi-classes utilisent les 8 premières charges utiles réelles en cache DataCite, Zenodo et Lever collectées en E03 (`data/raw/e03_freq/`).

## 1. Protocole de mesure

- **Matériel :** NVIDIA GeForce RTX 4050 Laptop GPU (`6 141 MiB` dédiés, `5 920 MiB` libres avant chargement), Windows 11, Python 3.11.9, `torch 2.8.0+cu126`, `transformers 4.57.6`, `bitsandbytes 0.49.2`.
- **Modèle :** `unsloth/Phi-4-mini-instruct-bnb-4bit` (`Phi3ForCausalLM`, vocabulaire `200 064`), décodage glouton (`do_sample=False`, `repetition_penalty=1.0` sur les essais principaux ; `1.05` pour le rejeu du prototype), `max_new_tokens=320`.
- **Invite partagée :** `ShapePromptBuilder` (`src/semstream/generate/prompts.py`), dérivée uniquement du fichier SHACL `.ttl` et de `shapes/examples/<forme>/valid_01.json`, strictement identique entre `FreeDecoder` et `ConstrainedDecoder`.
- **Moteurs évalués :**
  1. `free` (`FreeDecoder`, sans masque de jetons).
  2. `llguidance` `1.9.1` (`LLGuidanceBatchProcessor`, bitmask Rust appliqué sur logits GPU par décompression binaire PyTorch pure sans Triton, avec `JsonCompiler(whitespace_flexible=True)`).
  3. `lm_format_enforcer` `0.11.3` (`JsonSchemaParser` + `build_transformers_prefix_allowed_tokens_fn` sur CPU).
  4. `outlines` `1.3.3` / `outlines-core` `0.2.14` (`OutlinesCoreBackend` / `OutlinesCoreLogitsProcessor` ; `torch._dynamo` échoue sur `TritonMissing` sous Windows puis bascule en exécution PyTorch eager).
- **Sources des chiffres :**
  - Comparaison contrebalancée à chaud à `batch_size=16` (`n=48`, 3 lots complets de 16 en ordre alterné après échauffement, cache vidé entre essais) et audit VRAM `< 6 Go` : `build/e05_warm_vram.json` (`scripts/e05_verify_warm_and_vram.py`).
  - Passe initiale sur `n=50`, conformité multi-classes, déterminisme, invariance `B=1` vs `B=16` (`n=50`) et rejeu prototype (`n=32`) : `build/e05_benchmark.json` (`scripts/e05_benchmark_backends.py`).

## 2. Comparaison à chaud à taille de lot égale (`B = 16`, `n = 48`)

Critère de choix E05 : surcoût par jeton d'au plus **2×** le décodage libre à taille de lot égale, et **100 %** de conformité E02 pySHACL sur toute sortie complète.

| Moteur | Prep. tok. (s) | Prep. schéma (s) | Temps/pas (ms) | Ratio / libre (pas) | Temps/jeton (ms) | Ratio / libre (jeton) | Amorti/entité (ms) | Ratio / libre (entité) | Complètes | Tronquées | `check` JSON Schema | SHACL E02 (complètes) | F1 paires-valeurs | Pic VRAM (Go) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `free` | — | — | 187,69 | 1,000× | 22,01 | 1,000× | 2 862,3 | 1,000× | 47/48 | 1/48 | 21/48 | 21/47 | 0,5983 | 4,517 |
| **`llguidance` 1.9.1** | 2,118 | 0,0125 | **188,93** | **1,007×** | **19,54** | **0,888×** | **1 889,3** | **0,660×** | **48/48** | **0/48** | **48/48** | **48/48 (100 %)** | 0,6671 | **4,338** |
| `outlines` 1.3.3 | 1,114 | 1,8045 | 201,12 | 1,072× | 19,70 | 0,895× | 1 529,4 | 0,534× | 48/48 | 0/48 | 48/48 | 48/48 (100 %) | 0,6462 | 4,338 |
| `lm_format_enforcer` 0.11.3 | 5,340 | 0,0166 | 336,60 | 1,793× | 35,02 | 1,591× | 3 408,1 | 1,191× | 48/48 | 0/48 | 48/48 | 48/48 (100 %) | **0,6764** | 4,338 |

*Note méthodologique sur `build/e05_benchmark.json` (`n = 50`) :* lors de la première passe séquentielle sur 50 entités (`e05_benchmark.json`), le premier bras (`free`) avait subi un ralentissement transitoire d'état machine (`718,4 ms/pas` sur lots de 16), produisant des ratios artificiellement inférieurs à `0,5×`. La passe contrebalancée à chaud ci-dessus (`e05_warm_vram.json`, puissance GPU stable à `43,5–44,8 W`, température `61–68 °C`) rétablit une mesure de référence fiable (`free = 187,69 ms/pas`, cohérent avec les `210,94 ms/pas` de `pilot_speed_warm.json` sur une invite plus longue de 430 jetons). Sur la passe initiale `n = 50`, les trois moteurs contraints atteignent également **50/50** de conformité `check` et **50/50** de conformité pySHACL E02 (`0` troncature), contre **21/49** complètes conformes (`1` tronquée) pour `free`.

## 3. Choix du moteur retenu et compromis d'ordre des propriétés

### Moteur retenu par défaut : `llguidance` `1.9.1`

Les trois moteurs satisfont le seuil `<= 2×` sur l'invite compacte dérivée de la forme (`1,007×`, `1,072×`, `1,793×` par pas ; `0,888×`, `0,895×`, `1,591×` par jeton), avec **100 %** de conformité E02 et **0 %** de troncature. **`llguidance` `1.9.1`** est retenu comme moteur par défaut :

1. **Surcoût quasi nul à `B = 16` :** **`1,007×` par pas (+0,7 %)** contre `1,793×` pour `lm-format-enforcer` (qui approchait ou dépassait `2,0×` sur les invites plus longues de A2 : `1,968×` en moyenne, jusqu'à `2,189×` dans `pilot_speed_warm.json`). Comme le masque évite les propriétés parasites non autorisées (`96,71` jetons moyens contre `130,04` en libre), le temps amorti par entité tombe à **`1,889 s/entité`** (`0,660×` du libre).
2. **Compilation de schéma quasi instantanée :** `0,0125 s` par forme (contre `1,8045 s` pour `outlines`), sans dépendance Triton grâce à la décompression binaire vectorisée PyTorch dans `LLGuidanceBatchProcessor`.
3. **Fidélité supérieure à `outlines` :** `F1 = 0,6671` contre `0,6462` pour `outlines` (et `+6,88` points au-dessus du libre `0,5983`).

### Constat important : ordre fixe des propriétés (`llguidance`/`outlines`) vs ordre libre (`lm-format-enforcer`)

Le diagnostic du rejeu prototype (section 7) a révélé un mécanisme important pour l'étude :

- `llguidance` et `outlines` compilent un schéma JSON en grammaire/automate qui **impose l'ordre d'apparition des propriétés déclaré dans `properties`**, alors que `lm-format-enforcer` suit dynamiquement sur CPU l'ensemble des clés déjà émises et autorise **tout ordre de propriétés**.
- Initialement, `compile_shape` triait toutes les propriétés par ordre alphabétique (`aggregateRating`, `brand`, ..., `name`, `offers`), plaçant la propriété requise `name` en 14e position, et `llguidance` utilisait `whitespace_flexible=False`. Dès que Phi-4-mini émettait `"name"` en premier, 11 propriétés optionnelles antérieures étaient verrouillées, abaissant la F1 (`0,6238` sur l'invite compacte, `0,5447` et `28/32` complètes sur l'invite héritée).
- L'alignement purement dérivé de la forme dans `shacl2schema.py` (clés requises `sh:minCount >= 1` en tête, puis optionnelles triées, en miroir exact de `ShapePromptBuilder`) combiné à `JsonCompiler(whitespace_flexible=True)` a immédiatement relevé `llguidance` à **`0,6671`** sur l'invite dérivée de la forme (`+4,33` points, à `0,93` point de `lm-format-enforcer` à `0,6764`) et à **`0,7580`** (`31/32` complètes, `31/31` SHACL) sur le rejeu hérité.
- **Implication scientifique :** les deux moteurs (`llguidance` et `lm_format_enforcer`) restent disponibles dans `ConstrainedDecoder(backend_name=...)`. Pour l'étude principale, `llguidance` est choisi pour sa vitesse (`1,007×`) et sa compatibilité avec `ShapePromptBuilder` ; l'écart résiduel dû à l'ordre fixe des clés optionnelles est documenté et pourra être vérifié par sensibilité ponctuelle si nécessaire.

## 4. Conformité multi-classes sur les quatre formes (`llguidance`)

Extrait de `build/e05_benchmark.json` (partie 2) et `build/e05_warm_vram.json` (partie C) :

| Forme | Source | `n` | Prep. schéma (s) | Complètes | Tronquées | `check` JSON Schema | SHACL E02 (complètes) |
|---|---|---:|---:|---:|---:|---:|---:|
| `product` | WDC (`wdc_val_100`) | 50 | 0,0134 | 50/50 | 0 | 50/50 | **50/50 (100 %)** |
| `product` (passe chaude) | WDC (`wdc_val_100`) | 48 | 0,0125 | 48/48 | 0 | 48/48 | **48/48 (100 %)** |
| `dataset` | DataCite (réel) | 8 | 0,0128 | 8/8 | 0 | 8/8 | **8/8 (100 %)** |
| `scholarly_article` | Zenodo (réel) | 8 | 0,0116 | 8/8 | 0 | 8/8 | **8/8 (100 %)** |
| `job_posting` | Lever (réel) | 8 | 0,0110 | 8/8 | 0 | 8/8 | **8/8 (100 %)** |

**Zéro défaut de conformité** sur l'ensemble des sorties complètes du décodeur contraint sur les quatre classes.

## 5. Déterminisme (deux exécutions identiques)

Extrait de `build/e05_benchmark.json` (partie 3, `n = 16`, `batch_size = 16`) :

- `FreeDecoder` :
  - Exécution 1 : `4f8782173921bf86d3e08ef712cdbc6f5b1a70d6f9de82b18256416eaad2ade9`
  - Exécution 2 : `4f8782173921bf86d3e08ef712cdbc6f5b1a70d6f9de82b18256416eaad2ade9` → **identiques (`True`)**.
- `ConstrainedDecoder("llguidance")` :
  - Exécution 1 : `1b3a594f3e1210aa3bef1e98943530510c0dcf16a0654e813905fde9cf40b186`
  - Exécution 2 : `1b3a594f3e1210aa3bef1e98943530510c0dcf16a0654e813905fde9cf40b186` → **identiques (`True`)**.

## 6. Invariance à la taille de lot (`B = 1` vs `B = 16`, `n = 50`)

Extrait de `build/e05_benchmark.json` (partie 4, `n = 50`) :

| Décodeur | Corresp. texte exactes (`B=1` vs `B=16`) | Corresp. JSON exactes | SHACL E02 (`B=1` / `B=16`) | F1 (`B=1` / `B=16`) | Temps/jeton à `B=1` (ms) |
|---|---:|---:|---:|---:|---:|
| `FreeDecoder` | 39/50 | 44/50 | 20 / 21 | 0,6081 / 0,5955 | 86,93 |
| `ConstrainedDecoder("llguidance")` | 43/50 | 43/50 | 50 / 50 | 0,6268 / 0,6238 | 82,58 (`0,950×`) |

**Constat et décision opérationnelle (E05 point 7) :** l'invariance stricte jeton par jeton à la taille de lot **n'est pas vérifiée** (`43/50` objets JSON identiques pour `llguidance`, `44/50` pour `free`), en raison des différences d'arrondi virgule flottante entre GEMM/SDPA à lot 1 et lot 16 avec bourrage à gauche. En conséquence :
1. **`batch_size` doit être figé dans la configuration de l'étude** et maintenu identique entre les bras comparés.
2. **Conséquence pour E11 (bras gelés A0 et A1) :** réordonner des sorties calculées dans un autre regroupement par lot introduirait une divergence résiduelle sur ~12–14 % des entités. Grâce à `llguidance` (`1,007×`), recalculer A0 et A1 par graine ou fixer un regroupement canonique explicite devient un choix transparent à trancher avant E11.

## 7. Rejeu du pilote prototype (`n = 32`, `B = 16`, invite héritée `lov_rag`)

Comparaison avec `suite_nanosem/prototypes/out/pilot_batched_n32_t320_b16.json` (`n = 32`, `B = 16`, `max_new_tokens = 320`, `repetition_penalty = 1.05`) :

| Bras | Source | Complètes (`parse_ok`) | Conformes SHACL | Corresp. exactes | F1 paires-valeurs |
|---|---|---:|---:|---:|---:|
| `free` (prototype archivé) | `pilot_batched_n32_t320_b16.json` | 31/32 | 24/31 (ancien validateur) | 5 | 0,8110 |
| `free` (rejeu E05 `LoadedSLM`) | `build/e05_benchmark.json` | **31/32** | **24/31** (validateur E02) | **5** | **0,8110** |
| `lm_format_enforcer` (prototype archivé) | `pilot_batched_n32_t320_b16.json` | 31/32 | 31/31 (ancien validateur) | 11 | 0,8524 |
| `lm_format_enforcer` (rejeu E05) | `build/e05_benchmark.json` | **31/32** | **31/31** (validateur E02) | **11** | **0,8524** |
| `llguidance` (v1 alpha, `whitespace=False`) | `build/e05_benchmark.json` | 28/32 | 28/28 (validateur E02) | 0 | 0,5447 |
| `llguidance` (v2 req-first, `whitespace=True`) | `build/e05_warm_vram.json` | **31/32** | **31/31** (validateur E02) | 6 | 0,7580 |

Les deux bras du prototype (`free` et `lm_format_enforcer`) sont reproduits **exactement au dix-millième près** sur le validateur E02.

## 8. Enveloppe VRAM `< 6 Go` sur les quatre formes

Extrait de `build/e05_warm_vram.json` (partie C, `llguidance`, `max_input_tokens = 1024`) :

| Forme | Config (`B`, `max_in_len`) | Jetons prompt / lot | SHACL E02 | Pic VRAM allouée (Go) | `nvidia-smi` post-lot (MiB) | `< 6 Go` | Temps total `n=8` (s) |
|---|---|---:|---:|---:|---:|:---:|---:|
| `product` | `B=16`, `L=380` | 6 080 | 48/48 | 4,338 | 4 449 | **Oui** | — (`1,89 s/ent.`) |
| `dataset` | `B=8`, `L=1024` | 8 192 | 8/8 | **6,549** | 3 259 | **Non** (pagination WDDM) | 270,645 |
| `dataset` | `B=4`, `L=1024` | 4 096 | 8/8 | **4,726** | 4 655 | **Oui** | **71,177** (`3,8×` plus rapide) |
| `scholarly_article` | `B=8`, `L=908` | 7 264 | 8/8 | **4,616** | 3 259 | **Oui** | 134,317 |
| `scholarly_article` | `B=4`, `L=908` | 3 632 | 8/8 | **3,781** | 3 875 | **Oui** | 232,692 |
| `job_posting` | `B=8`, `L=1024` | 8 192 | — | > 6,0 (interrompu à 512 s) | — | **Non** (pagination WDDM) | — |
| `job_posting` | `B=4`, `L=1024` | 4 096 | 8/8 | **4,726** | 4 655 | **Oui** | 227,876 |

**Enseignement direct pour E06 (`payload_view.py`) :** sur RTX 4050 6 Go, la limite VRAM stricte se situe autour de **`7 300–7 500` jetons d'entrée par lot** (`B × max_in_len`). Au-delà (`8 × 1024 = 8 192`), Windows WDDM pagine en RAM système et multiplie la latence par ~4×. En E06, la vue de charge utile devra viser des invites complètes sous `~450–512` jetons (pour tourner à `B = 16` sous 5 Go) ou `~768` jetons (pour `B = 8` sous 5 Go), afin que tous les flux restent strictement sous `6,0 Go` sans pagination.
