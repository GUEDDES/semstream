# Guide d'annotation humaine — `SemStream-Pairs` (brouillon à valider par les auteurs)

**Statut :** brouillon initial généré à l'étape E16 (`semstream-study`), à relire et figer par les auteurs avant le début de la double annotation indépendante (décision **B5**).

## 1. Objectif

Vérifier indépendamment, par **deux annotateurs**, la fidélité factuelle de la référence JSON-LD normalisée issue des fournisseurs sur un échantillon stratifié de **100 entités** (`20` par source) tirées de la partition de validation et du flux confirmatoire (sans aucune sortie de modèle). Cet audit de validité de construit permet :
1. de mesurer le **taux d'erreur intrinsèque** de la référence publiée par les fournisseurs (avec intervalle de confiance Wilson 95 %) et l'accord inter-annotateurs ($\kappa$ de Cohen, $\alpha$ de Krippendorff) ;
2. de constituer la référence vérifiée `gold_human.jsonl` (`provenance = "human"`, `audited = true`) servant d'**analyse de sensibilité humaine** confirmant le classement et les écarts entre bras observés sur le critère confirmatoire principal (`provider_gold`, $n = 2\,282$ entités externes).

## 2. Format d'une feuille d'annotation

Chaque annotateur reçoit sa propre feuille (`sheet_<annotateur>.jsonl` et `.csv`) contenant, pour chaque entité :
- `entity_id`, `source`, `target_class`, `shape_id` ;
- `payload` : la charge utile JSON **après vue de charge utile** (celle exactement fournie aux modèles) ;
- `provider_gold_jsonld` : le JSON-LD Schema.org du fournisseur après normalisation sur la forme ;
- `pairs` : la liste des couples `(path, value)` extraits de `provider_gold_jsonld` ;
- `missing_pairs` : liste vide destinée à recevoir les couples dérivables de `payload` qui manquent dans la référence du fournisseur.

## 3. Étiquettes autorisées pour chaque couple `(path, value)`

Pour chaque couple de `pairs`, l'annotateur choisit **exactement une** étiquette parmi trois :

1. **`correct`** :
   - La valeur correspond fidèlement à une information présente dans `payload` (directement ou par une transformation déterministe autorisée : lecture d'un nombre, conversion de devise par symbole/code ISO, extraction d'une date ISO depuis un horodatage ISO-8601 ou Unix en millisecondes, réordonnancement `Nom, Prénom` ↔ `Prénom Nom`, résolution DOI `10.xxxx/...` ↔ `https://doi.org/10.xxxx/...`, URL canonique Hugging Face ou nom d'organisation présent dans l'URL hébergée) ; **ET**
   - la propriété Schema.org `path` est sémantiquement appropriée pour cette valeur dans la classe cible (`Product`, `Dataset`, `ScholarlyArticle`, `JobPosting`).
2. **`incorrect`** :
   - La valeur contredit `payload` (ex. mauvais prix, mauvaise devise, mauvaise date, mauvais auteur), **OU**
   - elle est affectée à une mauvaise propriété Schema.org (ex. `sku` placé dans `brand`, nom d'éditeur placé dans `author`).
3. **`not_derivable`** :
   - La valeur est absente de `payload` et ne peut pas en être déduite par une transformation déterministe (ex. texte générique généré par la plateforme, URL de logo externe non présente dans `payload`, métadonnée tronquée qui n'apparaît plus dans la vue de charge utile).

## 4. Couples manquants (`missing_pairs`)

Si `payload` contient clairement une information qui correspond à une propriété autorisée de la forme `shape_id` (voir `shapes/<shape_id>.ttl`) mais que le fournisseur l'a omise dans `provider_gold_jsonld`, l'annotateur ajoute un objet `{"path": "<chemin>", "value": "<valeur>"}` dans `missing_pairs` :
- utiliser les mêmes règles de troncature que la vue de charge utile (chaînes ≤ 220 caractères, dates au format `YYYY-MM-DD`, devises en 3 lettres majuscules ISO-4217) ;
- ne jamais ajouter une propriété hors de la forme fermée `shape_id` ;
- ne jamais inventer ni compléter une valeur par connaissance extérieure.

## 5. Règles d'indépendance et d'arbitrage

1. Les deux annotateurs travaillent **indépendamment**, sans consulter les étiquettes de l'autre ni aucune sortie de modèle.
2. Une phase de calibrage sur **20 entités pilotes** (hors des 100 entités finales) permet d'aligner l'interprétation du guide avant de démarrer les 100 entités.
3. L'accord inter-annotateurs est calculé automatiquement sur l'ensemble des couples étiquetés par `semstream.annotate.agreement` (**$\alpha$ de Krippendorff nominal** et **$\kappa$ de Cohen**).
4. Tout désaccord est arbitré explicitement dans un fichier de résolutions daté (`semstream.annotate.adjudicate`) pour produire `annotation/adjudicated/gold_human.jsonl`. Aucun désaccord ne peut être ignoré silencieusement.
