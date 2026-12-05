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
