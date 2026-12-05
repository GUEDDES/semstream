# `semstream-study`

Code et protocole de l'étude *Valid Is Not Faithful: Constraining, Repairing, or Learning SHACL Conformance in Small Language Models that Annotate API Streams*.

## Installation

```powershell
uv sync --all-extras
```

Sur CPU uniquement (intégration continue) :

```powershell
uv sync --extra dev --extra stats
```

## Vérifications rapides

```powershell
uv run ruff check .
uv run pytest -m "not gpu" -q
uv run semstream --help
```

## Journal d'implémentation

Voir `docs/journal.md`.
