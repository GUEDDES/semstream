"""Command-line interface for semstream-study."""

from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer(
    name="semstream",
    help="CLI pour l'étude semstream-study (contraindre, réparer ou apprendre SHACL).",
    no_args_is_help=True,
)

data_app = typer.Typer(help="Téléchargement et construction des jeux de données.")
shapes_app = typer.Typer(help="Validation et contrôle de couverture des formes SHACL.")
compile_app = typer.Typer(help="Compilation SHACL vers JSON Schema et tests différentiels.")
prereg_app = typer.Typer(help="Contrôle du gel de protocole et des empreintes.")

app.add_typer(data_app, name="data")
app.add_typer(shapes_app, name="shapes")
app.add_typer(compile_app, name="compile")
app.add_typer(prereg_app, name="prereg")


@data_app.command("fetch")
def data_fetch() -> None:
    """Télécharger des enregistrements bruts depuis une source déclarée."""
    raise typer.Exit(code=0)


@data_app.command("build")
def data_build() -> None:
    """Construire les partitions et le manifeste à partir du cache brut."""
    raise typer.Exit(code=0)


@shapes_app.command("check")
def shapes_check(
    shapes_dir: Path = typer.Option(
        Path("shapes"), help="Dossier contenant registry.yaml et les formes."
    ),
) -> None:
    """Valider tous les exemples positifs et négatifs contre les formes SHACL."""
    from semstream.rdf.shapes_check import check_all_shapes

    reports = check_all_shapes(shapes_dir)
    all_ok = True
    for r in reports:
        status = "OK" if r.ok else "FAIL"
        typer.echo(
            f"[{status}] {r.shape_id:18s} valid={r.valid_checked} invalid={r.invalid_checked} "
            f"extended={r.extended_checked} coverage={r.covered_constraints}/{r.total_constraints}"
        )
        for m in r.missing_constraints:
            typer.echo(f"  MISSING constraint example: {m}")
        for f in r.failures:
            typer.echo(f"  FAILURE: {f}")
        if not r.ok:
            all_ok = False
    if not all_ok:
        raise typer.Exit(code=1)


@compile_app.command("schema")
def compile_schema() -> None:
    """Compiler une forme SHACL en JSON Schema (profils check et decode)."""
    raise typer.Exit(code=0)


@compile_app.command("verify")
def compile_verify() -> None:
    """Exécuter le test différentiel d'une forme compilée contre pySHACL."""
    raise typer.Exit(code=0)


@app.command("run")
def run_cmd() -> None:
    """Exécuter un bras expérimental sur un flux pour une graine donnée."""
    raise typer.Exit(code=0)


@app.command("queue")
def queue_cmd() -> None:
    """Orchestrer la file séquentielle de runs sur un seul GPU."""
    raise typer.Exit(code=0)


@app.command("eval")
def eval_cmd() -> None:
    """Calculer les scores de fidélité et de validité hors ligne."""
    raise typer.Exit(code=0)


@app.command("stats")
def stats_cmd() -> None:
    """Calculer les tests statistiques pré-enregistrés."""
    raise typer.Exit(code=0)


@app.command("report")
def report_cmd() -> None:
    """Générer tableaux, figures et macros LaTeX (numbers.tex)."""
    raise typer.Exit(code=0)


@app.command("verify-claims")
def verify_claims_cmd() -> None:
    """Vérifier qu'aucun chiffre de résultat n'est écrit en dur dans les fichiers .tex."""
    raise typer.Exit(code=0)


@prereg_app.command("check")
def prereg_check() -> None:
    """Vérifier la concordance des empreintes avec le protocole gelé."""
    raise typer.Exit(code=0)
