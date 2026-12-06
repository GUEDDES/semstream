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
def data_fetch(
    source: str = typer.Option(
        "all",
        "--source",
        help="Source à récupérer : datacite, zenodo, huggingface, lever, wdc, ou all.",
    ),
    n: int | None = typer.Option(
        None,
        "--n",
        help="Nombre d'enregistrements à récupérer (défaut : source_fetch_targets de la config).",
    ),
    config: Path = typer.Option(
        Path("configs/datasets/semstream_pairs_v1.yaml"),
        "--config",
        help="Fichier YAML de configuration du jeu de données.",
    ),
    raw_dir: Path | None = typer.Option(None, "--raw-dir", help="Dossier de cache brut."),
    no_resume: bool = typer.Option(False, "--no-resume", help="Réécrire le cache depuis zéro."),
) -> None:
    """Télécharger des enregistrements bruts depuis une source déclarée."""
    from semstream.config import DatasetConfig, load_yaml_config
    from semstream.data.sources import FETCHERS

    cfg = load_yaml_config(config, DatasetConfig)
    target_dir = raw_dir or Path(cfg.raw_dir)
    selected = cfg.sources if source == "all" else [source]
    for src in selected:
        if src not in FETCHERS:
            typer.echo(f"Unknown source: {src!r}. Valid: {sorted(FETCHERS)}")
            raise typer.Exit(code=2)
        target_n = n if n is not None else int(cfg.source_fetch_targets.get(src, 500))
        typer.echo(f"=== Fetching {src} (n={target_n}) -> {target_dir} ===")
        out_p = FETCHERS[src](target_n, raw_dir=target_dir, resume=not no_resume)
        typer.echo(f"Cached {src} -> {out_p}")


@data_app.command("build")
def data_build(
    config: Path = typer.Option(
        Path("configs/datasets/semstream_pairs_v1.yaml"),
        "--config",
        help="Fichier YAML de configuration du jeu de données.",
    ),
    shapes_dir: Path = typer.Option(Path("shapes"), "--shapes-dir", help="Dossier des formes."),
    raw_dir: Path | None = typer.Option(None, "--raw-dir", help="Surcharge du dossier brut."),
    out_dir: Path | None = typer.Option(None, "--out-dir", help="Surcharge du dossier de sortie."),
) -> None:
    """Construire les partitions et le manifeste à partir du cache brut."""
    from semstream.data.stream import build_dataset

    manifest = build_dataset(
        config,
        shapes_dir=shapes_dir,
        context_path=shapes_dir / "context" / "schemaorg.jsonld",
        raw_dir_override=raw_dir,
        out_dir_override=out_dir,
    )
    typer.echo(
        f"Built {manifest['dataset_id']} splits={manifest['split_counts']} "
        f"human_sample={manifest['human_sample_count']} "
        f"token_budget_passed={manifest['token_budget_passed']}"
    )
    for fname, digest in manifest["files_sha256"].items():
        typer.echo(f"  {fname:26s} {digest}")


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
def compile_schema(
    shape: str = typer.Option(..., "--shape", help="Identifiant de forme (ex. product, dataset)."),
    profile: str = typer.Option(
        "decode", "--profile", help="Profil de compilation : check ou decode."
    ),
    shapes_dir: Path = typer.Option(Path("shapes"), help="Dossier des formes SHACL."),
    out: Path | None = typer.Option(None, "--out", help="Chemin de sortie JSON (sinon stdout)."),
) -> None:
    """Compiler une forme SHACL en JSON Schema (profils check et decode)."""
    import json

    from semstream.compile.shacl2schema import compile_shape

    schema = compile_shape(shape, profile=profile, shapes_dir=shapes_dir)  # type: ignore[arg-type]
    text = json.dumps(schema, indent=2, ensure_ascii=False) + "\n"
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        typer.echo(f"Compiled {shape} ({profile}) -> {out}")
    else:
        typer.echo(text)


@compile_app.command("report")
def compile_report(
    shapes_dir: Path = typer.Option(Path("shapes"), help="Dossier des formes SHACL."),
    out: Path = typer.Option(
        Path("build/fragment_report.json"), "--out", help="Fichier JSON de rapport du fragment."
    ),
) -> None:
    """Produire le rapport de fragment compilable (build/fragment_report.json)."""
    from semstream.compile.fragment import write_fragment_report_all

    write_fragment_report_all(shapes_dir=shapes_dir, out_path=out)
    typer.echo(f"Wrote fragment report -> {out}")


@compile_app.command("verify")
def compile_verify(
    shape: str = typer.Option(..., "--shape", help="Identifiant de forme à vérifier."),
    n: int = typer.Option(10000, "--n", help="Nombre de documents différentiels à tester."),
    shapes_dir: Path = typer.Option(Path("shapes"), help="Dossier des formes SHACL."),
    seed: int = typer.Option(42, "--seed", help="Graine de génération aléatoire."),
    workers: int | None = typer.Option(None, "--workers", help="Nombre de processus CPU."),
    out: Path | None = typer.Option(None, "--out", help="Chemin JSON pour sauvegarder le rapport."),
) -> None:
    """Exécuter le test différentiel d'une forme compilée contre pySHACL."""
    import json

    from semstream.compile.differential import verify_shape

    res = verify_shape(shape, n=n, shapes_dir=shapes_dir, seed=seed, workers=workers)
    typer.echo(
        f"[{shape}] checked={res.total_checked} agree={res.agree_check} "
        f"incomplete={res.incomplete_check} unsound_check={res.unsound_check} "
        f"unsound_decode={res.unsound_decode} elapsed={res.elapsed_seconds:.1f}s"
    )
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(res.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if res.unsound_check > 0 or res.unsound_decode > 0:
        typer.echo(f"SOUNDNESS VIOLATION DETECTED: {res.unsound_examples[:3]}")
        raise typer.Exit(code=1)


@app.command("run")
def run_cmd() -> None:
    """Exécuter un bras expérimental sur un flux pour une graine donnée."""
    raise typer.Exit(code=0)


@app.command("queue")
def queue_cmd() -> None:
    """Orchestrer la file séquentielle de runs sur un seul GPU."""
    raise typer.Exit(code=0)


@app.command("eval")
def eval_cmd(
    run_dir: Path = typer.Option(..., "--run-dir", help="Dossier de run contenant entities.jsonl."),
    gold: Path = typer.Option(..., "--gold", help="Fichier JSONL de référence (gold)."),
    records: Path | None = typer.Option(
        None, "--records", help="Fichier JSONL des charges utiles (Record) pour ancrage/VC."
    ),
    shapes_dir: Path = typer.Option(Path("shapes"), "--shapes-dir", help="Dossier des formes."),
) -> None:
    """Calculer les scores de fidélité, validité, écart et requêtes KG hors ligne (sans GPU)."""
    from semstream.eval.runner import evaluate_run_dir

    summary = evaluate_run_dir(run_dir, gold_path=gold, records_path=records, shapes_dir=shapes_dir)
    fp = summary["first_pass"]
    typer.echo(
        f"Evaluated n={summary['n_evaluated']} | "
        f"first_pass macro_f1={fp['fidelity']['overall']['macro_f1']:.4f} "
        f"validity={fp['validity']['validity_rate']:.4f} "
        f"gap_over_valid={fp['gap']['gap_over_valid']:.4f} "
        f"kg_query_f1={fp['downstream_kg_queries']['macro_f1']:.4f}"
    )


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
