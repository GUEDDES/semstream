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
annotate_app = typer.Typer(help="Accord inter-annotateurs et adjudication humaine (E16).")

app.add_typer(data_app, name="data")
app.add_typer(shapes_app, name="shapes")
app.add_typer(compile_app, name="compile")
app.add_typer(prereg_app, name="prereg")
app.add_typer(annotate_app, name="annotate")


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
def run_cmd(
    study: Path = typer.Option(..., "--study", help="Fichier YAML d'étude (pilot / confirmatory)."),
    arm: str = typer.Option(..., "--arm", help="Identifiant du bras (A0..A6, A2G, BMAP, BRULES)."),
    model: str = typer.Option(..., "--model", help="Identifiant du modèle (ex. phi4-mini)."),
    seed: int = typer.Option(11, "--seed", help="Graine de réplication."),
    configs_dir: Path = typer.Option(Path("configs"), "--configs-dir", help="Dossier configs."),
    dataset_dir: Path = typer.Option(
        Path("data/built/semstream_pairs_v1"), "--dataset-dir", help="Dossier du jeu construit."
    ),
    split: str = typer.Option("stream", "--split", help="Partition à exécuter (stream ou pilot)."),
    results_root: Path = typer.Option(Path("results"), "--results-root", help="Racine résultats."),
) -> None:
    """Exécuter un bras expérimental sur un flux pour une graine donnée."""
    from semstream.config import ArmConfig, ModelConfig, StudyConfig, load_yaml_config
    from semstream.runner.stream_runner import run_stream

    study_cfg = load_yaml_config(study, StudyConfig)
    arm_cfg = load_yaml_config(configs_dir / "arms" / f"{arm.lower()}.yaml", ArmConfig)
    model_cfg = load_yaml_config(configs_dir / "models" / f"{model}.yaml", ModelConfig)
    out_dir = (
        results_root / study_cfg.study_id / model_cfg.model_id / arm_cfg.arm_id / f"seed_{seed}"
    )
    res = run_stream(
        study_cfg,
        arm_cfg,
        model_cfg,
        seed,
        out_dir,
        dataset_dir=dataset_dir,
        split=split,
    )
    typer.echo(f"Run finished: {res}")


@app.command("queue")
def queue_cmd(
    study: Path = typer.Option(..., "--study", help="Fichier YAML d'étude."),
    configs_dir: Path = typer.Option(Path("configs"), "--configs-dir", help="Dossier configs."),
    results_root: Path = typer.Option(Path("results"), "--results-root", help="Racine résultats."),
    dataset_dir: Path = typer.Option(
        Path("data/built/semstream_pairs_v1"), "--dataset-dir", help="Dossier du jeu construit."
    ),
    split: str = typer.Option("stream", "--split", help="Partition (stream ou pilot)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Afficher la file sans exécuter."),
    only_arm: list[str] = typer.Option(
        [], "--only-arm", help="Exécuter uniquement ces bras (répétable, ex. --only-arm A3)."
    ),
    exclude_arm: list[str] = typer.Option(
        [], "--exclude-arm", help="Exclure temporairement certains bras (ex. --exclude-arm A3)."
    ),
) -> None:
    """Orchestrer la file séquentielle de runs sur un seul GPU."""
    from semstream.runner.queue import execute_queue

    rows = execute_queue(
        study,
        configs_dir=configs_dir,
        results_root=results_root,
        dataset_dir=dataset_dir,
        split=split,
        dry_run=dry_run,
        only_arms=only_arm or None,
        exclude_arms=exclude_arm or None,
    )
    if dry_run:
        typer.echo(f"Planned {len(rows)} sequential GPU runs for {study}:")
        for r in rows:
            tag = "DONE" if r["done"] else "PENDING"
            typer.echo(
                f"  [{r['index']:3d}] {r['model_id']:14s} {r['arm_id']:6s} "
                f"seed={r['seed']:2d} [{tag}] -> {r['out_dir']}"
            )
    else:
        typer.echo(f"Queue completed ({len(rows)} jobs).")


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
def stats_cmd(
    v3_scores: Path | None = typer.Option(
        None, "--v3-regression", help="Vérifier la régression sur per_entity_scores.jsonl archivé."
    ),
) -> None:
    """Calculer les tests statistiques pré-enregistrés ou la régression archivée v3."""
    import json

    from semstream.stats.did import archived_v3_regression_check

    if v3_scores is not None:
        res = archived_v3_regression_check(v3_scores)
        typer.echo(json.dumps(res, indent=2))
        return
    typer.echo("Pass --v3-regression <path> or invoke `semstream report` for study aggregates.")


@app.command("report")
def report_cmd(
    study: Path = typer.Option(..., "--study", help="Fichier YAML d'étude."),
    results_dir: Path = typer.Option(Path("results"), "--results-dir", help="Racine résultats."),
    out: Path = typer.Option(Path("paper/generated"), "--out", help="Dossier de sortie LaTeX."),
    configs_dir: Path = typer.Option(Path("configs"), "--configs-dir", help="Dossier configs."),
    dataset_dir: Path = typer.Option(
        Path("data/built/semstream_pairs_v1"), "--dataset-dir", help="Dossier du jeu construit."
    ),
    fragment_report: Path = typer.Option(
        Path("build/fragment_report.json"), "--fragment-report", help="Rapport E04."
    ),
    pilot_signals: Path | None = typer.Option(
        Path("results/pilot/signals_vs_fidelity.json"), "--pilot-signals", help="Rapport E08."
    ),
    pilot_repair: Path | None = typer.Option(
        Path("results/pilot/repair_comparison.json"), "--pilot-repair", help="Rapport E09."
    ),
) -> None:
    """Générer tableaux, figures et macros LaTeX (numbers.tex)."""
    from semstream.report.tables import build_full_report

    summary = build_full_report(
        study_config_path=study,
        results_dir=results_dir,
        out_dir=out,
        configs_dir=configs_dir,
        dataset_dir=dataset_dir,
        fragment_report_path=fragment_report,
        pilot_signals_path=pilot_signals,
        pilot_repair_path=pilot_repair,
    )
    typer.echo(
        f"Generated report for {summary['study_id']} (exploratory={summary['exploratory']}): "
        f"{summary['n_arms']} arms, {summary['n_macros']} macros -> {summary['numbers_tex']}"
    )


@app.command("verify-claims")
def verify_claims_cmd(
    paper_dir: Path = typer.Argument(
        Path("paper"), help="Dossier contenant les .tex du manuscrit."
    ),
) -> None:
    """Vérifier qu'aucun chiffre de résultat n'est écrit en dur dans les fichiers .tex."""
    from semstream.report.verify_claims import verify_paper_claims

    violations = verify_paper_claims(paper_dir)
    if violations:
        typer.echo(f"FAILED: {len(violations)} claim verification violation(s):")
        for v in violations:
            typer.echo(f"  {v.file}:{v.line_no} -> {v.reason} | {v.snippet}")
        raise typer.Exit(code=1)
    typer.echo(f"OK: 0 hardcoded result numbers or undefined macros in {paper_dir}")


@prereg_app.command("build")
def prereg_build(
    repo_root: Path = typer.Option(Path("."), "--repo-root", help="Racine du dépôt."),
) -> None:
    """Générer prereg/protocol.md et prereg/lock.json depuis configs/prereg/hypotheses.yaml."""
    from semstream.prereg.protocol import build_protocol

    lock = build_protocol(repo_root=repo_root)
    typer.echo(
        f"Built protocol {lock['protocol_version']} covering "
        f"{len(lock['files_sha256'])} frozen files -> prereg/protocol.md"
    )


@prereg_app.command("check")
def prereg_check(
    repo_root: Path = typer.Option(Path("."), "--repo-root", help="Racine du dépôt."),
    allow_dirty: bool = typer.Option(False, "--allow-dirty", help="Ignorer l'état git (test)."),
) -> None:
    """Vérifier la concordance des empreintes avec le protocole gelé."""
    from semstream.prereg.protocol import check_protocol

    ok, errs = check_protocol(repo_root=repo_root, require_clean_git=not allow_dirty)
    if not ok:
        typer.echo("PREREG CHECK FAILED:")
        for e in errs:
            typer.echo(f"  - {e}")
        raise typer.Exit(code=1)
    typer.echo("PREREG CHECK OK: all frozen configuration hashes match protocol lock.")


@annotate_app.command("agreement")
def annotate_agreement(
    sheet_a: Path = typer.Option(..., "--sheet-a", help="Feuille JSONL complétée annotateur 1."),
    sheet_b: Path = typer.Option(..., "--sheet-b", help="Feuille JSONL complétée annotateur 2."),
    out: Path | None = typer.Option(
        None, "--out", help="Chemin JSON optionnel pour sauvegarder le rapport + désaccords."
    ),
) -> None:
    """Calculer kappa de Cohen, alpha de Krippendorff et lister les désaccords."""
    import json

    from semstream.annotate.agreement import sheet_agreement
    from semstream.io.jsonl import read_jsonl

    res = sheet_agreement(read_jsonl(sheet_a), read_jsonl(sheet_b))
    typer.echo(
        f"Entities={res['entities_compared']} Pairs={res['pairs_compared']} "
        f"Exact={res['exact_agreement']:.4f} "
        f"Cohen_kappa={res['cohens_kappa']:.4f} "
        f"Krippendorff_alpha={res['krippendorff_alpha']:.4f} "
        f"Disagreements={res['disagreement_count']}"
    )
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        typer.echo(f"Wrote agreement report -> {out}")


@annotate_app.command("adjudicate")
def annotate_adjudicate(
    sheet_a: Path = typer.Option(..., "--sheet-a", help="Feuille JSONL complétée annotateur 1."),
    sheet_b: Path = typer.Option(..., "--sheet-b", help="Feuille JSONL complétée annotateur 2."),
    resolutions: Path | None = typer.Option(
        None,
        "--resolutions",
        help="JSON optionnel listant les arbitrages [{'entity_id','path','value','final_label'}].",
    ),
    out_log: Path = typer.Option(
        Path("data/built/semstream_pairs_v1/adjudication_log.jsonl"),
        "--out-log",
        help="Journal JSONL complet d'adjudication.",
    ),
    out_gold: Path = typer.Option(
        Path("data/built/semstream_pairs_v1/gold_human.jsonl"),
        "--out-gold",
        help="Fichier de sortie gold_human.jsonl (provenance='human', audited=True).",
    ),
) -> None:
    """Adjuger deux feuilles indépendantes et produire gold_human.jsonl."""
    import json

    from semstream.annotate.adjudicate import adjudicate
    from semstream.io.jsonl import read_jsonl

    res_map: dict[tuple[str, str, str], str] = {}
    if resolutions is not None and resolutions.exists():
        raw_res = json.loads(resolutions.read_text(encoding="utf-8"))
        items = raw_res.get("resolutions", raw_res) if isinstance(raw_res, dict) else raw_res
        for it in items:
            lbl = str(it.get("final_label") or "").strip()
            if lbl:
                res_map[(str(it["entity_id"]), str(it["path"]), str(it["value"]))] = lbl

    summary = adjudicate(
        read_jsonl(sheet_a),
        read_jsonl(sheet_b),
        res_map,
        out_adjudication_path=out_log,
        out_gold_human_path=out_gold,
    )
    typer.echo(json.dumps(summary, indent=2, ensure_ascii=False))
