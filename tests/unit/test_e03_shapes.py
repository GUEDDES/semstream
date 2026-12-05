"""Unit tests for E03: 4 SHACL shapes, <=12 root properties, 100% example coverage."""

from __future__ import annotations

from pathlib import Path

import rdflib
from rdflib import RDF, Namespace
from typer.testing import CliRunner

from semstream.cli import app
from semstream.rdf.shapes_check import check_all_shapes

REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPES_DIR = REPO_ROOT / "shapes"
SH = Namespace("http://www.w3.org/ns/shacl#")


def test_new_shapes_have_at_most_12_root_properties() -> None:
    expected_root = {
        "dataset.ttl": "DatasetShape",
        "scholarly_article.ttl": "ScholarlyArticleShape",
        "job_posting.ttl": "JobPostingShape",
    }
    for fname, shape_local in expected_root.items():
        g = rdflib.Graph()
        g.parse((SHAPES_DIR / fname).as_posix(), format="turtle")
        root_shapes = [
            s for s in g.subjects(RDF.type, SH.NodeShape) if str(s).endswith(shape_local)
        ]
        assert len(root_shapes) == 1
        n_props = len(list(g.objects(root_shapes[0], SH.property)))
        assert 1 <= n_props <= 12, f"{fname} has {n_props} root properties (limit 12)"


def test_all_shapes_pass_examples_and_full_constraint_coverage() -> None:
    reports = check_all_shapes(SHAPES_DIR)
    assert [r.shape_id for r in reports] == [
        "product",
        "dataset",
        "scholarly_article",
        "job_posting",
    ]
    for r in reports:
        assert r.ok, f"{r.shape_id} failed: missing={r.missing_constraints} failures={r.failures}"
        assert r.covered_constraints == r.total_constraints
        assert r.valid_checked >= 1
        assert r.extended_checked >= 1


def test_cli_shapes_check_command() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["shapes", "check", "--shapes-dir", str(SHAPES_DIR)])
    assert res.exit_code == 0, res.stdout
    for sid in ("product", "dataset", "scholarly_article", "job_posting"):
        assert f"[OK] {sid}" in res.stdout
