"""Smoke tests for E00 repository bootstrap."""

from typer.testing import CliRunner

import semstream
from semstream.cli import app


def test_version_defined() -> None:
    assert isinstance(semstream.__version__, str)
    assert semstream.__version__


def test_cli_help() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("data", "shapes", "compile", "run", "queue", "eval", "stats", "report", "prereg"):
        assert cmd in result.stdout
