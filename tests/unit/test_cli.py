from typer.testing import CliRunner

from gbsv_nfl.cli import app

runner = CliRunner()


def test_doctor_reports_scope_without_secrets() -> None:
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert '"expected_cells_per_game": 15' in result.stdout
    assert "not_configured" in result.stdout


def test_probe_without_key_is_explicitly_unavailable() -> None:
    result = runner.invoke(app, ["providers", "probe"])
    assert result.exit_code == 2
    assert "UNAVAILABLE" in result.stderr


def test_unknown_provider_is_rejected() -> None:
    result = runner.invoke(app, ["providers", "probe", "--provider", "unknown"])
    assert result.exit_code == 2