import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gbsv_nfl.cli import app
from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.settings import get_settings
from gbsv_nfl.storage.observations import ObservationStore

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("THE_ODDS_API_KEY", raising=False)
    monkeypatch.delenv("VIRTUAL_CROSSING_API_KEY", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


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


def test_coverage_report_outputs_all_cells_for_stored_quote() -> None:
    ObservationStore(Path("data")).persist(
        (
            OddsObservation(
                observation_id="test-only-observation",
                game_id="game-1",
                provider="test-provider",
                provider_event_id="event-1",
                bookmaker="test-book",
                segment=Segment.FULL_GAME,
                market=Market.MONEYLINE,
                side="Philadelphia Eagles",
                line=None,
                american_price=-110,
                decimal_price=1.91,
                implied_probability_raw=0.5235602094,
                provider_timestamp_utc=datetime(2026, 8, 14, 20, tzinfo=UTC),
                ingested_at_utc=datetime(2026, 8, 14, 20, 1, tzinfo=UTC),
                is_live=False,
                raw_payload_ref="test-only",
            ),
        )
    )
    result = runner.invoke(app, ["reports", "coverage", "--date", "2026-08-14"])

    assert result.exit_code == 0
    report = json.loads(result.stdout)
    assert report["report_count"] == 1
    assert report["reports"][0]["quoted_cell_count"] == 1
    assert len(report["reports"][0]["cells"]) == 15


runner = CliRunner()


def test_models_evaluate_dummy():
    result = runner.invoke(app, ["models", "evaluate", "--season", "2025", "--target", "ml"])
    assert result.exit_code == 0


def test_models_evaluate_missing():
    result = runner.invoke(app, ["models", "evaluate", "--season", "2025", "--target", "invalid"])
    assert result.exit_code != 0


def test_models_train():
    result = runner.invoke(app, ["models", "train", "--target", "ml", "--through-season", "2025"])
    assert result.exit_code == 0


def test_models_train_invalid():
    result = runner.invoke(
        app, ["models", "train", "--target", "invalid", "--through-season", "2025"]
    )
    assert result.exit_code != 0


def test_models_1q_out_of_scope():
    result = runner.invoke(app, ["models", "evaluate", "--season", "2025", "--target", "1q"])
    assert result.exit_code == 0
    assert "out of scope" in result.stdout

def test_models_evaluate_valid():
    from typer.testing import CliRunner

    from gbsv_nfl.cli import app
    runner = CliRunner()
    result = runner.invoke(app, ["models", "evaluate", "--season", "2025", "--target", "ml"])
    assert result.exit_code == 0
