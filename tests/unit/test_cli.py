import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pandas as pd  # type: ignore[import-untyped]
import pytest
from typer.testing import CliRunner

from gbsv_nfl.canonical.venues import RoofType, VenueRoofObservation
from gbsv_nfl.cli import app
from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import (
    CanonicalGame,
    GameStatus,
    OddsObservation,
    ProviderEventMapping,
)
from gbsv_nfl.pipeline.board import BoardRunResult
from gbsv_nfl.pipeline.live import LiveDryRunResult
from gbsv_nfl.providers.base import ProviderResponse
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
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


def test_models_evaluate_dummy() -> None:
    result = runner.invoke(app, ["models", "evaluate", "--season", "2025", "--target", "ml"])
    assert result.exit_code == 0


def test_models_evaluate_missing() -> None:
    result = runner.invoke(app, ["models", "evaluate", "--season", "2025", "--target", "invalid"])
    assert result.exit_code != 0


def test_models_train() -> None:
    result = runner.invoke(app, ["models", "train", "--target", "ml", "--through-season", "2025"])
    assert result.exit_code == 0


def test_models_train_invalid() -> None:
    result = runner.invoke(
        app,
        ["models", "train", "--target", "invalid", "--through-season", "2025"],
    )
    assert result.exit_code != 0


def test_models_1q_out_of_scope() -> None:
    result = runner.invoke(app, ["models", "evaluate", "--season", "2025", "--target", "1q"])
    assert result.exit_code == 0
    assert "out of scope" in result.stdout


def test_models_evaluate_valid() -> None:
    result = runner.invoke(app, ["models", "evaluate", "--season", "2025", "--target", "ml"])
    assert result.exit_code == 0


def test_reports_readiness_latest_artifact_passes() -> None:
    artifact_dir = Path("docs/audits/readiness/2099-01-01")
    artifact_dir.mkdir(parents=True)
    artifact = artifact_dir / "readiness_report_000001.json"
    artifact.write_text(
        json.dumps(
            {
                "ready": True,
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "quote_date_utc": datetime.now(UTC).date().isoformat(),
                "blockers": [],
                "evidence": {},
            }
        ),
        encoding="utf-8",
    )

    result = runner.invoke(
        app,
        ["reports", "readiness", "--latest-artifact", "--fail-on-blockers"],
    )

    assert result.exit_code == 0
    assert json.loads(result.stdout)["ready"] is True


def test_reports_readiness_artifact_blocks_when_stale() -> None:
    artifact = Path("readiness_report.json")
    artifact.write_text(
        json.dumps(
            {
                "ready": True,
                "generated_at_utc": "2000-01-01T00:00:00+00:00",
                "quote_date_utc": "2000-01-01",
                "blockers": [],
                "evidence": {},
            }
        ),
        encoding="utf-8",
    )

    result = runner.invoke(
        app,
        [
            "reports",
            "readiness",
            "--from-artifact",
            str(artifact),
            "--max-artifact-age-hours",
            "1",
            "--fail-on-blockers",
        ],
    )

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["ready"] is False
    assert any("readiness artifact is stale" in blocker for blocker in payload["blockers"])


def test_reports_readiness_artifact_blocks_when_not_ready() -> None:
    artifact = Path("readiness_report.json")
    artifact.write_text(
        json.dumps(
            {
                "ready": False,
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "quote_date_utc": datetime.now(UTC).date().isoformat(),
                "blockers": ["test blocker"],
                "evidence": {},
            }
        ),
        encoding="utf-8",
    )

    result = runner.invoke(
        app,
        ["reports", "readiness", "--from-artifact", str(artifact), "--fail-on-blockers"],
    )

    assert result.exit_code == 1
    assert "test blocker" in result.stdout


@patch("gbsv_nfl.cli.build_today_pick_card")
def test_reports_picks_today_outputs_research_card(mock_build_card: MagicMock) -> None:
    mock_build_card.return_value.payload = {
        "staking_policy": "PASS",
        "official_bet_count": 0,
        "pick_count": 0,
        "picks": [],
        "tracking_leans": [],
        "games": [],
    }
    mock_build_card.return_value.artifact_path = None

    result = runner.invoke(app, ["reports", "picks-today", "--season", "2026"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["staking_policy"] == "PASS"
    assert payload["official_bet_count"] == 0
    assert payload["pick_count"] == 0
    assert payload["picks"] == []
    mock_build_card.assert_called_once()


@patch("gbsv_nfl.cli.write_today_pick_card")
def test_reports_picks_today_can_write_artifact(mock_write_card: MagicMock) -> None:
    mock_write_card.return_value.payload = {
        "staking_policy": "PASS",
        "official_bet_count": 0,
        "pick_count": 0,
        "picks": [],
        "tracking_leans": [],
        "games": [],
    }
    mock_write_card.return_value.artifact_path = Path("data/picks/card.json")

    result = runner.invoke(
        app,
        ["reports", "picks-today", "--season", "2026", "--write-artifact"],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["artifact_path"] == "data/picks/card.json"
    mock_write_card.assert_called_once()


@patch("gbsv_nfl.pipeline.live.run_live_dry_run")
def test_pipeline_live_dry_run_command_outputs_result(mock_live_run: MagicMock) -> None:
    mock_live_run.return_value = LiveDryRunResult(
        run_id="20260910T120000Z",
        season=2026,
        game_count=16,
        quoted_cell_games=4,
        full_15_count=1,
        capture=None,
        output_dir="data/pipeline/2026-09-10",
    )

    result = runner.invoke(
        app,
        ["pipeline", "live-dry-run", "--season", "2026", "--capture-limit", "0"],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["run_id"] == "20260910T120000Z"
    assert payload["full_15_count"] == 1
    mock_live_run.assert_called_once()
    assert mock_live_run.call_args.args[1] == 2026
    assert mock_live_run.call_args.kwargs["capture_limit"] == 0


@patch("gbsv_nfl.pipeline.board.run_prediction_board")
def test_pipeline_board_command_defaults_to_no_capture(mock_board_run: MagicMock) -> None:
    mock_board_run.return_value = BoardRunResult(
        run_id="20260910T120000Z",
        model_version="test-model",
        season=2026,
        game_count=16,
        cell_count=240,
        quoted_cell_games=4,
        full_15_union_count=1,
        full_15_book_game_count=0,
        capture=None,
        output_dir="data/predictions/model=test/run=20260910T120000Z",
        board_sha256="a" * 64,
    )

    result = runner.invoke(app, ["pipeline", "board", "--season", "2026"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["cell_count"] == 240
    assert payload["capture"] is None
    mock_board_run.assert_called_once()
    assert mock_board_run.call_args.args[1] == 2026
    assert mock_board_run.call_args.kwargs["capture_limit"] == 0


@patch("gbsv_nfl.cli.NflverseSchedules")
@patch("gbsv_nfl.cli.TheOddsApi")
@patch("gbsv_nfl.cli.capture_upcoming_odds_snapshots")
def test_ingest_odds_snapshot_outputs_batch_result(
    mock_capture: MagicMock,
    mock_odds: MagicMock,
    mock_nflverse: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THE_ODDS_API_KEY", "test-odds")
    get_settings.cache_clear()

    mock_ingestion = MagicMock()
    mock_ingestion.records = []
    mock_nflverse.return_value.fetch.return_value = mock_ingestion
    mock_capture.return_value = MagicMock(
        selected_event_count=2,
        matched_event_count=2,
        missing_odds_event_count=0,
        requested_market_keys=("spreads", "totals", "h2h"),
        observed_count=20,
        inserted_count=20,
        duplicate_count=0,
        provider_quote_dates=(),
        quota_header_names=("x-requests-used",),
    )

    result = runner.invoke(
        app,
        ["ingest", "odds-snapshot", "--season", "2026", "--max-events", "2"],
    )
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["selected_event_count"] == 2
    assert payload["observed_count"] == 20


@patch("gbsv_nfl.cli.NflverseSchedules")
@patch("gbsv_nfl.cli.TheOddsApi")
def test_odds_history_backfill_handles_blocked_historical_endpoint(
    mock_odds: MagicMock,
    mock_nflverse: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THE_ODDS_API_KEY", "test-odds")
    get_settings.cache_clear()

    kickoff = datetime(2026, 9, 10, 20, 20, tzinfo=UTC)
    mock_ingestion = MagicMock()
    mock_ingestion.records = [_make_schedule_record("game-1", "SEA00", kickoff)]
    mock_nflverse.return_value.fetch.return_value = mock_ingestion

    response = httpx.Response(403, request=httpx.Request("GET", "https://example.com"))
    mock_odds.return_value.list_historical_events.side_effect = httpx.HTTPStatusError(
        "forbidden",
        request=response.request,
        response=response,
    )

    result = runner.invoke(
        app,
        [
            "ingest",
            "odds-history-backfill",
            "--season",
            "2026",
            "--start-date",
            "2026-09-01",
            "--end-date",
            "2026-09-01",
        ],
    )
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["blocked_days"][0]["status_code"] == 403


@patch("gbsv_nfl.cli.NflverseSchedules")
@patch("gbsv_nfl.cli.TheOddsApi")
def test_odds_history_backfill_records_day_totals(
    mock_odds: MagicMock,
    mock_nflverse: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THE_ODDS_API_KEY", "test-odds")
    get_settings.cache_clear()

    kickoff = datetime(2026, 9, 10, 20, 20, tzinfo=UTC)
    mock_ingestion = MagicMock()
    mock_ingestion.records = [_make_schedule_record("game-1", "SEA00", kickoff)]
    mock_nflverse.return_value.fetch.return_value = mock_ingestion

    mock_odds.return_value.list_historical_events.return_value = ProviderResponse(
        status_code=200,
        data=[
            {
                "id": "event-1",
                "home_team": "Seattle Seahawks",
                "away_team": "New England Patriots",
                "commence_time": "2026-09-10T20:20:00Z",
            }
        ],
        quota={},
    )
    mock_odds.return_value.fetch_historical_event_odds.return_value = ProviderResponse(
        status_code=200,
        data={
            "id": "event-1",
            "home_team": "Seattle Seahawks",
            "away_team": "New England Patriots",
            "bookmakers": [
                {
                    "key": "draftkings",
                    "markets": [
                        {
                            "key": "h2h",
                            "last_update": "2026-09-01T12:00:00Z",
                            "outcomes": [
                                {"name": "Seattle Seahawks", "price": 1.9},
                                {"name": "New England Patriots", "price": 1.9},
                            ],
                        }
                    ],
                }
            ],
        },
        quota={},
        raw_payload_ref="raw/provider=test/sha256=test.json.gz",
    )

    result = runner.invoke(
        app,
        [
            "ingest",
            "odds-history-backfill",
            "--season",
            "2026",
            "--start-date",
            "2026-09-01",
            "--end-date",
            "2026-09-01",
            "--max-events-per-day",
            "1",
        ],
    )
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["totals"]["observed_count"] >= 2


def test_readiness_report_outputs_payload() -> None:
    result = runner.invoke(app, ["reports", "readiness"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert "ready" in payload
    assert "blockers" in payload


def test_readiness_report_fail_on_blockers_exits_nonzero() -> None:
    result = runner.invoke(app, ["reports", "readiness", "--fail-on-blockers"])
    assert result.exit_code == 1


def _make_schedule_record(game_id: str, venue_id: str, kickoff: datetime) -> NflverseScheduleRecord:
    game = CanonicalGame(
        game_id=game_id,
        season=2026,
        season_type="REG",
        week=1,
        scheduled_start_utc=kickoff,
        home_team_id="SEA",
        away_team_id="NE",
        status=GameStatus.SCHEDULED,
        created_at_utc=kickoff,
        updated_at_utc=kickoff,
    )
    return NflverseScheduleRecord(
        game=game,
        provider_mapping=ProviderEventMapping(
            provider="test",
            provider_event_id=game_id,
            game_id=game_id,
            first_seen_at_utc=kickoff,
            last_seen_at_utc=kickoff,
            method="test",
            confidence=1.0,
        ),
        venue_observation=VenueRoofObservation(
            venue_id=venue_id,
            source="test",
            source_venue_id="test",
            source_venue_name="test",
            roof=RoofType.OUTDOORS,
            observed_for_game_id=game_id,
            observed_at_utc=kickoff,
        ),
        source_gameday="2026-09-10",
        source_gametime="20:20",
        source_timezone="America/New_York",
        is_neutral_site=False,
        home_rest=7,
        away_rest=7,
        div_game=False,
        surface="Turf",
        home_score=None,
        away_score=None,
        home_moneyline=None,
        away_moneyline=None,
        spread_line=None,
        total_line=None,
        source_row_sha256="",
        raw_payload_ref="",
        source_quality_flags=(),
    )


@patch("gbsv_nfl.providers.nflverse.NflverseSchedules")
@patch("gbsv_nfl.providers.the_odds_api.TheOddsApi")
@patch("gbsv_nfl.ingestion.odds_snapshot.capture_upcoming_odds_snapshots")
@patch("gbsv_nfl.providers.virtual_crossing.VirtualCrossing")
@patch("gbsv_nfl.models.baseline.build_dataset")
@patch("gbsv_nfl.models.baseline.walk_forward_train_predict")
def test_pipeline_weekly_dry_run_mocked(
    mock_walk_forward: MagicMock,
    mock_build_dataset: MagicMock,
    mock_vc: MagicMock,
    mock_capture: MagicMock,
    mock_odds: MagicMock,
    mock_nflverse: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THE_ODDS_API_KEY", "test-odds")
    monkeypatch.setenv("VIRTUAL_CROSSING_API_KEY", "test-vc")
    get_settings.cache_clear()

    kickoff = datetime(2026, 9, 10, 20, 20, tzinfo=UTC)
    record1 = _make_schedule_record("game-1", "SEA00", kickoff)
    record2 = _make_schedule_record("game-2", "FAKE_UNRESOLVED", kickoff)

    mock_ingestion = MagicMock()
    mock_ingestion.records = [record1, record2]
    mock_nflverse.return_value.fetch.return_value = mock_ingestion

    mock_build_dataset.return_value = pd.DataFrame()
    mock_walk_forward.return_value = [{"game_id": "game-1"}]

    result = runner.invoke(app, ["pipeline", "weekly-dry-run", "--season", "2026"])

    assert result.exit_code == 0
    assert mock_nflverse.return_value.fetch.call_count == 1
    assert mock_capture.call_count == 1
    assert mock_vc.return_value.fetch_hourly.call_count == 1
    assert mock_walk_forward.return_value[0]["model_quality"] == "walk_forward_logistic_stub"
    assert mock_walk_forward.return_value[0]["clv"] is None
