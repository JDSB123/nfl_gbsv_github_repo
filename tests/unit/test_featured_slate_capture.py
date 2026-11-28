"""Future-week games get fresh FG quotes from one sport-wide request each hour."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

from gbsv_nfl.domain.models import CanonicalGame, GameStatus
from gbsv_nfl.ingestion.odds_snapshot import capture_featured_slate_odds
from gbsv_nfl.providers.base import ProviderResponse
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.storage.observations import ObservationStore


def _record(game_id: str, home: str, away: str, kickoff: datetime) -> NflverseScheduleRecord:
    game = CanonicalGame(
        game_id=game_id,
        season=2026,
        season_type="REG",
        week=8,
        scheduled_start_utc=kickoff,
        home_team_id=home,
        away_team_id=away,
        status=GameStatus.SCHEDULED,
        created_at_utc=datetime(2026, 8, 20, tzinfo=UTC),
        updated_at_utc=datetime(2026, 8, 20, tzinfo=UTC),
    )
    return cast(NflverseScheduleRecord, SimpleNamespace(game=game))


def _event(event_id: str, home: str, away: str, kickoff: str) -> dict[str, object]:
    return {
        "id": event_id,
        "commence_time": kickoff,
        "home_team": home,
        "away_team": away,
        "bookmakers": [
            {
                "key": "draftkings",
                "title": "DraftKings",
                "last_update": "2026-10-23T07:00:00Z",
                "markets": [
                    {
                        "key": "totals",
                        "last_update": "2026-10-23T07:00:00Z",
                        "outcomes": [
                            {"name": "Over", "price": 1.91, "point": 49.5},
                            {"name": "Under", "price": 1.91, "point": 49.5},
                        ],
                    }
                ],
            }
        ],
    }


def test_featured_slate_refreshes_future_games_and_skips_detailed(tmp_path: Path) -> None:
    store = ObservationStore(tmp_path / "obs.sqlite")
    k1 = datetime(2026, 11, 1, 18, 0, tzinfo=UTC)
    k2 = datetime(2026, 10, 25, 17, 0, tzinfo=UTC)
    records = (_record("bal-buf", "BUF", "BAL", k1), _record("ind-min", "MIN", "IND", k2))
    adapter = MagicMock()
    adapter.fetch_sport_odds.return_value = ProviderResponse(
        status_code=200,
        data=[
            _event("e1", "Buffalo Bills", "Baltimore Ravens", "2026-11-01T18:00:00Z"),
            _event("e2", "Minnesota Vikings", "Indianapolis Colts", "2026-10-25T17:00:00Z"),
        ],
        quota={},
        raw_payload_ref="raw/provider=test/sha256=test.json.gz",
    )
    result = capture_featured_slate_odds(
        adapter,
        records,
        store,
        now_utc=datetime(2026, 10, 23, 7, 0, tzinfo=UTC),
        exclude_game_ids=frozenset({"ind-min"}),
    )
    adapter.fetch_sport_odds.assert_called_once()
    assert result.matched_game_ids == ("bal-buf",)
    assert result.skipped_game_ids == ("ind-min",)
    assert result.observed_count == 2
    assert result.inserted_count == 2
