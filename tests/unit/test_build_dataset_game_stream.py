"""build_dataset holds one game's quotes at a time (2 GB Flex OOM, 2026-10-17)."""

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from gbsv_nfl.canonical.venues import RoofType, VenueRoofObservation
from gbsv_nfl.domain.models import CanonicalGame, GameStatus, OddsObservation, ProviderEventMapping
from gbsv_nfl.models.baseline import build_dataset
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.storage.observations import ObservationStore as SqliteObservationStore

KICKOFF = datetime(2026, 10, 18, 17, 0, tzinfo=UTC)
AS_OF = datetime(2026, 10, 17, 2, 30, tzinfo=UTC)
TEAM_NAMES = {
    "HOU": "Houston Texans",
    "JAX": "Jacksonville Jaguars",
    "SEA": "Seattle Seahawks",
    "ARI": "Arizona Cardinals",
    "KC": "Kansas City Chiefs",
    "LV": "Las Vegas Raiders",
}


def _record(game_id: str, home: str, away: str, kickoff: datetime = KICKOFF) -> Any:
    game = CanonicalGame(
        game_id=game_id,
        season=2026,
        season_type="REG",
        week=7,
        scheduled_start_utc=kickoff,
        home_team_id=home,
        away_team_id=away,
        status=GameStatus.SCHEDULED,
        created_at_utc=kickoff - timedelta(days=30),
        updated_at_utc=kickoff - timedelta(days=30),
    )
    return NflverseScheduleRecord(
        game=game,
        provider_mapping=ProviderEventMapping(
            provider="test",
            provider_event_id=f"evt-{game_id}",
            game_id=game_id,
            first_seen_at_utc=game.created_at_utc,
            last_seen_at_utc=game.created_at_utc,
            method="test",
            confidence=1.0,
        ),
        venue_observation=VenueRoofObservation(
            "venue-1", "test", "test", "test", RoofType.OUTDOORS, game_id, kickoff
        ),
        source_gameday=kickoff.date().isoformat(),
        source_gametime="13:00",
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


def _ml(game_id: str, team: str, decimal: float, ts: datetime, n: int) -> OddsObservation:
    american = round((decimal - 1) * 100) if decimal >= 2 else round(-100 / (decimal - 1))
    return OddsObservation.model_validate(
        {
            "observation_id": f"{game_id}-{team}-{n}",
            "game_id": game_id,
            "provider": "the_odds_api",
            "provider_event_id": f"evt-{game_id}",
            "bookmaker": "draftkings",
            "segment": "FG",
            "market": "moneyline",
            "side": TEAM_NAMES[team],
            "line": None,
            "american_price": american,
            "decimal_price": decimal,
            "implied_probability_raw": 1 / decimal,
            "provider_timestamp_utc": ts.isoformat().replace("+00:00", "Z"),
            "ingested_at_utc": ts.isoformat().replace("+00:00", "Z"),
            "is_live": False,
            "raw_payload_ref": "raw/test.json.gz",
            "source_quality_flags": [],
            "source": "odds_api_live",
            "available_at_utc": None,
        }
    )


def _seed(tmp_path: Path) -> list[Any]:
    # Interleave games by timestamp so the default date order mixes them.
    games = [("g-c", "KC", "LV", 2.5), ("g-a", "HOU", "JAX", 1.8), ("g-b", "SEA", "ARI", 2.1)]
    observations = []
    for hour in range(6):
        ts = AS_OF - timedelta(hours=6 - hour)
        for gid, home, _away, price in games:
            observations.append(_ml(gid, home, price + hour / 100, ts, hour))
    SqliteObservationStore(tmp_path).persist(observations)
    # Schedule order deliberately differs from the game-id stream order.
    return [_record(gid, home, away) for gid, home, away, _ in games]


def test_sqlite_iter_order_by_game_is_contiguous_and_keeps_per_game_order(tmp_path: Path) -> None:
    _seed(tmp_path)
    store = SqliteObservationStore(tmp_path)
    start, end = AS_OF - timedelta(days=2), AS_OF
    plain = list(store.iter_between_utc(start, end, game_ids={"g-a", "g-b", "g-c"}))
    grouped = list(
        store.iter_between_utc(start, end, game_ids={"g-a", "g-b", "g-c"}, order_by_game=True)
    )
    assert sorted(o.observation_id for o in plain) == sorted(o.observation_id for o in grouped)
    seen: list[str] = []
    for obs in grouped:
        if not seen or seen[-1] != obs.game_id:
            assert obs.game_id not in seen, "game rows must be contiguous"
            seen.append(obs.game_id)
    for gid in seen:
        assert [o.observation_id for o in grouped if o.game_id == gid] == [
            o.observation_id for o in plain if o.game_id == gid
        ]


def _fetchers(records: list[Any]) -> Any:
    from gbsv_nfl.models.dataset_sources import DatasetFetchers

    ingestion = MagicMock()
    ingestion.records = records
    return DatasetFetchers(
        schedule=lambda season: ingestion,
        team_stats=lambda season: (),
        injuries=lambda season: (),
        period_boxes=lambda season: (),
    )


def test_build_dataset_streams_one_game_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STORE_BACKEND", "sqlite")
    records = _seed(tmp_path)
    real = SqliteObservationStore(tmp_path)
    calls: list[dict[str, Any]] = []

    class TrackingStore:
        def iter_between_utc(self, *args: Any, **kwargs: Any) -> Iterator[OddsObservation]:
            calls.append(kwargs)
            yield from real.iter_between_utc(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(real, name)

    with patch("gbsv_nfl.models.baseline.create_observation_store", return_value=TrackingStore()):
        df = build_dataset(
            tmp_path, 2026, min_season=2026, as_of_utc=AS_OF, fetchers=_fetchers(records)
        )

    assert calls and all(call.get("order_by_game") is True for call in calls)
    # Output keeps schedule order even though the stream delivers g-a, g-b, g-c.
    assert list(df["game_id"]) == ["g-c", "g-a", "g-b"]
    # Each game sees only its own quotes: open = hour 0, close = hour 5.
    expected = {"g-c": 2.5, "g-a": 1.8, "g-b": 2.1}
    for _, row in df.iterrows():
        assert row["home_ml_open_decimal"] == pytest.approx(expected[row["game_id"]])
        assert row["home_ml_close_decimal"] == pytest.approx(expected[row["game_id"]] + 0.05)


def test_build_dataset_matches_unordered_week_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Grouped streaming yields the same frame as reading the whole week at once."""
    monkeypatch.setenv("STORE_BACKEND", "sqlite")
    records = _seed(tmp_path)
    real = SqliteObservationStore(tmp_path)

    class UnorderedStore:
        """Ignores order_by_game, then regroups in memory (the old week-at-once shape)."""

        def iter_between_utc(self, *args: Any, **kwargs: Any) -> Iterator[OddsObservation]:
            kwargs.pop("order_by_game", None)
            rows = list(real.iter_between_utc(*args, **kwargs))
            order = {gid: i for i, gid in enumerate(dict.fromkeys(o.game_id for o in rows))}
            return iter(sorted(rows, key=lambda o: order[o.game_id]))

        def __getattr__(self, name: str) -> Any:
            return getattr(real, name)

    with patch("gbsv_nfl.models.baseline.create_observation_store", return_value=UnorderedStore()):
        expected = build_dataset(
            tmp_path, 2026, min_season=2026, as_of_utc=AS_OF, fetchers=_fetchers(records)
        )
    actual = build_dataset(
        tmp_path, 2026, min_season=2026, as_of_utc=AS_OF, fetchers=_fetchers(records)
    )
    assert expected.equals(actual)


def test_build_dataset_rejects_ungrouped_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STORE_BACKEND", "sqlite")
    records = _seed(tmp_path)
    real = SqliteObservationStore(tmp_path)

    class UngroupedStore:
        def iter_between_utc(self, *args: Any, **kwargs: Any) -> Iterator[OddsObservation]:
            kwargs.pop("order_by_game", None)
            return real.iter_between_utc(*args, **kwargs)  # interleaved by timestamp

        def __getattr__(self, name: str) -> Any:
            return getattr(real, name)

    with patch("gbsv_nfl.models.baseline.create_observation_store", return_value=UngroupedStore()):
        df = build_dataset(
            tmp_path, 2026, min_season=2026, as_of_utc=AS_OF, fetchers=_fetchers(records)
        )
    # The week fails loudly (recorded as a source gap) instead of mixing partial quotes.
    assert df.empty or len(df) == 0
