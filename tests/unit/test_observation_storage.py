from datetime import UTC, datetime
from pathlib import Path

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.storage.observations import ObservationStore


def _observation(*, observation_id: str = "observation-1") -> OddsObservation:
    return OddsObservation(
        observation_id=observation_id,
        game_id="game-1",
        provider="the_odds_api",
        provider_event_id="event-1",
        bookmaker="book-1",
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
        raw_payload_ref="raw/provider=test/sha256=test.json.gz",
    )


def test_observation_store_deduplicates_by_deterministic_observation_id(tmp_path: Path) -> None:
    store = ObservationStore(tmp_path)
    first = store.persist((_observation(),))
    second = store.persist((_observation(),))

    assert first.inserted_count == 1
    assert first.duplicate_count == 0
    assert second.inserted_count == 0
    assert second.duplicate_count == 1
    assert store.for_provider_timestamp_date("2026-08-14") == (_observation(),)


def test_observation_store_filters_by_provider_quote_date(tmp_path: Path) -> None:
    store = ObservationStore(tmp_path)
    august = _observation(observation_id="observation-august")
    september = august.model_copy(
        update={
            "observation_id": "observation-september",
            "provider_timestamp_utc": datetime(2026, 9, 1, 20, tzinfo=UTC),
        }
    )
    store.persist((august, september))

    assert store.for_provider_timestamp_date("2026-08-14") == (august,)
    assert store.for_provider_timestamp_date("2026-09-01") == (september,)


def test_observation_store_all_returns_all_rows(tmp_path: Path) -> None:
    store = ObservationStore(tmp_path)
    august = _observation(observation_id="observation-august")
    september = august.model_copy(
        update={
            "observation_id": "observation-september",
            "provider_timestamp_utc": datetime(2026, 9, 1, 20, tzinfo=UTC),
        }
    )
    store.persist((august, september))

    assert store.all() == (august, september)
