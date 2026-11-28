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


def test_observation_store_between_utc_uses_explicit_bounds_across_dates(tmp_path: Path) -> None:
    import pytest

    store = ObservationStore(tmp_path)
    late_aug_13 = _observation(observation_id="o-aug13").model_copy(
        update={"provider_timestamp_utc": datetime(2026, 8, 13, 23, 30, tzinfo=UTC)}
    )
    early_aug_14 = _observation(observation_id="o-aug14-early").model_copy(
        update={"provider_timestamp_utc": datetime(2026, 8, 14, 0, 30, tzinfo=UTC)}
    )
    late_aug_14 = _observation(observation_id="o-aug14-late")  # 20:00 UTC
    store.persist((late_aug_13, early_aug_14, late_aug_14))

    window = store.between_utc(
        datetime(2026, 8, 13, 23, 0, tzinfo=UTC),
        datetime(2026, 8, 14, 1, 0, tzinfo=UTC),
    )
    assert {obs.observation_id for obs in window} == {"o-aug13", "o-aug14-early"}

    # Bounds are inclusive and exact; nothing outside is returned.
    exact = store.between_utc(
        datetime(2026, 8, 14, 20, 0, tzinfo=UTC),
        datetime(2026, 8, 14, 20, 0, tzinfo=UTC),
    )
    assert [obs.observation_id for obs in exact] == ["o-aug14-late"]

    with pytest.raises(ValueError, match="timezone-aware"):
        store.between_utc(datetime(2026, 8, 13), datetime(2026, 8, 14, tzinfo=UTC))
    with pytest.raises(ValueError, match="start_utc <= end_utc"):
        store.between_utc(
            datetime(2026, 8, 15, tzinfo=UTC),
            datetime(2026, 8, 14, tzinfo=UTC),
        )


def test_observation_store_between_utc_filters_game_ids(tmp_path: Path) -> None:
    store = ObservationStore(tmp_path)
    keep = _observation(observation_id="o-keep")
    other = _observation(observation_id="o-other").model_copy(update={"game_id": "other-game"})
    store.persist((keep, other))
    start = datetime(2026, 8, 14, 0, 0, tzinfo=UTC)
    end = datetime(2026, 8, 14, 23, 0, tzinfo=UTC)

    assert {o.observation_id for o in store.between_utc(start, end)} == {"o-keep", "o-other"}
    only = store.between_utc(start, end, game_ids=[keep.game_id])
    assert [o.observation_id for o in only] == ["o-keep"]
    assert store.between_utc(start, end, game_ids=[]) == ()


def test_board_observations_keeps_two_latest_available_per_key() -> None:
    from datetime import timedelta

    from gbsv_nfl.pipeline.board import _board_observations

    base = _observation(observation_id="o-0")
    ts0 = base.provider_timestamp_utc
    rows = [
        base.model_copy(
            update={
                "observation_id": f"o-{i}",
                "provider_timestamp_utc": ts0 + timedelta(minutes=i),
                "ingested_at_utc": ts0 + timedelta(minutes=i),
            }
        )
        for i in range(4)
    ]
    other = base.model_copy(update={"observation_id": "o-x", "game_id": "unselected"})
    kickoff = ts0 + timedelta(days=1)
    now = ts0 + timedelta(hours=1)
    kept = _board_observations([*rows, other], {base.game_id: kickoff}, now)
    assert [o.observation_id for o in kept] == ["o-2", "o-3"]
