"""Snapshot horizons share one latest-quote read per game and window."""

from collections.abc import Collection, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

from gbsv_nfl.evaluation.quote_history import SharedLatestQuoteReads, latest_quote_context

END = datetime(2026, 11, 15, 16, tzinfo=UTC)
START = END - timedelta(hours=8)


class _Obs:
    def __init__(self, game_id: str, n: int) -> None:
        self.game_id = game_id
        self.observation_id = f"{game_id}-{n}"


class _Store:
    def __init__(self, rows: list[_Obs]) -> None:
        self.rows = rows
        self.calls: list[tuple[tuple[str, ...] | None, int | None, bool]] = []

    def iter_between_utc(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        game_ids: Collection[str] | None = None,
        latest_timestamps_per_key: int | None = None,
        order_by_game: bool = False,
    ) -> Iterator[Any]:
        ids = None if game_ids is None else tuple(sorted(game_ids))
        self.calls.append((ids, latest_timestamps_per_key, order_by_game))
        return iter([r for r in self.rows if game_ids is None or r.game_id in set(game_ids)])

    def ping(self) -> str:
        return "pong"


ROWS = [_Obs("a", 1), _Obs("b", 1), _Obs("a", 2), _Obs("c", 1), _Obs("b", 2)]


def _ids(rows: Iterator[Any]) -> list[str]:
    return [r.observation_id for r in rows]


def test_second_horizon_reuses_rows_and_keeps_store_order() -> None:
    store = _Store(ROWS)
    shared = SharedLatestQuoteReads(store)  # type: ignore[arg-type]
    first = _ids(
        shared.iter_between_utc(START, END, game_ids=["a", "b"], latest_timestamps_per_key=1)
    )
    second = _ids(shared.iter_between_utc(START, END, game_ids=["b"], latest_timestamps_per_key=1))
    direct = _ids(store.iter_between_utc(START, END, game_ids=["a", "b"]))
    assert first == direct == ["a-1", "b-1", "a-2", "b-2"]
    assert second == ["b-1", "b-2"]
    assert len(store.calls) == 2 and store.calls[0] == (("a", "b"), 1, False)
    assert shared.stats() == {"queries": 1, "reused": 1, "windows": 1}


def test_only_unread_games_are_queried() -> None:
    store = _Store(ROWS)
    shared = SharedLatestQuoteReads(store)  # type: ignore[arg-type]
    list(shared.iter_between_utc(START, END, game_ids=["a"], latest_timestamps_per_key=1))
    out = _ids(
        shared.iter_between_utc(START, END, game_ids=["a", "c"], latest_timestamps_per_key=1)
    )
    assert store.calls[1] == (("c",), 1, False)
    assert sorted(out) == ["a-1", "a-2", "c-1"]
    assert [o for o in out if o.startswith("a")] == ["a-1", "a-2"]


def test_different_window_or_unreduced_reads_pass_through() -> None:
    store = _Store(ROWS)
    shared = SharedLatestQuoteReads(store)  # type: ignore[arg-type]
    list(shared.iter_between_utc(START, END, game_ids=["a"], latest_timestamps_per_key=1))
    list(
        shared.iter_between_utc(
            START, END - timedelta(hours=1), game_ids=["a"], latest_timestamps_per_key=1
        )
    )
    list(shared.iter_between_utc(START, END, game_ids=["a"]))
    list(
        shared.iter_between_utc(
            START, END, game_ids=["a"], latest_timestamps_per_key=1, order_by_game=True
        )
    )
    assert len(store.calls) == 4
    assert shared.ping() == "pong"


def test_latest_quote_context_is_identical_through_shared_reads() -> None:
    from gbsv_nfl.domain.markets import Market, Segment
    from gbsv_nfl.domain.models import OddsObservation

    def obs(game: str, side: str, minutes: int, price: int) -> OddsObservation:
        ts = END - timedelta(minutes=minutes)
        dec = 1 + (price / 100 if price > 0 else 100 / -price)
        return OddsObservation(
            observation_id=f"{game}-{side}-{minutes}",
            provider="the_odds_api",
            provider_event_id=f"evt-{game}",
            game_id=game,
            bookmaker="pinnacle",
            segment=Segment.FULL_GAME,
            market=Market.TOTAL,
            side=side,
            line=44.5,
            american_price=price,
            decimal_price=dec,
            implied_probability_raw=1 / dec,
            provider_timestamp_utc=ts,
            ingested_at_utc=ts,
            is_live=False,
            raw_payload_ref="r",
            available_at_utc=ts,
        )

    rows = [
        obs(g, side, m, p)
        for g in ("g1", "g2")
        for side, m, p in (
            ("over", 300, -110),
            ("under", 300, -110),
            ("over", 30, -105),
            ("under", 30, -115),
        )
    ]

    class _Real(_Store):
        def iter_between_utc(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
            ids = set(kwargs.get("game_ids") or ())
            self.calls.append((tuple(sorted(ids)), kwargs.get("latest_timestamps_per_key"), False))
            return iter([r for r in self.rows if r.game_id in ids])

    plain = _Real(rows)  # type: ignore[arg-type]
    shared = SharedLatestQuoteReads(_Real(rows))  # type: ignore[arg-type]
    cut = [END - timedelta(minutes=120)]
    direct = latest_quote_context(plain, ["g1", "g2"], START, END, historical_cutoffs=cut)  # type: ignore[arg-type]
    first = latest_quote_context(shared, ["g1", "g2"], START, END, historical_cutoffs=cut)
    again = latest_quote_context(shared, ["g2"], START, END, historical_cutoffs=cut)
    assert [o.observation_id for o in first] == [o.observation_id for o in direct]
    assert [o.observation_id for o in again] == [
        o.observation_id for o in direct if o.game_id == "g2"
    ]


def test_snapshot_rebuild_shares_one_quote_store_and_card_time(monkeypatch: Any) -> None:
    import function_app as fa

    seen: list[dict[str, Any]] = []

    def fake_build(key: Any, settings: Any, season: Any, records: Any, **kwargs: Any) -> bytes:
        seen.append(kwargs)
        return b"{}"

    class _Settings:
        gbsv_nfl_data_dir = "/tmp/unused"

    monkeypatch.setattr(fa, "_hydrate_cloud_data", lambda *a, **k: None)
    monkeypatch.setattr(fa, "evaluate_readiness", lambda *a, **k: None)
    monkeypatch.setattr(fa, "_hosted_readiness_thresholds", lambda s: None)
    monkeypatch.setattr(fa, "create_observation_store", lambda *a, **k: _Store(ROWS))
    monkeypatch.setattr(fa, "_build_picks_snapshot_with_ledger_records", fake_build)
    monkeypatch.setattr("gbsv_nfl.tracking.ledger.BetRecordStore", lambda d: _Store([]))
    result = fa._rebuild_picks_snapshots(_Settings())  # type: ignore[arg-type]
    assert len(seen) == len(fa._PICKS_SNAPSHOT_KEYS)
    stores = {id(kw["observation_store"]) for kw in seen}
    nows = {kw["now_utc"] for kw in seen}
    assert len(stores) == 1 and isinstance(seen[0]["observation_store"], SharedLatestQuoteReads)
    assert len(nows) == 1 and None not in nows
    assert result["shared_quote_reads"] == {"queries": 0, "reused": 0, "windows": 0}
