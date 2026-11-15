"""Retain board-time quote evidence as well as current quotes for card pricing."""
from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping
from datetime import UTC, datetime
from typing import Any

from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.storage.observation_store import ObservationStoreProtocol


def _timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.astimezone(UTC) if parsed.utcoffset() is not None else None


def board_quote_cutoffs(
    predictions: Mapping[str, Mapping[str, Mapping[str, Any]]],
    start: datetime,
    end: datetime,
) -> tuple[datetime, ...]:
    """Match the card's per-market cutoff: max(board build time, displayed quote time)."""
    cutoffs: set[datetime] = set()
    for targets in predictions.values():
        for prediction in targets.values():
            quote = prediction.get("board_quote")
            if not isinstance(quote, dict):
                continue
            quoted = _timestamp(quote.get("quote_asof_utc"))
            if quoted is None:
                continue
            built = _timestamp(quote.get("board_built_utc"))
            cutoff = max(quoted, built) if built is not None else quoted
            if start <= cutoff < end:
                cutoffs.add(cutoff)
    return tuple(sorted(cutoffs))


def latest_quote_context(
    store: ObservationStoreProtocol,
    game_ids: Collection[str],
    start: datetime,
    end: datetime,
    *,
    historical_cutoffs: Iterable[datetime] = (),
) -> tuple[OddsObservation, ...]:
    """Union latest-per-key evidence at board cutoffs and at request time.

    Reducing only at request time discards the displayed board snapshot after any
    newer capture, so even an unchanged offer can be reported missing. Query each
    distinct cutoff independently, then deduplicate by observation identity. Keep
    all lines tied at a key's latest timestamp. Historical pairs cannot backfill a
    current one-sided snapshot. Existing quote matching, movement,
    freshness, two-sided-offer and kickoff checks remain the decision boundary.
    """
    if start.utcoffset() is None or end.utcoffset() is None or start > end:
        raise ValueError("Quote context requires an ordered timezone-aware window")
    if not game_ids:
        return ()
    cutoffs = {end}
    for cutoff in historical_cutoffs:
        if cutoff.utcoffset() is None:
            raise ValueError("Board quote cutoff must be timezone-aware")
        if start <= cutoff <= end:
            cutoffs.add(cutoff)
    retained: dict[str, OddsObservation] = {}
    current_ids: set[str] = set()
    current_sides: dict[tuple[str, str, str, str], dict[str, datetime]] = {}
    for cutoff in sorted(cutoffs):
        latest: dict[tuple[str, str, str, str, str], list[OddsObservation]] = {}
        for obs in store.iter_between_utc(
            start, cutoff, game_ids=game_ids, latest_timestamps_per_key=1
        ):
            if obs.is_live or not start <= obs.provider_timestamp_utc <= cutoff:
                continue
            key = (obs.game_id, obs.bookmaker, str(obs.segment), str(obs.market), obs.side)
            current = latest.get(key)
            if current is None or obs.provider_timestamp_utc > current[0].provider_timestamp_utc:
                latest[key] = [obs]
            elif obs.provider_timestamp_utc == current[0].provider_timestamp_utc:
                current.append(obs)
        for group in latest.values():
            for obs in group:
                retained[obs.observation_id] = obs
                if cutoff == end:
                    current_ids.add(obs.observation_id)
                    cell = (obs.game_id, obs.bookmaker, str(obs.segment), str(obs.market))
                    current_sides.setdefault(cell, {})[obs.side] = obs.provider_timestamp_utc
    coherent_cells = {
        cell for cell, sides in current_sides.items()
        if len(sides) >= 2 and len(set(sides.values())) == 1
    }
    # Keep the newest evidence even when incomplete, so downstream pricing reports
    # the missing side. Do not resurrect its superseded opposite from board history.
    return tuple(
        obs for obs in retained.values()
        if obs.observation_id in current_ids
        or (obs.game_id, obs.bookmaker, str(obs.segment), str(obs.market)) in coherent_cells
    )


class SharedLatestQuoteReads:
    """Reuse latest-quote reads across pick-card horizons in one snapshot rebuild.

    The store's ``latest_timestamps_per_key`` read ranks quotes per
    (game, book, segment, market, side), so one game's rows do not depend on which
    other games share the query. For each exact ``(start, end, latest)`` window,
    keep rows in the store's order and query only games not read yet. A request
    for already-read games returns the same per-game rows in the same relative
    order as a direct read. All other reads and methods pass through unchanged.
    """

    def __init__(self, store: ObservationStoreProtocol) -> None:
        self._store = store
        self._rows: dict[tuple[datetime, datetime, int], list[OddsObservation]] = {}
        self._games: dict[tuple[datetime, datetime, int], set[str]] = {}
        self._queries = 0
        self._reused = 0

    def iter_between_utc(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        game_ids: Collection[str] | None = None,
        latest_timestamps_per_key: int | None = None,
        order_by_game: bool = False,
    ) -> Iterator[OddsObservation]:
        if game_ids is None or latest_timestamps_per_key is None or order_by_game:
            return self._store.iter_between_utc(
                start_utc,
                end_utc,
                game_ids=game_ids,
                latest_timestamps_per_key=latest_timestamps_per_key,
                order_by_game=order_by_game,
            )
        key = (start_utc, end_utc, latest_timestamps_per_key)
        rows = self._rows.setdefault(key, [])
        read = self._games.setdefault(key, set())
        wanted = set(game_ids)
        missing = wanted - read
        if missing:
            self._queries += 1
            rows.extend(
                obs
                for obs in self._store.iter_between_utc(
                    start_utc,
                    end_utc,
                    game_ids=missing,
                    latest_timestamps_per_key=latest_timestamps_per_key,
                )
                if obs.game_id in missing
            )
            read.update(missing)
        if len(missing) < len(wanted):
            self._reused += 1
        return iter([obs for obs in rows if obs.game_id in wanted])

    def stats(self) -> dict[str, int]:
        return {"queries": self._queries, "reused": self._reused, "windows": len(self._rows)}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)
