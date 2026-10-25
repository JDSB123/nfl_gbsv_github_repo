"""Retain board-time quote evidence as well as current quotes for card pricing."""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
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
