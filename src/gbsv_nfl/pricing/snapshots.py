"""Pair both sides of a bookmaker market without joining different observations."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from gbsv_nfl.domain.markets import Market
from gbsv_nfl.domain.models import HISTORICAL_OBSERVATION_SOURCE, OddsObservation
from gbsv_nfl.pricing.sides import SideKey, classify_quote_side

SnapshotKey = tuple[str, str, datetime, datetime, str]


def snapshot_key(observation: OddsObservation) -> SnapshotKey:
    """Provider/event/time and raw-response identity, including observation availability."""
    available = (
        observation.available_at_utc
        if observation.source == HISTORICAL_OBSERVATION_SOURCE
        and observation.available_at_utc is not None
        else observation.ingested_at_utc
    )
    return (
        observation.provider,
        observation.provider_event_id,
        observation.provider_timestamp_utc,
        available,
        observation.raw_payload_ref,
    )


def market_sides(market: Market) -> tuple[SideKey, SideKey]:
    return ("home", "away") if market in {Market.SPREAD, Market.MONEYLINE} else ("over", "under")


def comparable_lines(primary: OddsObservation, secondary: OddsObservation) -> bool:
    if primary.market is Market.MONEYLINE:
        return primary.line is None and secondary.line is None
    if primary.line is None or secondary.line is None:
        return False
    delta = (
        primary.line + secondary.line
        if primary.market is Market.SPREAD
        else primary.line - secondary.line
    )
    return abs(delta) <= 1e-9


def latest_two_sided_quotes(
    observations: Sequence[OddsObservation],
    *,
    market: Market,
    home_team_id: str,
    away_team_id: str,
) -> dict[str, dict[SideKey, OddsObservation]]:
    """Return each book's latest snapshot only if it is complete and unambiguous.

    Callers first filter to one game/cell and the desired as-of window. A newer
    one-sided/malformed snapshot invalidates that book; an older complete snapshot is
    never revived to fill an absent side. Repeated quotes from different raw responses
    cannot be combined, even when their provider timestamps happen to match.
    """
    grouped: dict[str, dict[SnapshotKey, list[OddsObservation]]] = {}
    for observation in observations:
        snapshots = grouped.setdefault(observation.bookmaker, {})
        snapshots.setdefault(snapshot_key(observation), []).append(observation)

    sides = market_sides(market)
    complete: dict[str, dict[SideKey, OddsObservation]] = {}
    for book, snapshots in grouped.items():
        newest = max((key[2], key[3]) for key in snapshots)
        candidates = [rows for key, rows in snapshots.items() if (key[2], key[3]) == newest]
        if len(candidates) != 1:
            continue  # conflicting providers/raw responses at the same latest instant
        selected: dict[SideKey, OddsObservation] = {}
        invalid = False
        for observation in candidates[0]:
            if any(flag.startswith("MALFORMED") for flag in observation.source_quality_flags):
                invalid = True
                break
            side = classify_quote_side(
                observation, home_team_id=home_team_id, away_team_id=away_team_id
            )
            if side not in sides:
                continue
            previous = selected.get(side)
            if previous is not None and (
                previous.line != observation.line
                or previous.decimal_price != observation.decimal_price
            ):
                invalid = True
                break  # ambiguous alternate lines/prices; never depend on input order
            selected[side] = observation
        if (
            not invalid
            and all(side in selected for side in sides)
            and comparable_lines(selected[sides[0]], selected[sides[1]])
        ):
            complete[book] = selected
    return complete
