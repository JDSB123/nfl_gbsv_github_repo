"""Normalize only directly quoted Odds API markets into canonical observations."""

import hashlib
import logging
from collections import Counter
from datetime import datetime
from typing import Any

from pydantic import TypeAdapter

from gbsv_nfl.canonical.bookmakers import resolve_bookmaker
from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation, UtcDatetime
from gbsv_nfl.pricing.odds import decimal_to_american, implied_probability

logger = logging.getLogger(__name__)

MARKET_KEY_MAP: dict[str, tuple[Segment, Market]] = {
    "spreads_q1": (Segment.FIRST_QUARTER, Market.SPREAD),
    "totals_q1": (Segment.FIRST_QUARTER, Market.TOTAL),
    "h2h_q1": (Segment.FIRST_QUARTER, Market.MONEYLINE),
    "team_totals_q1": (Segment.FIRST_QUARTER, Market.HOME_TEAM_TOTAL),
    "spreads_h1": (Segment.FIRST_HALF, Market.SPREAD),
    "totals_h1": (Segment.FIRST_HALF, Market.TOTAL),
    "h2h_h1": (Segment.FIRST_HALF, Market.MONEYLINE),
    "team_totals_h1": (Segment.FIRST_HALF, Market.HOME_TEAM_TOTAL),
    "spreads": (Segment.FULL_GAME, Market.SPREAD),
    "totals": (Segment.FULL_GAME, Market.TOTAL),
    "h2h": (Segment.FULL_GAME, Market.MONEYLINE),
    "team_totals": (Segment.FULL_GAME, Market.HOME_TEAM_TOTAL),
}

_utc_adapter = TypeAdapter(UtcDatetime)


def _observation_id(parts: tuple[str, ...]) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def _team_total_market(description: str, home_team: str, away_team: str) -> Market | None:
    try:
        described = resolve_team(description)
        home = resolve_team(home_team)
        away = resolve_team(away_team)
    except ValueError:
        return None
    if described.team_id == away.team_id:
        return Market.AWAY_TEAM_TOTAL
    if described.team_id == home.team_id:
        return Market.HOME_TEAM_TOTAL
    return None


def normalize_event_odds(
    payload: dict[str, Any],
    *,
    game_id: str,
    raw_payload_ref: str,
    ingested_at_utc: datetime,
) -> tuple[OddsObservation, ...]:
    """Normalize supported direct quotes; unknown keys are preserved only in raw storage."""
    provider_event_id = str(payload["id"])
    home_team = str(payload["home_team"])
    away_team = str(payload["away_team"])
    observations: list[OddsObservation] = []
    for bookmaker in payload.get("bookmakers", []):
        book_key = str(bookmaker["key"])
        canonical_book = resolve_bookmaker(book_key)
        for market_payload in bookmaker.get("markets", []):
            market_key = str(market_payload["key"])
            if market_key not in MARKET_KEY_MAP:
                continue
            segment, default_market = MARKET_KEY_MAP[market_key]
            outcomes = market_payload.get("outcomes", [])
            groups = Counter(str(outcome.get("description", "market")) for outcome in outcomes)
            provider_timestamp = _utc_adapter.validate_python(
                market_payload.get("last_update") or bookmaker.get("last_update")
            )
            for outcome in outcomes:
                description = str(outcome.get("description", ""))
                canonical_market = default_market
                if market_key.startswith("team_totals"):
                    mapped = _team_total_market(description, home_team, away_team)
                    if mapped is None:
                        logger.warning(
                            "dropped unresolved team-total quote: "
                            "event=%s book=%s market=%s description=%r",
                            provider_event_id,
                            book_key,
                            market_key,
                            description,
                        )
                        continue
                    canonical_market = mapped
                decimal_price = float(outcome["price"])
                group = description or "market"
                flags = [] if groups[group] >= 2 else ["MALFORMED_ONE_SIDED_MARKET"]
                if canonical_book.book_class.value == "unknown":
                    flags.append("UNKNOWN_BOOKMAKER")
                side = f"{description}:{outcome['name']}" if description else str(outcome["name"])
                observation_id = _observation_id(
                    (
                        provider_event_id,
                        book_key,
                        market_key,
                        side,
                        str(outcome.get("point")),
                        str(decimal_price),
                        provider_timestamp.isoformat(),
                    )
                )
                observations.append(
                    OddsObservation(
                        observation_id=observation_id,
                        game_id=game_id,
                        provider="the_odds_api",
                        provider_event_id=provider_event_id,
                        bookmaker=canonical_book.key,
                        segment=segment,
                        market=canonical_market,
                        side=side,
                        line=outcome.get("point"),
                        american_price=decimal_to_american(decimal_price),
                        decimal_price=decimal_price,
                        implied_probability_raw=implied_probability(decimal_price),
                        provider_timestamp_utc=provider_timestamp,
                        ingested_at_utc=ingested_at_utc,
                        is_live=False,
                        raw_payload_ref=raw_payload_ref,
                        source_quality_flags=tuple(flags),
                    )
                )
    return tuple(observations)
