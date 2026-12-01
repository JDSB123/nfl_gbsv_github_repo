"""Publish board predictions to the paper-trading ledger."""

import logging
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any

from gbsv_nfl.domain.models import AvailabilityStatus, DecisionStatus
from gbsv_nfl.pricing.odds import american_to_decimal, implied_probability, proportional_no_vig
from gbsv_nfl.tracking.ledger import BetRecord, BetRecordStore, generate_bet_id

logger = logging.getLogger(__name__)
# block_reason of an AVAILABLE cell the board published as a LEAN (tracking only).
LEAN_BLOCK_REASON = "LEAN (tracking only)"


def publish_board_to_ledger(
    board_payload: dict[str, Any],
    data_dir: Path,
    *,
    now_utc: datetime | None = None,
    stake_type: str = "paper",
) -> tuple[int, int]:
    """Publish ALL board cells to paper-trading ledger; returns (inserted, duplicate) counts.

    Records EVERY cell (AVAILABLE, UNAVAILABLE, UNKNOWN) to capture full counterfactual record.
    - AVAILABLE cells: Record with line/price
    - UNAVAILABLE/UNKNOWN cells: Record with block_reason for evaluation
    - stake_type: 'paper' for tracking, 'real' when live betting enabled
    """
    from datetime import UTC

    from gbsv_nfl.tracking.model_health import fire_block

    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    games = board_payload.get("games", [])
    records: list[BetRecord] = []

    for game_entry in games:
        if not isinstance(game_entry, dict):
            continue
        game = game_entry.get("game", {})
        if not isinstance(game, dict):
            continue

        game_id = game.get("game_id")
        season = game.get("season")
        week = game.get("week")
        home_team_id = game.get("home_team_id")
        away_team_id = game.get("away_team_id")
        kickoff_raw = game.get("kickoff_utc")

        if not isinstance(game_id, str) or not isinstance(season, int):
            continue
        if not isinstance(home_team_id, str) or not isinstance(away_team_id, str):
            continue
        if not isinstance(kickoff_raw, str):
            logger.warning("Invalid kickoff_utc for game %s: not a string", game_id)
            continue
        try:
            kickoff_utc = datetime.fromisoformat(kickoff_raw)
        except ValueError:
            logger.warning("Invalid kickoff_utc for game %s: %s", game_id, kickoff_raw)
            continue
        if kickoff_utc.utcoffset() is None:
            logger.warning("Invalid kickoff_utc for game %s: timezone is missing", game_id)
            continue

        cells = game_entry.get("cells", [])
        for cell in cells:
            if not isinstance(cell, dict):
                continue

            segment = cell.get("segment")
            market = cell.get("market")

            if not isinstance(segment, str) or not isinstance(market, str):
                continue

            availability = cell.get("availability")
            decision = cell.get("decision", DecisionStatus.PASS.value)
            bookmaker = cell.get("bookmaker")
            line = cell.get("line")
            american_price = cell.get("american_price")
            model_probability = cell.get("p_model")
            model_family = cell.get("model_family")
            edge = cell.get("edge")
            decimal_price = cell.get("decimal_price")
            selection_side = cell.get("selection_side") or cell.get("side")
            expected_sides = (
                {"home", "away"} if market in {"spread", "moneyline"} else {"over", "under"}
            )
            if isinstance(selection_side, str):
                selection_side = selection_side.lower()
            if selection_side not in expected_sides:
                selection_side = None
            quote_timestamp = None
            quote_timestamp_raw = cell.get("quote_timestamp_utc")
            if isinstance(quote_timestamp_raw, str):
                with suppress(ValueError):
                    parsed = datetime.fromisoformat(quote_timestamp_raw)
                    if parsed.utcoffset() is not None and parsed <= now and parsed < kickoff_utc:
                        quote_timestamp = parsed

            if availability == AvailabilityStatus.AVAILABLE.value:
                if not isinstance(bookmaker, str):
                    bookmaker = "unknown"
            else:
                bookmaker = "N/A"

            implied_probability_book = None
            if isinstance(american_price, int):
                try:
                    decimal = american_to_decimal(american_price)
                    implied_probability_book = implied_probability(decimal)
                except ValueError:
                    pass
            elif isinstance(decimal_price, (float, int)) and decimal_price > 1:
                implied_probability_book = implied_probability(float(decimal_price))

            opening_no_vig_probability = None
            opposite_price = cell.get("opposite_american_price")
            if isinstance(american_price, int) and isinstance(opposite_price, int):
                with suppress(ValueError):
                    opening_no_vig_probability = proportional_no_vig(
                        (american_to_decimal(american_price), american_to_decimal(opposite_price))
                    )[0]

            stake_policy = "PASS"
            stake_amount = None
            block_reason = None

            if availability == AvailabilityStatus.AVAILABLE.value:
                if decision == DecisionStatus.BET.value:
                    stake_policy = "BET"
                    stake_amount = 1.0 if stake_type == "real" else None
                    block_reason = None
                elif decision == DecisionStatus.LEAN.value:
                    stake_policy = "PASS"
                    block_reason = LEAN_BLOCK_REASON
                elif decision == DecisionStatus.DATA_QUALITY_BLOCK.value:
                    stake_policy = "PASS"
                    block_reason = cell.get("reason", "DATA_QUALITY_BLOCK")
                else:
                    stake_policy = "PASS"
                    block_reason = cell.get("reason", "decision=PASS")
            else:
                stake_policy = "NO_BET"
                block_reason = cell.get("reason", f"availability={availability}")

            bet_id = generate_bet_id(game_id, segment, market, now, bookmaker)
            # Freeze the board's fire with the entry: model health reads it from the ledger,
            # so fire evidence does not depend on the 7-day board archive retention.
            entry_fire = fire_block({"games": [game_entry]}, game_id, segment, market) or {}

            records.append(
                BetRecord(
                    bet_id=bet_id,
                    game_id=game_id,
                    season=season,
                    week=week,
                    home_team_id=home_team_id,
                    away_team_id=away_team_id,
                    kickoff_utc=kickoff_utc,
                    segment=segment,
                    market=market,
                    published_at_utc=now,
                    model_probability=model_probability,
                    model_family=model_family,
                    bookmaker=bookmaker,
                    line=line,
                    american_price=american_price,
                    implied_probability_book=implied_probability_book,
                    edge=edge,
                    stake_policy=stake_policy,
                    stake_amount=stake_amount,
                    stake_type=stake_type,
                    block_reason=block_reason,
                    selection_side=selection_side,
                    opening_no_vig_probability=opening_no_vig_probability,
                    quote_timestamp_utc=quote_timestamp,
                    quote_provider=cell.get("provider"),
                    quote_provider_event_id=cell.get("quote_provider_event_id"),
                    quote_observation_id=cell.get("quote_observation_id"),
                    quote_raw_payload_ref=cell.get("quote_raw_payload_ref"),
                    entry_fire=entry_fire,
                )
            )

    if not records:
        logger.info("No cells found for ledger publish")
        return 0, 0

    store = BetRecordStore(data_dir)
    inserted, duplicate = store.persist(tuple(records))
    logger.info(
        "Published %d cells to ledger: inserted=%d, duplicate=%d",
        len(records),
        inserted,
        duplicate,
    )
    return inserted, duplicate
