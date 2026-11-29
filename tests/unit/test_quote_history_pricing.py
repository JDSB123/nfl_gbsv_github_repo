"""Quote storage through production pricing: no false missing-history blocks."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation import picks
from gbsv_nfl.evaluation.market_quotes import MarketQuoteUnavailable, TwoSidedConsensus
from gbsv_nfl.evaluation.quote_history import board_quote_cutoffs, latest_quote_context
from gbsv_nfl.evaluation.stats_card_source import STATS_SOURCE
from gbsv_nfl.pricing.odds import american_to_decimal
from gbsv_nfl.storage.observations import ObservationStore

NOW = datetime(2026, 10, 25, 16, tzinfo=UTC)
BUILT = NOW - timedelta(minutes=30)
QUOTED = BUILT - timedelta(minutes=5)
START = NOW - timedelta(hours=8)
GAME = SimpleNamespace(
    game_id="g1", home_team_id="NO", away_team_id="PIT",
    scheduled_start_utc=NOW + timedelta(hours=2), week=7,
)
CONFIG = next(c for c in picks.CELL_CONFIGS if c.segment == "FG" and c.market == "spread")


def _pair(
    when: datetime, line: float = 3.5, home: int = -118, away: int = 105
) -> list[OddsObservation]:
    out = []
    for side, handicap, price in (("NO", line, home), ("PIT", -line, away)):
        decimal = american_to_decimal(price)
        out.append(OddsObservation(
            observation_id=f"{side}:{when.isoformat()}:{handicap}:{price}", game_id="g1",
            provider="the_odds_api", provider_event_id="g1", bookmaker="pinnacle",
            segment=Segment.FULL_GAME, market=Market.SPREAD, side=side, line=handicap,
            american_price=price, decimal_price=decimal, implied_probability_raw=1 / decimal,
            provider_timestamp_utc=when, ingested_at_utc=when,
            is_live=False, raw_payload_ref="raw/test",
        ))
    return out


def _prediction() -> dict[str, Any]:
    return {
        "projection_source": STATS_SOURCE,
        "board_quote": {
            "bookmaker": "pinnacle", "quote_asof_utc": QUOTED.isoformat(),
            "board_built_utc": BUILT.isoformat(), "line": 3.5,
            "primary_price": -118, "secondary_price": 105,
        },
    }


def _price(observations: tuple[OddsObservation, ...]) -> TwoSidedConsensus | MarketQuoteUnavailable:
    return picks._quote_for_prediction(
        observations, prediction=_prediction(), game=GAME, config=CONFIG,
        now=NOW, max_quote_age_hours=8, research_line=None,
    )


def test_real_store_to_pricing_preserves_unchanged_board_offer(tmp_path: Path) -> None:
    store = ObservationStore(tmp_path)
    store.persist(_pair(QUOTED))
    for minute in range(1, 21):
        store.persist(_pair(BUILT + timedelta(minutes=minute)))
    records: Any = [SimpleNamespace(game=GAME)]
    old_evidence = picks._latest_quotes(store, records, START, NOW)
    assert isinstance(_price(old_evidence), MarketQuoteUnavailable)
    evidence = latest_quote_context(
        store, ["g1"], START, NOW,
        historical_cutoffs=board_quote_cutoffs({"g1": {"home_cover": _prediction()}}, START, NOW),
    )
    priced = _price(evidence)
    assert isinstance(priced, TwoSidedConsensus)
    assert priced.quote_asof_utc == QUOTED
    assert priced.method == picks.BOARD_QUOTE_METHOD
    assert len(evidence) == 4


@pytest.mark.parametrize("line,home,away,reason", [
    (2.5, -110, -110, "moved the line"),
    (3.5, -140, 120, "moved the price"),
])
def test_material_moves_still_reject_the_old_displayed_offer(
    tmp_path: Path, line: float, home: int, away: int, reason: str,
) -> None:
    store = ObservationStore(tmp_path)
    store.persist(_pair(QUOTED))
    store.persist(_pair(NOW - timedelta(minutes=1), line, home, away))
    evidence = latest_quote_context(store, ["g1"], START, NOW, historical_cutoffs=[BUILT])
    priced = _price(evidence)
    assert isinstance(priced, MarketQuoteUnavailable)
    assert reason in priced.reason


def test_card_builder_requests_its_actual_board_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    loader = MagicMock(return_value=picks.PipelineArtifacts(status="LOADED", directory=tmp_path))
    monkeypatch.setattr(picks, "_load_latest_pipeline_artifacts", loader)
    schedule = MagicMock()
    schedule.fetch.return_value.records = ()
    monkeypatch.setattr(picks, "NflverseSchedules", MagicMock(return_value=schedule))
    monkeypatch.setattr(picks, "_candidate_records", MagicMock(
        return_value=([SimpleNamespace(game=GAME)], "test game")
    ))
    monkeypatch.setattr(picks, "_load_board", MagicMock(return_value={}))
    monkeypatch.setattr(picks, "overlay_stats_predictions", MagicMock(
        return_value={"g1": {"home_cover": _prediction()}}
    ))
    reader = MagicMock(return_value=())
    monkeypatch.setattr(picks, "latest_quote_context", reader)
    monkeypatch.setattr(picks, "_evaluate_candidates", MagicMock(return_value=([], [], [], [])))
    monkeypatch.setattr(picks, "_build_model_diagnostics", MagicMock(return_value={"games": []}))
    monkeypatch.setattr(picks, "_human_summary", MagicMock(return_value={}))
    store = ObservationStore(tmp_path)
    card = picks.build_today_pick_card(tmp_path, season=2026, now_utc=NOW, observation_store=store)
    reader.assert_called_once_with(store, ["g1"], START, NOW, historical_cutoffs=(BUILT,))
    assert card.payload["staking_policy"] == "PASS"
    assert card.payload["official_bet_count"] == 0
