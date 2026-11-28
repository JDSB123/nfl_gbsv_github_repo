from datetime import UTC, datetime, timedelta
from pathlib import Path

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation
from gbsv_nfl.evaluation.clv_report import (
    GameMeta,
    build_clv_report,
    game_signed_clv_across_books,
    target_to_cell,
)
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.observations import ObservationStore

KICKOFF = datetime(2026, 9, 22, 0, tzinfo=UTC)


def _quote(
    stamp: datetime,
    side: str,
    price: float,
    *,
    bookmaker: str = "book",
    game_id: str = "g1",
    market: Market = Market.MONEYLINE,
    segment: Segment = Segment.FULL_GAME,
    line: float | None = None,
) -> OddsObservation:
    return OddsObservation(
        observation_id=f"{game_id}:{bookmaker}:{stamp.isoformat()}:{side}",
        game_id=game_id,
        provider="the_odds_api",
        provider_event_id="event-1",
        bookmaker=bookmaker,
        segment=segment,
        market=market,
        side=side,
        line=line,
        american_price=None,
        decimal_price=price,
        implied_probability_raw=1 / price,
        provider_timestamp_utc=stamp,
        ingested_at_utc=stamp,
        is_live=False,
        raw_payload_ref="raw/test",
    )


def test_target_to_cell_covers_all_fifteen_cells() -> None:
    cells = set()
    for base, market in (
        ("home_win", Market.MONEYLINE),
        ("home_cover", Market.SPREAD),
        ("over", Market.TOTAL),
        ("away_team_total", Market.AWAY_TEAM_TOTAL),
        ("home_team_total", Market.HOME_TEAM_TOTAL),
    ):
        for suffix, segment in (
            ("", Segment.FULL_GAME),
            ("_1h", Segment.FIRST_HALF),
            ("_1q", Segment.FIRST_QUARTER),
        ):
            assert target_to_cell(f"{base}{suffix}") == (segment, market)
            cells.add((segment, market))
    assert len(cells) == 15


def test_game_signed_clv_medians_across_books() -> None:
    opening = KICKOFF - timedelta(hours=6)
    closing = KICKOFF - timedelta(minutes=10)
    observations = (
        # book A: home steams in (positive CLV for home)
        _quote(opening, "IND", 2.0, bookmaker="A"),
        _quote(opening, "BAL", 2.0, bookmaker="A"),
        _quote(closing, "IND", 1.8, bookmaker="A"),
        _quote(closing, "BAL", 2.2, bookmaker="A"),
        # book B: home drifts out (negative CLV for home)
        _quote(opening, "IND", 1.8, bookmaker="B"),
        _quote(opening, "BAL", 2.2, bookmaker="B"),
        _quote(closing, "IND", 2.0, bookmaker="B"),
        _quote(closing, "BAL", 2.0, bookmaker="B"),
    )
    meta = GameMeta(home_team_id="IND", away_team_id="BAL", kickoff_utc=KICKOFF)
    signed = game_signed_clv_across_books(
        observations,
        game_id="g1",
        segment=Segment.FULL_GAME,
        market=Market.MONEYLINE,
        meta=meta,
        selection_side="home",
    )
    assert signed is not None
    # Symmetric opposite moves around a fair 50/50 median to ~0.
    assert abs(signed) < 1e-9


def test_build_clv_report_aggregates_beat_close() -> None:
    opening = KICKOFF - timedelta(hours=6)
    closing = KICKOFF - timedelta(minutes=10)
    observations = (
        _quote(opening, "IND", 2.0),
        _quote(opening, "BAL", 2.0),
        _quote(closing, "IND", 1.8),
        _quote(closing, "BAL", 2.2),
    )
    predictions = [{"game_id": "g1", "target": "home_win", "side": "home"}]
    game_meta = {"g1": GameMeta(home_team_id="IND", away_team_id="BAL", kickoff_utc=KICKOFF)}
    report = build_clv_report(predictions, game_meta, observations)

    assert report.games_with_meta == 1
    assert report.games_scored == 1
    assert report.beat_close_games == 1
    assert report.beat_close_rate == 1.0
    assert len(report.cells) == 15
    scored = [c for c in report.cells if c.games_scored > 0]
    assert len(scored) == 1
    assert scored[0].segment == Segment.FULL_GAME.value
    assert scored[0].market == Market.MONEYLINE.value
    assert scored[0].beat_close_rate == 1.0


def test_build_clv_report_skips_games_without_meta() -> None:
    observations = (_quote(KICKOFF - timedelta(hours=1), "IND", 2.0),)
    predictions = [{"game_id": "missing", "target": "home_win", "side": "home"}]
    report = build_clv_report(predictions, {}, observations)
    assert report.games_with_meta == 0
    assert report.games_scored == 0
    assert report.beat_close_rate is None


def test_build_clv_report_records_line_changed_reason() -> None:
    from gbsv_nfl.evaluation.clv_report import REASON_LINE_CHANGED

    opening = KICKOFF - timedelta(hours=6)
    closing = KICKOFF - timedelta(minutes=10)
    observations = (
        _quote(opening, "IND", 1.91, market=Market.SPREAD, line=-2.5),
        _quote(opening, "BAL", 1.91, market=Market.SPREAD, line=2.5),
        _quote(closing, "IND", 1.91, market=Market.SPREAD, line=-3.5),
        _quote(closing, "BAL", 1.91, market=Market.SPREAD, line=3.5),
    )
    predictions = [{"game_id": "g1", "target": "home_cover", "side": "home"}]
    game_meta = {"g1": GameMeta(home_team_id="IND", away_team_id="BAL", kickoff_utc=KICKOFF)}
    report = build_clv_report(predictions, game_meta, observations)

    assert report.games_scored == 0
    assert report.unavailable_reasons.get(REASON_LINE_CHANGED) == 1
    spread_cell = next(
        c
        for c in report.cells
        if c.segment == Segment.FULL_GAME.value and c.market == Market.SPREAD.value
    )
    assert spread_cell.unavailable_reasons.get(REASON_LINE_CHANGED) == 1


def test_build_clv_report_records_no_observations_reason() -> None:
    from gbsv_nfl.evaluation.clv_report import REASON_NO_OBSERVATIONS

    # Observation exists for moneyline only; the total cell has no prints.
    observations = (
        _quote(KICKOFF - timedelta(hours=1), "IND", 2.0),
        _quote(KICKOFF - timedelta(hours=1), "BAL", 2.0),
    )
    predictions = [{"game_id": "g1", "target": "over", "side": "over"}]
    game_meta = {"g1": GameMeta(home_team_id="IND", away_team_id="BAL", kickoff_utc=KICKOFF)}
    report = build_clv_report(predictions, game_meta, observations)

    assert report.games_scored == 0
    assert report.unavailable_reasons.get(REASON_NO_OBSERVATIONS) == 1


def test_write_clv_report_is_resilient_and_always_writes_json(tmp_path: Path) -> None:
    import json

    from gbsv_nfl import cli

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    # Intentionally missing predictions.json/features.json: must not raise.
    settings = Settings(gbsv_nfl_data_dir=tmp_path)
    cli._write_clv_report(settings, run_dir)

    report_path = run_dir / "clv_report.json"
    assert report_path.exists()
    payload = json.loads(report_path.read_text())
    assert "error" in payload
    assert payload["note"] == "read-only diagnostic; not a promotion gate"


def test_per_prediction_clv_populates_real_values_and_reasons() -> None:
    from gbsv_nfl.evaluation.clv_report import REASON_NO_OBSERVATIONS, per_prediction_clv

    opening = KICKOFF - timedelta(hours=6)
    closing = KICKOFF - timedelta(minutes=10)
    observations = (
        # g1 moneyline: home steams in -> positive CLV for home.
        _quote(opening, "IND", 2.0, game_id="g1"),
        _quote(opening, "BAL", 2.0, game_id="g1"),
        _quote(closing, "IND", 1.8, game_id="g1"),
        _quote(closing, "BAL", 2.2, game_id="g1"),
    )
    predictions: list[dict[str, object]] = [
        {"game_id": "g1", "target": "home_win", "side": "home"},
        # g1 total has no captured prints -> no_observations reason.
        {"game_id": "g1", "target": "over", "side": "over"},
        # g2 has meta but no prints at all.
        {"game_id": "g2", "target": "home_win", "side": "home"},
        # invalid side is skipped entirely (caller keeps its existing value).
        {"game_id": "g1", "target": "home_cover", "side": None},
    ]
    game_meta = {
        "g1": GameMeta(home_team_id="IND", away_team_id="BAL", kickoff_utc=KICKOFF),
        "g2": GameMeta(home_team_id="KC", away_team_id="DEN", kickoff_utc=KICKOFF),
    }
    outcomes = per_prediction_clv(predictions, game_meta, observations)

    scored = outcomes[("g1", "home_win")]
    assert scored.signed_clv is not None
    assert scored.signed_clv > 0.0
    assert scored.unavailable_reason is None

    assert outcomes[("g1", "over")].signed_clv is None
    assert outcomes[("g1", "over")].unavailable_reason == REASON_NO_OBSERVATIONS
    assert outcomes[("g2", "home_win")].unavailable_reason == REASON_NO_OBSERVATIONS
    # Invalid side row is omitted so the caller does not overwrite its value.
    assert ("g1", "home_cover") not in outcomes


def test_enrich_predictions_with_clv_replaces_placeholders(tmp_path: Path) -> None:
    import json

    from gbsv_nfl import cli

    opening = KICKOFF - timedelta(hours=6)
    closing = KICKOFF - timedelta(minutes=10)
    observations = [
        _quote(opening, "IND", 2.0, game_id="g1"),
        _quote(opening, "BAL", 2.0, game_id="g1"),
        _quote(closing, "IND", 1.8, game_id="g1"),
        _quote(closing, "BAL", 2.2, game_id="g1"),
    ]
    data_dir = tmp_path
    store = ObservationStore(data_dir)
    store.persist(observations)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    features = [
        {
            "game_id": "g1",
            "home_team_id": "IND",
            "away_team_id": "BAL",
            "kickoff_utc": KICKOFF.isoformat(),
        }
    ]
    (run_dir / "features.json").write_text(json.dumps(features))

    predictions: list[dict[str, object]] = [
        {
            "game_id": "g1",
            "target": "home_win",
            "side": "home",
            "clv": None,
            "clv_unavailable_reason": "signed CLV requires two same-book prints",
        }
    ]
    settings = Settings(gbsv_nfl_data_dir=data_dir)
    cli._enrich_predictions_with_clv(settings, run_dir, predictions)

    assert predictions[0]["clv"] is not None
    assert float(predictions[0]["clv"]) > 0.0  # type: ignore[arg-type]
    assert "clv_unavailable_reason" not in predictions[0]




def test_enrich_uses_this_runs_features_not_a_concurrently_overwritten_file(
    tmp_path: Path,
) -> None:
    import json

    from gbsv_nfl import cli

    opening = KICKOFF - timedelta(hours=6)
    closing = KICKOFF - timedelta(minutes=10)
    ObservationStore(tmp_path).persist(
        [
            _quote(opening, "IND", 2.0, game_id="g1"),
            _quote(opening, "BAL", 2.0, game_id="g1"),
            _quote(closing, "IND", 1.8, game_id="g1"),
            _quote(closing, "BAL", 2.2, game_id="g1"),
        ]
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    this_run: list[dict[str, object]] = [
        {
            "game_id": "g1",
            "home_team_id": "IND",
            "away_team_id": "BAL",
            "kickoff_utc": KICKOFF.isoformat(),
            # Decided 3h before kickoff: entry is the opener, close moves toward home.
            "feature_as_of_utc": (KICKOFF - timedelta(hours=3)).isoformat(),
        }
    ]
    # A concurrent same-day run overwrote the shared file with a decision time that
    # predates every snapshot (CLV would be unavailable if this file were read).
    other_run = [dict(this_run[0], feature_as_of_utc=(KICKOFF - timedelta(days=3)).isoformat())]
    (run_dir / "features.json").write_text(json.dumps(other_run))
    predictions: list[dict[str, object]] = [
        {"game_id": "g1", "target": "home_win", "side": "home", "clv": None}
    ]
    cli._enrich_predictions_with_clv(
        Settings(gbsv_nfl_data_dir=tmp_path), run_dir, predictions, features=this_run
    )
    assert predictions[0]["clv"] is not None and float(predictions[0]["clv"]) > 0.0  # type: ignore[arg-type]
