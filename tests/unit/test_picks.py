import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest

from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import CanonicalGame, GameStatus, OddsObservation
from gbsv_nfl.evaluation.picks import (
    CELL_CONFIGS,
    build_today_pick_card,
    write_today_pick_card,
)
from gbsv_nfl.models.bakeoff import PRODUCTION_VARIANTS
from gbsv_nfl.models.feature_policy import MODEL_INPUT_POLICY_VERSION
from gbsv_nfl.models.quality import CLV_CANDIDATE_QUALITY
from gbsv_nfl.providers.nflverse import NflverseScheduleRecord
from gbsv_nfl.storage.observations import ObservationStore

NOW = datetime(2026, 9, 9, 23, 0, tzinfo=UTC)
KICKOFF = datetime(2026, 9, 10, 0, 20, tzinfo=UTC)
QUOTE_TS = datetime(2026, 9, 9, 22, 0, tzinfo=UTC)
HOME = "Indianapolis Colts"
AWAY = "Baltimore Ravens"


@pytest.fixture
def open_segment_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise 1H/1Q pick mechanics as if a segment model had passed its gate."""
    import gbsv_nfl.evaluation.picks as picks_module

    monkeypatch.setattr(picks_module, "NO_SKILL_SEGMENTS", frozenset())


@pytest.fixture(autouse=True)
def _artifact_projection_source(request: pytest.FixtureRequest) -> Any:
    """Pricing-mechanics tests drive mu/sigma through the artifact directly.

    Production overlays every projection with the board's stats-only score
    (``overlay_stats_predictions``); tests marked ``stats_source`` exercise that path.
    """
    if request.node.get_closest_marker("stats_source"):
        yield
        return
    with patch(
        "gbsv_nfl.evaluation.picks.overlay_stats_predictions",
        side_effect=lambda by_game, _board, _ids: by_game,
    ):
        yield


def _record(
    game_id: str = "game-1",
    scheduled_start_utc: datetime = KICKOFF,
) -> NflverseScheduleRecord:
    game = CanonicalGame(
        game_id=game_id,
        season=2026,
        season_type="REG",
        week=1,
        scheduled_start_utc=scheduled_start_utc,
        home_team_id="IND",
        away_team_id="BAL",
        status=GameStatus.SCHEDULED,
        created_at_utc=datetime(2026, 9, 1, tzinfo=UTC),
        updated_at_utc=datetime(2026, 9, 1, tzinfo=UTC),
    )
    return cast(NflverseScheduleRecord, SimpleNamespace(game=game))


def _obs(
    *,
    game_id: str = "game-1",
    segment: Segment,
    market: Market,
    side: str,
    decimal_price: float,
    line: float | None = None,
    bookmaker: str = "draftkings",
    ts: datetime = QUOTE_TS,
    is_live: bool = False,
) -> OddsObservation:
    return OddsObservation(
        observation_id=f"{game_id}:{bookmaker}:{segment.value}:{market.value}:{side}:{ts.isoformat()}",
        game_id=game_id,
        provider="the_odds_api",
        provider_event_id="evt-1",
        bookmaker=bookmaker,
        segment=segment,
        market=market,
        side=side,
        line=line,
        american_price=None,
        decimal_price=decimal_price,
        implied_probability_raw=1.0 / decimal_price,
        provider_timestamp_utc=ts,
        ingested_at_utc=ts,
        is_live=is_live,
        raw_payload_ref="raw/test",
    )


def _two_sided(
    *,
    segment: Segment,
    market: Market,
    p_home: float,
    line: float | None = None,
    game_id: str = "game-1",
    bookmaker: str = "draftkings",
) -> list[OddsObservation]:
    """Fair (vig-free) two-sided quote so the no-vig consensus equals ``p_home``."""
    if market in {Market.MONEYLINE, Market.SPREAD}:
        primary, secondary = HOME, AWAY
        primary_line, secondary_line = line, (-line if line is not None else None)
    else:
        primary, secondary = "Over", "Under"
        primary_line, secondary_line = line, line
    return [
        _obs(
            game_id=game_id,
            segment=segment,
            market=market,
            side=primary,
            line=primary_line,
            decimal_price=1.0 / p_home,
            bookmaker=bookmaker,
        ),
        _obs(
            game_id=game_id,
            segment=segment,
            market=market,
            side=secondary,
            line=secondary_line,
            decimal_price=1.0 / (1.0 - p_home),
            bookmaker=bookmaker,
        ),
    ]


def _prediction(target: str, p: float, **extra: Any) -> dict[str, Any]:
    return {
        "game_id": "game-1",
        "target": target,
        "p_calibrated": p,
        "model_quality": "candidate_v1",
        "model_feature_family": "context_market_injury_h2h_v2",
        "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
        "model_variant": PRODUCTION_VARIANTS.get(target),
        "model_feature_count": 12,
        "clv": None,
        **extra,
    }


def _write_artifacts(
    data_dir: Path,
    predictions: list[dict[str, Any]],
    *,
    features: list[dict[str, Any]] | None = None,
    model_quality: dict[str, Any] | None = None,
    pipeline_manifest: dict[str, Any] | None = None,
) -> None:
    pipeline_dir = data_dir / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    if pipeline_manifest is None:  # artifacts without a manifest are ignored
        pipeline_manifest = {"season": 2026, "run_completed_utc": NOW.isoformat()}
    features = features or [
        {
            "game_id": "game-1",
            "season": 2026,
            "week": 1,
            "home_team_id": "IND",
            "away_team_id": "BAL",
            "home_moneyline": 145,
            "away_moneyline": -175,
        }
    ]
    (pipeline_dir / "features.json").write_text(json.dumps(features), encoding="utf-8")
    (pipeline_dir / "predictions.json").write_text(json.dumps(predictions), encoding="utf-8")
    if model_quality is not None:
        (pipeline_dir / "model_quality.json").write_text(
            json.dumps(model_quality), encoding="utf-8"
        )
    if pipeline_manifest is not None:
        (pipeline_dir / "pipeline_run.json").write_text(
            json.dumps(pipeline_manifest), encoding="utf-8"
        )


def _cell(payload: dict[str, Any], segment: str, market: str) -> dict[str, Any]:
    rows: list[dict[str, Any]] = [
        row for row in payload["games"] if row["segment"] == segment and row["market"] == market
    ]
    assert len(rows) == 1
    return rows[0]


def _score_projection_predictions(*, joint: bool) -> list[dict[str, Any]]:
    predictions: list[dict[str, Any]] = []
    segment_scores = {
        "1Q": {"mu_home": 4.5, "mu_away": 3.5, "sigma_home": 2.0, "sigma_away": 2.0, "rho": 0.1},
        "1H": {"mu_home": 11.0, "mu_away": 10.0, "sigma_home": 4.0, "sigma_away": 4.0, "rho": 0.1},
        "FG": {"mu_home": 24.0, "mu_away": 21.0, "sigma_home": 7.0, "sigma_away": 7.0, "rho": 0.1},
    }
    for config in CELL_CONFIGS:
        assert config.target is not None
        target = config.target
        prediction = _prediction(
            target,
            0.53,
            model_kind="classification" if config.market == "moneyline" else "regression",
            model_quality="candidate_v3_score_route",
            model_quality_blockers=[],
            model_variant=("joint:curated_ridge" if joint else PRODUCTION_VARIANTS[target]),
            joint_score=segment_scores[config.segment],
            mu=24.0,
            sigma=7.0,
        )
        predictions.append(prediction)
    return predictions


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_build_today_pick_card_emits_tracking_lean(mock_schedules: object, tmp_path: Path) -> None:
    _write_artifacts(tmp_path, [_prediction("home_win", 0.53, clv=float("nan"))])
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FULL_GAME, market=Market.MONEYLINE, p_home=0.38)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    assert result.payload["staking_policy"] == "PASS"
    assert result.payload["official_bet_count"] == 0
    assert result.payload["tracking_lean_count"] == 1
    assert result.payload["pick_count"] == 1
    lean = result.payload["tracking_leans"][0]
    assert lean["decision"] == "LEAN"
    assert lean["pick_team_id"] == "IND"
    assert lean["market_probability_method"] == "consensus_no_vig"
    assert lean["market_book_count"] == 1
    assert lean["market_books"] == ["draftkings"]
    assert lean["market_quote_asof_utc"] == QUOTE_TS.isoformat()
    assert lean["p_market_home_no_vig"] == pytest.approx(0.38, abs=1e-6)
    assert lean["model_feature_family"] == "context_market_injury_h2h_v2"
    # Dashboard-facing: the selected side's book price (home at 1/0.38 decimal -> +163)
    assert lean["selected_price"] == 163
    assert lean["selected_price_source"] == "median_consensus_book_price_at_line_used"
    assert result.payload["date"] == "2026-09-09"
    assert result.payload["run_id"] == "pipeline-2026-09-09"
    assert result.payload["model_version"] == "context_market_injury_h2h_v2"
    assert result.payload["candidate_window"]["candidate_game_count"] == 1
    assert result.payload["quote_window"]["max_quote_age_hours"] == 8


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_pick_card_human_summary_is_additive_and_readable(
    mock_schedules: object, tmp_path: Path
) -> None:
    _write_artifacts(tmp_path, [_prediction("home_win", 0.53, clv=float("nan"))])
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FULL_GAME, market=Market.MONEYLINE, p_home=0.38)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    # Additive: raw dashboard contract keys are preserved alongside the summary.
    assert "games" in result.payload
    assert "tracking_leans" in result.payload
    summary = result.payload["human_summary"]
    assert isinstance(summary["headline"], str) and summary["headline"]
    assert summary["action"] in {"NO_BET", "BET_AVAILABLE"}
    assert summary["odds_freshness"]["status"] == "FRESH"
    assert summary["odds_freshness"]["fresh_quote_count"] >= 1
    assert summary["odds_freshness"]["window_hours"] == 8
    assert len(summary["games"]) == 1
    game = summary["games"][0]
    assert " @ " in game["matchup"]
    assert "kickoff_central" in game
    assert isinstance(game["status"], str) and game["status"]


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_pick_card_exposes_safe_model_diagnostics_for_all_cells(
    mock_schedules: object, tmp_path: Path
) -> None:
    _write_artifacts(
        tmp_path,
        [
            _prediction(
                "home_win",
                0.53,
                p_raw=0.51,
                line_used=1.9,
                model_feature_columns=[
                    "rest_diff",
                    "epa_net_diff_5",
                    "home_qb_id",
                    "home_qb_starts_prior",
                ],
            )
        ],
        features=[
            {
                "game_id": "game-1",
                "season": 2026,
                "week": 1,
                "home_team_id": "IND",
                "away_team_id": "BAL",
                "rest_home": 7,
                "rest_away": 4,
                "rest_diff": 3,
                "short_week": False,
                "div_game": False,
                "home_margin_roll_5": 4.2,
                "away_margin_roll_5": -1.6,
                "epa_net_diff_5": 6.5,
                "home_red_zone_td_rate_roll_5": 0.62,
                "away_red_zone_td_rate_roll_5": 0.47,
                "home_third_down_conv_rate_roll_5": 0.42,
                "away_third_down_conv_rate_roll_5": 0.36,
                "home_qb_out_prior": 0,
                "away_qb_out_prior": 1,
                "home_key_player_out_ids_prior": ["player-id-not-public"],
                "away_key_player_out_ids_prior": [],
                "temp": 68.0,
                "wind": 7.0,
                "weather_source": "virtual_crossing",
                "market_home_prob_novig": 0.51,
                "home_qb_name": "must-not-be-published",
                "home_score": 99,
            }
        ],
        model_quality={
            "model_quality": "candidate_v3_context_market_injury_h2h_market_anchor",
            "quality_blockers": [],
            "target_quality": {
                "home_win": {
                    "model_kind": "classification",
                    "model_quality": "candidate_v3_context_market_injury_h2h_market_anchor",
                    "quality_blockers": [],
                    "metrics": {"logloss_model": 0.61, "skill_vs_market": 0.01},
                }
            },
        },
        pipeline_manifest={"season": 2026, "run_completed_utc": NOW.isoformat()},
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    diagnostics = result.payload["model_diagnostics"]
    assert diagnostics["schema_version"] == "nfl-model-diagnostics-v1"
    assert diagnostics["pipeline"] == {
        "run_id": "pipeline-2026-09-09",
        "run_completed_utc": NOW.isoformat(),
        "manifest_validated": True,
        "artifact_status": "LOADED",
        "model_quality_available": True,
        "overall_model_quality": "candidate_v3_context_market_injury_h2h_market_anchor",
        "overall_quality_blockers": [],
    }
    game = diagnostics["games"][0]
    assert game["cell_count"] == 15
    assert len(game["cells"]) == 15
    moneyline = next(
        cell for cell in game["cells"] if cell["segment"] == "FG" and cell["market"] == "moneyline"
    )
    assert moneyline["decision"] == "DATA_QUALITY_BLOCK"
    assert moneyline["model"] == {
        "available": False,
        "kind": "classification",
        "quality": "candidate_v1",
        "quality_blockers": [],
        "quality_metrics": {"logloss_model": 0.61, "skill_vs_market": 0.01},
        "feature_family": "context_market_injury_h2h_v2",
        "input_policy_version": MODEL_INPUT_POLICY_VERSION,
        "input_policy_current": True,
        "variant": "independent:curated_ridge",
        "feature_count": 12,
        "feature_columns": ["rest_diff", "epa_net_diff_5", "home_qb_starts_prior"],
        "withheld_feature_column_count": 1,
        "unverified_pre_event_feature_columns": ["home_qb_starts_prior"],
        "reason": "prediction uses model features without verified pre-event availability",
        "blocked_model_feature_columns": ["home_qb_starts_prior"],
    }
    assert moneyline["quote_context"]["available"] is False
    assert moneyline["quote_context"]["model_probability_at_live_line"] is None
    # No board here: the retained Stack B row is the labelled fallback source.
    summary = game["feature_summary"]
    assert summary["available"] is True
    assert summary["source"] == "stack_b_retained_feature_row"
    assert summary["board_joint"]["available"] is False
    assert summary["reason"] == summary["board_joint"]["reason"]
    feature_summary = summary["stack_b_fallback"]
    assert "provenance only" in feature_summary["provenance"]
    assert feature_summary["artifact_feature_as_of_utc"] is None
    assert feature_summary["feature_as_of_status"] == "NOT_RECORDED"
    assert feature_summary["context"]["rest_difference_days"] == 3
    assert feature_summary["form"]["epa_net_difference_roll_5"] == 6.5
    assert feature_summary["pbp_efficiency_prior_five_completed_games"] == {
        "window": "same_season_prior_five_completed_games",
        "home_red_zone_td_rate": 0.62,
        "away_red_zone_td_rate": 0.47,
        "home_red_zone_td_rate_allowed": None,
        "away_red_zone_td_rate_allowed": None,
        "home_third_down_conversion_rate": 0.42,
        "away_third_down_conversion_rate": 0.36,
        "home_third_down_conversion_rate_allowed": None,
        "away_third_down_conversion_rate_allowed": None,
        "home_fourth_down_conversion_rate": None,
        "away_fourth_down_conversion_rate": None,
        "home_fourth_down_conversion_rate_allowed": None,
        "away_fourth_down_conversion_rate_allowed": None,
    }
    assert feature_summary["injuries"]["home_key_player_out_count"] == 1
    assert feature_summary["weather"]["temperature_f"] == 68.0
    serialized = json.dumps(feature_summary)
    assert "must-not-be-published" not in serialized
    assert "player-id-not-public" not in serialized
    assert "home_score" not in serialized
    score_projection = game["score_projection"]
    assert score_projection["available"] is False
    assert score_projection["coherent"] is False
    assert score_projection["segments"][2]["segment"] == "FG"
    assert score_projection["segments"][2]["home_expected_points"] is None


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_score_projection_never_synthesizes_independent_market_models(
    mock_schedules: object, tmp_path: Path
) -> None:
    _write_artifacts(tmp_path, _score_projection_predictions(joint=False))
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    projection = result.payload["model_diagnostics"]["games"][0]["score_projection"]
    assert projection["available"] is False
    full_game = next(item for item in projection["segments"] if item["segment"] == "FG")
    assert full_game["source_status"] == "UNAVAILABLE_NO_ACTIVE_COMPATIBLE_JOINT_ROUTE"
    assert full_game["home_expected_points"] is None
    assert full_game["away_expected_points"] is None


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_score_projection_exposes_only_complete_validated_active_joint_routes(
    mock_schedules: object, tmp_path: Path
) -> None:
    joint_routes = {config.target: "joint:curated_ridge" for config in CELL_CONFIGS}
    with patch.dict(PRODUCTION_VARIANTS, joint_routes):
        _write_artifacts(tmp_path, _score_projection_predictions(joint=True))
        mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

        result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    projection = result.payload["model_diagnostics"]["games"][0]["score_projection"]
    assert projection["available"] is True
    assert projection["coherent"] is True
    full_game = next(item for item in projection["segments"] if item["segment"] == "FG")
    assert full_game == {
        "available": True,
        "coherent": True,
        "reason": None,
        "source_status": "VALIDATED_ACTIVE_JOINT_SCORE_MODEL",
        "segment": "FG",
        "home_expected_points": 24.0,
        "away_expected_points": 21.0,
        "total_expected_points": 45.0,
        "margin_expected_points": 3.0,
        "model_route": "joint:curated_ridge",
        "model_feature_family": "context_market_injury_h2h_v2",
        "quality": {
            "by_target": {
                "home_cover": "candidate_v3_score_route",
                "over": "candidate_v3_score_route",
                "home_win": "candidate_v3_score_route",
                "away_team_total": "candidate_v3_score_route",
                "home_team_total": "candidate_v3_score_route",
            }
        },
    }


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_score_projection_redacts_policy_incompatible_joint_artifact(
    mock_schedules: object, tmp_path: Path
) -> None:
    joint_routes = {config.target: "joint:curated_ridge" for config in CELL_CONFIGS}
    predictions = _score_projection_predictions(joint=True)
    next(prediction for prediction in predictions if prediction["target"] == "home_cover")[
        "model_input_policy_version"
    ] = "pre_event_inputs_v0"
    with patch.dict(PRODUCTION_VARIANTS, joint_routes):
        _write_artifacts(tmp_path, predictions)
        mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

        result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    projection = result.payload["model_diagnostics"]["games"][0]["score_projection"]
    full_game = next(item for item in projection["segments"] if item["segment"] == "FG")
    assert projection["available"] is False
    assert full_game["source_status"] == "UNAVAILABLE_POLICY_BLOCK"
    assert full_game["total_expected_points"] is None


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_build_today_pick_card_blocks_unverified_model_features(
    mock_schedules: object, tmp_path: Path
) -> None:
    _write_artifacts(
        tmp_path,
        [
            _prediction(
                "home_win",
                0.53,
                model_feature_columns=["home_qb_starts_prior", "ref_games_prior_missing"],
            )
        ],
    )
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FULL_GAME, market=Market.MONEYLINE, p_home=0.38)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    row = _cell(result.payload, "FG", "moneyline")
    assert row["decision"] == "DATA_QUALITY_BLOCK"
    assert row["blocked_model_feature_columns"] == [
        "home_qb_starts_prior",
        "ref_games_prior_missing",
    ]
    assert result.payload["tracking_lean_count"] == 0


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_build_today_pick_card_blocks_artifact_without_current_input_policy(
    mock_schedules: object, tmp_path: Path
) -> None:
    _write_artifacts(
        tmp_path,
        [_prediction("home_win", 0.53, model_input_policy_version="pre_event_inputs_v0")],
    )
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FULL_GAME, market=Market.MONEYLINE, p_home=0.38)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    row = _cell(result.payload, "FG", "moneyline")
    assert row["decision"] == "DATA_QUALITY_BLOCK"
    assert row["reason"] == "prediction artifact uses an unknown or obsolete pre-event input policy"
    assert row["artifact_model_input_policy_version"] == "pre_event_inputs_v0"
    assert row["required_model_input_policy_version"] == MODEL_INPUT_POLICY_VERSION
    assert result.payload["tracking_lean_count"] == 0
    diagnostic = next(
        cell
        for cell in result.payload["model_diagnostics"]["games"][0]["cells"]
        if cell["segment"] == "FG" and cell["market"] == "moneyline"
    )
    assert diagnostic["model"]["available"] is False
    assert diagnostic["model"]["reason"] == (
        "prediction artifact uses an unknown or obsolete pre-event input policy"
    )
    assert "p_calibrated_at_artifact_line" not in diagnostic["model"]


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_build_today_pick_card_blocks_artifact_with_obsolete_variant(
    mock_schedules: object, tmp_path: Path
) -> None:
    _write_artifacts(
        tmp_path,
        [_prediction("home_win_1q", 0.53, model_variant="joint:full_ridge")],
    )
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FIRST_QUARTER, market=Market.MONEYLINE, p_home=0.38)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    row = _cell(result.payload, "1Q", "moneyline")
    assert row["decision"] == "DATA_QUALITY_BLOCK"
    assert row["reason"] == (
        "prediction artifact variant does not match the active production policy"
    )
    assert row["artifact_model_variant"] == "joint:full_ridge"
    assert row["required_model_variant"] == "independent:curated_ridge"
    assert result.payload["tracking_lean_count"] == 0


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_build_today_pick_card_rejects_unapproved_staking_override(
    mock_schedules: object, tmp_path: Path
) -> None:
    _write_artifacts(tmp_path, [_prediction("home_win", 0.53)])
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FULL_GAME, market=Market.MONEYLINE, p_home=0.38)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(
        tmp_path, season=2026, now_utc=NOW, lookahead_hours=24, unlock_staking=True
    )

    assert result.payload["staking_policy"] == "PASS"
    assert result.payload["staking_override_requested"] is True
    assert result.payload["staking_override_status"] == (
        "REJECTED_MISSING_CLV_AND_RISK_POLICY_EVIDENCE"
    )
    assert result.payload["official_bet_count"] == 0
    assert result.payload["tracking_lean_count"] == 1
    assert result.payload["picks"][0]["decision"] == "LEAN"


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_build_today_pick_card_passes_when_edge_is_below_threshold(
    mock_schedules: object, tmp_path: Path
) -> None:
    _write_artifacts(tmp_path, [_prediction("home_win", 0.53)])
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FULL_GAME, market=Market.MONEYLINE, p_home=0.51)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    assert result.payload["tracking_lean_count"] == 0
    assert result.payload["picks"] == []
    row = _cell(result.payload, "FG", "moneyline")
    assert row["decision"] == "PASS"
    assert row["edge"] < 0.03


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_build_today_pick_card_never_backs_the_projected_loser(
    mock_schedules: object, tmp_path: Path
) -> None:
    # Home projected to win (53%) but priced at 61%: the away side has the value edge, yet
    # the model says it loses. Owner rule 2026-12-08: the side is the projected winner, and
    # its negative edge makes the cell a PASS, never an away pick.
    _write_artifacts(tmp_path, [_prediction("home_win", 0.53)])
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FULL_GAME, market=Market.MONEYLINE, p_home=0.61)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    assert result.payload["tracking_lean_count"] == 0
    assert result.payload["picks"] == []
    (pick,) = [
        row
        for row in result.payload["games"]
        if row["segment"] == "FG" and row["market"] == "moneyline"
    ]
    assert pick["side"] == "home"
    assert pick["decision"] == "PASS"
    assert pick["edge"] < 0


@pytest.mark.usefixtures("open_segment_gates")
@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_build_today_pick_card_emits_multi_segment_picks(
    mock_schedules: object, tmp_path: Path
) -> None:
    _write_artifacts(
        tmp_path,
        [
            _prediction("home_win", 0.52),
            _prediction("home_win_1h", 0.62, line_used=2.20, close_line=2.15, clv=0.01),
            _prediction("home_win_1q", 0.30, line_used=2.50, close_line=2.40, clv=0.02),
        ],
    )
    ObservationStore(tmp_path).persist(
        [
            *_two_sided(segment=Segment.FULL_GAME, market=Market.MONEYLINE, p_home=0.51),
            *_two_sided(segment=Segment.FIRST_HALF, market=Market.MONEYLINE, p_home=0.50),
            *_two_sided(segment=Segment.FIRST_QUARTER, market=Market.MONEYLINE, p_home=0.50),
        ]
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    assert result.payload["tracking_lean_count"] == 2
    assert {row["segment"] for row in result.payload["picks"]} == {"1H", "1Q"}
    assert any(row["segment"] == "1Q" and row["side"] == "away" for row in result.payload["picks"])
    assert _cell(result.payload, "FG", "moneyline")["decision"] == "PASS"


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_build_today_pick_card_prices_spread_and_total_from_two_sided_quotes(
    mock_schedules: object, tmp_path: Path
) -> None:
    _write_artifacts(
        tmp_path,
        [
            _prediction("home_win", 0.58),
            _prediction("home_cover", 0.56, line_used=-2.5, close_line=-2.5),
            _prediction("over", 0.59, line_used=45.5, close_line=45.5),
        ],
    )
    ObservationStore(tmp_path).persist(
        [
            *_two_sided(segment=Segment.FULL_GAME, market=Market.MONEYLINE, p_home=0.52),
            *_two_sided(segment=Segment.FULL_GAME, market=Market.SPREAD, p_home=0.50, line=-2.5),
            *_two_sided(segment=Segment.FULL_GAME, market=Market.TOTAL, p_home=0.50, line=45.5),
        ]
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    assert len(result.payload["games"]) == 15
    spread = _cell(result.payload, "FG", "spread")
    assert spread["decision"] == "LEAN"
    assert spread["side"] == "home"
    assert spread["market_probability_method"] == "consensus_no_vig"
    total = _cell(result.payload, "FG", "total")
    assert total["decision"] == "LEAN"
    assert total["side"] == "over"
    away_tt = _cell(result.payload, "FG", "away_team_total")
    assert away_tt["decision"] == "DATA_QUALITY_BLOCK"
    assert "missing prediction row for target=away_team_total" in away_tt["reason"]


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_spread_line_mismatch_blocks_instead_of_assuming_even_prior(
    mock_schedules: object, tmp_path: Path
) -> None:
    _write_artifacts(tmp_path, [_prediction("home_cover", 0.56, line_used=-2.5)])
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FULL_GAME, market=Market.SPREAD, p_home=0.50, line=-3.5)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    spread = _cell(result.payload, "FG", "spread")
    assert spread["decision"] == "DATA_QUALITY_BLOCK"
    assert "quotes both sides" in spread["reason"]
    assert spread["observed_lines"] == [-3.5]
    assert spread["candidate_book_count"] == 1
    assert result.payload["tracking_lean_count"] == 0
    assert (
        result.payload["blocked_reasons"][
            "market baseline unavailable: no bookmaker quotes both sides of FG/spread at line=-2.5"
        ]
        == 1
    )


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_missing_line_used_blocks_spread_cell(mock_schedules: object, tmp_path: Path) -> None:
    _write_artifacts(tmp_path, [_prediction("home_cover", 0.56)])
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FULL_GAME, market=Market.SPREAD, p_home=0.50, line=-2.5)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    spread = _cell(result.payload, "FG", "spread")
    assert spread["decision"] == "DATA_QUALITY_BLOCK"
    assert "no line_used" in spread["reason"]


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_single_sided_quote_never_yields_market_probability(
    mock_schedules: object, tmp_path: Path
) -> None:
    _write_artifacts(tmp_path, [_prediction("home_win", 0.53)])
    ObservationStore(tmp_path).persist(
        [
            _obs(
                segment=Segment.FULL_GAME,
                market=Market.MONEYLINE,
                side=HOME,
                decimal_price=2.6,
            )
        ]
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    row = _cell(result.payload, "FG", "moneyline")
    assert row["decision"] == "DATA_QUALITY_BLOCK"
    assert "quotes both sides" in row["reason"]


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_stale_and_live_quotes_are_excluded(mock_schedules: object, tmp_path: Path) -> None:
    _write_artifacts(tmp_path, [_prediction("home_win", 0.53)])
    stale_ts = datetime(2026, 9, 9, 10, 0, tzinfo=UTC)  # 13h before NOW
    ObservationStore(tmp_path).persist(
        [
            _obs(
                segment=Segment.FULL_GAME,
                market=Market.MONEYLINE,
                side=HOME,
                decimal_price=1 / 0.38,
                ts=stale_ts,
            ),
            _obs(
                segment=Segment.FULL_GAME,
                market=Market.MONEYLINE,
                side=AWAY,
                decimal_price=1 / 0.62,
                ts=stale_ts,
            ),
            _obs(
                segment=Segment.FULL_GAME,
                market=Market.MONEYLINE,
                side=HOME,
                decimal_price=1 / 0.38,
                is_live=True,
            ),
            _obs(
                segment=Segment.FULL_GAME,
                market=Market.MONEYLINE,
                side=AWAY,
                decimal_price=1 / 0.62,
                is_live=True,
            ),
        ]
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    row = _cell(result.payload, "FG", "moneyline")
    assert row["decision"] == "DATA_QUALITY_BLOCK"
    assert "no pre-kickoff non-live quotes" in row["reason"]


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_empty_lookahead_window_is_not_widened(mock_schedules: object, tmp_path: Path) -> None:
    _write_artifacts(tmp_path, [_prediction("home_win", 0.56)])
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FULL_GAME, market=Market.MONEYLINE, p_home=0.40)
    )
    weekend = _record(scheduled_start_utc=datetime(2026, 9, 12, 20, 20, tzinfo=UTC))
    mock_schedules.return_value.fetch.return_value.records = (weekend,)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    assert result.payload["lookahead_hours"] == 24
    assert "effective_lookahead_hours" not in result.payload
    assert "lookahead_fallback_applied" not in result.payload
    assert result.payload["candidate_window"]["candidate_game_count"] == 0
    assert "window not widened" in result.payload["candidate_window"]["note"]
    assert "2026-09-12T20:20:00+00:00" in result.payload["candidate_window"]["note"]
    assert result.payload["games"] == []
    assert result.payload["tracking_lean_count"] == 0


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_unknown_prediction_target_is_ignored(mock_schedules: object, tmp_path: Path) -> None:
    _write_artifacts(tmp_path, [_prediction("mystery_target", 0.56)])
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    card = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)
    status = card.payload["source_artifacts"]["pipeline_artifact_status"]
    assert status.startswith("IGNORED: ") and "unknown target" in status


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_non_object_artifact_row_is_ignored(mock_schedules: object, tmp_path: Path) -> None:
    pipeline_dir = tmp_path / "pipeline" / "2026-09-09"
    pipeline_dir.mkdir(parents=True)
    (pipeline_dir / "features.json").write_text(json.dumps([{"game_id": "game-1"}]))
    (pipeline_dir / "predictions.json").write_text(json.dumps([{"game_id": "game-1"}, 7]))
    (pipeline_dir / "pipeline_run.json").write_text(
        json.dumps({"season": 2026, "run_completed_utc": NOW.isoformat()})
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    card = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)
    status = card.payload["source_artifacts"]["pipeline_artifact_status"]
    assert status.startswith("IGNORED: ") and "not an object" in status


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_duplicate_prediction_row_is_ignored(mock_schedules: object, tmp_path: Path) -> None:
    _write_artifacts(tmp_path, [_prediction("home_win", 0.56), _prediction("home_win", 0.57)])
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    card = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)
    status = card.payload["source_artifacts"]["pipeline_artifact_status"]
    assert status.startswith("IGNORED: ") and "duplicate rows" in status


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_missing_pipeline_root_does_not_fail_the_card(
    mock_schedules: object, tmp_path: Path
) -> None:
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]
    card = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)
    artifacts = card.payload["source_artifacts"]
    assert artifacts["pipeline_artifact_status"] == "IGNORED: pipeline artifact root missing"
    assert artifacts["pipeline_dir"] is None
    assert card.payload["run_id"] == "board-unavailable"


def test_non_positive_windows_raise(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="lookahead_hours"):
        build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=0)
    with pytest.raises(ValueError, match="max_quote_age_hours"):
        build_today_pick_card(
            tmp_path, season=2026, now_utc=NOW, lookahead_hours=24, max_quote_age_hours=0
        )


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_write_today_pick_card_writes_strict_json(mock_schedules: object, tmp_path: Path) -> None:
    _write_artifacts(tmp_path, [_prediction("home_win", 0.53, clv=float("nan"))])
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FULL_GAME, market=Market.MONEYLINE, p_home=0.38)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = write_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    assert result.artifact_path is not None
    text = result.artifact_path.read_text(encoding="utf-8")
    assert "NaN" not in text
    payload = json.loads(text)
    assert payload["tracking_lean_count"] == 1
    assert payload["picks"][0]["decision"] == "LEAN"


def _regression_prediction(
    target: str, mu: float, sigma: float | None, **extra: Any
) -> dict[str, Any]:
    return {
        "game_id": "game-1",
        "target": target,
        "model_kind": "regression",
        "regression_kind": "spread" if target.startswith("home_cover") else "total",
        "mu": mu,
        "sigma": sigma,
        "p_calibrated": None,
        "line_used": None,
        "close_line": None,
        "line_convention": "home_handicap" if target.startswith("home_cover") else "total",
        "model_quality": "candidate_v1_ridge_normal_residual",
        "model_feature_family": "ridge_normal_residual_v1",
        "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
        "model_variant": PRODUCTION_VARIANTS[target],
        "model_feature_count": 12,
        "clv": None,
        **extra,
    }


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_regression_prediction_is_priced_at_market_modal_line(
    mock_schedules: object, tmp_path: Path
) -> None:
    # 1H margin ~ N(4, 6): home is a clear favourite; market quotes IND -1.5 at 50/50.
    _write_artifacts(
        tmp_path,
        [
            _regression_prediction("home_cover_1h", mu=4.0, sigma=6.0),
            _regression_prediction("over_1h", mu=21.0, sigma=7.0),
        ],
    )
    ObservationStore(tmp_path).persist(
        [
            *_two_sided(segment=Segment.FIRST_HALF, market=Market.SPREAD, p_home=0.5, line=-1.5),
            *_two_sided(
                segment=Segment.FIRST_HALF,
                market=Market.SPREAD,
                p_home=0.5,
                line=-1.5,
                bookmaker="fanduel",
            ),
            *_two_sided(
                segment=Segment.FIRST_HALF,
                market=Market.SPREAD,
                p_home=0.5,
                line=-2.5,
                bookmaker="mgm",
            ),
            *_two_sided(segment=Segment.FIRST_HALF, market=Market.TOTAL, p_home=0.5, line=24.5),
        ]
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    spread = _cell(result.payload, "1H", "spread")
    assert spread["decision"] == "DATA_QUALITY_BLOCK"
    assert spread["reason"] == (
        "regression model lacks market-relative validation; research lean disabled"
    )
    assert spread["side"] == "home"
    assert spread["line_used"] == -1.5  # modal two-sided line, not the -2.5 outlier
    assert spread["line_source"] == "market_modal_two_sided_line"
    assert spread["market_book_count"] == 2
    assert spread["model_mu"] == 4.0
    assert spread["model_sigma"] == 6.0
    assert spread["model_p_push"] == 0.0
    assert spread["model_probability_method"] == "normal_residual_continuity"
    assert spread["p_model_home"] > 0.6
    assert spread["p_market_home_no_vig"] == pytest.approx(0.5, abs=1e-6)

    total = _cell(result.payload, "1H", "total")
    assert total["line_used"] == 24.5
    assert total["side"] == "under"
    assert total["p_model_over"] < 0.4
    assert total["decision"] == "DATA_QUALITY_BLOCK"
    assert total["reason"] == (
        "regression model lacks market-relative validation; research lean disabled"
    )
    assert result.payload["tracking_lean_count"] == 0


@pytest.mark.usefixtures("open_segment_gates")
@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_forward_clv_validated_regression_emits_tracking_lean(
    mock_schedules: object, tmp_path: Path
) -> None:
    # Same setup as the modal-line test, but the regression model has passed the
    # pre-registered forward closing-line-value gate. That IS market-relative
    # validation, so an edge now becomes a tracking LEAN instead of a block.
    _write_artifacts(
        tmp_path,
        [
            _regression_prediction(
                "home_cover_1h", mu=4.0, sigma=6.0, model_quality=CLV_CANDIDATE_QUALITY
            ),
        ],
    )
    ObservationStore(tmp_path).persist(
        [
            *_two_sided(segment=Segment.FIRST_HALF, market=Market.SPREAD, p_home=0.5, line=-1.5),
            *_two_sided(
                segment=Segment.FIRST_HALF,
                market=Market.SPREAD,
                p_home=0.5,
                line=-1.5,
                bookmaker="fanduel",
            ),
        ]
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    spread = _cell(result.payload, "1H", "spread")
    assert spread["decision"] == "LEAN"
    assert spread["reason"] == "forward-CLV-validated model edge; staking policy remains PASS"
    assert result.payload["tracking_lean_count"] == 1


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_model_projection_surfaces_engine_output_additively(
    mock_schedules: object, tmp_path: Path
) -> None:
    _write_artifacts(tmp_path, [_prediction("home_win", 0.53, clv=float("nan"))])
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FULL_GAME, market=Market.MONEYLINE, p_home=0.38)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    # Additive: raw diagnostics are preserved alongside the plain-English projection.
    assert "model_diagnostics" in result.payload
    projection = result.payload["model_projection"]
    assert isinstance(projection["headline"], str) and projection["headline"]
    assert projection["validated_actionable_count"] >= 0
    assert len(projection["games"]) == 1
    game = projection["games"][0]
    assert " @ " in game["matchup"]
    assert len(game["projections"]) == len(CELL_CONFIGS)
    for cell in game["projections"]:
        assert cell["status"] in {"ACTIONABLE", "RESEARCH_ONLY", "UNAVAILABLE"}
    assert "segment_scores" in game
    assert len(game["segment_scores"]) == 3
    for seg_score in game["segment_scores"]:
        assert seg_score["segment"] in {"1Q", "1H", "FG"}


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_regression_prediction_blocks_without_two_sided_market_line(
    mock_schedules: object, tmp_path: Path
) -> None:
    _write_artifacts(
        tmp_path,
        [
            _regression_prediction("home_cover_1q", mu=1.0, sigma=4.0),
            _regression_prediction("over_1q", mu=9.0, sigma=None),
        ],
    )
    ObservationStore(tmp_path).persist(
        [
            _obs(
                segment=Segment.FIRST_QUARTER,
                market=Market.SPREAD,
                side=HOME,
                line=-0.5,
                decimal_price=1.91,
            ),
            *_two_sided(segment=Segment.FIRST_QUARTER, market=Market.TOTAL, p_home=0.5, line=9.5),
        ]
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    spread = _cell(result.payload, "1Q", "spread")
    assert spread["decision"] == "DATA_QUALITY_BLOCK"
    assert "no bookmaker quotes both sides" in spread["reason"]
    assert spread["observed_lines"] == [-0.5]
    assert spread["model_mu"] == 1.0

    total = _cell(result.payload, "1Q", "total")
    assert total["decision"] == "DATA_QUALITY_BLOCK"
    assert total["reason"] == "regression prediction is missing a finite mu/sigma"


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_spread_pick_text_displays_away_line_for_away_picks(
    mock_schedules: object, tmp_path: Path
) -> None:
    """Away spread picks should display the away line (negated home line)."""
    # Home line -2.5 means away line +2.5
    _write_artifacts(tmp_path, [_prediction("home_cover", 0.46, line_used=-2.5)])
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FULL_GAME, market=Market.SPREAD, p_home=0.50, line=-2.5)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    spread = _cell(result.payload, "FG", "spread")
    assert spread["decision"] == "LEAN"
    assert spread["side"] == "away"
    assert spread["pick_team_id"] == "BAL"
    assert spread["line_used"] == -2.5  # stored as home line
    assert spread["pick"] == "BAL +2.5"  # displayed as away line


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_spread_pick_text_displays_home_line_for_home_picks(
    mock_schedules: object, tmp_path: Path
) -> None:
    """Home spread picks should display the home line unchanged."""
    # Home line -2.5
    _write_artifacts(tmp_path, [_prediction("home_cover", 0.54, line_used=-2.5)])
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FULL_GAME, market=Market.SPREAD, p_home=0.50, line=-2.5)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    spread = _cell(result.payload, "FG", "spread")
    assert spread["decision"] == "LEAN"
    assert spread["side"] == "home"
    assert spread["pick_team_id"] == "IND"
    assert spread["line_used"] == -2.5
    assert spread["pick"] == "IND -2.5"


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_spread_pick_text_handles_pickem_zero_line(mock_schedules: object, tmp_path: Path) -> None:
    """Pick'em (0) lines should display correctly for both sides."""
    _write_artifacts(tmp_path, [_prediction("home_cover", 0.54, line_used=0.0)])
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FULL_GAME, market=Market.SPREAD, p_home=0.50, line=0.0)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    spread = _cell(result.payload, "FG", "spread")
    assert spread["line_used"] == 0.0
    assert spread["pick"] in {"IND 0.0", "BAL 0.0"}  # either side, 0 displayed


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_spread_pick_text_handles_half_point_lines(mock_schedules: object, tmp_path: Path) -> None:
    """Half-point spread lines should format correctly."""
    # Home underdog +3.5 (stored as 3.5), away favorite -3.5 (displayed as -3.5)
    _write_artifacts(tmp_path, [_prediction("home_cover", 0.46, line_used=3.5)])
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FULL_GAME, market=Market.SPREAD, p_home=0.50, line=3.5)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    spread = _cell(result.payload, "FG", "spread")
    assert spread["decision"] == "LEAN"
    assert spread["side"] == "away"
    assert spread["pick_team_id"] == "BAL"
    assert spread["line_used"] == 3.5
    assert spread["pick"] == "BAL -3.5"


@pytest.mark.usefixtures("open_segment_gates")
@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_spread_pick_text_first_half_away_pick(mock_schedules: object, tmp_path: Path) -> None:
    """1H away spread picks should display the away line."""
    _write_artifacts(tmp_path, [_prediction("home_cover_1h", 0.46, line_used=-2.5)])
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FIRST_HALF, market=Market.SPREAD, p_home=0.50, line=-2.5)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    spread = _cell(result.payload, "1H", "spread")
    assert spread["decision"] == "LEAN"
    assert spread["side"] == "away"
    assert spread["pick_team_id"] == "BAL"
    assert spread["line_used"] == -2.5
    assert spread["pick"] == "BAL +2.5"


@pytest.mark.usefixtures("open_segment_gates")
@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_spread_pick_text_first_quarter_home_pick(mock_schedules: object, tmp_path: Path) -> None:
    """1Q home spread picks should display the home line."""
    _write_artifacts(tmp_path, [_prediction("home_cover_1q", 0.54, line_used=-1.5)])
    ObservationStore(tmp_path).persist(
        _two_sided(segment=Segment.FIRST_QUARTER, market=Market.SPREAD, p_home=0.50, line=-1.5)
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    spread = _cell(result.payload, "1Q", "spread")
    assert spread["decision"] == "LEAN"
    assert spread["side"] == "home"
    assert spread["pick_team_id"] == "IND"
    assert spread["line_used"] == -1.5
    assert spread["pick"] == "IND -1.5"


class _FakeSqlStore:
    """Stands in for the Azure SQL odds store (no ``path`` attribute)."""

    def __init__(self, rows: list[OddsObservation]) -> None:
        self.rows = rows
        self.calls: list[dict[str, Any]] = []

    def iter_between_utc(self, start_utc, end_utc, *, game_ids=None, **kwargs):  # type: ignore[no-untyped-def]
        self.calls.append({"start": start_utc, "end": end_utc, "game_ids": game_ids, **kwargs})
        return iter(
            r
            for r in self.rows
            if start_utc <= r.provider_timestamp_utc <= end_utc
            and (game_ids is None or r.game_id in game_ids)
        )


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_pick_card_reads_configured_sql_store_with_latest_quote(
    mock_schedules: object, tmp_path: Path
) -> None:
    _write_artifacts(tmp_path, [_prediction("home_win", 0.53, clv=float("nan"))])
    older = datetime(2026, 9, 9, 20, 0, tzinfo=UTC)
    rows = (
        list(
            o.model_copy(
                update={
                    "provider_timestamp_utc": older,
                    "observation_id": o.observation_id + "-old",
                }
            )
            for o in _two_sided(segment=Segment.FULL_GAME, market=Market.MONEYLINE, p_home=0.60)
        )
        + list(
            # Superseded spread line from the older pull must be dropped.
            o.model_copy(
                update={"provider_timestamp_utc": older, "observation_id": o.observation_id + "-sp"}
            )
            for o in _two_sided(
                segment=Segment.FULL_GAME, market=Market.SPREAD, p_home=0.5, line=-3.0
            )
        )
        + list(_two_sided(segment=Segment.FULL_GAME, market=Market.MONEYLINE, p_home=0.38))
    )
    rows += [
        _obs(
            segment=Segment.FULL_GAME,
            market=Market.MONEYLINE,
            side=HOME,
            decimal_price=1.2,
            ts=QUOTE_TS,
            is_live=True,
            bookmaker="fanduel",
        ),
    ]
    store = _FakeSqlStore(rows)
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    with patch("gbsv_nfl.evaluation.picks.create_observation_store") as factory:
        factory.return_value = store
        result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)
        factory.assert_called_once_with(tmp_path, read_only=True)

    # No SQLite file was created or read.
    assert not (tmp_path / "silver" / "odds_observations.sqlite3").exists()
    assert store.calls[0]["game_ids"] == ["game-1"]
    assert store.calls[0]["latest_timestamps_per_key"] == 1
    lean = result.payload["tracking_leans"][0]
    assert lean["market_quote_asof_utc"] == QUOTE_TS.isoformat()
    assert lean["p_market_home_no_vig"] == pytest.approx(0.38, abs=1e-6)
    assert lean["market_books"] == ["draftkings"]
    assert result.payload["human_summary"]["odds_freshness"]["status"] == "FRESH"

    from gbsv_nfl.evaluation.picks import _latest_quotes

    kept = _latest_quotes(cast(Any, store), [_record()], NOW.replace(hour=0), NOW)
    assert all(not o.is_live for o in kept)
    assert {o.provider_timestamp_utc for o in kept if o.market == Market.MONEYLINE} == {QUOTE_TS}
    newer_spread = _two_sided(
        segment=Segment.FULL_GAME, market=Market.SPREAD, p_home=0.5, line=-3.5
    )
    store.rows.extend(newer_spread)
    kept = _latest_quotes(cast(Any, store), [_record()], NOW.replace(hour=0), NOW)
    assert {o.line for o in kept if o.market == Market.SPREAD} == {-3.5, 3.5}
    assert result.payload["source_artifacts"]["observations"] == "_FakeSqlStore"


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_pick_card_no_candidate_games_skips_store_read(
    mock_schedules: object, tmp_path: Path
) -> None:
    _write_artifacts(tmp_path, [_prediction("home_win", 0.53, clv=float("nan"))])
    store = _FakeSqlStore([])
    mock_schedules.return_value.fetch.return_value.records = ()  # type: ignore[attr-defined]
    result = build_today_pick_card(
        tmp_path, season=2026, now_utc=NOW, lookahead_hours=24, observation_store=cast(Any, store)
    )
    assert store.calls == []
    assert result.payload["pick_count"] == 0


@pytest.mark.stats_source
@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_card_projects_from_board_stats_score_not_market_family(
    mock_schedules: object, tmp_path: Path
) -> None:
    # Artifact (market-input family) says away by 4; the board's stats score says home by 3.
    _write_artifacts(
        tmp_path,
        [
            _regression_prediction("home_cover_1h", mu=-4.0, sigma=6.0),
            _regression_prediction("over_1h", mu=30.0, sigma=7.0),
        ],
    )
    board = {
        "primary_output": "stats_ensemble_v5_joint",
        "generated_at_utc": NOW.isoformat(),
        "games": [
            {
                "game": {"game_id": "game-1"},
                "preview": {
                    "model_id": "stats_ensemble_v5_joint",
                    "market_inputs_used": False,
                    "predicted_home_score": 26.0,
                    "predicted_away_score": 20.0,
                    "segments": {
                        "1H": {
                            "predicted_home_score": 13.0,
                            "predicted_away_score": 10.0,
                            "market_home_spread": -1.5,
                            "market_total": 24.5,
                            "market_home_spread_price": 100,
                            "market_away_spread_price": 100,
                            "market_over_price": 100,
                            "market_under_price": 100,
                            "market_spread_bookmaker": "draftkings",
                            "market_total_bookmaker": "draftkings",
                            "market_spread_quote_asof_utc": QUOTE_TS.isoformat(),
                            "market_total_quote_asof_utc": QUOTE_TS.isoformat(),
                        }
                    },
                },
            }
        ],
    }
    (tmp_path / "predictions").mkdir(parents=True, exist_ok=True)
    (tmp_path / "predictions" / "latest.json").write_text(json.dumps(board), encoding="utf-8")
    ObservationStore(tmp_path).persist(
        [
            *_two_sided(segment=Segment.FIRST_HALF, market=Market.SPREAD, p_home=0.5, line=-1.5),
            *_two_sided(segment=Segment.FIRST_HALF, market=Market.TOTAL, p_home=0.5, line=24.5),
        ]
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    spread = _cell(result.payload, "1H", "spread")
    assert spread["model_mu"] == pytest.approx(3.0)
    assert spread["side"] == "home"
    assert spread["model_feature_family"] == "stats_ensemble_v5_joint"
    total = _cell(result.payload, "1H", "total")
    assert total["model_mu"] == pytest.approx(23.0)
    assert total["side"] == "under"
    # 1H spread passed the 2026-11-19 revalidation: a research row, never a lean or stake.
    assert spread["decision"] == "PASS"
    assert result.payload["official_bet_count"] == 0
    assert result.payload["model_version"] == "stats_ensemble_v5_joint"


@patch("gbsv_nfl.evaluation.picks.NflverseSchedules")
def test_board_projected_row_is_priced_at_board_displayed_line(
    mock_schedules: object, tmp_path: Path
) -> None:
    # Board summary shows -2.5 (its displayed book); the modal line is -1.5. The card must
    # use the board's quote so board and card match (WAS@SF 52.0 vs 51.5 regression).
    _write_artifacts(
        tmp_path,
        [
            _regression_prediction(
                "home_cover_1h",
                mu=4.0,
                sigma=6.0,
                line_used=-2.5,
                projection_source="board_stats_ensemble",
                market_inputs_used=False,  # the overlay always sets it from the board
                board_quote={
                    "bookmaker": "mgm",
                    "line": -2.5,
                    "primary_price": 100,
                    "secondary_price": 100,
                    "quote_asof_utc": QUOTE_TS.isoformat(),
                },
            ),
            _regression_prediction("over_1h", mu=21.0, sigma=7.0),
        ],
    )
    ObservationStore(tmp_path).persist(
        [
            *_two_sided(segment=Segment.FIRST_HALF, market=Market.SPREAD, p_home=0.5, line=-1.5),
            *_two_sided(
                segment=Segment.FIRST_HALF,
                market=Market.SPREAD,
                p_home=0.5,
                line=-1.5,
                bookmaker="fanduel",
            ),
            *_two_sided(
                segment=Segment.FIRST_HALF,
                market=Market.SPREAD,
                p_home=0.5,
                line=-2.5,
                bookmaker="mgm",
            ),
            *_two_sided(segment=Segment.FIRST_HALF, market=Market.TOTAL, p_home=0.5, line=24.5),
        ]
    )
    mock_schedules.return_value.fetch.return_value.records = (_record(),)  # type: ignore[attr-defined]

    result = build_today_pick_card(tmp_path, season=2026, now_utc=NOW, lookahead_hours=24)

    spread = _cell(result.payload, "1H", "spread")
    assert spread["line_used"] == -2.5
    assert spread["line_source"] == "board_displayed_quote"
    assert spread["market_books"] == ["mgm"]
    assert spread["selected_price"] == 100
    total = _cell(result.payload, "1H", "total")  # not board-projected -> modal line
    assert total["line_used"] == 24.5
    assert total["line_source"] == "market_modal_two_sided_line"


def test_board_ml_probabilities_must_be_complementary_with_mixed_sources() -> None:
    """Board attach_dashboard_preview must not mix ML quotes from different sources.

    Regression test for Nov 8 2026 symptom: BUF@NYJ .200+.772 = 0.972, LAC@BAL .579+.483 = 1.062.
    The bug: board_preview set market_home_ml_prob from FG cell, but attach_dashboard_preview
    used setdefault to fill market_away_ml_prob from FG segment - potentially different snapshots.
    """
    from gbsv_nfl.pipeline.board_preview_segments import attach_dashboard_preview

    # Simulate the production scenario: preview has FG ML from one quote
    preview = {
        "market_home_ml_prob": 0.200,  # From board_preview's FG ML cell
        "market_home_ml": -400,  # Paired home price
        "market_away_ml": 300,  # Paired away price from SAME quote
    }

    # Segments has FG moneyline from a DIFFERENT quote/snapshot
    segments = {
        "fg": {
            "moneyline": {
                "market_away_ml_prob": 0.772,  # From different snapshot - would cause .200+.772!
                "market_away_ml": -250,  # Different away price
                "away_win_prob": 0.445,
                "away_ml_edge_prob": 0.1,
            }
        }
    }

    # Call the actual function
    attach_dashboard_preview(preview, segments)

    # CRITICAL: must be complementary
    p_home = preview["market_home_ml_prob"]
    p_away = preview["market_away_ml_prob"]
    assert abs(p_home + p_away - 1.0) < 1e-6, (
        f"NONCOMPLEMENTARY after attach: {p_home} + {p_away} = {p_home + p_away}"
    )

    # Away prob must be computed as 1 - home, not taken from segment
    assert abs(p_away - 0.800) < 1e-6, f"Expected 1-0.200=0.800, got {p_away}"

    # Prices must stay from preview (not overwritten from segment)
    assert preview["market_away_ml"] == 300, "Away price was overwritten from segment!"


def test_board_ml_probabilities_when_preview_missing_uses_segment() -> None:
    """When preview has no FG ML cell, safely use segment's complementary values."""
    from gbsv_nfl.pipeline.board_preview_segments import attach_dashboard_preview

    # Preview has NO FG ML market_home_ml_prob
    preview = {
        "home_win_prob": 0.55,
    }

    # Segments has FG moneyline (internally complementary)
    segments = {
        "fg": {
            "moneyline": {
                "market_home_ml_prob": 0.600,
                "market_away_ml_prob": 0.400,  # Complementary to 0.600
                "market_home_ml": -150,
                "market_away_ml": 125,
                "away_win_prob": 0.400,
                "away_ml_edge_prob": 0.0,
            }
        }
    }

    attach_dashboard_preview(preview, segments)

    # Should use segment values (which are already complementary)
    assert preview["market_away_ml_prob"] == 0.400
    assert preview["market_away_ml"] == 125

    # Still complementary
    if "market_home_ml_prob" in preview:
        p_home = preview["market_home_ml_prob"]
        p_away = preview["market_away_ml_prob"]
        assert abs(p_home + p_away - 1.0) < 1e-6
