"""Production fixes for stale board, missing market lines, and fake home_win probs."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from gbsv_nfl.models.baseline import (
    regression_outcome,
    walk_forward_train_predict,
)
from gbsv_nfl.models.normal_outcome import cover_probability, over_probability
from gbsv_nfl.pipeline.board import BoardRunResult
from gbsv_nfl.pipeline.model_pipeline import check_odds_freshness, run_model_pipeline
from gbsv_nfl.settings import Settings
from gbsv_nfl.storage.blob_sync import hydrate_live_observation_store
from gbsv_nfl.storage.observations import ObservationStore


def test_hydrate_live_observation_store_streams_sqlite(tmp_path: Path) -> None:
    container = MagicMock()
    local = tmp_path / "silver" / "odds_observations.sqlite3"
    container.download_blob_with_etag_streaming.return_value = ("etag-1", 128)

    assert hydrate_live_observation_store(tmp_path, container) is True
    container.download_blob_with_etag_streaming.assert_called_once_with(
        "silver/odds_observations.sqlite3",
        local,
    )


def test_hydrate_live_observation_store_missing_blob(tmp_path: Path) -> None:
    container = MagicMock()
    container.download_blob_with_etag_streaming.return_value = None
    assert hydrate_live_observation_store(tmp_path, container) is False


def test_check_odds_freshness_sees_recent_local_store(tmp_path: Path) -> None:
    from gbsv_nfl.domain.markets import Market, Segment
    from gbsv_nfl.domain.models import OddsObservation

    store = ObservationStore(tmp_path)
    now = datetime(2026, 10, 12, 16, 0, tzinfo=UTC)
    obs = OddsObservation(
        observation_id="obs-1",
        game_id="nfl-test",
        provider="the_odds_api",
        provider_event_id="evt",
        bookmaker="pinnacle",
        segment=Segment.FULL_GAME,
        market=Market.SPREAD,
        side="Los Angeles Rams",
        line=-3.0,
        american_price=-110,
        decimal_price=1.91,
        implied_probability_raw=0.5238,
        provider_timestamp_utc=now,
        ingested_at_utc=now,
        is_live=False,
        raw_payload_ref="raw/test.json",
        source_quality_flags=(),
        source="odds_api_live",
    )
    store.persist_normalized((obs,), ())
    assert check_odds_freshness(store, now, freshness_hours=4) is True
    later = datetime(2026, 10, 12, 22, 0, tzinfo=UTC)
    assert check_odds_freshness(store, later, freshness_hours=4) is False


def _frame_with_partial_market_anchors() -> pd.DataFrame:
    """Minimal walk-forward frame; every third row lacks market_home_prob_novig."""
    rows: list[dict[str, object]] = []
    for week in (1, 2, 3, 4):
        for game_idx in range(30):
            rows.append(
                {
                    "game_id": f"game_2025_{week}_{game_idx}",
                    "season": 2025,
                    "week": week,
                    "home_win": 1 if game_idx % 2 == 0 else 0,
                    "rest_diff": 0,
                    "div_game": False,
                    "short_week": False,
                    "market_home_prob_novig": (
                        None if game_idx % 3 == 0 else 0.5 + game_idx / 100.0
                    ),
                    "home_off_epa_roll_3": 0.01,
                    "away_off_epa_roll_3": -0.01,
                    "home_def_epa_roll_3": 0.0,
                    "away_def_epa_roll_3": 0.0,
                    "home_qb_out_prior": 0.0,
                    "away_qb_out_prior": 0.0,
                    "away_travel_miles": 500.0,
                    "home_travel_miles": 0.0,
                    "away_tz_shift_hours": 0.0,
                    "temp": 70.0,
                    "wind": 5.0,
                    "home_skill_out_prior": 0.0,
                    "away_skill_out_prior": 0.0,
                }
            )
    return pd.DataFrame(rows)


def test_home_win_null_when_market_anchor_missing() -> None:
    df = _frame_with_partial_market_anchors()
    preds = walk_forward_train_predict(df, "home_win")
    missing = [p for p in preds if p.get("market_home_prob_novig") is None]
    present = [p for p in preds if p.get("market_home_prob_novig") is not None]
    assert missing, "expected rows without market anchor"
    assert all(p["p_calibrated"] is None for p in missing)
    assert all(p["p_raw"] is None for p in missing)
    assert all(p["side"] is None for p in missing)
    assert all(
        "missing market_home_prob_novig" in (p.get("probability_unavailable_reason") or "")
        for p in missing
    )
    assert present
    assert all(isinstance(p["p_calibrated"], float) for p in present)


def test_spread_total_sign_and_scale_conventions() -> None:
    """Sanity: home margin is home-away; handicap negative = home favoured; totals unscaled."""
    df = pd.DataFrame(
        {
            "home_score": [27, 17],
            "away_score": [20, 24],
            "market_spread_home_handicap": [-3.0, 3.0],
            "market_total": [54.5, 40.5],
        }
    )
    margin = regression_outcome(df, "home_cover")
    total = regression_outcome(df, "over")
    assert list(margin) == [7.0, -7.0]
    assert list(total) == [47.0, 41.0]

    # When mu equals the cover threshold implied by -3 (home by 3), cover ~ 0.5.
    cover = cover_probability(mu=3.0, sigma=13.0, home_handicap=-3.0)
    assert 0.45 <= cover.p_primary <= 0.55

    # Total priced at the line when mu equals the line.
    over = over_probability(mu=54.5, sigma=13.0, total_line=54.5)
    assert 0.45 <= over.p_primary <= 0.55


def test_run_model_pipeline_hydrates_odds_and_refreshes_board(tmp_path: Path) -> None:
    settings = Settings()
    settings.gbsv_nfl_data_dir = tmp_path
    now = datetime(2026, 10, 12, 3, 0, tzinfo=UTC)

    with (
        patch(
            "gbsv_nfl.storage.blob_sync.hydrate_live_observation_store",
            return_value=True,
        ) as hydrate,
        patch("gbsv_nfl.pipeline.model_pipeline.NflverseSchedules") as schedules,
        patch("gbsv_nfl.pipeline.model_pipeline.create_observation_store"),
        patch("gbsv_nfl.pipeline.model_pipeline.check_odds_freshness", return_value=True),
        patch("gbsv_nfl.pipeline.model_pipeline.build_dataset") as mock_dataset,
        patch(
            "gbsv_nfl.pipeline.model_pipeline.predict_target_with_variant",
            return_value=[{"game_id": "g1", "target": "home_win", "p_calibrated": 0.55}],
        ),
        patch("gbsv_nfl.pipeline.model_pipeline.save_prediction_artifact"),
        patch("gbsv_nfl.pipeline.board.run_prediction_board") as mock_board,
        patch("gbsv_nfl.pipeline.model_pipeline.enrich_completed_games", create=True),
    ):
        schedules.return_value.fetch.return_value.records = ()
        mock_dataset.return_value = pd.DataFrame({"season": [2026], "week": [5]})
        mock_dataset.return_value.attrs = {"source_gaps": []}
        mock_board.return_value = BoardRunResult(
            run_id="20261012T030000Z",
            model_version="pred-v1.0.0",
            season=2026,
            game_count=1,
            cell_count=15,
            quoted_cell_games=1,
            full_15_union_count=0,
            full_15_book_game_count=0,
            capture=None,
            output_dir=str(tmp_path / "predictions"),
            board_sha256="deadbeef",
        )

        # Avoid post-game import failure path
        with patch(
            "gbsv_nfl.pipeline.post_game.enrich_completed_games",
            return_value={},
        ):
            result = run_model_pipeline(
                settings=settings,
                season=2026,
                now_utc=now,
                window_type="daily",
                train_models=True,
            )

    hydrate.assert_called_once()
    mock_board.assert_called_once()
    assert mock_board.call_args.kwargs.get("capture_limit") == 0 or (
        len(mock_board.call_args.args) >= 0
        and mock_board.call_args.kwargs.get("capture_limit", 0) == 0
    )
    # capture_limit is positional kw
    assert mock_board.call_args.kwargs["capture_limit"] == 0
    assert result["board_refresh"]["run_id"] == "20261012T030000Z"
    assert (tmp_path / "pipeline" / "2026-10-12" / "predictions.json").exists()


def test_evaluate_baseline_skips_null_calibrated(tmp_path: Path) -> None:
    """Metrics must ignore null p_calibrated rows (no NaN into sklearn)."""
    from gbsv_nfl.models.baseline import evaluate_baseline

    preds = [
        {
            "game_id": "g1",
            "actual": 1,
            "p_calibrated": None,
            "clv": None,
        },
        {
            "game_id": "g2",
            "actual": 0,
            "p_calibrated": 0.4,
            "clv": None,
        },
        {
            "game_id": "g3",
            "actual": 1,
            "p_calibrated": 0.7,
            "clv": None,
        },
    ]
    with patch(
        "gbsv_nfl.models.baseline.build_dataset",
        return_value=pd.DataFrame({"home_win": [1, 0, 1]}),
    ), patch(
        "gbsv_nfl.models.baseline.walk_forward_train_predict",
        return_value=preds,
    ):
        metrics = evaluate_baseline(tmp_path, "ml", 2025)
    assert metrics["n"] == 3
    assert metrics["n_priced"] == 2
    assert metrics["logloss"] is not None
    assert metrics["brier"] is not None
    assert 0.0 <= float(metrics["hit_rate"]) <= 1.0
