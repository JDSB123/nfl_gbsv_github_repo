import dataclasses
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore
import sklearn.metrics as skmetrics  # type: ignore
from sklearn.calibration import CalibratedClassifierCV  # type: ignore
from sklearn.linear_model import LogisticRegression  # type: ignore
from sklearn.pipeline import Pipeline  # type: ignore
from sklearn.preprocessing import StandardScaler  # type: ignore

from gbsv_nfl.canonical.venues import resolve_venue
from gbsv_nfl.domain.markets import Segment
from gbsv_nfl.features.builder import build_game_feature_row, quote_open_close
from gbsv_nfl.features.schedule_strength import (
    DIFF_FEATURE_COLS,
    MARGIN_FEATURE_COLS,
    attach_context_diffs,
    attach_prior_margins,
    attach_prior_period_profile,
    expected_calibration_error,
)
from gbsv_nfl.features.situation import SITUATION_FEATURE_COLS, attach_situation
from gbsv_nfl.providers.nflverse import NflverseSchedules
from gbsv_nfl.providers.nflverse_injuries import NflverseInjuries
from gbsv_nfl.providers.nflverse_pbp import NflversePlayByPlay, PeriodBoxScore
from gbsv_nfl.providers.nflverse_stats import NflverseTeamWeekStats
from gbsv_nfl.storage.observations import ObservationStore
from gbsv_nfl.storage.raw import RawObjectStore

logger = logging.getLogger(__name__)

CONTEXT_FEATURE_COLS = ["rest_diff", "div_game", "short_week"]
QUOTE_FEATURE_COLS = ["consensus_home_ml", "consensus_spread", "consensus_total"]
EPA_FEATURE_COLS = [
    "home_off_epa_roll_3",
    "away_off_epa_roll_3",
    "home_def_epa_roll_3",
    "away_def_epa_roll_3",
]
STUB_QUALITY = "walk_forward_logistic_stub"
CONTEXT_QUALITY = "walk_forward_logistic_fg_context"
BASELINE_QUALITY = "walk_forward_logistic_fg_baseline"
MARKET_IMPLIED_QUALITY = "market_implied_no_vig"
BLEND_QUALITY = "walk_forward_context_market_blend"
DEFAULT_MIN_SEASON = 2022
QUOTE_ROW_THRESHOLD = 40
MARGIN_ROW_THRESHOLD = 40
BLEND_WEIGHTS = tuple(i / 10 for i in range(11))
TARGET_COLUMNS = {
    "ml": ("home_win", Segment.FULL_GAME),
    "spread": ("home_cover", Segment.FULL_GAME),
    "total": ("over", Segment.FULL_GAME),
    "1h_ml": ("home_win", Segment.FIRST_HALF),
    "1h_spread": ("home_cover", Segment.FIRST_HALF),
    "1h_total": ("over", Segment.FIRST_HALF),
}


def _period_scores_by_provider(
    raw_store: RawObjectStore, seasons: range
) -> dict[str, PeriodBoxScore]:
    adapter = NflversePlayByPlay(raw_store)
    by_provider: dict[str, PeriodBoxScore] = {}
    for season in seasons:
        try:
            for item in adapter.fetch(season):
                by_provider[item.provider_game_id] = item
        except Exception as error:
            logger.warning("Could not load play-by-play %s: %s", season, error)
    return by_provider


def _period_box_for_record(
    record: Any, period_scores: dict[str, PeriodBoxScore]
) -> PeriodBoxScore | None:
    mapping_id = getattr(getattr(record, "provider_mapping", None), "provider_event_id", None)
    if isinstance(mapping_id, str) and mapping_id in period_scores:
        return period_scores[mapping_id]
    for item in period_scores.values():
        if (
            item.season == record.game.season
            and item.week == record.game.week
            and item.home_team_id == record.game.home_team_id
            and item.away_team_id == record.game.away_team_id
        ):
            return item
    return None


def _binary_home_win(home_score: int | None, away_score: int | None) -> int | None:
    if home_score is None or away_score is None or home_score == away_score:
        return None
    return int(home_score > away_score)


def _binary_cover(
    home_score: int | None, away_score: int | None, spread: float | None
) -> int | None:
    if home_score is None or away_score is None or spread is None:
        return None
    margin = home_score + spread - away_score
    if margin == 0:
        return None
    return int(margin > 0)


def _binary_over(home_score: int | None, away_score: int | None, total: float | None) -> int | None:
    if home_score is None or away_score is None or total is None:
        return None
    combined = home_score + away_score
    if combined == total:
        return None
    return int(combined > total)


def build_dataset(
    data_dir: Path,
    max_season: int,
    min_season: int = DEFAULT_MIN_SEASON,
    segment: Segment = Segment.FULL_GAME,
) -> pd.DataFrame:
    raw_store = RawObjectStore(data_dir)
    nflverse = NflverseSchedules(raw_store)
    observations = ObservationStore(data_dir).all() if (data_dir / "silver").exists() else ()
    by_game: dict[str, list[Any]] = defaultdict(list)
    for observation in observations:
        by_game[observation.game_id].append(observation)

    rows = []
    start_season = min_season - 1
    team_stats: list[Any] = []
    injury_rows: list[Any] = []
    stats_adapter = NflverseTeamWeekStats(raw_store)
    injury_adapter = NflverseInjuries(raw_store)
    period_scores: dict[str, PeriodBoxScore] = {}
    if segment != Segment.FULL_GAME:
        period_scores = _period_scores_by_provider(raw_store, range(start_season, max_season + 1))
    for season in range(start_season, max_season + 1):
        try:
            team_stats.extend(stats_adapter.fetch(season))
        except Exception as error:
            logger.warning("Could not load team-week stats %s: %s", season, error)
        try:
            injury_rows.extend(injury_adapter.fetch(season))
        except Exception as error:
            logger.warning("Could not load injuries %s: %s", season, error)

    for season in range(start_season, max_season + 1):
        try:
            ingestion = nflverse.fetch(season)
            for record in ingestion.records:
                features = build_game_feature_row(
                    record,
                    by_game.get(record.game.game_id, []),
                    [],
                    team_stats,
                    segment=segment,
                )
                if segment == Segment.FULL_GAME:
                    home_score = record.home_score
                    away_score = record.away_score
                    spread_line = record.spread_line
                    total_line = record.total_line
                    home_moneyline = record.home_moneyline
                    away_moneyline = record.away_moneyline
                else:
                    box = _period_box_for_record(record, period_scores)
                    if segment == Segment.FIRST_HALF:
                        home_score = None if box is None else box.home_score_1h
                        away_score = None if box is None else box.away_score_1h
                    else:
                        home_score = None if box is None else box.home_score_1q
                        away_score = None if box is None else box.away_score_1q
                    spread_line = features.consensus_spread
                    total_line = features.consensus_total
                    home_moneyline = None
                    away_moneyline = None

                home_win = _binary_home_win(home_score, away_score)
                home_cover = _binary_cover(home_score, away_score, spread_line)
                over = _binary_over(home_score, away_score, total_line)

                row_dict = {
                    "game_id": record.game.game_id,
                    "season": record.game.season,
                    "week": record.game.week,
                    "segment": segment.value,
                    "home_score": home_score,
                    "away_score": away_score,
                    "fg_home_score": record.home_score,
                    "fg_away_score": record.away_score,
                    "home_moneyline": home_moneyline,
                    "away_moneyline": away_moneyline,
                    "spread_line": spread_line,
                    "total_line": total_line,
                    "home_win": home_win,
                    "home_cover": home_cover,
                    "over": over,
                    "has_direct_quotes": features.consensus_home_ml is not None,
                    "in_evaluation_window": record.game.season >= min_season,
                    "is_neutral_site": record.is_neutral_site,
                    "period_label_source": (
                        "nflverse_pbp" if segment != Segment.FULL_GAME else "nflverse_schedule"
                    ),
                }
                venue = resolve_venue(record.venue_observation.source_venue_id)
                row_dict["latitude"] = venue.latitude
                row_dict["longitude"] = venue.longitude
                row_dict["timezone"] = venue.timezone
                valid_odds = [
                    observation
                    for observation in by_game.get(record.game.game_id, [])
                    if observation.provider_timestamp_utc < record.game.scheduled_start_utc
                ]
                row_dict.update(
                    quote_open_close(
                        valid_odds,
                        record.game.home_team_id,
                        record.game.away_team_id,
                        segment=segment,
                    )
                )
                for key, value in dataclasses.asdict(features).items():
                    row_dict[key] = value
                rows.append(row_dict)
        except Exception as error:
            logger.warning("Could not load season %s: %s", season, error)

    return attach_situation(
        attach_context_diffs(attach_prior_period_profile(attach_prior_margins(pd.DataFrame(rows)))),
        tuple(injury_rows),
    )


def _count_complete_rows(frame: pd.DataFrame, columns: list[str]) -> int:
    if frame.empty or not all(column in frame.columns for column in columns):
        return 0
    return int(frame[columns].notna().all(axis=1).sum())


def _feature_plan(frame: pd.DataFrame, family: str) -> tuple[list[str], str]:
    context_cols = list(CONTEXT_FEATURE_COLS)
    if _count_complete_rows(frame, list(MARGIN_FEATURE_COLS)) >= MARGIN_ROW_THRESHOLD:
        context_cols = CONTEXT_FEATURE_COLS + list(MARGIN_FEATURE_COLS)
    if _count_complete_rows(frame, EPA_FEATURE_COLS) >= MARGIN_ROW_THRESHOLD:
        context_cols = context_cols + EPA_FEATURE_COLS
    for column in (*DIFF_FEATURE_COLS, *SITUATION_FEATURE_COLS):
        if (
            column not in context_cols
            and _count_complete_rows(frame, [column]) >= MARGIN_ROW_THRESHOLD
        ):
            context_cols.append(column)
    quote_ok = _count_complete_rows(frame, QUOTE_FEATURE_COLS) >= QUOTE_ROW_THRESHOLD
    enriched_cols = (
        *MARGIN_FEATURE_COLS,
        *EPA_FEATURE_COLS,
        *DIFF_FEATURE_COLS,
        *SITUATION_FEATURE_COLS,
    )
    context_enriched = any(column in context_cols for column in enriched_cols)

    if family == "context":
        quality = CONTEXT_QUALITY if context_enriched else STUB_QUALITY
        return context_cols, quality
    if family == "combined":
        if quote_ok:
            return context_cols + QUOTE_FEATURE_COLS, BASELINE_QUALITY
        quality = CONTEXT_QUALITY if context_enriched else STUB_QUALITY
        return context_cols, quality
    if family == "auto":
        return _feature_plan(frame, "combined" if quote_ok else "context")
    raise ValueError(f"unsupported model family: {family}")


def walk_forward_train_predict(
    df: pd.DataFrame, target: str, family: str = "auto"
) -> list[dict[str, Any]]:
    if df.empty:
        return []
    if family == "market_implied":
        return market_implied_predict(df, target)
    if family == "blend":
        return blend_context_and_market(df, target)

    feature_cols, quality = _feature_plan(df, family)
    working = df.dropna(subset=feature_cols).copy()
    if "in_evaluation_window" in working.columns:
        predict_base = working[working["in_evaluation_window"].fillna(True)]
    else:
        predict_base = working
    if working.empty:
        return []

    working = working.sort_values(["season", "week"])
    predict_base = predict_base.sort_values(["season", "week"])
    all_predictions = []
    windows = predict_base[["season", "week"]].drop_duplicates()

    for _, window in windows.iterrows():
        season, week = window["season"], window["week"]
        train_mask = (
            (working["season"] < season)
            | ((working["season"] == season) & (working["week"] < week))
        ) & working[target].notna()
        test_mask = (working["season"] == season) & (working["week"] == week)
        if "in_evaluation_window" in working.columns:
            test_mask = test_mask & working["in_evaluation_window"].fillna(True)
        train_df = working[train_mask]
        test_df = working[test_mask]
        if len(train_df) < 10 or test_df.empty:
            continue

        x_train = train_df[feature_cols].astype(float)
        y_train = train_df[target]
        x_test = test_df[feature_cols].astype(float)
        base_model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )
        calibrated = CalibratedClassifierCV(estimator=base_model, method="isotonic", cv=3)
        try:
            if len(y_train.unique()) < 2:
                continue
            calibrated.fit(x_train, y_train)
            p_calibrated = calibrated.predict_proba(x_test)[:, 1]
            p_raw = (
                calibrated.calibrated_classifiers_[0]
                .estimator.fit(x_train, y_train)
                .predict_proba(x_test)[:, 1]
            )
            for index, (_, row) in enumerate(test_df.iterrows()):
                pred_dict = {
                    "game_id": row["game_id"],
                    "target": target,
                    "p_raw": float(p_raw[index]),
                    "p_calibrated": float(p_calibrated[index]),
                    "side": "home" if p_calibrated[index] > 0.5 else "away",
                    "fold_id": f"{season}_W{week}",
                    "season": int(season),
                    "week": int(week),
                    "actual": row[target],
                    "model_quality": quality,
                    "model_family": (
                        family
                        if family != "auto"
                        else ("combined" if quality == BASELINE_QUALITY else "context")
                    ),
                    "features_used": feature_cols,
                }
                pred_dict.update(_clv_fields(target, row, side=pred_dict["side"]))
                all_predictions.append(pred_dict)
        except ValueError as error:
            if "CLV cannot be computed" in str(error):
                raise
            logger.warning("Fold %s W%s failed: %s", season, week, error)
            continue
        except Exception as error:
            logger.warning("Fold %s W%s failed: %s", season, week, error)
            continue

    return all_predictions


def market_implied_predict(df: pd.DataFrame, target: str) -> list[dict[str, Any]]:
    """Moneyline-only: no-vig consensus home probability is the forecast. Not a fitted model."""
    if df.empty or target != "home_win":
        return []
    if "consensus_home_ml" not in df.columns:
        return []
    working = df.dropna(subset=["consensus_home_ml"]).copy()
    if "in_evaluation_window" in working.columns:
        working = working[working["in_evaluation_window"].fillna(True)]
    predictions = []
    for _, row in working.iterrows():
        probability = float(row["consensus_home_ml"])
        predictions.append(
            {
                "game_id": row["game_id"],
                "target": target,
                "p_raw": probability,
                "p_calibrated": probability,
                "side": "home" if probability > 0.5 else "away",
                "fold_id": f"{int(row['season'])}_W{int(row['week'])}",
                "season": int(row["season"]),
                "week": int(row["week"]),
                "actual": row[target],
                "model_quality": MARKET_IMPLIED_QUALITY,
                "model_family": "market_implied",
                "features_used": ["consensus_home_ml"],
                **_clv_fields(target, row, side="home" if probability > 0.5 else "away"),
            }
        )
    return predictions


def _clip_probability(value: float) -> float:
    return min(1 - 1e-6, max(1e-6, value))


def select_blend_weight(
    actuals: list[float], context_p: list[float], market_p: list[float]
) -> float:
    """Train-only grid search. w=1 is all context, w=0 is all market."""
    if len(actuals) < 10:
        return 0.0
    y = pd.Series(actuals)
    best_weight = 0.0
    best_loss = float("inf")
    for weight in BLEND_WEIGHTS:
        blended = [
            _clip_probability((1 - weight) * market + weight * context)
            for context, market in zip(context_p, market_p, strict=True)
        ]
        loss = float(skmetrics.log_loss(y, blended, labels=[0, 1]))
        if loss < best_loss:
            best_loss = loss
            best_weight = weight
    return best_weight


def blend_context_and_market(df: pd.DataFrame, target: str) -> list[dict[str, Any]]:
    """Walk-forward convex blend of context p and market p. Weight from prior weeks only."""
    if target != "home_win":
        return []
    context_preds = {
        row["game_id"]: row for row in walk_forward_train_predict(df, target, family="context")
    }
    market_preds = {row["game_id"]: row for row in market_implied_predict(df, target)}
    keyed: list[dict[str, Any]] = []
    for game_id, context in context_preds.items():
        market = market_preds.get(game_id)
        if market is None:
            continue
        keyed.append(
            {
                "game_id": game_id,
                "season": int(context["season"]),
                "week": int(context["week"]),
                "p_context": float(context["p_calibrated"]),
                "p_market": float(market["p_calibrated"]),
                "actual": context["actual"],
                "context": context,
            }
        )
    if not keyed:
        return []
    keyed.sort(key=lambda item: (item["season"], item["week"], item["game_id"]))
    predictions: list[dict[str, Any]] = []
    windows = sorted({(item["season"], item["week"]) for item in keyed})
    for season, week in windows:
        train = [
            item
            for item in keyed
            if (item["season"] < season or (item["season"] == season and item["week"] < week))
            and item["actual"] is not None
            and not (isinstance(item["actual"], float) and pd.isna(item["actual"]))
        ]
        test = [item for item in keyed if item["season"] == season and item["week"] == week]
        if not test:
            continue
        weight = select_blend_weight(
            [float(item["actual"]) for item in train],
            [item["p_context"] for item in train],
            [item["p_market"] for item in train],
        )
        for item in test:
            probability = _clip_probability(
                (1 - weight) * item["p_market"] + weight * item["p_context"]
            )
            context = item["context"]
            predictions.append(
                {
                    "game_id": item["game_id"],
                    "target": target,
                    "p_raw": probability,
                    "p_calibrated": probability,
                    "side": "home" if probability > 0.5 else "away",
                    "fold_id": f"{season}_W{week}",
                    "season": season,
                    "week": week,
                    "actual": item["actual"],
                    "model_quality": BLEND_QUALITY,
                    "model_family": "blend",
                    "features_used": ["p_context", "consensus_home_ml", f"blend_w={weight:.1f}"],
                    "blend_weight": weight,
                    "close_line": context.get("close_line"),
                    "line_used": context.get("line_used"),
                    "clv": context.get("clv"),
                    "clv_market": context.get("clv_market"),
                    "clv_unavailable_reason": context.get("clv_unavailable_reason"),
                    "quote_close_book": context.get("quote_close_book"),
                }
            )
    return predictions


def _clv_fields(target: str, row: pd.Series, *, side: str) -> dict[str, Any]:
    open_ts = row.get("quote_open_ts")
    close_ts = row.get("quote_close_ts")
    two_prints = pd.notna(open_ts) and pd.notna(close_ts) and str(open_ts) != str(close_ts)
    close_book = row.get("quote_close_book") if pd.notna(row.get("quote_close_book")) else None
    if target == "home_win":
        open_value = row.get("quote_open_home_ml")
        close_value = row.get("quote_close_home_ml")
        schedule_close = row.get("home_moneyline")
        missing = "missing pinnacle/preferred home moneyline pair"
    elif target == "home_cover":
        open_value = row.get("quote_open_spread")
        close_value = row.get("quote_close_spread")
        schedule_close = row.get("spread_line")
        missing = "missing preferred-book spread pair"
    elif target == "over":
        open_value = row.get("quote_open_total")
        close_value = row.get("quote_close_total")
        schedule_close = row.get("total_line")
        missing = "missing preferred-book total pair"
    else:
        open_value = None
        close_value = None
        schedule_close = None
        missing = "unsupported target"
    close_line = (
        float(close_value)
        if pd.notna(close_value)
        else (float(schedule_close) if pd.notna(schedule_close) else None)
    )
    empty = {
        "close_line": close_line,
        "line_used": close_line,
        "clv": None,
        "clv_market": None,
        "clv_unavailable_reason": missing,
        "quote_close_book": close_book,
    }
    if two_prints and pd.notna(open_value) and pd.notna(close_value):
        home_move = _home_direction_move(target, float(open_value), float(close_value))
        signed = home_move if side == "home" else -home_move
        return {
            "close_line": close_line,
            "line_used": float(open_value),
            "clv": round(signed, 6),
            "clv_market": round(home_move, 6),
            "clv_unavailable_reason": None,
            "quote_close_book": close_book,
        }
    if two_prints:
        empty["clv_unavailable_reason"] = missing
    elif close_book:
        empty["clv_unavailable_reason"] = (
            "single as-of quote only; no later pre-kickoff close quote"
        )
    elif pd.notna(schedule_close):
        empty["clv_unavailable_reason"] = "no pre-close quotes; schedule close only"
    return empty


def _home_direction_move(target: str, open_value: float, close_value: float) -> float:
    """Positive means the market moved toward home / over between open and close."""
    if target == "home_win":
        return 100.0 * (close_value - open_value)
    if target == "home_cover":
        return open_value - close_value
    if target == "over":
        return close_value - open_value
    return close_value - open_value


def _empty_metrics(quality: str) -> dict[str, float | int | str | None]:
    return {
        "n": 0,
        "logloss": None,
        "brier": None,
        "clv_mean": None,
        "clv_median": None,
        "clv_n": 0,
        "beat_close_rate": None,
        "hit_rate": None,
        "calibration_error": None,
        "model_quality": quality,
    }


def _metrics_from_predictions(
    predictions: list[dict[str, Any]],
) -> dict[str, float | int | str | None]:
    if not predictions:
        return _empty_metrics(STUB_QUALITY)
    preds_df = pd.DataFrame(predictions)
    quality = str(preds_df["model_quality"].iloc[0])
    labeled = preds_df.dropna(subset=["actual"])
    if labeled.empty:
        metrics = _empty_metrics(quality)
        metrics["model_quality"] = quality
        return metrics
    y_true = labeled["actual"].astype(float)
    y_prob = labeled["p_calibrated"].astype(float)
    clv_rows = labeled["clv"].dropna() if "clv" in labeled.columns else pd.Series(dtype=float)
    clv_mean = float(clv_rows.mean()) if not clv_rows.empty else None
    clv_median = float(clv_rows.median()) if not clv_rows.empty else None
    beat_close = float((clv_rows > 0).mean()) if not clv_rows.empty else None
    return {
        "n": len(labeled),
        "logloss": float(skmetrics.log_loss(y_true, y_prob, labels=[0, 1])),
        "brier": float(skmetrics.brier_score_loss(y_true, y_prob)),
        "clv_mean": clv_mean,
        "clv_median": clv_median,
        "clv_n": len(clv_rows),
        "beat_close_rate": beat_close,
        "hit_rate": float(skmetrics.accuracy_score(y_true, y_prob > 0.5)),
        "calibration_error": expected_calibration_error(y_true, y_prob),
        "model_quality": quality,
        "model_family": (
            str(preds_df["model_family"].iloc[0]) if "model_family" in preds_df else None
        ),
    }


def train_baseline(data_dir: Path, target: str, through_season: int) -> None:
    evaluate_baseline(data_dir, target, through_season)


def evaluate_baseline(
    data_dir: Path, target: str, season: int, family: str = "auto"
) -> dict[str, Any]:
    output_dir = data_dir.parent / "silver" / "models" / target
    output_dir.mkdir(parents=True, exist_ok=True)

    if target not in TARGET_COLUMNS:
        raise ValueError(f"unsupported target: {target}")
    target_col, segment = TARGET_COLUMNS[target]
    frame = build_dataset(data_dir, season, segment=segment)
    predictions = walk_forward_train_predict(frame, target_col, family=family)
    metrics: dict[str, Any] = _metrics_from_predictions(predictions)

    family_metrics: dict[str, Any] = {}
    for research_family in ("context", "combined"):
        family_metrics[research_family] = _metrics_from_predictions(
            walk_forward_train_predict(frame, target_col, family=research_family)
        )
    if target_col == "home_win":
        family_metrics["market_implied"] = _metrics_from_predictions(
            market_implied_predict(frame, target_col)
        )
        blend_preds = blend_context_and_market(frame, target_col)
        family_metrics["blend"] = _metrics_from_predictions(blend_preds)
        if blend_preds:
            family_metrics["blend"]["mean_blend_weight"] = float(
                pd.Series([row["blend_weight"] for row in blend_preds]).mean()
            )
    metrics["families"] = family_metrics

    if predictions:
        preds_df = pd.DataFrame(predictions)
        try:
            import pyarrow as pa  # type: ignore
            import pyarrow.parquet as pq  # type: ignore

            table = pa.Table.from_pandas(preds_df)
            pq.write_table(table, output_dir / f"predictions_{season}.parquet")
        except ModuleNotFoundError:
            logger.warning("pyarrow unavailable; writing CSV predictions artifact instead")
            preds_df.to_csv(output_dir / f"predictions_{season}.csv", index=False)

    with open(output_dir / f"metrics_{season}.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    return metrics
