import json
import logging
import math
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore
import sklearn.metrics as skmetrics  # type: ignore
from sklearn.calibration import CalibratedClassifierCV  # type: ignore
from sklearn.linear_model import LogisticRegression  # type: ignore

from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.features.builder import build_game_feature_row
from gbsv_nfl.pricing.odds import implied_probability
from gbsv_nfl.providers.nflverse import NflverseSchedules
from gbsv_nfl.providers.nflverse_injuries import NflverseInjuries
from gbsv_nfl.providers.nflverse_stats import NflverseTeamWeekStats
from gbsv_nfl.storage.observations import ObservationStore
from gbsv_nfl.storage.raw import RawObjectStore

logger = logging.getLogger(__name__)

CORE_FEATURE_COLS = ("rest_diff", "div_game", "short_week")
RICH_OPTIONAL_FEATURE_COLS = (
    "consensus_home_ml",
    "consensus_away_ml",
    "consensus_spread",
    "consensus_total",
    "home_off_epa_roll_3",
    "home_off_epa_roll_5",
    "home_off_epa_roll_8",
    "home_def_epa_roll_3",
    "home_def_epa_roll_5",
    "home_def_epa_roll_8",
    "away_off_epa_roll_3",
    "away_off_epa_roll_5",
    "away_off_epa_roll_8",
    "away_def_epa_roll_3",
    "away_def_epa_roll_5",
    "away_def_epa_roll_8",
    "home_cpoe_roll_5",
    "away_cpoe_roll_5",
    "temp",
    "wind",
    "home_skill_out_prior",
    "away_skill_out_prior",
    "home_qb_out_prior",
    "away_qb_out_prior",
    "home_h2h_win_pct_prior",
    "home_h2h_games_prior",
)
MODEL_FEATURE_FAMILY = "context_market_injury_h2h_v2"


def promote_model_quality(
    predictions: list[dict[str, Any]],
    *,
    min_prediction_rows: int = 200,
    min_labeled_rows: int = 100,
    max_logloss: float = 0.90,
) -> tuple[str, tuple[str, ...]]:
    blockers: list[str] = []
    if len(predictions) < min_prediction_rows:
        blockers.append(
            f"insufficient prediction rows: {len(predictions)} < {min_prediction_rows}"
        )

    labeled = [row for row in predictions if row.get("actual") in (0, 1)]
    if len(labeled) < min_labeled_rows:
        blockers.append(f"insufficient labeled rows: {len(labeled)} < {min_labeled_rows}")

    probabilities = [row.get("p_calibrated") for row in labeled]
    if not all(
        isinstance(value, (float, int)) and 0.0 <= float(value) <= 1.0
        for value in probabilities
    ):
        blockers.append("invalid calibrated probabilities")

    if not blockers and labeled:
        y_true = [int(row["actual"]) for row in labeled]
        y_prob = [float(row["p_calibrated"]) for row in labeled]
        try:
            logloss = float(skmetrics.log_loss(y_true, y_prob))
            if math.isnan(logloss) or math.isinf(logloss) or logloss > max_logloss:
                blockers.append(f"logloss gate failed: {logloss:.4f} > {max_logloss}")
        except ValueError:
            blockers.append("logloss could not be computed")

    if blockers:
        return "walk_forward_logistic_stub", tuple(blockers)
    return "candidate_v2_context_market_injury_h2h", ()


def _binary_home_win(home_score: int | None, away_score: int | None) -> int | None:
    if home_score is None or away_score is None:
        return None
    if home_score == away_score:
        return None
    return int(home_score > away_score)


def _binary_cover(
    home_score: int | None,
    away_score: int | None,
    spread_line: float | None,
) -> int | None:
    if home_score is None or away_score is None or spread_line is None:
        return None
    margin = home_score + spread_line - away_score
    if margin == 0:
        return None
    return int(margin > 0)


def _binary_over(
    home_score: int | None,
    away_score: int | None,
    total_line: float | None,
) -> int | None:
    if home_score is None or away_score is None or total_line is None:
        return None
    total = home_score + away_score
    if total == total_line:
        return None
    return int(total > total_line)


def build_dataset(data_dir: Path, max_season: int, *, min_season: int = 2025) -> pd.DataFrame:
    raw_store = RawObjectStore(data_dir)
    observation_store = ObservationStore(data_dir)

    nflverse = NflverseSchedules(raw_store)
    observations = observation_store.all()

    rows = []
    # Only try to fetch 2025 and 2026, or use mock logic if no raw data is present.
    # The prompt allows using schedule data.
    # To strictly avoid live calls, we will just use 2026 if possible,
    # but we need historical data. We'll use the raw_store if it has data.

    stats_provider = NflverseTeamWeekStats(raw_store)
    injuries_provider = NflverseInjuries(raw_store)

    start_season = min_season
    for season in range(start_season, max_season + 1):
        try:
            ingestion = nflverse.fetch(season)
            try:
                team_stats = stats_provider.fetch(season)
            except Exception as error:
                logger.warning("Could not load team stats for season %s: %s", season, error)
                team_stats = ()
            try:
                injuries = injuries_provider.fetch(season)
            except Exception as error:
                logger.warning("Could not load injuries for season %s: %s", season, error)
                injuries = ()
            for record in ingestion.records:
                # For features, we just use empty observations for now unless they exist
                # In this phase, we rely on the builder working perfectly with empty lists
                # for missing observations, generating None for odds/weather.
                # The model will use the `schedule` lines instead if available for naive baseline

                # To make it a robust baseline, we'll use rest diff and div game, and schedule odds.
                features = build_game_feature_row(record, observations, [], team_stats, injuries)
                open_ml_decimal, close_ml_decimal = _home_moneyline_open_close_decimal(
                    record,
                    observations,
                )

                # Label formulation
                home_win = _binary_home_win(record.home_score, record.away_score)
                home_cover = _binary_cover(record.home_score, record.away_score, record.spread_line)
                over = _binary_over(record.home_score, record.away_score, record.total_line)

                row_dict = {
                    "game_id": record.game.game_id,
                    "season": record.game.season,
                    "week": record.game.week,
                    "home_score": record.home_score,
                    "away_score": record.away_score,
                    "home_moneyline": record.home_moneyline,
                    "away_moneyline": record.away_moneyline,
                    "spread_line": record.spread_line,
                    "total_line": record.total_line,
                    "home_win": home_win,
                    "home_cover": home_cover,
                    "over": over,
                    "home_ml_open_decimal": open_ml_decimal,
                    "home_ml_close_decimal": close_ml_decimal,
                    "is_neutral_site": record.is_neutral_site,
                    "source_timezone": record.source_timezone,
                    "home_h2h_win_pct_prior": _home_h2h_win_pct_prior(
                        record,
                        ingestion.records,
                    ),
                    "home_h2h_games_prior": _h2h_games_prior(record, ingestion.records),
                }
                import dataclasses

                for k, v in dataclasses.asdict(features).items():
                    row_dict[k] = v
                rows.append(row_dict)
        except Exception as e:
            logger.warning(f"Could not load season {season}: {e}")

    df = pd.DataFrame(rows)
    return df


def _prior_h2h_records(record: Any, records: tuple[Any, ...]) -> list[Any]:
    game = record.game
    prior = []
    teams = {game.home_team_id, game.away_team_id}
    for candidate in records:
        candidate_game = candidate.game
        if candidate_game.game_id == game.game_id:
            continue
        if candidate_game.scheduled_start_utc >= game.scheduled_start_utc:
            continue
        if {candidate_game.home_team_id, candidate_game.away_team_id} != teams:
            continue
        if candidate.home_score is None or candidate.away_score is None:
            continue
        prior.append(candidate)
    return prior


def _home_h2h_win_pct_prior(record: Any, records: tuple[Any, ...]) -> float | None:
    prior = _prior_h2h_records(record, records)
    if not prior:
        return None
    home_team_id = record.game.home_team_id
    wins = 0
    for candidate in prior:
        if candidate.home_score == candidate.away_score:
            continue
        candidate_home_won = candidate.home_score > candidate.away_score
        if (
            (candidate.game.home_team_id == home_team_id and candidate_home_won)
            or (candidate.game.away_team_id == home_team_id and not candidate_home_won)
        ):
            wins += 1
    return wins / len(prior)


def _h2h_games_prior(record: Any, records: tuple[Any, ...]) -> int:
    return len(_prior_h2h_records(record, records))


def _home_moneyline_open_close_decimal(
    record: Any,
    observations: tuple[Any, ...],
) -> tuple[float | None, float | None]:
    """Return earliest and latest pre-kickoff home moneyline decimal quotes for a game."""
    kickoff = record.game.scheduled_start_utc
    home_team = resolve_team(record.game.home_team_id)
    home_aliases = {
        "".join(ch.lower() for ch in alias if ch.isalnum())
        for alias in (
            home_team.team_id,
            home_team.abbreviation,
            home_team.full_name,
            *home_team.aliases,
        )
    }

    by_timestamp: dict[Any, list[float]] = {}
    for obs in observations:
        if obs.game_id != record.game.game_id:
            continue
        if obs.segment.value != "FG" or obs.market.value != "moneyline":
            continue
        if obs.provider_timestamp_utc >= kickoff:
            continue
        side_team = obs.side.split(":", maxsplit=1)[0].strip()
        side_alias = "".join(ch.lower() for ch in side_team if ch.isalnum())
        if side_alias not in home_aliases:
            continue
        by_timestamp.setdefault(obs.provider_timestamp_utc, []).append(float(obs.decimal_price))

    if not by_timestamp:
        return None, None

    ordered = sorted((ts, sum(vals) / len(vals)) for ts, vals in by_timestamp.items())
    return float(ordered[0][1]), float(ordered[-1][1])


def walk_forward_train_predict(df: pd.DataFrame, target: str) -> list[dict[str, Any]]:
    if df.empty:
        return []

    feature_cols = _available_feature_columns(df)
    df = df.dropna(subset=list(CORE_FEATURE_COLS)).copy()

    if df.empty:
        return []

    # Sort by season and week
    df = df.sort_values(["season", "week"])

    all_predictions = []

    # Get unique season/week combos
    windows = df[["season", "week"]].drop_duplicates()

    for _, window in windows.iterrows():
        s, w = window["season"], window["week"]

        # Train on strictly prior games
        train_mask = ((df["season"] < s) | ((df["season"] == s) & (df["week"] < w))) & df[
            target
        ].notna()
        test_mask = (df["season"] == s) & (df["week"] == w)

        train_df = df[train_mask]
        test_df = df[test_mask]

        if len(train_df) < 10 or test_df.empty:
            continue

        X_train, X_test, model_feature_cols = _prepare_feature_frames(
            train_df,
            test_df,
            feature_cols,
        )
        y_train = train_df[target]

        # Train base model
        base_model = LogisticRegression(random_state=42, max_iter=1000, C=0.25)

        # Calibrate out of fold
        calibrated = CalibratedClassifierCV(estimator=base_model, method="sigmoid", cv=3)

        try:
            # Need at least 2 classes in all folds
            if len(y_train.unique()) < 2:
                continue
            calibrated.fit(X_train, y_train)

            p_calibrated = calibrated.predict_proba(X_test)[:, 1]
            p_raw = (
                calibrated.calibrated_classifiers_[0]
                .estimator.fit(X_train, y_train)
                .predict_proba(X_test)[:, 1]
            )

            for i, (_, row) in enumerate(test_df.iterrows()):
                pred_dict = {
                    "game_id": row["game_id"],
                    "target": target,
                    "p_raw": float(p_raw[i]),
                    "p_calibrated": float(p_calibrated[i]),
                    "side": "home" if p_calibrated[i] > 0.5 else "away",
                    "fold_id": f"{s}_W{w}",
                    "actual": row[target],
                    "model_feature_family": MODEL_FEATURE_FAMILY,
                    "model_feature_count": len(model_feature_cols),
                    "model_feature_columns": model_feature_cols,
                }

                # CLV logic
                if target == "home_win":
                    open_decimal = (
                        float(row["home_ml_open_decimal"])
                        if pd.notna(row.get("home_ml_open_decimal"))
                        else None
                    )
                    close_decimal = (
                        float(row["home_ml_close_decimal"])
                        if pd.notna(row.get("home_ml_close_decimal"))
                        else None
                    )
                    pred_dict["line_used"] = open_decimal
                    pred_dict["close_line"] = close_decimal
                    if open_decimal is not None and close_decimal is not None:
                        pred_dict["clv"] = float(
                            implied_probability(close_decimal) - implied_probability(open_decimal)
                        )
                    else:
                        pred_dict["clv"] = None
                        pred_dict["clv_unavailable_reason"] = (
                            "no pre-close quotes; "
                            "no pre-kickoff open/close direct home moneyline quotes"
                        )
                elif target == "home_cover":
                    close_line = float(row["spread_line"]) if pd.notna(row["spread_line"]) else None
                    if close_line is None:
                        pred_dict["clv_unavailable_reason"] = "missing spread_line"
                    pred_dict["close_line"] = close_line
                    pred_dict["line_used"] = close_line
                    pred_dict["clv"] = None
                    pred_dict["clv_unavailable_reason"] = "no pre-close quotes; schedule close only"
                elif target == "over":
                    close_line = float(row["total_line"]) if pd.notna(row["total_line"]) else None
                    if close_line is None:
                        pred_dict["clv_unavailable_reason"] = "missing total_line"
                    pred_dict["close_line"] = close_line
                    pred_dict["line_used"] = close_line
                    pred_dict["clv"] = None
                    pred_dict["clv_unavailable_reason"] = "no pre-close quotes; schedule close only"
                all_predictions.append(pred_dict)
        except ValueError as e:
            if "CLV cannot be computed" in str(e):
                raise
            logger.warning(f"Fold {s} W{w} failed: {e}")
            continue
        except Exception as e:
            logger.warning(f"Fold {s} W{w} failed: {e}")
            continue

    return all_predictions


def _available_feature_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in (*CORE_FEATURE_COLS, *RICH_OPTIONAL_FEATURE_COLS) if column in df]


def _prepare_feature_frames(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    train_features = train_df[feature_cols].copy()
    test_features = test_df[feature_cols].copy()
    transformed_train: dict[str, pd.Series] = {}
    transformed_test: dict[str, pd.Series] = {}

    for column in feature_cols:
        train_values = pd.to_numeric(train_features[column], errors="coerce")
        test_values = pd.to_numeric(test_features[column], errors="coerce")
        if column in RICH_OPTIONAL_FEATURE_COLS:
            non_null_count = int(train_values.notna().sum())
            unique_count = int(train_values.dropna().nunique())
            if non_null_count < 20 or unique_count < 2:
                continue
            transformed_train[f"{column}_missing"] = train_values.isna().astype(float)
            transformed_test[f"{column}_missing"] = test_values.isna().astype(float)
        fill_value = train_values.median()
        if pd.isna(fill_value):
            fill_value = 0.0
        transformed_train[column] = train_values.fillna(float(fill_value)).astype(float)
        transformed_test[column] = test_values.fillna(float(fill_value)).astype(float)

    train_out = pd.DataFrame(transformed_train, index=train_df.index)
    test_out = pd.DataFrame(transformed_test, index=test_df.index)
    return (*_standardize_feature_frames(train_out, test_out), list(transformed_train))


def _standardize_feature_frames(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_out = train_df.copy()
    test_out = test_df.copy()
    for column in train_out.columns:
        mean = float(train_out[column].mean())
        std = float(train_out[column].std(ddof=0))
        if math.isnan(std) or std == 0.0:
            std = 1.0
        train_out[column] = (train_out[column] - mean) / std
        test_out[column] = (test_out[column] - mean) / std
    return train_out, test_out


def train_baseline(data_dir: Path, target: str, through_season: int) -> None:
    pass  # Training and evaluation are combined in walk_forward in this simple script


def evaluate_baseline(
    data_dir: Path,
    target: str,
    season: int,
    *,
    family: str = "auto",
) -> dict[str, Any]:
    output_dir = data_dir.parent / "silver" / "models" / target
    output_dir.mkdir(parents=True, exist_ok=True)

    del family
    target_map = {
        "ml": "home_win",
        "spread": "home_cover",
        "total": "over",
        "1h_ml": "home_win",
        "1h_spread": "home_cover",
        "1h_total": "over",
    }
    target_col = target_map[target]
    df = build_dataset(data_dir, season)

    predictions = walk_forward_train_predict(df, target_col)

    if not predictions:
        metrics: dict[str, float | int | None] = {
            "n": 0,
            "logloss": None,
            "brier": None,
            "clv_mean": None,
            "clv_median": None,
            "hit_rate": None,
            "calibration_error": None,
        }
    else:
        preds_df = pd.DataFrame(predictions)
        labeled_df = preds_df[preds_df["actual"].isin((0, 1))].copy()

        if labeled_df.empty:
            metrics = {
                "n": len(predictions),
                "logloss": None,
                "brier": None,
                "clv_mean": None,
                "clv_median": None,
                "hit_rate": None,
                "calibration_error": None,
            }
            with open(output_dir / f"metrics_{season}.json", "w") as f:
                json.dump(metrics, f, indent=2)
            return metrics

        y_true = labeled_df["actual"].astype(int)
        y_prob = labeled_df["p_calibrated"].astype(float)

        hit_rate = skmetrics.accuracy_score(y_true, labeled_df["p_calibrated"] > 0.5)
        brier = skmetrics.brier_score_loss(y_true, y_prob)
        ll = skmetrics.log_loss(y_true, y_prob)

        clv_mean = preds_df["clv"].mean() if not preds_df["clv"].isnull().all() else None
        clv_median = preds_df["clv"].median() if not preds_df["clv"].isnull().all() else None

        metrics = {
            "n": len(predictions),
            "logloss": float(ll),
            "brier": float(brier),
            "clv_mean": float(clv_mean) if clv_mean is not None else None,
            "clv_median": float(clv_median) if clv_median is not None else None,
            "hit_rate": float(hit_rate),
            "calibration_error": 0.0,  # Placeholder
        }

        try:
            import pyarrow as pa  # type: ignore
            import pyarrow.parquet as pq  # type: ignore

            table = pa.Table.from_pandas(preds_df)
            pq.write_table(table, output_dir / f"predictions_{season}.parquet")
        except ModuleNotFoundError:
            logger.warning("pyarrow unavailable; writing CSV predictions artifact instead")
            preds_df.to_csv(output_dir / f"predictions_{season}.csv", index=False)

    with open(output_dir / f"metrics_{season}.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics
