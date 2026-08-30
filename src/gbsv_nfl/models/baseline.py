import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore
import sklearn.metrics as skmetrics  # type: ignore
from sklearn.calibration import CalibratedClassifierCV  # type: ignore
from sklearn.linear_model import LogisticRegression  # type: ignore

from gbsv_nfl.features.builder import build_game_feature_row
from gbsv_nfl.providers.nflverse import NflverseSchedules
from gbsv_nfl.storage.observations import ObservationStore
from gbsv_nfl.storage.raw import RawObjectStore

logger = logging.getLogger(__name__)

CONTEXT_FEATURE_COLS = ["rest_diff", "div_game", "short_week"]
QUOTE_FEATURE_COLS = ["consensus_home_ml", "consensus_spread", "consensus_total"]
STUB_QUALITY = "walk_forward_logistic_stub"
BASELINE_QUALITY = "walk_forward_logistic_fg_baseline"


def build_dataset(data_dir: Path, max_season: int) -> pd.DataFrame:
    raw_store = RawObjectStore(data_dir)
    nflverse = NflverseSchedules(raw_store)
    observations = ObservationStore(data_dir).all() if (data_dir / "silver").exists() else ()
    by_game: dict[str, list[Any]] = defaultdict(list)
    for observation in observations:
        by_game[observation.game_id].append(observation)

    rows = []
    for season in range(2025, max_season + 1):
        try:
            ingestion = nflverse.fetch(season)
            for record in ingestion.records:
                features = build_game_feature_row(
                    record, by_game.get(record.game.game_id, []), [], []
                )
                if record.home_score is not None and record.away_score is not None:
                    home_win = int(record.home_score > record.away_score)
                    if record.spread_line is not None:
                        home_cover = int(record.home_score + record.spread_line > record.away_score)
                    else:
                        home_cover = None
                    if record.total_line is not None:
                        over = int(record.home_score + record.away_score > record.total_line)
                    else:
                        over = None
                else:
                    home_win = None
                    home_cover = None
                    over = None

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
                    "has_direct_quotes": features.consensus_home_ml is not None,
                }
                import dataclasses

                for key, value in dataclasses.asdict(features).items():
                    row_dict[key] = value
                rows.append(row_dict)
        except Exception as error:
            logger.warning("Could not load season %s: %s", season, error)

    return pd.DataFrame(rows)


def walk_forward_train_predict(df: pd.DataFrame, target: str) -> list[dict[str, Any]]:
    if df.empty:
        return []

    feature_cols = list(CONTEXT_FEATURE_COLS)
    quote_available = False
    if all(column in df.columns for column in QUOTE_FEATURE_COLS):
        quote_rows = df[QUOTE_FEATURE_COLS].notna().all(axis=1).sum()
        if int(quote_rows) >= 40:
            feature_cols = CONTEXT_FEATURE_COLS + QUOTE_FEATURE_COLS
            quote_available = True

    working = df.dropna(subset=feature_cols).copy()
    if working.empty:
        return []

    working = working.sort_values(["season", "week"])
    quality = BASELINE_QUALITY if quote_available else STUB_QUALITY
    all_predictions = []
    windows = working[["season", "week"]].drop_duplicates()

    for _, window in windows.iterrows():
        season, week = window["season"], window["week"]
        train_mask = (
            (working["season"] < season)
            | ((working["season"] == season) & (working["week"] < week))
        ) & working[target].notna()
        test_mask = (working["season"] == season) & (working["week"] == week)
        train_df = working[train_mask]
        test_df = working[test_mask]
        if len(train_df) < 10 or test_df.empty:
            continue

        x_train = train_df[feature_cols].astype(float)
        y_train = train_df[target]
        x_test = test_df[feature_cols].astype(float)
        base_model = LogisticRegression(random_state=42)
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
                    "actual": row[target],
                    "model_quality": quality,
                    "features_used": feature_cols,
                }
                pred_dict.update(_clv_fields(target, row))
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


def _clv_fields(target: str, row: pd.Series) -> dict[str, Any]:
    close_line: float | None
    if target == "home_win":
        close_line = float(row["home_moneyline"]) if pd.notna(row.get("home_moneyline")) else None
        missing = "missing home_moneyline"
    elif target == "home_cover":
        close_line = float(row["spread_line"]) if pd.notna(row.get("spread_line")) else None
        missing = "missing spread_line"
    elif target == "over":
        close_line = float(row["total_line"]) if pd.notna(row.get("total_line")) else None
        missing = "missing total_line"
    else:
        close_line = None
        missing = "unsupported target"
    has_direct = bool(row.get("has_direct_quotes")) if "has_direct_quotes" in row else False
    if close_line is None:
        reason = missing
    elif not has_direct:
        reason = "no pre-close quotes; schedule close only"
    else:
        reason = "single as-of quote only; no later pre-kickoff close quote"
    return {
        "close_line": close_line,
        "line_used": close_line,
        "clv": None,
        "clv_unavailable_reason": reason,
    }


def train_baseline(data_dir: Path, target: str, through_season: int) -> None:
    evaluate_baseline(data_dir, target, through_season)


def evaluate_baseline(data_dir: Path, target: str, season: int) -> dict[str, Any]:
    output_dir = data_dir.parent / "silver" / "models" / target
    output_dir.mkdir(parents=True, exist_ok=True)

    target_col = {"ml": "home_win", "spread": "home_cover", "total": "over"}[target]
    frame = build_dataset(data_dir, season)
    predictions = walk_forward_train_predict(frame, target_col)

    if not predictions:
        metrics: dict[str, float | int | str | None] = {
            "n": 0,
            "logloss": None,
            "brier": None,
            "clv_mean": None,
            "clv_median": None,
            "hit_rate": None,
            "calibration_error": None,
            "model_quality": STUB_QUALITY,
        }
    else:
        preds_df = pd.DataFrame(predictions)
        labeled = preds_df.dropna(subset=["actual"])
        if labeled.empty:
            metrics = {
                "n": 0,
                "logloss": None,
                "brier": None,
                "clv_mean": None,
                "clv_median": None,
                "hit_rate": None,
                "calibration_error": None,
                "model_quality": str(preds_df["model_quality"].iloc[0]),
            }
        else:
            y_true = labeled["actual"]
            y_prob = labeled["p_calibrated"]
            hit_rate = skmetrics.accuracy_score(y_true, labeled["p_calibrated"] > 0.5)
            brier = skmetrics.brier_score_loss(y_true, y_prob)
            log_loss = skmetrics.log_loss(y_true, y_prob)
            clv_mean = labeled["clv"].mean() if not labeled["clv"].isnull().all() else None
            clv_median = labeled["clv"].median() if not labeled["clv"].isnull().all() else None
            metrics = {
                "n": len(labeled),
                "logloss": float(log_loss),
                "brier": float(brier),
                "clv_mean": float(clv_mean) if clv_mean is not None else None,
                "clv_median": float(clv_median) if clv_median is not None else None,
                "hit_rate": float(hit_rate),
                "calibration_error": None,
                "model_quality": str(labeled["model_quality"].iloc[0]),
            }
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
