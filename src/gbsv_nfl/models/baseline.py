import json
import logging
import math
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import sklearn.metrics as skmetrics  # type: ignore
from sklearn.calibration import CalibratedClassifierCV  # type: ignore
from sklearn.linear_model import LogisticRegression  # type: ignore

from gbsv_nfl.canonical.identities import canonical_optional_text_token
from gbsv_nfl.canonical.teams import resolve_team
from gbsv_nfl.domain.markets import Market, Segment
from gbsv_nfl.domain.models import OddsObservation, is_pre_event_available
from gbsv_nfl.features.builder import build_game_feature_row, consensus_moneyline_probabilities
from gbsv_nfl.features.schedule_strength import (
    PBP_EFFICIENCY_FEATURE_COLS,
    SEGMENT_SCORING_FEATURE_COLS,
    attach_context_diffs,
    attach_prior_margins,
    attach_prior_pbp_efficiency,
    attach_prior_segment_scoring,
    expected_calibration_error,
)
from gbsv_nfl.features.situation import attach_situation
from gbsv_nfl.logging_redact import safe_error_text
from gbsv_nfl.models.dataset_sources import DatasetFetchers
from gbsv_nfl.models.feature_policy import (
    MODEL_INPUT_POLICY_VERSION,
    UNVERIFIED_SCHEDULE_IDENTITY_FEATURE_COLS,
)
from gbsv_nfl.models.learners import (
    CORE_CONTEXT_RIDGE,
    CROSS_SEASON_FEATURE_LEARNERS,
    CURATED_RIDGE,
    FULL_FEATURE_LEARNERS,
    PBP_AUGMENTED_FEATURE_LEARNERS,
    PBP_AUGMENTED_RIDGE,
    REGRESSION_LEARNERS,
    fit_regressor,
)
from gbsv_nfl.models.normal_outcome import MIN_SIGMA, cover_probability, over_probability
from gbsv_nfl.pricing.odds import american_to_decimal, proportional_no_vig
from gbsv_nfl.pricing.sides import classify_quote_side
from gbsv_nfl.providers.nflverse import NflverseSchedules
from gbsv_nfl.providers.nflverse_injuries import InjuryReportRow, NflverseInjuries
from gbsv_nfl.providers.nflverse_pbp import NflversePlayByPlay, PeriodBoxScore
from gbsv_nfl.providers.nflverse_stats import NflverseTeamWeekStats
from gbsv_nfl.storage.obs_cache import GameObservationCache
from gbsv_nfl.storage.observation_store import create_observation_store
from gbsv_nfl.storage.raw import RawObjectStore
from gbsv_nfl.storage.train_checkpoint import TrainBudget, TrainCheckpoint, TrainDeferred
from gbsv_nfl.storage.weather import WeatherStore

# Bound per-week reads; season-long lines can be captured months before kickoff.
OBSERVATION_LOOKBACK_DAYS = 400
# A game is cacheable once every pre-kickoff quote has landed.
SETTLED_AFTER = timedelta(days=1)

logger = logging.getLogger(__name__)

CORE_FEATURE_COLS = ("rest_diff", "div_game", "short_week")
RICH_OPTIONAL_FEATURE_COLS = (
    # Market anchors (see ``market_anchor_columns``): available for every historical row
    # via the nflverse schedule close and for upcoming rows via consensus odds quotes.
    "market_spread_home_handicap",
    "market_total",
    "market_home_prob_novig",
    "market_home_prob_novig_1h",
    "market_home_prob_novig_1q",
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
    "home_wr_out_prior",
    "away_wr_out_prior",
    "home_rb_out_prior",
    "away_rb_out_prior",
    "home_te_out_prior",
    "away_te_out_prior",
    "outdoor",
    "roof_retractable",
    "roof_closed",
    "venue_is_unresolved",
    "away_travel_miles",
    "home_travel_miles",
    "away_tz_shift_hours",
    "home_margin_roll_5",
    "away_margin_roll_5",
    "margin_diff_5",
    "epa_net_diff_5",
    "cpoe_diff_5",
    "home_h2h_win_pct_prior",
    "home_h2h_games_prior",
    # Research-only candidates not selected by the current curated learners. The
    # 2026-10-02 walk-forward experiment degraded every cell when these features were
    # added, so they remain artifact-visible for future pre-registered bake-offs only.
    # All values are rolling over strictly prior games.
    "home_off_pass_epa_roll_5",
    "away_off_pass_epa_roll_5",
    "home_off_rush_epa_roll_5",
    "away_off_rush_epa_roll_5",
    "home_def_pass_epa_roll_5",
    "away_def_pass_epa_roll_5",
    "home_def_rush_epa_roll_5",
    "away_def_rush_epa_roll_5",
    "home_giveaways_roll_5",
    "away_giveaways_roll_5",
    "home_takeaways_roll_5",
    "away_takeaways_roll_5",
    # Prior-game 1Q/1H scoring profile (points for/against), leakage-safe rolling mean.
    *SEGMENT_SCORING_FEATURE_COLS,
    # Completed-game PBP is transformed into strictly prior-week pooled efficiency
    # rates. These are experimental full-feature bake-off candidates, not forced into
    # the curated production learners without target-level promotion evidence.
    *PBP_EFFICIENCY_FEATURE_COLS,
)
MODEL_FEATURE_FAMILY = "context_market_injury_h2h_v6_segment_market_pit"
CORE_CONTEXT_MODEL_FEATURE_FAMILY = "context_market_injury_h2h_v6_core_candidate_pit"
PBP_AUGMENTED_MODEL_FEATURE_FAMILY = "context_market_injury_h2h_v6_pbp_candidate_pit"

MARKET_ANCHOR_SOURCE_CONSENSUS = "consensus_odds"
MARKET_ANCHOR_SOURCE_SCHEDULE = "schedule_close"
MONEYLINE_MODEL_WEIGHT = 0.20
MONEYLINE_MARKET_WEIGHT = 0.80

if not math.isclose(MONEYLINE_MODEL_WEIGHT + MONEYLINE_MARKET_WEIGHT, 1.0):
    raise RuntimeError("moneyline blend weights must sum to one")


def market_anchor_columns(
    *,
    consensus_spread: float | None,
    consensus_total: float | None,
    consensus_home_ml: float | None,
    consensus_away_ml: float | None,
    schedule_spread_line: float | None,
    schedule_total_line: float | None,
    schedule_home_moneyline: float | None,
    schedule_away_moneyline: float | None,
) -> dict[str, float | str | None]:
    """Unify the two market sources into one anchor per market with an explicit source.

    Consensus odds observations (sportsbook quotes captured pre-kickoff) are preferred.
    When none exist for a game, the nflverse schedule closing line is used and tagged
    ``schedule_close``. Conventions: spread is the HOME HANDICAP (negative = home
    favoured; nflverse ``spread_line`` is the home margin and is negated); moneyline is
    the proportional no-vig home win probability. Nothing is filled when neither source
    has a quote; the source column is then ``None`` and the anchor is missing data.
    """
    out: dict[str, float | str | None] = {}

    if consensus_spread is not None:
        out["market_spread_home_handicap"] = float(consensus_spread)
        out["market_spread_source"] = MARKET_ANCHOR_SOURCE_CONSENSUS
    elif schedule_spread_line is not None:
        out["market_spread_home_handicap"] = -float(schedule_spread_line)
        out["market_spread_source"] = MARKET_ANCHOR_SOURCE_SCHEDULE
    else:
        out["market_spread_home_handicap"] = None
        out["market_spread_source"] = None

    if consensus_total is not None:
        out["market_total"] = float(consensus_total)
        out["market_total_source"] = MARKET_ANCHOR_SOURCE_CONSENSUS
    elif schedule_total_line is not None:
        out["market_total"] = float(schedule_total_line)
        out["market_total_source"] = MARKET_ANCHOR_SOURCE_SCHEDULE
    else:
        out["market_total"] = None
        out["market_total_source"] = None

    if consensus_home_ml is not None and consensus_away_ml is not None:
        # ``_get_consensus_ml`` already returns no-vig probabilities.
        out["market_home_prob_novig"] = float(consensus_home_ml)
        out["market_ml_source"] = MARKET_ANCHOR_SOURCE_CONSENSUS
    elif (
        schedule_home_moneyline is not None
        and schedule_away_moneyline is not None
        and schedule_home_moneyline != 0
        and schedule_away_moneyline != 0
    ):
        home_prob, _away_prob = proportional_no_vig(
            (
                american_to_decimal(int(schedule_home_moneyline)),
                american_to_decimal(int(schedule_away_moneyline)),
            )
        )
        out["market_home_prob_novig"] = float(home_prob)
        out["market_ml_source"] = MARKET_ANCHOR_SOURCE_SCHEDULE
    else:
        out["market_home_prob_novig"] = None
        out["market_ml_source"] = None
    return out


def moneyline_market_anchor_column(target: str) -> str:
    """Return the direct market anchor column for one moneyline target.

    Full-game moneyline rows retain the historical ``market_home_prob_novig`` name.
    Segment moneyline rows require their matching 1H/1Q market: a full-game price is a
    useful context feature only when deliberately selected, never a substitute for the
    segment's market baseline or post-model blend.
    """
    if target in {"home_win", "home_win_fg"}:
        return "market_home_prob_novig"
    if target == "home_win_1h":
        return "market_home_prob_novig_1h"
    if target == "home_win_1q":
        return "market_home_prob_novig_1q"
    raise ValueError(f"unknown moneyline target {target!r}")


def moneyline_market_anchor_source_column(target: str) -> str:
    """Return the source-provenance column paired with a moneyline anchor."""
    if target in {"home_win", "home_win_fg"}:
        return "market_ml_source"
    if target == "home_win_1h":
        return "market_ml_source_1h"
    if target == "home_win_1q":
        return "market_ml_source_1q"
    raise ValueError(f"unknown moneyline target {target!r}")


# Earliest season used to build the training dataset. Schedules, team stats, injuries and
# play-by-play period boxes are all available from nflverse back to 1999; injuries from 2009.
# Extended from 2022 to 2015 to increase training sample depth for walk-forward validation.
# With only 2022-2025 the walk-forward folds trained on ~300 labelled games; extending to
# 2015+ provides ~2000+ additional games for better feature-target relationships.
DEFAULT_TRAIN_MIN_SEASON = 2015


def promote_model_quality(
    predictions: list[dict[str, Any]],
    *,
    min_prediction_rows: int = 200,
    min_labeled_rows: int = 100,
    max_logloss: float = 0.85,
    min_skill_vs_constant: float = 0.0,
) -> tuple[str, tuple[str, ...]]:
    """Promote a classification target only with out-of-sample skill.

    Besides the sample-size and absolute log-loss gates, the model log-loss must beat the
    walk-forward-honest constant baseline that predicts each fold's *training* positive
    rate (``train_positive_rate`` on every prediction). A model that cannot beat that
    baseline carries no information and must not be served as a candidate.
    """
    blockers: list[str] = []
    if len(predictions) < min_prediction_rows:
        blockers.append(f"insufficient prediction rows: {len(predictions)} < {min_prediction_rows}")

    labeled = [row for row in predictions if row.get("actual") in (0, 1)]
    # Rows missing a market anchor intentionally carry null calibrated probabilities;
    # score skill only on priced rows so a missing-market path cannot emit fakes.
    scored = [
        row
        for row in labeled
        if isinstance(row.get("p_calibrated"), (float, int))
        and 0.0 <= float(row["p_calibrated"]) <= 1.0
    ]
    if len(scored) < min_labeled_rows:
        blockers.append(
            f"insufficient labeled rows with calibrated probability: "
            f"{len(scored)} < {min_labeled_rows}"
        )

    baselines = [row.get("train_positive_rate") for row in scored]
    if scored and not all(
        isinstance(value, (float, int)) and 0.0 < float(value) < 1.0 for value in baselines
    ):
        blockers.append("missing or degenerate train_positive_rate; skill gate cannot run")

    if not blockers and scored:
        y_true = [int(row["actual"]) for row in scored]
        y_prob = [float(row["p_calibrated"]) for row in scored]
        y_base = [float(row["train_positive_rate"]) for row in scored]
        try:
            logloss = float(skmetrics.log_loss(y_true, y_prob, labels=[0, 1]))
            logloss_constant = float(skmetrics.log_loss(y_true, y_base, labels=[0, 1]))
            if math.isnan(logloss) or math.isinf(logloss) or logloss > max_logloss:
                blockers.append(f"logloss gate failed: {logloss:.4f} > {max_logloss}")
            else:
                skill = 1.0 - logloss / logloss_constant
                if skill <= min_skill_vs_constant:
                    blockers.append(
                        "no skill over constant training-rate baseline: "
                        f"skill={skill:.4f} (logloss_model={logloss:.4f}, "
                        f"logloss_constant={logloss_constant:.4f})"
                    )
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


def build_dataset(
    data_dir: Path,
    max_season: int,
    *,
    min_season: int = DEFAULT_TRAIN_MIN_SEASON,
    as_of_utc: datetime | None = None,
    fetchers: DatasetFetchers | None = None,
    use_historical_store: bool = False,
    checkpoint: TrainCheckpoint | None = None,
    budget: TrainBudget | None = None,
) -> pd.DataFrame:
    """Build the walk-forward training frame.

    ``checkpoint`` keeps finished ``max_season`` rows in blob storage and reuses
    them on the next attempt; ``budget`` raises ``TrainDeferred`` (after flushing the
    checkpoint) once the invocation's time is spent, always between two games. With
    a checkpoint each pending game is read with its own query, so progress is saved
    game by game instead of after a whole week's quotes.
    """
    if as_of_utc is not None and as_of_utc.utcoffset() is None:
        raise ValueError("dataset as_of_utc must be timezone-aware")
    dataset_as_of = (as_of_utc or datetime.now(UTC)).astimezone(UTC)
    raw_store = RawObjectStore(data_dir)
    observation_store = create_observation_store(data_dir)

    # Without the historical store, observations are streamed per week of games
    # (see _week_observations) instead of materialising the whole store, which
    # exceeded the 2 GB Flex instance and scanned every row once per game.
    observations: tuple[OddsObservation, ...] | None = None

    # Optionally merge historical observations for training to avoid train/serve skew
    if use_historical_store:
        from gbsv_nfl.storage.observations import HistoricalObservationStore
        historical_store = HistoricalObservationStore(data_dir)
        historical_observations = historical_store.all()
        observations = observation_store.all()
        # Merge: prefer historical observations, fallback to live observations
        historical_ids = {h.observation_id for h in historical_observations}
        observations = (*historical_observations, *(
            obs for obs in observations if obs.observation_id not in historical_ids
        ))
    merged_by_game: dict[str, list[OddsObservation]] | None = None
    if observations is not None:
        merged_by_game = defaultdict(list)
        for obs in observations:
            merged_by_game[obs.game_id].append(obs)
        observations = None

    obs_cache = GameObservationCache.from_environment()

    def _check_budget(stage: str) -> None:
        if budget is not None and checkpoint is not None and budget.expired():
            checkpoint.flush()
            raise TrainDeferred(
                stage,
                checkpoint.attempt,
                f"rows_checkpointed={checkpoint.row_count} elapsed_s={budget.elapsed_s():.0f}",
            )

    def _iter_week_records(
        records: Sequence[Any],
        *,
        per_game_reads: bool = False,
    ) -> Iterator[tuple[int, Any, Sequence[OddsObservation]]]:
        """Yield ``(position, record, observations)`` holding one game's quotes at a time.

        Upcoming games accumulate ~60k quote rows each over a week of hourly
        captures; materialising a whole week (15+ games, ~800k pydantic rows)
        exceeded the 2 GB Flex instance (exit 137, 2026-10-17). The week is still
        read with one query, but ordered by game so each game's rows are complete
        (and in the same per-game order as before) before the next game starts.
        """
        by_game: dict[str, list[tuple[int, Any]]] = defaultdict(list)
        for position, record in enumerate(records):
            by_game[record.game.game_id].append((position, record))
        if merged_by_game is not None:
            for gid, items in by_game.items():
                for position, record in items:
                    yield position, record, merged_by_game.get(gid, [])
            return
        # Completed games: quotes are immutable after kickoff, so serve them from
        # the per-game blob cache and only read SQL for the rest.
        settled = {
            record.game.game_id
            for record in records
            if record.game.scheduled_start_utc + SETTLED_AFTER <= dataset_as_of
        }
        pending = set(by_game)
        for gid in sorted(settled):
            cached = obs_cache.get(gid)
            if cached is not None:
                pending.discard(gid)
                for position, record in by_game[gid]:
                    yield position, record, cached
        if not pending:
            return
        emitted: set[str] = set()

        def _emit(
            gid: str, game_rows: list[OddsObservation]
        ) -> Iterator[tuple[int, Any, Sequence[OddsObservation]]]:
            if gid in emitted or gid not in pending:
                raise RuntimeError(f"observation stream not grouped by game: {gid}")
            emitted.add(gid)
            if gid in settled and game_rows:
                obs_cache.put(gid, game_rows)
            for position, record in by_game[gid]:
                yield position, record, game_rows

        kickoffs = [by_game[gid][0][1].game.scheduled_start_utc for gid in pending]
        start = min(kickoffs) - timedelta(days=OBSERVATION_LOOKBACK_DAYS)
        end = min(max(kickoffs), dataset_as_of)
        if end >= start and per_game_reads:
            # Same window and per-game row order as the week query, one game at a
            # time, so a deferred attempt keeps every game finished so far.
            for gid in sorted(pending):
                _check_budget("dataset")
                game_rows = list(
                    observation_store.iter_between_utc(
                        start, end, game_ids={gid}, order_by_game=True
                    )
                )
                if game_rows:
                    yield from _emit(gid, game_rows)
                del game_rows
        elif end >= start:
            current_gid: str | None = None
            current: list[OddsObservation] = []
            for obs in observation_store.iter_between_utc(
                start, end, game_ids=pending, order_by_game=True
            ):
                if obs.game_id != current_gid:
                    if current_gid is not None:
                        yield from _emit(current_gid, current)
                    current_gid, current = obs.game_id, []
                current.append(obs)
            if current_gid is not None:
                yield from _emit(current_gid, current)
            current = []
        for gid in sorted(pending - emitted):
            for position, record in by_game[gid]:
                yield position, record, []

    weather_observations = WeatherStore(data_dir).all()

    rows: list[dict[str, Any]] = []
    # Only try to fetch 2025 and 2026, or use mock logic if no raw data is present.
    # The prompt allows using schedule data.
    # To strictly avoid live calls, we will just use 2026 if possible,
    # but we need historical data. We'll use the raw_store if it has data.

    if fetchers is None:
        schedule_provider = NflverseSchedules(raw_store)
        stats_provider = NflverseTeamWeekStats(raw_store)
        injuries_provider = NflverseInjuries(raw_store)
        pbp_provider = NflversePlayByPlay(raw_store)
        fetchers = DatasetFetchers(
            schedule=schedule_provider.fetch,
            team_stats=stats_provider.fetch,
            injuries=injuries_provider.fetch,
            period_boxes=pbp_provider.fetch,
        )
    all_injuries: list[InjuryReportRow] = []
    schedule_history: list[Any] = []
    source_gaps: list[dict[str, Any]] = []

    def _record_gap(season: int, source: str, error: Exception) -> None:
        gap = {
            "season": season,
            "source": source,
            "error_type": type(error).__name__,
            "error": safe_error_text(error),
        }
        source_gaps.append(gap)
        logger.warning("source gap season=%s source=%s: %s", season, source, error)

    start_season = min_season
    for season in range(start_season, max_season + 1):
        try:
            ingestion = fetchers.schedule(season)
            try:
                team_stats = fetchers.team_stats(season)
            except Exception as error:
                _record_gap(season, "nflverse_stats", error)
                team_stats = ()
            try:
                injuries = fetchers.injuries(season)
            except Exception as error:
                _record_gap(season, "nflverse_injuries", error)
                injuries = ()
            all_injuries.extend(injuries)
            try:
                period_boxes = fetchers.period_boxes(season)
            except Exception as error:
                _record_gap(season, "nflverse_pbp", error)
                period_boxes = ()

            schedule_history.extend(ingestion.records)
            period_by_provider_id = {box.provider_game_id: box for box in period_boxes}
            period_by_key = {
                (box.season, box.week, box.home_team_id, box.away_team_id): box
                for box in period_boxes
            }
            records_by_week: dict[Any, list[Any]] = defaultdict(list)
            for record in ingestion.records:
                records_by_week[record.game.week].append(record)
            use_checkpoint = checkpoint is not None and season == max_season
            for week_records in records_by_week.values():
                week_rows: list[tuple[int, dict[str, Any]]] = []
                todo_records = list(week_records)
                todo_positions = list(range(len(week_records)))
                if use_checkpoint and checkpoint is not None:
                    todo_records, todo_positions = [], []
                    for original_position, record in enumerate(week_records):
                        saved_row = checkpoint.get_row(record.game.game_id)
                        if saved_row is not None:
                            week_rows.append((original_position, saved_row))
                        else:
                            todo_records.append(record)
                            todo_positions.append(original_position)
                for todo_position, record, observations_for_game in _iter_week_records(
                    todo_records, per_game_reads=use_checkpoint
                ):
                    position = todo_positions[todo_position]
                    game_observations = tuple(observations_for_game)
                    # For features, we just use empty observations for now unless they exist
                    # In this phase, we rely on the builder working perfectly with empty lists
                    # for missing observations, generating None for odds/weather.
                    # The model uses `schedule` lines instead when available (naive baseline)

                    # Robust baseline: rest diff, div game and schedule odds.
                    feature_as_of = min(record.game.scheduled_start_utc, dataset_as_of)
                    features = build_game_feature_row(
                        record,
                        game_observations,
                        weather_observations,
                        team_stats,
                        injuries,
                        as_of_utc=feature_as_of,
                    )
                    open_ml_decimal, close_ml_decimal = _home_moneyline_open_close_decimal(
                        record,
                        game_observations,
                        as_of_utc=feature_as_of,
                    )

                    open_ml_decimal_1h, close_ml_decimal_1h = _home_moneyline_open_close_decimal(
                        record,
                        game_observations,
                        segment=Segment.FIRST_HALF,
                        as_of_utc=feature_as_of,
                    )
                    open_ml_decimal_1q, close_ml_decimal_1q = _home_moneyline_open_close_decimal(
                        record,
                        game_observations,
                        segment=Segment.FIRST_QUARTER,
                        as_of_utc=feature_as_of,
                    )
                    consensus_home_ml_1h, consensus_away_ml_1h = _segment_moneyline_consensus(
                        record,
                        game_observations,
                        segment=Segment.FIRST_HALF,
                        as_of_utc=feature_as_of,
                    )
                    consensus_home_ml_1q, consensus_away_ml_1q = _segment_moneyline_consensus(
                        record,
                        game_observations,
                        segment=Segment.FIRST_QUARTER,
                        as_of_utc=feature_as_of,
                    )

                    period_box = _resolve_period_box(
                        record,
                        period_by_provider_id,
                        period_by_key,
                    )

                    home_score_1q = period_box.home_score_1q if period_box else None
                    away_score_1q = period_box.away_score_1q if period_box else None
                    home_score_1h = period_box.home_score_1h if period_box else None
                    away_score_1h = period_box.away_score_1h if period_box else None
                    home_score_q2 = (
                        home_score_1h - home_score_1q
                        if home_score_1h is not None and home_score_1q is not None
                        else None
                    )
                    away_score_q2 = (
                        away_score_1h - away_score_1q
                        if away_score_1h is not None and away_score_1q is not None
                        else None
                    )

                    line_specs = {
                        "market_spread_home_handicap": (Segment.FULL_GAME, Market.SPREAD),
                        "market_total": (Segment.FULL_GAME, Market.TOTAL),
                        "spread_line_1h": (Segment.FIRST_HALF, Market.SPREAD),
                        "total_line_1h": (Segment.FIRST_HALF, Market.TOTAL),
                        "spread_line_1q": (Segment.FIRST_QUARTER, Market.SPREAD),
                        "total_line_1q": (Segment.FIRST_QUARTER, Market.TOTAL),
                        "away_team_total_line_fg": (Segment.FULL_GAME, Market.AWAY_TEAM_TOTAL),
                        "home_team_total_line_fg": (Segment.FULL_GAME, Market.HOME_TEAM_TOTAL),
                        "away_team_total_line_1h": (Segment.FIRST_HALF, Market.AWAY_TEAM_TOTAL),
                        "home_team_total_line_1h": (Segment.FIRST_HALF, Market.HOME_TEAM_TOTAL),
                        "away_team_total_line_1q": (Segment.FIRST_QUARTER, Market.AWAY_TEAM_TOTAL),
                        "home_team_total_line_1q": (Segment.FIRST_QUARTER, Market.HOME_TEAM_TOTAL),
                    }
                    line_selections = {
                        column: _segment_close_line(
                            record,
                            game_observations,
                            segment=segment,
                            market=market,
                            as_of_utc=feature_as_of,
                        )
                        for column, (segment, market) in line_specs.items()
                    }
                    line_values = {
                        column: selection.line for column, selection in line_selections.items()
                    }

                    # Label formulation.
                    # nflverse `spread_line` is the expected HOME MARGIN (positive = home
                    # favoured). `_binary_cover` expects the HOME HANDICAP (sportsbook sign:
                    # negative = home favoured), so the schedule line is negated explicitly.
                    home_spread_handicap = (
                        -record.spread_line if record.spread_line is not None else None
                    )
                    home_win_fg = _binary_home_win(record.home_score, record.away_score)
                    home_cover_fg = _binary_cover(
                        record.home_score,
                        record.away_score,
                        home_spread_handicap,
                    )
                    over_fg = _binary_over(record.home_score, record.away_score, record.total_line)

                    home_win_1h = _binary_home_win(home_score_1h, away_score_1h)
                    home_cover_1h = _binary_cover(
                        home_score_1h,
                        away_score_1h,
                        line_values["spread_line_1h"],
                    )
                    over_1h = _binary_over(
                        home_score_1h,
                        away_score_1h,
                        line_values["total_line_1h"],
                    )

                    home_win_1q = _binary_home_win(home_score_1q, away_score_1q)
                    home_cover_1q = _binary_cover(
                        home_score_1q,
                        away_score_1q,
                        line_values["spread_line_1q"],
                    )
                    over_1q = _binary_over(
                        home_score_1q,
                        away_score_1q,
                        line_values["total_line_1q"],
                    )

                    row_dict: dict[str, Any] = {
                        "game_id": record.game.game_id,
                        "season": record.game.season,
                        "week": record.game.week,
                        "kickoff_utc": record.game.scheduled_start_utc.isoformat(),
                        "feature_as_of_utc": feature_as_of.isoformat(),
                        "home_score": record.home_score,
                        "away_score": record.away_score,
                        "home_score_1h": home_score_1h,
                        "away_score_1h": away_score_1h,
                        "home_score_1q": home_score_1q,
                        "away_score_1q": away_score_1q,
                        "home_score_q2": home_score_q2,
                        "away_score_q2": away_score_q2,
                        "home_moneyline": record.home_moneyline,
                        "away_moneyline": record.away_moneyline,
                        "spread_line": record.spread_line,
                        "spread_line_convention": "nflverse_home_margin",
                        "home_spread_handicap": home_spread_handicap,
                        "total_line": record.total_line,
                        **line_values,
                        # Legacy FG labels retained for compatibility in tests and ad hoc calls.
                        "home_win": home_win_fg,
                        "home_cover": home_cover_fg,
                        "over": over_fg,
                        "home_win_fg": home_win_fg,
                        "home_cover_fg": home_cover_fg,
                        "over_fg": over_fg,
                        "home_win_1h": home_win_1h,
                        "home_cover_1h": home_cover_1h,
                        "over_1h": over_1h,
                        "home_win_1q": home_win_1q,
                        "home_cover_1q": home_cover_1q,
                        "over_1q": over_1q,
                        "home_ml_open_decimal": open_ml_decimal,
                        "home_ml_close_decimal": close_ml_decimal,
                        "home_ml_open_decimal_1h": open_ml_decimal_1h,
                        "home_ml_close_decimal_1h": close_ml_decimal_1h,
                        "home_ml_open_decimal_1q": open_ml_decimal_1q,
                        "home_ml_close_decimal_1q": close_ml_decimal_1q,
                        "is_neutral_site": record.is_neutral_site,
                        "source_timezone": record.source_timezone,
                        "referee": record.referee,
                        "home_qb_id": record.home_qb_id,
                        "away_qb_id": record.away_qb_id,
                        "home_qb_name": record.home_qb_name,
                        "away_qb_name": record.away_qb_name,
                        "home_coach": record.home_coach,
                        "away_coach": record.away_coach,
                        "home_h2h_win_pct_prior": _home_h2h_win_pct_prior(
                            record,
                            tuple(schedule_history),
                        ),
                        "home_h2h_games_prior": _h2h_games_prior(record, tuple(schedule_history)),
                        **_pbp_efficiency_count_columns(period_box),
                    }
                    import dataclasses

                    for k, v in dataclasses.asdict(features).items():
                        row_dict[k] = v
                    # nflverse schedule odds are historical close anchors only. Upcoming
                    # schedule rows have no timestamped quote provenance, so their values do
                    # not enter a live prediction when direct observations are unavailable.
                    has_historical_result = (
                        record.home_score is not None and record.away_score is not None
                    )
                    row_dict.update(
                        market_anchor_columns(
                            consensus_spread=line_values["market_spread_home_handicap"],
                            consensus_total=line_values["market_total"],
                            consensus_home_ml=features.consensus_home_ml,
                            consensus_away_ml=features.consensus_away_ml,
                            schedule_spread_line=(
                                record.spread_line if has_historical_result else None
                            ),
                            schedule_total_line=(
                            record.total_line if has_historical_result else None
                        ),
                            schedule_home_moneyline=(
                                record.home_moneyline if has_historical_result else None
                            ),
                            schedule_away_moneyline=(
                                record.away_moneyline if has_historical_result else None
                            ),
                        )
                    )
                    row_dict.update(
                        {
                            "market_home_prob_novig_1h": consensus_home_ml_1h,
                            "market_ml_source_1h": (
                                MARKET_ANCHOR_SOURCE_CONSENSUS
                                if consensus_home_ml_1h is not None
                                and consensus_away_ml_1h is not None
                                else None
                            ),
                            "market_home_prob_novig_1q": consensus_home_ml_1q,
                            "market_ml_source_1q": (
                                MARKET_ANCHOR_SOURCE_CONSENSUS
                                if consensus_home_ml_1q is not None
                                and consensus_away_ml_1q is not None
                                else None
                            ),
                        }
                    )
                    for column, selection in line_selections.items():
                        row_dict.update(
                            _line_selection_columns(
                                column,
                                selection,
                                # The unified FG total anchor already holds the authoritative
                                # direct-or-schedule source. Avoid replacing a schedule-close
                                # tag with None when no direct total quote exists.
                                include_source=column != "market_total",
                            )
                        )
                    week_rows.append((position, row_dict))
                    if use_checkpoint and checkpoint is not None:
                        checkpoint.put_row(record.game.game_id, row_dict)
                    del game_observations, observations_for_game
                # Keep schedule order so the frame (and its training hash) is unchanged.
                rows.extend(row for _, row in sorted(week_rows, key=lambda item: item[0]))
            if use_checkpoint and checkpoint is not None:
                checkpoint.flush()
                logger.info(
                    "Dataset season %d built: rows=%d checkpointed=%d elapsed_s=%.0f",
                    season,
                    sum(len(v) for v in records_by_week.values()),
                    checkpoint.row_count,
                    budget.elapsed_s() if budget is not None else -1.0,
                )
        except TrainDeferred:
            raise
        except Exception as e:
            _record_gap(season, "nflverse_schedule", e)

    logger.info("observation cache: hits=%d writes=%d", obs_cache.hits, obs_cache.writes)
    df = pd.DataFrame(rows)
    enriched = _attach_contextual_enrichment(df, tuple(all_injuries))
    enriched.attrs["source_gaps"] = source_gaps
    return enriched


def _attach_contextual_enrichment(
    frame: pd.DataFrame,
    injury_rows: tuple[InjuryReportRow, ...],
) -> pd.DataFrame:
    if frame.empty:
        return frame
    enriched = attach_situation(frame, injury_rows)
    enriched = attach_prior_margins(enriched)
    enriched = attach_context_diffs(enriched)
    enriched = attach_prior_segment_scoring(enriched)
    enriched = attach_prior_pbp_efficiency(enriched)
    return _attach_referee_qb_coach_context(enriched)


def _attach_referee_qb_coach_context(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach schedule-identity diagnostics without making them model eligible.

    The source has no field-level publication timestamps for assigned QB, coach, or
    referee values. Derived continuity/tendency columns are kept only for audit and
    future timestamped-source research; ``UNVERIFIED_SCHEDULE_IDENTITY_FEATURE_COLS``
    explicitly excludes them from every production learner.
    """
    needed = {"season", "week", "game_id", "home_team_id", "away_team_id"}
    if frame.empty or not needed.issubset(set(frame.columns)):
        return frame
    out = frame.copy()
    sort_cols = ["season", "week", "game_id"]
    if "kickoff_utc" in out.columns:
        sort_cols = ["season", "week", "kickoff_utc", "game_id"]
    ordered = list(out.sort_values(sort_cols).index)

    prev_qb: dict[str, str] = {}
    qb_starts: dict[tuple[str, str], int] = {}
    prev_coach: dict[str, str] = {}
    coach_starts: dict[tuple[str, str], int] = {}
    ref_games: dict[str, int] = {}
    ref_total_points: dict[str, float] = {}
    ref_home_margin: dict[str, float] = {}

    home_qb_change: dict[object, int | None] = {}
    away_qb_change: dict[object, int | None] = {}
    home_qb_starts_prior: dict[object, int | None] = {}
    away_qb_starts_prior: dict[object, int | None] = {}
    home_coach_change: dict[object, int | None] = {}
    away_coach_change: dict[object, int | None] = {}
    home_coach_starts_prior: dict[object, int | None] = {}
    away_coach_starts_prior: dict[object, int | None] = {}
    ref_games_prior: dict[object, int | None] = {}
    ref_total_points_mean_prior: dict[object, float | None] = {}
    ref_home_margin_mean_prior: dict[object, float | None] = {}

    def _clean_text(value: object) -> str | None:
        if value is None or pd.isna(value):
            return None
        return canonical_optional_text_token(value)

    def _prior_change(
        prev_by_team: dict[str, str],
        team_id: str,
        current: str | None,
    ) -> int | None:
        if current is None:
            return None
        prior = prev_by_team.get(team_id)
        return None if prior is None else int(prior != current)

    for idx in ordered:
        row = out.loc[idx]
        home_team = str(row["home_team_id"])
        away_team = str(row["away_team_id"])
        home_qb = _clean_text(row.get("home_qb_id"))
        away_qb = _clean_text(row.get("away_qb_id"))
        home_coach = _clean_text(row.get("home_coach"))
        away_coach = _clean_text(row.get("away_coach"))
        referee = _clean_text(row.get("referee"))

        home_qb_change[idx] = _prior_change(prev_qb, home_team, home_qb)
        away_qb_change[idx] = _prior_change(prev_qb, away_team, away_qb)
        home_qb_starts_prior[idx] = (
            qb_starts.get((home_team, home_qb), 0) if home_qb is not None else None
        )
        away_qb_starts_prior[idx] = (
            qb_starts.get((away_team, away_qb), 0) if away_qb is not None else None
        )

        home_coach_change[idx] = _prior_change(prev_coach, home_team, home_coach)
        away_coach_change[idx] = _prior_change(prev_coach, away_team, away_coach)
        home_coach_starts_prior[idx] = (
            coach_starts.get((home_team, home_coach), 0) if home_coach is not None else None
        )
        away_coach_starts_prior[idx] = (
            coach_starts.get((away_team, away_coach), 0) if away_coach is not None else None
        )

        ref_games_prior[idx] = ref_games.get(referee, 0) if referee is not None else None
        referee_game_count = ref_games.get(referee, 0) if referee is not None else 0
        ref_total_points_mean_prior[idx] = (
            ref_total_points.get(referee, 0.0) / referee_game_count
            if referee is not None and referee_game_count > 0
            else None
        )
        ref_home_margin_mean_prior[idx] = (
            ref_home_margin.get(referee, 0.0) / referee_game_count
            if referee is not None and referee_game_count > 0
            else None
        )

        if home_qb is not None:
            prev_qb[home_team] = home_qb
            qb_starts[(home_team, home_qb)] = qb_starts.get((home_team, home_qb), 0) + 1
        if away_qb is not None:
            prev_qb[away_team] = away_qb
            qb_starts[(away_team, away_qb)] = qb_starts.get((away_team, away_qb), 0) + 1
        if home_coach is not None:
            prev_coach[home_team] = home_coach
            coach_starts[(home_team, home_coach)] = coach_starts.get((home_team, home_coach), 0) + 1
        if away_coach is not None:
            prev_coach[away_team] = away_coach
            coach_starts[(away_team, away_coach)] = coach_starts.get((away_team, away_coach), 0) + 1
        if referee is not None:
            home_score = row.get("home_score")
            away_score = row.get("away_score")
            if pd.notna(home_score) and pd.notna(away_score):
                ref_games[referee] = ref_games.get(referee, 0) + 1
                ref_total_points[referee] = ref_total_points.get(referee, 0.0) + float(
                    home_score + away_score
                )
                ref_home_margin[referee] = ref_home_margin.get(referee, 0.0) + float(
                    home_score - away_score
                )

    out["home_qb_change_prior"] = [home_qb_change.get(idx) for idx in out.index]
    out["away_qb_change_prior"] = [away_qb_change.get(idx) for idx in out.index]
    out["home_qb_starts_prior"] = [home_qb_starts_prior.get(idx) for idx in out.index]
    out["away_qb_starts_prior"] = [away_qb_starts_prior.get(idx) for idx in out.index]
    out["home_coach_change_prior"] = [home_coach_change.get(idx) for idx in out.index]
    out["away_coach_change_prior"] = [away_coach_change.get(idx) for idx in out.index]
    out["home_coach_starts_prior"] = [home_coach_starts_prior.get(idx) for idx in out.index]
    out["away_coach_starts_prior"] = [away_coach_starts_prior.get(idx) for idx in out.index]
    out["ref_games_prior"] = [ref_games_prior.get(idx) for idx in out.index]
    out["ref_total_points_mean_prior"] = [ref_total_points_mean_prior.get(idx) for idx in out.index]
    out["ref_home_margin_mean_prior"] = [ref_home_margin_mean_prior.get(idx) for idx in out.index]
    return out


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
        if (candidate.game.home_team_id == home_team_id and candidate_home_won) or (
            candidate.game.away_team_id == home_team_id and not candidate_home_won
        ):
            wins += 1
    return wins / len(prior)


def _h2h_games_prior(record: Any, records: tuple[Any, ...]) -> int:
    return len(_prior_h2h_records(record, records))


def _home_moneyline_open_close_decimal(
    record: Any,
    observations: tuple[Any, ...],
    *,
    segment: Segment = Segment.FULL_GAME,
    as_of_utc: datetime,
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
        if obs.segment is not segment or obs.market is not Market.MONEYLINE:
            continue
        if not is_pre_event_available(obs, as_of_utc=as_of_utc, kickoff_utc=kickoff):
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


def _segment_moneyline_consensus(
    record: Any,
    observations: tuple[OddsObservation, ...],
    *,
    segment: Segment,
    as_of_utc: datetime,
) -> tuple[float | None, float | None]:
    """Return direct, point-in-time-safe two-sided moneyline consensus for ``segment``."""
    kickoff = record.game.scheduled_start_utc
    available = tuple(
        observation
        for observation in observations
        if observation.game_id == record.game.game_id
        and is_pre_event_available(
            observation,
            as_of_utc=as_of_utc,
            kickoff_utc=kickoff,
        )
    )
    return consensus_moneyline_probabilities(
        available,
        record.game.home_team_id,
        record.game.away_team_id,
        segment=segment,
    )


@dataclass(frozen=True, slots=True)
class SegmentLineSelection:
    """A direct consensus line and immutable observations that produced it."""

    line: float | None
    source: str | None
    bookmaker_keys: tuple[str, ...]
    observation_ids: tuple[str, ...]
    provider_timestamp_utc: str | None
    ingested_at_utc: str | None


def _line_selection_columns(
    column: str,
    selection: SegmentLineSelection,
    *,
    include_source: bool = True,
) -> dict[str, object]:
    """Serialize direct-line provenance beside its numeric model-frame column."""
    result: dict[str, object] = {
        f"{column}_bookmakers": list(selection.bookmaker_keys),
        f"{column}_observation_ids": list(selection.observation_ids),
        f"{column}_provider_timestamp_utc": selection.provider_timestamp_utc,
        f"{column}_ingested_at_utc": selection.ingested_at_utc,
    }
    if include_source:
        result[f"{column}_source"] = selection.source
    return result


def _segment_close_line(
    record: Any,
    observations: tuple[OddsObservation, ...],
    *,
    segment: Segment,
    market: Market,
    as_of_utc: datetime,
) -> SegmentLineSelection:
    """Latest direct, pre-kickoff consensus line for a segment market.

    Spread lines are taken from HOME-side quotes only (home handicap, sportsbook sign),
    so home and away lines are never mixed. Totals use over/under quotes, which share
    the same line. The returned provenance describes the exact immutable observations
    contributing to the median; it is intentionally absent when no qualifying quote
    exists rather than filled from an untimestamped schedule field.
    """
    kickoff = record.game.scheduled_start_utc
    latest_ts: datetime | None = None
    latest_observations: list[OddsObservation] = []
    for obs in observations:
        if obs.game_id != record.game.game_id:
            continue
        if obs.segment is not segment or obs.market is not market:
            continue
        if obs.line is None or not is_pre_event_available(
            obs, as_of_utc=as_of_utc, kickoff_utc=kickoff
        ):
            continue
        side = classify_quote_side(
            obs,
            home_team_id=record.game.home_team_id,
            away_team_id=record.game.away_team_id,
        )
        if market is Market.SPREAD and side != "home":
            continue
        if market in {
            Market.TOTAL,
            Market.AWAY_TEAM_TOTAL,
            Market.HOME_TEAM_TOTAL,
        } and side not in {"over", "under"}:
            continue
        ts = obs.provider_timestamp_utc
        if latest_ts is None or ts > latest_ts:
            latest_ts = ts
            latest_observations = [obs]
        elif ts == latest_ts:
            latest_observations.append(obs)
    if not latest_observations or latest_ts is None:
        return SegmentLineSelection(None, None, (), (), None, None)
    latest_lines = sorted(float(obs.line) for obs in latest_observations if obs.line is not None)
    latest_lines.sort()
    middle = len(latest_lines) // 2
    if len(latest_lines) % 2 == 1:
        line = latest_lines[middle]
    else:
        line = 0.5 * (latest_lines[middle - 1] + latest_lines[middle])
    ingested_at = max(observation.ingested_at_utc for observation in latest_observations)
    return SegmentLineSelection(
        line=line,
        source=MARKET_ANCHOR_SOURCE_CONSENSUS,
        bookmaker_keys=tuple(
            sorted({observation.bookmaker for observation in latest_observations})
        ),
        observation_ids=tuple(
            sorted(observation.observation_id for observation in latest_observations)
        ),
        provider_timestamp_utc=latest_ts.isoformat(),
        ingested_at_utc=ingested_at.isoformat(),
    )


def _resolve_period_box(
    record: Any,
    by_provider_id: dict[str, PeriodBoxScore],
    by_key: dict[tuple[int, int, str, str], PeriodBoxScore],
) -> PeriodBoxScore | None:
    provider_event_id = record.provider_mapping.provider_event_id
    if provider_event_id in by_provider_id:
        return by_provider_id[provider_event_id]
    key = (
        record.game.season,
        record.game.week,
        record.game.home_team_id,
        record.game.away_team_id,
    )
    return by_key.get(key)


def _pbp_efficiency_count_columns(period_box: PeriodBoxScore | None) -> dict[str, int | None]:
    """Serialize raw completed-game PBP counts for the rolling feature transform.

    A missing PBP game remains missing for every count. It is never filled from a
    schedule score or an opponent value, so the downstream rate transformer can retain
    missingness as source-quality information.
    """
    fields = (
        "home_red_zone_opportunities",
        "away_red_zone_opportunities",
        "home_red_zone_touchdowns",
        "away_red_zone_touchdowns",
        "home_third_down_attempts",
        "away_third_down_attempts",
        "home_third_down_conversions",
        "away_third_down_conversions",
        "home_fourth_down_attempts",
        "away_fourth_down_attempts",
        "home_fourth_down_conversions",
        "away_fourth_down_conversions",
    )
    return {
        field: getattr(period_box, field) if period_box is not None else None for field in fields
    }


@dataclass(frozen=True, slots=True)
class FoldSkip:
    fold_id: str
    reason: str


MIN_TRAIN_ROWS = 10


def walk_forward_train_predict(
    df: pd.DataFrame,
    target: str,
    *,
    fold_skips: list[FoldSkip] | None = None,
    learner: str = CURATED_RIDGE,
) -> list[dict[str, Any]]:
    """Walk-forward predictions for ``target``.

    Every fold that produces no predictions is recorded in ``fold_skips`` (when provided)
    with an explicit reason. The ``core_context_ridge`` and ``pbp_augmented_ridge``
    bake-off routes add approved schedule context, then PBP rates, to the curated
    moneyline inputs. Unexpected exceptions propagate; nothing is swallowed.
    """
    if learner not in {CURATED_RIDGE, CORE_CONTEXT_RIDGE, PBP_AUGMENTED_RIDGE}:
        raise KeyError(f"unknown classification learner {learner!r}")
    if learner != CURATED_RIDGE and not target.startswith("home_win"):
        raise ValueError(f"{learner} is only defined for moneyline classification")
    skips = fold_skips if fold_skips is not None else []
    if df.empty:
        skips.append(FoldSkip("*", "dataset is empty"))
        return []

    if target not in df.columns:
        raise KeyError(f"target column {target!r} is not present in the dataset")

    feature_cols = _available_feature_columns(df)
    if target.startswith("home_win"):
        market_anchor_column = moneyline_market_anchor_column(target)
        allowed = {
            market_anchor_column,
            "home_off_epa_roll_3",
            "away_off_epa_roll_3",
            "home_def_epa_roll_3",
            "away_def_epa_roll_3",
            "home_qb_out_prior",
            "away_qb_out_prior",
            "away_travel_miles",
            "home_travel_miles",
            "away_tz_shift_hours",
            "temp",
            "wind",
            "home_skill_out_prior",
            "away_skill_out_prior",
        }
        if learner in {CORE_CONTEXT_RIDGE, PBP_AUGMENTED_RIDGE}:
            allowed.update(CORE_FEATURE_COLS)
        if learner == PBP_AUGMENTED_RIDGE:
            allowed.update(PBP_EFFICIENCY_FEATURE_COLS)
        feature_cols = [c for c in feature_cols if c in allowed]

    dropped_core = int(df[list(CORE_FEATURE_COLS)].isna().any(axis=1).sum())
    df = df.dropna(subset=list(CORE_FEATURE_COLS)).copy()
    if dropped_core:
        skips.append(FoldSkip("*", f"{dropped_core} rows dropped for missing core features"))

    if df.empty:
        skips.append(FoldSkip("*", "no rows remain after core-feature filter"))
        return []

    # Sort by season and week
    df = df.sort_values(["season", "week"])

    all_predictions = []

    # Get unique season/week combos
    windows = df[["season", "week"]].drop_duplicates()

    for _, window in windows.iterrows():
        s, w = window["season"], window["week"]
        fold_id = f"{s}_W{w}"

        # Train on strictly prior games
        train_mask = ((df["season"] < s) | ((df["season"] == s) & (df["week"] < w))) & df[
            target
        ].notna()
        test_mask = (df["season"] == s) & (df["week"] == w)

        train_df = df[train_mask]
        test_df = df[test_mask]

        if test_df.empty:
            skips.append(FoldSkip(fold_id, "no test rows"))
            continue
        if len(train_df) < MIN_TRAIN_ROWS:
            skips.append(
                FoldSkip(
                    fold_id,
                    f"insufficient labelled training rows: {len(train_df)} < {MIN_TRAIN_ROWS}",
                )
            )
            continue

        X_train, X_test, model_feature_cols = _prepare_feature_frames(
            train_df,
            test_df,
            feature_cols,
        )
        if not model_feature_cols:
            skips.append(
                FoldSkip(
                    fold_id,
                    "no eligible model inputs after point-in-time availability filtering",
                )
            )
            continue
        y_train = train_df[target]

        # Train base model
        if target.startswith("home_win"):
            base_model = LogisticRegression(random_state=42, max_iter=1000, C=1.0)
        else:
            base_model = LogisticRegression(random_state=42, max_iter=1000, C=0.25)
            calibrated = CalibratedClassifierCV(estimator=base_model, method="sigmoid", cv=3)

        # Need at least 2 classes in all folds
        if len(y_train.unique()) < 2:
            skips.append(FoldSkip(fold_id, "training labels contain a single class"))
            continue

        try:
            if target.startswith("home_win"):
                base_model.fit(X_train, y_train)
                p_calibrated = base_model.predict_proba(X_test)[:, 1]
                p_raw = p_calibrated
            else:
                calibrated.fit(X_train, y_train)
                p_calibrated = calibrated.predict_proba(X_test)[:, 1]
                p_raw = (
                    calibrated.calibrated_classifiers_[0]
                    .estimator.fit(X_train, y_train)
                    .predict_proba(X_test)[:, 1]
                )

            for i, (_, row) in enumerate(test_df.iterrows()):
                market_prob: float | None = None
                market_anchor_source: str | None = None
                probability_unavailable_reason: str | None = None
                if target.startswith("home_win"):
                    market_anchor_column = moneyline_market_anchor_column(target)
                    market_anchor_source_column = moneyline_market_anchor_source_column(target)
                    v = row.get(market_anchor_column)
                    if pd.notna(v):
                        market_prob = float(v)
                        source_value = row.get(market_anchor_source_column)
                        market_anchor_source = (
                            str(source_value) if isinstance(source_value, str) else None
                        )
                    # No full-game proxy or fabricated 50/50 market baseline is allowed
                    # for a missing segment quote. Never emit a fake calibrated win
                    # probability (e.g. ~1.0 from a missing-market ridge path).
                    if market_prob is not None:
                        p_calib = (
                            MONEYLINE_MODEL_WEIGHT * p_calibrated[i]
                            + MONEYLINE_MARKET_WEIGHT * market_prob
                        )
                    else:
                        p_calib = None
                        probability_unavailable_reason = (
                            f"missing {market_anchor_column}; "
                            "calibrated probability unavailable"
                        )
                else:
                    p_calib = p_calibrated[i]

                pred_dict = {
                    "game_id": row["game_id"],
                    "target": target,
                    "p_raw": (
                        None
                        if probability_unavailable_reason is not None
                        else float(p_raw[i])
                    ),
                    "p_calibrated": (
                        None if p_calib is None else float(p_calib)
                    ),
                    "side": (
                        None
                        if p_calib is None
                        else ("home" if p_calib > 0.5 else "away")
                    ),
                    "fold_id": f"{s}_W{w}",
                    "actual": int(row[target]) if pd.notna(row[target]) else None,
                    "train_positive_rate": float(y_train.mean()),
                    "train_row_count": len(train_df),
                    "market_home_prob_novig": (
                        market_prob if target.startswith("home_win") else None
                    ),
                    "market_anchor_column": (
                        moneyline_market_anchor_column(target)
                        if target.startswith("home_win")
                        else None
                    ),
                    "market_anchor_source": market_anchor_source,
                    "probability_unavailable_reason": probability_unavailable_reason,
                    "model_feature_family": (
                        PBP_AUGMENTED_MODEL_FEATURE_FAMILY
                        if learner == PBP_AUGMENTED_RIDGE
                        else (
                            CORE_CONTEXT_MODEL_FEATURE_FAMILY
                            if learner == CORE_CONTEXT_RIDGE
                            else MODEL_FEATURE_FAMILY
                        )
                    ),
                    "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
                    "model_learner": learner,
                    "model_feature_count": len(model_feature_cols),
                    "model_feature_columns": model_feature_cols,
                }

                # CLV logic
                period = _target_period_suffix(target)
                if target.startswith("home_win"):
                    open_column = (
                        "home_ml_open_decimal"
                        if period == "fg"
                        else f"home_ml_open_decimal_{period}"
                    )
                    close_column = (
                        "home_ml_close_decimal"
                        if period == "fg"
                        else f"home_ml_close_decimal_{period}"
                    )
                    open_decimal = (
                        float(row[open_column]) if pd.notna(row.get(open_column)) else None
                    )
                    close_decimal = (
                        float(row[close_column]) if pd.notna(row.get(close_column)) else None
                    )
                    pred_dict["line_used"] = open_decimal
                    pred_dict["close_line"] = close_decimal
                    pred_dict["clv"] = None
                    pred_dict["clv_unavailable_reason"] = (
                        "signed CLV requires two same-book, two-sided no-vig prints; "
                        "cross-book averaged home prices are retained only as diagnostics"
                    )
                elif target.startswith("home_cover"):
                    close_column = (
                        "market_spread_home_handicap"
                        if period == "fg"
                        else f"spread_line_{period}"
                    )
                    close_line = (
                        float(row[close_column]) if pd.notna(row.get(close_column)) else None
                    )
                    pred_dict["close_line"] = close_line
                    pred_dict["line_used"] = close_line
                    pred_dict["line_convention"] = "home_handicap"
                    pred_dict["clv"] = None
                    pred_dict["clv_unavailable_reason"] = (
                        f"missing {close_column}"
                        if close_line is None
                        else "no pre-close quotes; schedule close only"
                    )
                elif target.startswith("over"):
                    close_column = "market_total" if period == "fg" else f"total_line_{period}"
                    close_line = (
                        float(row[close_column]) if pd.notna(row.get(close_column)) else None
                    )
                    pred_dict["close_line"] = close_line
                    pred_dict["line_used"] = close_line
                    pred_dict["line_convention"] = "total"
                    pred_dict["clv"] = None
                    pred_dict["clv_unavailable_reason"] = (
                        f"missing {close_column}"
                        if close_line is None
                        else "no pre-close quotes; schedule close only"
                    )
                all_predictions.append(pred_dict)
        except ValueError as e:
            # Estimator-level ValueErrors (e.g. too few samples per calibration fold)
            # are recorded explicitly; anything else propagates.
            skips.append(FoldSkip(fold_id, f"estimator error: {e}"))
            logger.warning("Fold %s skipped: %s", fold_id, e)
            continue

    return all_predictions


def _target_period_suffix(target: str) -> str:
    if target.endswith("_1h"):
        return "1h"
    if target.endswith("_1q"):
        return "1q"
    return "fg"


# --- Regression-backed spread/total targets -------------------------------------------
#
# Segment spread/total cells cannot be labelled as binary "cover at the close" for history
# because no historical 1H/1Q sportsbook lines exist in the store and lines are never
# fabricated. Instead the *continuous* outcome (home margin or total points) is regressed,
# and probabilities are derived at whatever line is actually quoted.


@dataclass(frozen=True, slots=True)
class RegressionTargetSpec:
    kind: str
    home_score_column: str
    away_score_column: str
    line_column: str


REGRESSION_TARGETS: dict[str, RegressionTargetSpec] = {
    "home_cover": RegressionTargetSpec(
        "spread", "home_score", "away_score", "market_spread_home_handicap"
    ),
    "over": RegressionTargetSpec("total", "home_score", "away_score", "market_total"),
    "away_team_total": RegressionTargetSpec(
        "away_team_total", "home_score", "away_score", "away_team_total_line_fg"
    ),
    "home_team_total": RegressionTargetSpec(
        "home_team_total", "home_score", "away_score", "home_team_total_line_fg"
    ),
    "home_cover_1h": RegressionTargetSpec(
        "spread", "home_score_1h", "away_score_1h", "spread_line_1h"
    ),
    "over_1h": RegressionTargetSpec("total", "home_score_1h", "away_score_1h", "total_line_1h"),
    "away_team_total_1h": RegressionTargetSpec(
        "away_team_total", "home_score_1h", "away_score_1h", "away_team_total_line_1h"
    ),
    "home_team_total_1h": RegressionTargetSpec(
        "home_team_total", "home_score_1h", "away_score_1h", "home_team_total_line_1h"
    ),
    "home_cover_1q": RegressionTargetSpec(
        "spread", "home_score_1q", "away_score_1q", "spread_line_1q"
    ),
    "over_1q": RegressionTargetSpec("total", "home_score_1q", "away_score_1q", "total_line_1q"),
    "away_team_total_1q": RegressionTargetSpec(
        "away_team_total", "home_score_1q", "away_score_1q", "away_team_total_line_1q"
    ),
    "home_team_total_1q": RegressionTargetSpec(
        "home_team_total", "home_score_1q", "away_score_1q", "home_team_total_line_1q"
    ),
}
REGRESSION_MODEL_FAMILY = "ridgecv_market_anchor_v2_pit"
PBP_AUGMENTED_REGRESSION_MODEL_FAMILY = "ridgecv_market_anchor_v2_pbp_candidate_pit"
REGRESSION_PROBABILITY_METHOD = "normal_residual_continuity"
MIN_REGRESSION_TRAIN_ROWS = 30
REGRESSION_ALPHA_GRID: tuple[float, ...] = tuple(10.0 ** (k / 5.0) for k in range(26))
REGRESSION_FEATURE_COLS: tuple[str, ...] = (
    *CORE_FEATURE_COLS,
    "market_spread_home_handicap",
    "market_total",
    "market_home_prob_novig",
    "home_off_epa_roll_3",
    "away_off_epa_roll_3",
    "home_def_epa_roll_3",
    "away_def_epa_roll_3",
    "home_qb_out_prior",
    "away_qb_out_prior",
    "away_travel_miles",
    "home_travel_miles",
    "away_tz_shift_hours",
    "temp",
    "wind",
    "home_skill_out_prior",
    "away_skill_out_prior",
)
PBP_AUGMENTED_REGRESSION_FEATURE_COLS: tuple[str, ...] = (
    *REGRESSION_FEATURE_COLS,
    *PBP_EFFICIENCY_FEATURE_COLS,
)
CROSS_SEASON_EPA_FEATURE_COLS: tuple[str, ...] = (
    "home_off_epa_cross",
    "away_off_epa_cross",
    "home_def_epa_cross",
    "away_def_epa_cross",
)
CROSS_SEASON_REGRESSION_FEATURE_COLS: tuple[str, ...] = (
    *REGRESSION_FEATURE_COLS,
    *CROSS_SEASON_EPA_FEATURE_COLS,
)


def regression_outcome(df: pd.DataFrame, target: str) -> pd.Series:
    spec = REGRESSION_TARGETS[target]
    for column in (spec.home_score_column, spec.away_score_column):
        if column not in df.columns:
            raise KeyError(f"score column {column!r} required by {target!r} is not present")
    home = pd.to_numeric(df[spec.home_score_column], errors="coerce")
    away = pd.to_numeric(df[spec.away_score_column], errors="coerce")
    if spec.kind == "spread":
        return home - away
    if spec.kind == "total":
        return home + away
    if spec.kind == "home_team_total":
        return home.astype(float)
    if spec.kind == "away_team_total":
        return away.astype(float)
    raise ValueError(f"unsupported regression kind: {spec.kind}")


def _probability_at_line(kind: str, mu: float, sigma: float, line: float) -> tuple[float, float]:
    if kind == "spread":
        outcome = cover_probability(mu, sigma, line)
    else:
        outcome = over_probability(mu, sigma, line)
    return outcome.p_primary, outcome.p_push


def _line_provenance_for_row(row: pd.Series, line_column: str) -> dict[str, object]:
    """Return auditable provenance for the market line used to price one prediction.

    Direct segment lines preserve their selected raw observations. Full-game schedule
    fallbacks are explicitly marked as ``schedule_close`` and retain no invented book
    or timestamp metadata.
    """
    source = row.get(f"{line_column}_source")
    if not isinstance(source, str):
        if line_column in {"home_spread_handicap", "market_spread_home_handicap"}:
            source = row.get("market_spread_source")
        elif line_column in {"total_line", "market_total"}:
            source = row.get("market_total_source")
    bookmakers = row.get(f"{line_column}_bookmakers")
    observation_ids = row.get(f"{line_column}_observation_ids")
    provider_timestamp = row.get(f"{line_column}_provider_timestamp_utc")
    ingested_at = row.get(f"{line_column}_ingested_at_utc")
    normalized_source = source if isinstance(source, str) else None
    normalized_bookmakers = (
        list(bookmakers) if isinstance(bookmakers, (list, tuple)) else []
    )
    normalized_observation_ids = (
        list(observation_ids) if isinstance(observation_ids, (list, tuple)) else []
    )
    return {
        "line_source": normalized_source,
        "line_bookmakers": normalized_bookmakers,
        "line_observation_ids": normalized_observation_ids,
        "line_provider_timestamp_utc": (
            provider_timestamp if isinstance(provider_timestamp, str) else None
        ),
        "line_ingested_at_utc": ingested_at if isinstance(ingested_at, str) else None,
        "line_provenance_complete": bool(
            normalized_source == MARKET_ANCHOR_SOURCE_CONSENSUS
            and normalized_bookmakers
            and normalized_observation_ids
            and isinstance(provider_timestamp, str)
            and isinstance(ingested_at, str)
        ),
    }



def calibrate_unanchored_regression_mu(
    mu: float,
    *,
    train_mean: float,
    kind: str,
) -> float:
    """Shrink unanchored continuous preds toward the training mean.

    When market lines are missing, ridge features (EPA/travel/weather) can push
    margins far from the historical mean (e.g. +7.5 vs ~+2) while totals sit on
    the low training mean (~47 vs a 54.5 MNF number). Without using market
    inputs, pull toward ``train_mean`` so published point estimates stay sane.
    """
    # Spread over-scales harder when unanchored; totals get a milder pull.
    shrink_to_mean = 0.70 if kind == "spread" else 0.40
    return float(train_mean + (1.0 - shrink_to_mean) * (mu - train_mean))


def walk_forward_regress_predict(
    df: pd.DataFrame,
    target: str,
    *,
    fold_skips: list[FoldSkip] | None = None,
    learner: str = CURATED_RIDGE,
) -> list[dict[str, Any]]:
    """Walk-forward regression on the continuous outcome behind ``target``.

    Each prediction carries ``mu`` and ``sigma`` (train residual standard deviation) so a
    probability can be derived at the market's actual line. When the dataset row already
    has a consensus line (``spread_line_<period>``/``total_line_<period>``), ``p_calibrated``
    and ``line_used`` are filled at that line; otherwise both are ``None`` with an explicit
    ``line_unavailable_reason``.

    ``learner`` selects the estimator (see ``gbsv_nfl.models.learners``). The default
    ``curated_ridge`` is the production RidgeCV on ``REGRESSION_FEATURE_COLS``; the
    full-feature learners consume every available rich column and exist for bake-offs.
    """
    if target not in REGRESSION_TARGETS:
        raise KeyError(f"{target!r} is not a regression target: {sorted(REGRESSION_TARGETS)}")
    if learner not in REGRESSION_LEARNERS:
        raise KeyError(f"unknown learner {learner!r}; known: {REGRESSION_LEARNERS}")
    skips = fold_skips if fold_skips is not None else []
    if df.empty:
        skips.append(FoldSkip("*", "dataset is empty"))
        return []

    spec = REGRESSION_TARGETS[target]
    kind = spec.kind
    line_column = spec.line_column
    if kind == "spread":
        line_convention = "home_handicap"
    elif kind == "total":
        line_convention = "total"
    else:
        line_convention = "team_total"

    df = df.copy()
    df["_outcome"] = regression_outcome(df, target)

    if learner in FULL_FEATURE_LEARNERS:
        feature_cols = _available_feature_columns(df)
    elif learner in PBP_AUGMENTED_FEATURE_LEARNERS:
        feature_cols = [column for column in PBP_AUGMENTED_REGRESSION_FEATURE_COLS if column in df]
    elif learner in CROSS_SEASON_FEATURE_LEARNERS:
        feature_cols = [column for column in CROSS_SEASON_REGRESSION_FEATURE_COLS if column in df]
    else:
        feature_cols = [column for column in REGRESSION_FEATURE_COLS if column in df]
    if line_column in df.columns and line_column not in feature_cols:
        feature_cols.append(line_column)
    anchor_cols = tuple(
        c
        for c in (
            "market_spread_home_handicap",
            "market_total",
            "market_home_prob_novig",
            line_column,
        )
        if c in feature_cols
    )

    dropped_core = int(df[list(CORE_FEATURE_COLS)].isna().any(axis=1).sum())
    df = df.dropna(subset=list(CORE_FEATURE_COLS)).copy()
    if dropped_core:
        skips.append(FoldSkip("*", f"{dropped_core} rows dropped for missing core features"))
    if df.empty:
        skips.append(FoldSkip("*", "no rows remain after core-feature filter"))
        return []

    df = df.sort_values(["season", "week"])
    predictions: list[dict[str, Any]] = []
    for _, window in df[["season", "week"]].drop_duplicates().iterrows():
        s, w = window["season"], window["week"]
        fold_id = f"{s}_W{w}"
        train_mask = ((df["season"] < s) | ((df["season"] == s) & (df["week"] < w))) & df[
            "_outcome"
        ].notna()
        test_mask = (df["season"] == s) & (df["week"] == w)
        train_df = df[train_mask]
        test_df = df[test_mask]
        if test_df.empty:
            skips.append(FoldSkip(fold_id, "no test rows"))
            continue
        if len(train_df) < MIN_REGRESSION_TRAIN_ROWS:
            skips.append(
                FoldSkip(
                    fold_id,
                    "insufficient outcome-labelled training rows: "
                    f"{len(train_df)} < {MIN_REGRESSION_TRAIN_ROWS}",
                )
            )
            continue

        X_train, X_test, model_feature_cols = _prepare_feature_frames(
            train_df, test_df, feature_cols
        )
        y_train = train_df["_outcome"].astype(float)
        weeks_ago = (s - train_df["season"]) * 18 + (w - train_df["week"])
        sample_weight = (0.85 ** weeks_ago).values

        fitted = fit_regressor(
            learner,
            X_train,
            y_train,
            X_test,
            sample_weight=sample_weight,
            always_keep=anchor_cols,
        )
        sigma = fitted.sigma
        ridge_alpha = fitted.details.get("ridge_alpha")
        if not math.isfinite(sigma) or sigma <= MIN_SIGMA:
            skips.append(FoldSkip(fold_id, "degenerate residual variance"))
            continue
        train_mean = float(y_train.mean())
        mu_values = fitted.mu_test
        model_feature_cols = list(fitted.selected_columns)

        for i, (_, row) in enumerate(test_df.iterrows()):
            mu = float(mu_values[i])
            line_value = row.get(line_column)
            line = float(line_value) if pd.notna(line_value) else None
            mu_raw = mu
            if line is None:
                mu = calibrate_unanchored_regression_mu(
                    mu, train_mean=train_mean, kind=kind
                )
            outcome_actual = row["_outcome"]
            actual = row.get(target)
            pred: dict[str, Any] = {
                "game_id": row["game_id"],
                "target": target,
                "fold_id": fold_id,
                "model_kind": "regression",
                "regression_kind": kind,
                "mu": mu,
                "mu_raw": mu_raw,
                "mu_calibrated_unanchored": line is None and mu != mu_raw,
                "sigma": sigma,
                "ridge_alpha": ridge_alpha,
                "train_outcome_mean": train_mean,
                "train_row_count": len(train_df),
                "outcome_actual": (float(outcome_actual) if pd.notna(outcome_actual) else None),
                "actual": int(actual) if pd.notna(actual) else None,
                "model_probability_method": REGRESSION_PROBABILITY_METHOD,
                "model_feature_family": (
                    PBP_AUGMENTED_REGRESSION_MODEL_FAMILY
                    if learner == PBP_AUGMENTED_RIDGE
                    else REGRESSION_MODEL_FAMILY
                ),
                "model_input_policy_version": MODEL_INPUT_POLICY_VERSION,
                "model_learner": learner,
                "model_feature_count": len(model_feature_cols),
                "model_feature_columns": model_feature_cols,
                "line_convention": line_convention,
                "close_line": line,
                "line_used": line,
                "clv": None,
                "clv_unavailable_reason": (
                    f"missing {line_column}"
                    if line is None
                    else "no pre-close quotes; consensus close only"
                ),
                **_line_provenance_for_row(row, line_column),
            }
            if line is None:
                pred["p_raw"] = None
                pred["p_calibrated"] = None
                pred["p_push"] = None
                pred["side"] = None
                pred["line_unavailable_reason"] = (
                    f"no {line_column} in dataset; price at the quoted line downstream"
                )
            else:
                p_primary, p_push = _probability_at_line(kind, mu, sigma, line)
                pred["p_raw"] = p_primary
                pred["p_calibrated"] = p_primary
                pred["p_push"] = p_push
                if kind == "spread":
                    pred["side"] = "home" if p_primary > 0.5 else "away"
                else:
                    pred["side"] = "over" if p_primary > 0.5 else "under"
            predictions.append(pred)

    return predictions


REGRESSION_STUB_QUALITY = "walk_forward_ridgecv_stub"
REGRESSION_CANDIDATE_QUALITY = "candidate_v2_ridgecv_market_anchor"


def promote_regression_quality(
    predictions: list[dict[str, Any]],
    *,
    min_prediction_rows: int = 200,
    min_outcome_rows: int = 100,
    min_skill_vs_mean: float = 0.0,
    coverage_1sigma_bounds: tuple[float, float] = (0.55, 0.80),
) -> tuple[str, tuple[str, ...]]:
    """Promote a regression target only with out-of-sample skill and sane dispersion.

    - RMSE must beat predicting the training mean (``skill`` = 1 - RMSE_model/RMSE_mean).
    - The share of outcomes within +/- one sigma must be plausible for a normal residual
      model (nominal 0.683); far outside the bounds means sigma is mis-stated and derived
      probabilities would be wrong.
    """
    blockers: list[str] = []
    if len(predictions) < min_prediction_rows:
        blockers.append(f"insufficient prediction rows: {len(predictions)} < {min_prediction_rows}")
    scored = [
        row
        for row in predictions
        if isinstance(row.get("outcome_actual"), (int, float))
        and isinstance(row.get("mu"), (int, float))
        and isinstance(row.get("sigma"), (int, float))
        and isinstance(row.get("train_outcome_mean"), (int, float))
    ]
    if len(scored) < min_outcome_rows:
        blockers.append(f"insufficient outcome rows: {len(scored)} < {min_outcome_rows}")
    if blockers:
        return REGRESSION_STUB_QUALITY, tuple(blockers)

    sq_model = [(float(r["outcome_actual"]) - float(r["mu"])) ** 2 for r in scored]
    sq_mean = [(float(r["outcome_actual"]) - float(r["train_outcome_mean"])) ** 2 for r in scored]
    rmse_model = math.sqrt(sum(sq_model) / len(sq_model))
    rmse_mean = math.sqrt(sum(sq_mean) / len(sq_mean))
    mse_gains = [baseline - model for baseline, model in zip(sq_mean, sq_model, strict=True)]
    mean_gain = sum(mse_gains) / len(mse_gains)
    gain_variance = sum((value - mean_gain) ** 2 for value in mse_gains) / max(
        len(mse_gains) - 1, 1
    )
    gain_standard_error = math.sqrt(gain_variance / len(mse_gains))
    gain_lower_95 = mean_gain - 1.96 * gain_standard_error
    if gain_lower_95 <= 0.0:
        blockers.append(
            "paired MSE improvement is not positive at 95% confidence: "
            f"mean_gain={mean_gain:.4f}, lower_95={gain_lower_95:.4f}"
        )
    if rmse_mean <= 0.0:
        blockers.append("baseline RMSE is zero; skill undefined")
    else:
        skill = 1.0 - rmse_model / rmse_mean
        if skill <= min_skill_vs_mean:
            blockers.append(
                f"no skill over training-mean baseline: skill={skill:.4f} "
                f"(rmse_model={rmse_model:.3f}, rmse_mean={rmse_mean:.3f})"
            )
    within = sum(
        1 for r in scored if abs(float(r["outcome_actual"]) - float(r["mu"])) <= float(r["sigma"])
    )
    coverage = within / len(scored)
    low, high = coverage_1sigma_bounds
    if not low <= coverage <= high:
        blockers.append(
            f"1-sigma coverage {coverage:.3f} outside [{low}, {high}]; sigma is mis-stated"
        )
    if blockers:
        return REGRESSION_STUB_QUALITY, tuple(blockers)
    return REGRESSION_CANDIDATE_QUALITY, ()


def _available_feature_columns(df: pd.DataFrame) -> list[str]:
    columns = [
        column for column in (*CORE_FEATURE_COLS, *RICH_OPTIONAL_FEATURE_COLS) if column in df
    ]
    unsafe = set(UNVERIFIED_SCHEDULE_IDENTITY_FEATURE_COLS)
    return [column for column in columns if column not in unsafe]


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
        fill_value = train_values.median() if train_values.notna().any() else float("nan")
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
    del data_dir, target, through_season
    raise RuntimeError(
        "standalone training is disabled; use `gbsv-nfl pipeline weekly-dry-run` "
        "to produce audited walk-forward artifacts"
    )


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
        "ml": ("home_win_fg", "home_win"),
        "spread": ("home_cover_fg", "home_cover"),
        "total": ("over_fg", "over"),
        "1h_ml": ("home_win_1h",),
        "1h_spread": ("home_cover_1h",),
        "1h_total": ("over_1h",),
        "1q_ml": ("home_win_1q",),
        "1q_spread": ("home_cover_1q",),
        "1q_total": ("over_1q",),
    }
    df = build_dataset(data_dir, season)
    candidate_columns = target_map[target]
    target_col = next((column for column in candidate_columns if column in df.columns), None)
    if target_col is None:
        missing_target_metrics: dict[str, float | int | str | None] = {
            "n": 0,
            "logloss": None,
            "brier": None,
            "clv_mean": None,
            "clv_median": None,
            "hit_rate": None,
            "calibration_error": None,
            "reason": f"missing target columns: {candidate_columns}",
        }
        with open(output_dir / f"metrics_{season}.json", "w") as f:
            json.dump(missing_target_metrics, f, indent=2)
        return missing_target_metrics

    if target_col in REGRESSION_TARGETS:
        predictions = walk_forward_regress_predict(df, target_col)
    elif target_col.endswith("_fg") and target_col[:-3] in REGRESSION_TARGETS:
        predictions = walk_forward_regress_predict(df, target_col[:-3])
    else:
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
        # Rows without a market anchor intentionally carry null calibrated
        # probabilities; score metrics only on finite priced rows.
        if "p_calibrated" in labeled_df.columns:
            priced_df = labeled_df[
                pd.to_numeric(labeled_df["p_calibrated"], errors="coerce").notna()
            ].copy()
        else:
            priced_df = labeled_df.iloc[0:0].copy()

        if priced_df.empty:
            metrics = {
                "n": len(predictions),
                "n_priced": 0,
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

        y_true = priced_df["actual"].astype(int)
        y_prob = priced_df["p_calibrated"].astype(float)

        hit_rate = skmetrics.accuracy_score(y_true, y_prob > 0.5)
        brier = skmetrics.brier_score_loss(y_true, y_prob)
        ll = skmetrics.log_loss(y_true, y_prob)

        clv_mean = preds_df["clv"].mean() if not preds_df["clv"].isnull().all() else None
        clv_median = preds_df["clv"].median() if not preds_df["clv"].isnull().all() else None

        metrics = {
            "n": len(predictions),
            "n_priced": len(priced_df),
            "logloss": float(ll),
            "brier": float(brier),
            "clv_mean": float(clv_mean) if clv_mean is not None else None,
            "clv_median": float(clv_median) if clv_median is not None else None,
            "hit_rate": float(hit_rate),
            "calibration_error": expected_calibration_error(y_true, y_prob),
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
