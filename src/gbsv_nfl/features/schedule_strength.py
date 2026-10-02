"""Prior-week scoring strength from completed nflverse games. Not EPA."""

from __future__ import annotations

import pandas as pd  # type: ignore[import-untyped]

MARGIN_FEATURE_COLS = ("home_margin_roll_5", "away_margin_roll_5")
PERIOD_FEATURE_COLS = (
    "home_period_pf_roll_5",
    "home_period_pa_roll_5",
    "away_period_pf_roll_5",
    "away_period_pa_roll_5",
    "home_h1_surplus_roll_5",
    "away_h1_surplus_roll_5",
)
DIFF_FEATURE_COLS = ("epa_net_diff_5", "cpoe_diff_5", "margin_diff_5")
MARGIN_WINDOW = 5
_TEAM_GAME_COLUMNS = {
    "season",
    "week",
    "home_score",
    "away_score",
    "home_team_id",
    "away_team_id",
}


def _chrono_key(season: int, week: int) -> int:
    return int(season) * 64 + int(week)


def _team_game_margins(frame: pd.DataFrame) -> pd.DataFrame:
    completed = frame.dropna(subset=["home_score", "away_score", "home_team_id", "away_team_id"])
    if completed.empty:
        return pd.DataFrame(
            columns=["team_id", "season", "week", "game_id", "margin", "chrono_key"]
        )

    home = pd.DataFrame(
        {
            "team_id": completed["home_team_id"],
            "season": completed["season"],
            "week": completed["week"],
            "game_id": completed["game_id"],
            "margin": completed["home_score"].astype(float) - completed["away_score"].astype(float),
        }
    )
    away = pd.DataFrame(
        {
            "team_id": completed["away_team_id"],
            "season": completed["season"],
            "week": completed["week"],
            "game_id": completed["game_id"],
            "margin": completed["away_score"].astype(float) - completed["home_score"].astype(float),
        }
    )
    long = pd.concat([home, away], ignore_index=True)
    long["chrono_key"] = [
        _chrono_key(season, week) for season, week in zip(long["season"], long["week"], strict=True)
    ]
    return long.sort_values(["team_id", "chrono_key", "game_id"]).reset_index(drop=True)


def rolling_margin_for_team(
    history: pd.DataFrame,
    team_id: str,
    season: int,
    week: int,
    *,
    window: int = MARGIN_WINDOW,
) -> float | None:
    """Mean scoring margin over the prior `window` completed games for `team_id`.

    Uses strictly earlier (season, week) only. Never includes the current game.
    Returns None when fewer than `window` prior games exist. Does not impute 0.
    """
    if history.empty:
        return None
    cutoff = _chrono_key(season, week)
    prior = history[(history["team_id"] == team_id) & (history["chrono_key"] < cutoff)]
    if len(prior) < window:
        return None
    recent = prior.tail(window)
    value = recent["margin"].mean()
    if pd.isna(value):
        return None
    return float(value)


def attach_prior_margins(frame: pd.DataFrame, *, window: int = MARGIN_WINDOW) -> pd.DataFrame:
    """Attach leakage-safe prior-week margin features.

    No-op if identity/score columns are missing.
    """
    if frame.empty or not _TEAM_GAME_COLUMNS.issubset(set(frame.columns)):
        return frame

    working = frame.copy()
    history = _team_game_margins(working)
    home_values: list[float | None] = []
    away_values: list[float | None] = []
    for row in working.itertuples(index=False):
        season = int(row.season)
        week = int(row.week)
        home_values.append(
            rolling_margin_for_team(history, str(row.home_team_id), season, week, window=window)
        )
        away_values.append(
            rolling_margin_for_team(history, str(row.away_team_id), season, week, window=window)
        )
    working["home_margin_roll_5"] = home_values
    working["away_margin_roll_5"] = away_values
    return working


def _team_period_profile(frame: pd.DataFrame) -> pd.DataFrame:
    needed = {
        "season",
        "week",
        "game_id",
        "home_score",
        "away_score",
        "fg_home_score",
        "fg_away_score",
        "home_team_id",
        "away_team_id",
    }
    if frame.empty or not needed.issubset(set(frame.columns)):
        return pd.DataFrame(
            columns=["team_id", "season", "week", "game_id", "pf", "pa", "surplus", "chrono_key"]
        )
    completed = frame.dropna(
        subset=[
            "home_score",
            "away_score",
            "fg_home_score",
            "fg_away_score",
            "home_team_id",
            "away_team_id",
        ]
    )
    if completed.empty:
        return pd.DataFrame(
            columns=["team_id", "season", "week", "game_id", "pf", "pa", "surplus", "chrono_key"]
        )
    home_1h = completed["home_score"].astype(float) - completed["away_score"].astype(float)
    home_fg = completed["fg_home_score"].astype(float) - completed["fg_away_score"].astype(float)
    away_1h = -home_1h
    away_fg = -home_fg
    home = pd.DataFrame(
        {
            "team_id": completed["home_team_id"],
            "season": completed["season"],
            "week": completed["week"],
            "game_id": completed["game_id"],
            "pf": completed["home_score"].astype(float),
            "pa": completed["away_score"].astype(float),
            "surplus": (2.0 * home_1h) - home_fg,
        }
    )
    away = pd.DataFrame(
        {
            "team_id": completed["away_team_id"],
            "season": completed["season"],
            "week": completed["week"],
            "game_id": completed["game_id"],
            "pf": completed["away_score"].astype(float),
            "pa": completed["home_score"].astype(float),
            "surplus": (2.0 * away_1h) - away_fg,
        }
    )
    long = pd.concat([home, away], ignore_index=True)
    long["chrono_key"] = [
        _chrono_key(season, week) for season, week in zip(long["season"], long["week"], strict=True)
    ]
    return long.sort_values(["team_id", "chrono_key", "game_id"]).reset_index(drop=True)


def _rolling_profile_value(
    history: pd.DataFrame,
    team_id: str,
    season: int,
    week: int,
    column: str,
    *,
    window: int,
) -> float | None:
    if history.empty:
        return None
    cutoff = _chrono_key(season, week)
    prior = history[(history["team_id"] == team_id) & (history["chrono_key"] < cutoff)]
    if len(prior) < window:
        return None
    value = prior.tail(window)[column].mean()
    if pd.isna(value):
        return None
    return float(value)


def attach_prior_period_profile(
    frame: pd.DataFrame, *, window: int = MARGIN_WINDOW
) -> pd.DataFrame:
    """Prior-game period points and H1 surplus. Current-game PBP stays a label."""
    if frame.empty or "segment" not in frame.columns:
        return frame
    segments = {str(value) for value in frame["segment"].dropna().unique()}
    if segments.isdisjoint({"1H", "1Q"}):
        return frame
    history = _team_period_profile(frame)
    working = frame.copy()
    home_pf: list[float | None] = []
    home_pa: list[float | None] = []
    away_pf: list[float | None] = []
    away_pa: list[float | None] = []
    home_surplus: list[float | None] = []
    away_surplus: list[float | None] = []
    if history.empty or "home_team_id" not in working.columns:
        working["home_period_pf_roll_5"] = None
        working["home_period_pa_roll_5"] = None
        working["away_period_pf_roll_5"] = None
        working["away_period_pa_roll_5"] = None
        working["home_h1_surplus_roll_5"] = None
        working["away_h1_surplus_roll_5"] = None
        return working
    for row in working.itertuples(index=False):
        season = int(row.season)
        week = int(row.week)
        home_id = str(row.home_team_id)
        away_id = str(row.away_team_id)
        home_pf.append(_rolling_profile_value(history, home_id, season, week, "pf", window=window))
        home_pa.append(_rolling_profile_value(history, home_id, season, week, "pa", window=window))
        away_pf.append(_rolling_profile_value(history, away_id, season, week, "pf", window=window))
        away_pa.append(_rolling_profile_value(history, away_id, season, week, "pa", window=window))
        home_surplus.append(
            _rolling_profile_value(history, home_id, season, week, "surplus", window=window)
        )
        away_surplus.append(
            _rolling_profile_value(history, away_id, season, week, "surplus", window=window)
        )
    working["home_period_pf_roll_5"] = home_pf
    working["home_period_pa_roll_5"] = home_pa
    working["away_period_pf_roll_5"] = away_pf
    working["away_period_pa_roll_5"] = away_pa
    working["home_h1_surplus_roll_5"] = home_surplus
    working["away_h1_surplus_roll_5"] = away_surplus
    return working


def expected_calibration_error(
    y_true: pd.Series,
    y_prob: pd.Series,
    *,
    n_bins: int = 10,
) -> float | None:
    """Weighted |accuracy - confidence| across equal-width probability bins. None if empty."""
    labeled = pd.DataFrame({"y": y_true, "p": y_prob}).dropna()
    if labeled.empty:
        return None
    edges = [i / n_bins for i in range(n_bins + 1)]
    labeled["bin"] = pd.cut(labeled["p"], bins=edges, labels=False, include_lowest=True)
    total = len(labeled)
    ece = 0.0
    for _, group in labeled.groupby("bin", observed=True):
        ece += (len(group) / total) * abs(float(group["y"].mean()) - float(group["p"].mean()))
    return float(ece)


SEGMENT_SCORING_FEATURE_COLS = (
    "home_seg_1q_pf_roll_5",
    "home_seg_1q_pa_roll_5",
    "away_seg_1q_pf_roll_5",
    "away_seg_1q_pa_roll_5",
    "home_seg_1h_pf_roll_5",
    "home_seg_1h_pa_roll_5",
    "away_seg_1h_pf_roll_5",
    "away_seg_1h_pa_roll_5",
)


def _team_segment_scores(frame: pd.DataFrame, home_col: str, away_col: str) -> pd.DataFrame:
    """Long per-team prior-game segment points-for/against from production columns."""
    needed = {"season", "week", "game_id", "home_team_id", "away_team_id", home_col, away_col}
    empty = pd.DataFrame(columns=["team_id", "season", "week", "game_id", "pf", "pa", "chrono_key"])
    if frame.empty or not needed.issubset(set(frame.columns)):
        return empty
    completed = frame.dropna(subset=[home_col, away_col, "home_team_id", "away_team_id"])
    if completed.empty:
        return empty
    home = pd.DataFrame(
        {
            "team_id": completed["home_team_id"],
            "season": completed["season"],
            "week": completed["week"],
            "game_id": completed["game_id"],
            "pf": completed[home_col].astype(float),
            "pa": completed[away_col].astype(float),
        }
    )
    away = pd.DataFrame(
        {
            "team_id": completed["away_team_id"],
            "season": completed["season"],
            "week": completed["week"],
            "game_id": completed["game_id"],
            "pf": completed[away_col].astype(float),
            "pa": completed[home_col].astype(float),
        }
    )
    long = pd.concat([home, away], ignore_index=True)
    long["chrono_key"] = [
        _chrono_key(season, week) for season, week in zip(long["season"], long["week"], strict=True)
    ]
    return long.sort_values(["team_id", "chrono_key", "game_id"]).reset_index(drop=True)


def attach_prior_segment_scoring(
    frame: pd.DataFrame, *, window: int = MARGIN_WINDOW
) -> pd.DataFrame:
    """Prior-game 1Q and 1H points-for/against per team from the wide production frame.

    Leakage-safe: ``_rolling_profile_value`` uses strictly earlier (season, week)
    only and never the current game. Current-game period scores stay labels.
    """
    if frame.empty:
        return frame
    out = frame.copy()
    segments = {
        "1q": ("home_score_1q", "away_score_1q"),
        "1h": ("home_score_1h", "away_score_1h"),
    }
    for seg, (home_col, away_col) in segments.items():
        hpf = f"home_seg_{seg}_pf_roll_5"
        hpa = f"home_seg_{seg}_pa_roll_5"
        apf = f"away_seg_{seg}_pf_roll_5"
        apa = f"away_seg_{seg}_pa_roll_5"
        history = _team_segment_scores(out, home_col, away_col)
        if history.empty or "home_team_id" not in out.columns:
            out[hpf] = None
            out[hpa] = None
            out[apf] = None
            out[apa] = None
            continue
        home_pf: list[float | None] = []
        home_pa: list[float | None] = []
        away_pf: list[float | None] = []
        away_pa: list[float | None] = []
        for row in out.itertuples(index=False):
            season = int(row.season)
            week = int(row.week)
            home_id = str(row.home_team_id)
            away_id = str(row.away_team_id)
            home_pf.append(
                _rolling_profile_value(history, home_id, season, week, "pf", window=window)
            )
            home_pa.append(
                _rolling_profile_value(history, home_id, season, week, "pa", window=window)
            )
            away_pf.append(
                _rolling_profile_value(history, away_id, season, week, "pf", window=window)
            )
            away_pa.append(
                _rolling_profile_value(history, away_id, season, week, "pa", window=window)
            )
        out[hpf] = home_pf
        out[hpa] = home_pa
        out[apf] = away_pf
        out[apa] = away_pa
    return out


def attach_context_diffs(frame: pd.DataFrame) -> pd.DataFrame:
    """Home minus away differentials. Null if either side is null. Never fill 0."""
    if frame.empty:
        return frame
    out = frame.copy()
    off_def = (
        "home_off_epa_roll_5",
        "home_def_epa_roll_5",
        "away_off_epa_roll_5",
        "away_def_epa_roll_5",
    )
    if all(column in out.columns for column in off_def):
        home_net = out["home_off_epa_roll_5"] - out["home_def_epa_roll_5"]
        away_net = out["away_off_epa_roll_5"] - out["away_def_epa_roll_5"]
        out["epa_net_diff_5"] = home_net - away_net
    if "home_cpoe_roll_5" in out.columns and "away_cpoe_roll_5" in out.columns:
        out["cpoe_diff_5"] = out["home_cpoe_roll_5"] - out["away_cpoe_roll_5"]
    if "home_margin_roll_5" in out.columns and "away_margin_roll_5" in out.columns:
        out["margin_diff_5"] = out["home_margin_roll_5"] - out["away_margin_roll_5"]
    if "home_period_pf_roll_5" in out.columns and "away_period_pf_roll_5" in out.columns:
        out["period_pf_diff_5"] = out["home_period_pf_roll_5"] - out["away_period_pf_roll_5"]
    if "home_h1_surplus_roll_5" in out.columns and "away_h1_surplus_roll_5" in out.columns:
        out["h1_surplus_diff_5"] = out["home_h1_surplus_roll_5"] - out["away_h1_surplus_roll_5"]
    return out
