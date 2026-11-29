"""Reproducible refit of ``segment_score_coefs`` (``stats_segment_ridge_v1``, 1H/1Q team points).

The committed coefficients came from a research prototype that was never in this repo. The
documented protocol (``segment_score_coefs`` / docs/audits/SEGMENT_STATS_MODEL_2026-10-20.md):

* Team-game segment rows from nflverse pbp (production ``aggregate_segment_pbp``), from 2015 on.
* Features: each team's exponentially weighted mean (half-life in games) over its games dated
  strictly before the target game (production ``team_features``; no season reset). Point in
  time by construction: a game's own segment scores are only ever its label.
* Two team rows per game (offense = that team, defense = the opponent, ``is_home``); the target
  is that team's 1H (``h1``) or 1Q (``q1``) points.
* Ridge per segment on inputs standardized with the training mean and sample sd (ddof=1, the
  committed ``scale``), prediction floored at 0.
* Hyperparameters (alpha per segment, one shared half-life) chosen on expanding walk-forward
  folds 2017-2022 (fold S fit on 2015..S-1), by pooled team-points MAE. The grid of the original
  search is not in the repo; ``SegmentScoreConfig`` holds the one used here.
* Committed coefficients were fit on 2015-2025, so 2023-25 is in-sample for them; only a later
  season (2026, optional) is out of sample for both.

Market lines never enter.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge  # type: ignore[import-untyped]

from gbsv_nfl.models.segment_score_coefs import COEFS
from gbsv_nfl.models.segment_scores import VARS, TeamGameRow

SEGMENTS: tuple[str, ...] = ("h1", "q1")
COLUMNS: tuple[str, ...] = (
    *(f"{side}_f_{v}" for v in VARS for side in ("o", "d")),
    "is_home",
)


@dataclass(frozen=True)
class SegmentScoreConfig:
    feature_first_season: int = 2015
    fold_seasons: tuple[int, ...] = tuple(range(2017, 2023))
    holdout_train_seasons: tuple[int, ...] = tuple(range(2015, 2023))
    test_seasons: tuple[int, ...] = (2023, 2024, 2025)
    production_train_seasons: tuple[int, ...] = tuple(range(2015, 2026))
    extra_holdout_seasons: tuple[int, ...] = ()
    alphas: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0, 10000.0)
    halflives: tuple[float, ...] = (3.0, 4.0, 6.0, 8.0, 12.0)
    selection_metric: str = "rmse"

    def __post_init__(self) -> None:
        if self.selection_metric not in ("mae", "rmse"):
            raise ValueError("selection_metric must be mae or rmse")
        train, test = set(self.holdout_train_seasons), set(self.test_seasons)
        if list(self.fold_seasons) != sorted(set(self.fold_seasons)) or len(self.fold_seasons) < 2:
            raise ValueError("need at least two distinct, ascending fold seasons")
        if not set(self.fold_seasons) <= train:
            raise ValueError("fold seasons must be holdout train seasons")
        if min(self.fold_seasons) <= self.feature_first_season:
            raise ValueError("the first fold needs at least one earlier season")
        if train & test or max(train) >= min(test):
            raise ValueError("test seasons must come after every holdout train season")
        extra = set(self.extra_holdout_seasons)
        if extra and min(extra) <= max(self.production_train_seasons):
            raise ValueError("extra holdout seasons must come after the production fit")
        if min(train | set(self.production_train_seasons)) < self.feature_first_season:
            raise ValueError("train seasons start before the first feature season")


@dataclass(frozen=True)
class SegmentFit:
    alpha: float
    intercept: float
    coef: np.ndarray[Any, Any]
    mean: np.ndarray[Any, Any]
    scale: np.ndarray[Any, Any]
    columns: tuple[str, ...] = COLUMNS

    def predict(self, x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        z = (np.asarray(x, dtype=float) - self.mean) / self.scale
        out: np.ndarray[Any, Any] = np.maximum(self.intercept + z @ self.coef, 0.0)
        return out

    def as_block(self) -> dict[str, Any]:
        """The ``COEFS["segments"][seg]`` layout."""
        return {
            "alpha": self.alpha,
            "coef": [round(float(c), 6) for c in self.coef],
            "columns": list(self.columns),
            "intercept": round(self.intercept, 6),
            "mean": [round(float(m), 6) for m in self.mean],
            "scale": [round(float(s), 6) for s in self.scale],
        }


def committed_fit(seg: str) -> SegmentFit:
    spec = COEFS["segments"][seg]
    if tuple(spec["columns"]) != COLUMNS:
        raise ValueError(f"committed {seg} columns differ from the fitter's layout")
    return SegmentFit(
        float(spec["alpha"]),
        float(spec["intercept"]),
        np.asarray(spec["coef"], dtype=float),
        np.asarray(spec["mean"], dtype=float),
        np.asarray(spec["scale"], dtype=float),
    )


def raw_means(rows: Iterable[TeamGameRow]) -> dict[str, float]:
    """Mean of each raw team-game variable (the fallback for a team with no observation)."""
    sums = dict.fromkeys(VARS, 0.0)
    counts = dict.fromkeys(VARS, 0)
    for r in rows:
        for j, v in enumerate(VARS):
            x = r[3 + j]
            if x is not None:
                sums[v] += float(x)
                counts[v] += 1
    return {v: sums[v] / counts[v] for v in VARS if counts[v]}


def pregame_features(
    rows: Iterable[TeamGameRow],
    halflife: float,
    fallback: Mapping[str, float] | None = None,
    *,
    stats: dict[str, int] | None = None,
) -> dict[tuple[str, str], np.ndarray[Any, Any]]:
    """(game_id, team) -> EWMA features over that team's earlier games (``VARS`` order).

    Same weights as production ``segment_scores.team_features(rows, game_date)``: the latest
    earlier game has weight 1, each older game ``0.5 ** (1 / halflife)`` times the next, and
    missing values are skipped. A team's first game has no entry (production returns no
    features for it either).

    A variable the team never observed before the game falls back to ``fallback`` when given
    (production parity: the committed ``raw_means``). Without it, the fallback is point in
    time: the league mean of that variable over all rows dated strictly before the game, or NaN
    if there is none (``build_design`` then drops the game). ``stats`` counts fallback uses.
    """
    decay = 0.5 ** (1.0 / halflife)
    rows = list(rows)
    fixed = None if fallback is None else np.array([float(fallback[v]) for v in VARS])
    league = _league_means_before(rows) if fixed is None else {}
    by_team: dict[str, list[TeamGameRow]] = {}
    for r in rows:
        by_team.setdefault(str(r[2]), []).append(r)
    out: dict[tuple[str, str], np.ndarray[Any, Any]] = {}
    used = 0
    for team, games in by_team.items():
        games.sort(key=lambda r: (str(r[0]), str(r[1])))
        num = np.zeros(len(VARS))
        den = np.zeros(len(VARS))
        last_date: str | None = None
        for r in games:
            if last_date is not None and str(r[0]) == last_date:
                raise ValueError(f"{team} has two games dated {last_date}")
            if last_date is not None:
                fill = fixed if fixed is not None else league[str(r[0])]
                used += int(np.sum(den == 0))
                out[(str(r[1]), team)] = np.where(den > 0, num / np.where(den > 0, den, 1), fill)
            x = np.array([np.nan if v is None else float(v) for v in r[3:]], dtype=float)
            seen = ~np.isnan(x)
            num *= decay
            den *= decay
            num[seen] += x[seen]
            den[seen] += 1.0
            last_date = str(r[0])
    if stats is not None:
        stats["fallback_values_used"] = stats.get("fallback_values_used", 0) + used
    return out


def _league_means_before(rows: Sequence[TeamGameRow]) -> dict[str, np.ndarray[Any, Any]]:
    """date -> league mean of each variable over rows dated strictly before it (NaN if none)."""
    by_date: dict[str, list[TeamGameRow]] = {}
    for r in rows:
        by_date.setdefault(str(r[0]), []).append(r)
    total = np.zeros(len(VARS))
    count = np.zeros(len(VARS))
    out: dict[str, np.ndarray[Any, Any]] = {}
    for date in sorted(by_date):
        out[date] = np.where(count > 0, total / np.where(count > 0, count, 1), np.nan)
        for r in by_date[date]:
            x = np.array([np.nan if v is None else float(v) for v in r[3:]], dtype=float)
            seen = ~np.isnan(x)
            total[seen] += x[seen]
            count[seen] += 1.0
    return out


@dataclass(frozen=True)
class Design:
    """Two rows per game (home row first): inputs, per-segment targets, season and game_id."""

    x: np.ndarray[Any, Any]
    y: dict[str, np.ndarray[Any, Any]]
    season: np.ndarray[Any, Any]
    game_id: np.ndarray[Any, Any]
    dropped_no_history: int
    dropped_unsupported: int = 0

    def rows(self, seasons: Iterable[int]) -> np.ndarray[Any, Any]:
        out: np.ndarray[Any, Any] = np.isin(self.season, list(seasons))
        return out


def build_design(
    outcomes: pd.DataFrame, features: Mapping[tuple[str, str], np.ndarray[Any, Any]]
) -> Design:
    """Team rows for every outcome game where both teams have earlier games."""
    xs: list[np.ndarray[Any, Any]] = []
    ys: dict[str, list[float]] = {seg: [] for seg in SEGMENTS}
    seasons: list[int] = []
    gids: list[str] = []
    dropped = unsupported = 0
    for g in outcomes.itertuples(index=False):
        fh, fa = features.get((g.game_id, g.home)), features.get((g.game_id, g.away))
        if fh is None or fa is None:
            dropped += 1
            continue
        if np.isnan(fh).any() or np.isnan(fa).any():
            unsupported += 1
            continue
        for off, de, home, side in ((fh, fa, 1.0, "h"), (fa, fh, 0.0, "a")):
            xs.append(np.append(np.column_stack([off, de]).ravel(), home))
            for seg in SEGMENTS:
                ys[seg].append(float(getattr(g, f"{seg}_{side}")))
            seasons.append(int(g.season))
            gids.append(str(g.game_id))
    return Design(
        np.vstack(xs) if xs else np.empty((0, len(COLUMNS))),
        {seg: np.asarray(v, dtype=float) for seg, v in ys.items()},
        np.asarray(seasons, dtype=int),
        np.asarray(gids, dtype=object),
        dropped,
        unsupported,
    )


def fit_segment(x: np.ndarray[Any, Any], y: np.ndarray[Any, Any], alpha: float) -> SegmentFit:
    """Ridge on z-scored inputs (training mean, sample sd; constant columns get sd 1)."""
    if len(y) < 2:
        raise ValueError("segment fit needs at least two rows")
    mean = x.mean(axis=0)
    scale = x.std(axis=0, ddof=1)
    scale[scale == 0] = 1.0
    model = Ridge(alpha=alpha).fit((x - mean) / scale, y)
    return SegmentFit(
        float(alpha), float(model.intercept_), np.asarray(model.coef_, dtype=float), mean, scale
    )


def _mae(pred: np.ndarray[Any, Any], actual: np.ndarray[Any, Any]) -> float:
    return float(np.mean(np.abs(pred - actual)))


def walk_forward(
    designs: Mapping[float, Design], config: SegmentScoreConfig
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """metric -> seg -> "halflife=H" -> "alpha=A" -> pooled out-of-fold team-points error."""
    out: dict[str, dict[str, dict[str, dict[str, float]]]] = {
        m: {seg: {} for seg in SEGMENTS} for m in ("mae", "rmse")
    }
    for halflife, d in designs.items():
        for seg in SEGMENTS:
            errors: dict[float, list[np.ndarray[Any, Any]]] = {a: [] for a in config.alphas}
            for season in config.fold_seasons:
                fit_rows = (d.season >= config.feature_first_season) & (d.season < season)
                score_rows = d.season == season
                if not fit_rows.any() or not score_rows.any():
                    raise ValueError(f"fold {season} has no fit or score rows")
                for alpha in config.alphas:
                    fit = fit_segment(d.x[fit_rows], d.y[seg][fit_rows], alpha)
                    errors[alpha].append(
                        np.abs(fit.predict(d.x[score_rows]) - d.y[seg][score_rows])
                    )
            key = f"halflife={halflife:g}"
            pooled = {f"alpha={a:g}": np.concatenate(e) for a, e in errors.items()}
            out["mae"][seg][key] = {k: round(float(np.mean(e)), 5) for k, e in pooled.items()}
            out["rmse"][seg][key] = {
                k: round(float(np.sqrt(np.mean(e**2))), 5) for k, e in pooled.items()
            }
    return out


def select(
    cv: Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]], config: SegmentScoreConfig
) -> tuple[float, dict[str, float]]:
    """Shared half-life minimizing the sum of per-segment best error, then alpha per segment
    (``config.selection_metric``; ties go to the smaller value)."""

    def best(seg: str, halflife: float) -> tuple[float, float]:
        row = cv[config.selection_metric][seg][f"halflife={halflife:g}"]
        alpha = min(config.alphas, key=lambda a: (row[f"alpha={a:g}"], a))
        return row[f"alpha={alpha:g}"], alpha

    halflife = min(config.halflives, key=lambda h: (sum(best(seg, h)[0] for seg in SEGMENTS), h))
    return halflife, {seg: best(seg, halflife)[1] for seg in SEGMENTS}


def score_block(
    design: Design, rows: np.ndarray[Any, Any], predictors: Mapping[str, Any]
) -> dict[str, Any]:
    """MAE of home, away, margin, total and team points per predictor on ``rows``.

    With a ``committed`` predictor, ``paired_team_mae_diff_vs_committed`` gives each other
    predictor's team-MAE difference and its standard error over games (home + away per game).
    """
    out: dict[str, Any] = {}
    for seg in SEGMENTS:
        y = design.y[seg][rows]
        yh, ya = y[0::2], y[1::2]
        block: dict[str, Any] = {"n_games": len(yh)}
        game_err: dict[str, np.ndarray[Any, Any]] = {}
        for name, predict in predictors.items():
            p = np.asarray(predict(seg, design.x[rows]), dtype=float)
            ph, pa = p[0::2], p[1::2]
            game_err[name] = (np.abs(ph - yh) + np.abs(pa - ya)) / 2
            block[name] = {
                "team_mae": round(_mae(p, y), 4),
                "team_rmse": round(float(np.sqrt(np.mean((p - y) ** 2))), 4),
                "home_mae": round(_mae(ph, yh), 4),
                "away_mae": round(_mae(pa, ya), 4),
                "margin_mae": round(_mae(ph - pa, yh - ya), 4),
                "total_mae": round(_mae(ph + pa, yh + ya), 4),
                "mean_bias": round(float(np.mean(p - y)), 4),
            }
        if "committed" in game_err and len(yh) > 1:
            ref = game_err["committed"]
            block["paired_team_mae_diff_vs_committed"] = {
                name: {
                    "diff": round(float(np.mean(e - ref)), 4),
                    "se": round(float(np.std(e - ref, ddof=1) / np.sqrt(len(ref))), 4),
                }
                for name, e in game_err.items()
                if name != "committed"
            }
        out[seg] = block
    return out


def reproduction(refit: SegmentFit, committed: SegmentFit, x: np.ndarray[Any, Any]) -> Any:
    """How close a refit is to the committed coefficients, and to its predictions on ``x``."""
    diff = refit.predict(x) - committed.predict(x)
    return {
        "max_abs_coef_diff": round(float(np.max(np.abs(refit.coef - committed.coef))), 5),
        "coef_correlation": round(float(np.corrcoef(refit.coef, committed.coef)[0, 1]), 5),
        "coef_sign_agreement": int(np.sum(np.sign(refit.coef) == np.sign(committed.coef))),
        "n_coef": len(refit.coef),
        "intercept": {"refit": round(refit.intercept, 4), "committed": committed.intercept},
        "prediction_diff_pts": {
            "mean_abs": round(float(np.mean(np.abs(diff))), 4),
            "max_abs": round(float(np.max(np.abs(diff))), 4),
        },
        "columns_scale_rel_diff_gt_5pct": [
            c
            for c, a, b in zip(COLUMNS, refit.scale, committed.scale, strict=True)
            if abs(a / b - 1) > 0.05
        ],
    }


@dataclass
class SegmentScoreRefit:
    config: SegmentScoreConfig
    cv: dict[str, dict[str, dict[str, dict[str, float]]]]
    halflife: float
    alphas: dict[str, float]
    holdout_fits: dict[str, SegmentFit]
    production_fits: dict[str, SegmentFit]
    committed_protocol_fits: dict[str, SegmentFit]
    raw_means: dict[str, float]
    holdout_raw_means: dict[str, float]
    fallback_values_used: int
    metrics: dict[str, Any] = field(default_factory=dict)


def refit(
    rows: Sequence[TeamGameRow], outcomes: pd.DataFrame, config: SegmentScoreConfig | None = None
) -> SegmentScoreRefit:
    """Walk-forward selection, holdout fit (train seasons), production-protocol fit, scoring."""
    config = config or SegmentScoreConfig()
    rows = [r for r in rows if int(str(r[1])[:4]) >= config.feature_first_season]
    train_rows = [r for r in rows if int(str(r[1])[:4]) in config.production_train_seasons]
    means = raw_means(train_rows)
    # Raw means of the holdout train seasons, for the holdout coefficients file only. Features
    # never use them: a variable a team has not observed yet falls back to the league mean of
    # rows dated strictly before the game (point in time).
    holdout_means = raw_means(r for r in rows if int(str(r[1])[:4]) in config.holdout_train_seasons)
    committed_hl = float(COEFS["halflife_games"])
    halflives = sorted({*config.halflives, committed_hl})
    fallback_stats: dict[float, dict[str, int]] = {h: {} for h in halflives}
    designs = {
        h: build_design(outcomes, pregame_features(rows, h, stats=fallback_stats[h]))
        for h in halflives
    }
    cv = walk_forward({h: designs[h] for h in config.halflives}, config)
    halflife, alphas = select(cv, config)
    d = designs[halflife]
    d_committed = designs[committed_hl]
    hold = d.rows(config.holdout_train_seasons)
    prod = d.rows(config.production_train_seasons)
    holdout_fits = {s: fit_segment(d.x[hold], d.y[s][hold], alphas[s]) for s in SEGMENTS}
    production_fits = {s: fit_segment(d.x[prod], d.y[s][prod], alphas[s]) for s in SEGMENTS}
    c_prod = d_committed.rows(config.production_train_seasons)
    committed_protocol_fits = {
        s: fit_segment(
            d_committed.x[c_prod], d_committed.y[s][c_prod], float(COEFS["segments"][s]["alpha"])
        )
        for s in SEGMENTS
    }
    result = SegmentScoreRefit(
        config,
        cv,
        halflife,
        alphas,
        holdout_fits,
        production_fits,
        committed_protocol_fits,
        means,
        holdout_means,
        fallback_stats[halflife].get("fallback_values_used", 0),
    )
    result.metrics = _metrics(result, d, d_committed)
    return result


def _metrics(r: SegmentScoreRefit, d: Design, dc: Design) -> dict[str, Any]:
    cfg = r.config
    if not np.array_equal(d.game_id, dc.game_id):
        raise ValueError("designs for different half-lives cover different games")
    train = d.rows(cfg.holdout_train_seasons)
    naive = {
        seg: (float(np.mean(d.y[seg][train][0::2])), float(np.mean(d.y[seg][train][1::2])))
        for seg in SEGMENTS
    }

    def naive_predict(seg: str, x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        h, a = naive[seg]
        out: np.ndarray[Any, Any] = np.where(x[:, -1] == 1.0, h, a)
        return out

    def periods() -> list[tuple[str, tuple[int, ...]]]:
        out = [("test_" + "_".join(map(str, cfg.test_seasons)), cfg.test_seasons)]
        if cfg.extra_holdout_seasons:
            out.append(
                (
                    "extra_holdout_" + "_".join(map(str, cfg.extra_holdout_seasons)),
                    cfg.extra_holdout_seasons,
                )
            )
        return out

    scored: dict[str, Any] = {}
    for label, seasons in periods():
        rows = d.rows(seasons)
        if not rows.any():
            raise ValueError(f"{label}: no scored games")
        idx = np.flatnonzero(rows)
        xc = dc.x[idx]

        def committed_predict(seg: str, _x: np.ndarray[Any, Any], xc: Any = xc) -> Any:
            return committed_fit(seg).predict(xc)

        def hold_predict(seg: str, x: np.ndarray[Any, Any]) -> Any:
            return r.holdout_fits[seg].predict(x)

        def prod_predict(seg: str, x: np.ndarray[Any, Any]) -> Any:
            return r.production_fits[seg].predict(x)

        scored[label] = score_block(
            d,
            rows,
            {
                "refit_holdout_fit": hold_predict,
                "refit_production_protocol_fit": prod_predict,
                "committed": committed_predict,
                "naive_train_mean": naive_predict,
            },
        )
    test_rows = dc.rows(cfg.test_seasons)
    return {
        "selected": {"halflife_games": r.halflife, "alpha": r.alphas},
        "committed_hyperparameters": {
            "halflife_games": COEFS["halflife_games"],
            "alpha": {s: COEFS["segments"][s]["alpha"] for s in SEGMENTS},
        },
        "games_dropped_no_prior_game": d.dropped_no_history,
        "games_dropped_no_pregame_value": d.dropped_unsupported,
        "pregame_fallback_values_used": r.fallback_values_used,
        "n_team_rows": {
            "holdout_train": int(train.sum()),
            "production_train": int(d.rows(cfg.production_train_seasons).sum()),
        },
        "scored": scored,
        "reproduction_committed_hyperparameters": {
            s: reproduction(r.committed_protocol_fits[s], committed_fit(s), dc.x[test_rows])
            for s in SEGMENTS
        },
        "raw_means_diff_vs_committed": {
            v: round(r.raw_means[v] - float(COEFS["raw_means"][v]), 5) for v in VARS
        },
    }


def coefficients(
    fits: Mapping[str, SegmentFit],
    halflife: float,
    means: Mapping[str, float],
    seasons: Sequence[int],
) -> dict[str, Any]:
    """A candidate in the ``segment_score_coefs.COEFS`` layout."""
    return {
        "halflife_games": halflife,
        "raw_means": {v: round(float(means[v]), 6) for v in sorted(means)},
        "segments": {seg: fits[seg].as_block() for seg in SEGMENTS},
        "trained_seasons": [min(seasons), max(seasons)],
        "vars": list(VARS),
    }
