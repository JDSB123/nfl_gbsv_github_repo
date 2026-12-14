"""Point-in-time, week-by-week replay of the production joint path (``stats_ensemble_v5_joint``).

Moved here from ``scripts/research/score_gap/backtest_joint.py`` (which now delegates to this
module) so the scheduled refit job, whose image carries ``src/`` only, runs the very same code.

For each completed week ``w`` of ``season`` it calls production ``stats_ensemble.predict`` with
the inputs board.py assembles (pbp team/QB/unit efficiency for S-2..S, QBR/NGS, snap + injury
availability, nflverse QB Out/Doubtful overrides), using only games strictly before week ``w``
as history, and records the prediction plus every intermediate (v4, elastic net, stacked
margin, v3 total, QB-value adjust, joint features).

Modes (see the script docstring): ``sched`` (actual starter, observed weather; hindsight),
``blind`` (last starter unless Out/Doubtful), ``pregame`` (blind + no observed game-day weather:
the point-in-time mode the refit uses), ``scores`` (scores-only path).

Point in time: target rows never carry their final score into ``predict`` (``hide_scores``);
history rows are games of seasons S-2..S strictly before the target week. Market lines are never
inputs; they are joined only at evaluation time.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from gbsv_nfl.models import stats_ensemble
from gbsv_nfl.models.stats_ensemble import GameRow
from gbsv_nfl.models.stats_joint import JointInputs, nflverse_qb_out
from gbsv_nfl.providers.nflverse_injuries import normalize_injuries_csv
from gbsv_nfl.providers.nflverse_pbp_efficiency import aggregate_pbp_all
from gbsv_nfl.providers.nflverse_qb_context import parse_depth_csv, parse_ngs_csv, parse_qbr_csv
from gbsv_nfl.providers.nflverse_snap_counts import parse_snap_counts_csv, team_availability

MODES: tuple[str, ...] = ("sched", "blind", "scores", "pregame")
GAME_TYPES: tuple[str, ...] = ("REG", "WC", "DIV", "CON", "SB")
TEAM_ALIASES = {"STL": "LA", "SD": "LAC", "OAK": "LV"}
# Roster strength as the replay reproduces it: the board's own code path with no ESPN roster
# for either team, i.e. key players only -- non-QB contributors (snap share over their last 6
# games x position weight) listed Out/Doubtful on that week's injury report. The live board
# also counts ESPN IR/PUP/suspended designations and departures, which have no point-in-time
# history (ADR_MODEL_LIFECYCLE, roster strength amendment).
ROSTER_REPLAY_VARIANT = "injury_report_key_players_v1"

# Extra hook: (history rows, target rows, venues) -> {game_id: value} recorded as ``elo_v2``.
ExtraFn = Callable[[list[GameRow], list[GameRow], dict[str, Any]], dict[str, Any]]


def _s(v: Any) -> Any:
    return None if pd.isna(v) else v


def required_inputs(season: int, cache: Path, extra: Path | None = None) -> list[Path]:
    nv = extra or cache
    s = season
    return [
        cache / "games.csv",
        *(cache / f"pbp_{year}.csv.gz" for year in (s - 2, s - 1, s)),
        cache / f"snap_counts_{s - 1}.csv",
        cache / f"snap_counts_{s}.csv",
        cache / f"injuries_{s}.csv",
        nv / "qbr_week_level.csv.gz",
        cache / "ngs_passing.csv.gz",
    ]


def load_games(path: Path) -> pd.DataFrame:
    g = pd.read_csv(path, low_memory=False)
    g = g[g.game_type.isin(GAME_TYPES)].copy()
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(TEAM_ALIASES)
    return g


def game_row(g: Any, blind: bool = False) -> GameRow:
    done = pd.notna(g.home_score) and pd.notna(g.result)
    return GameRow(
        g.game_id,
        int(g.season),
        int(g.week),
        g.home_team,
        g.away_team,
        int(g.home_score) if done else None,
        int(g.away_score) if done else None,
        int(g.home_rest) if pd.notna(g.home_rest) else 7,
        int(g.away_rest) if pd.notna(g.away_rest) else 7,
        g.location == "Neutral",
        _s(g.roof),
        _s(g.temp),
        _s(g.wind),
        None if blind else _s(g.home_qb_name),
        None if blind else _s(g.away_qb_name),
        bool(g.div_game == 1),
        _s(g.gameday),
        venue=_s(getattr(g, "stadium_id", None)),
        home_qb_id=None if blind else _s(getattr(g, "home_qb_id", None)),
        away_qb_id=None if blind else _s(getattr(g, "away_qb_id", None)),
    )


def depth_proxy(qb_eff: Sequence[Any], season: int, week: int) -> dict[str, tuple[str, ...]]:
    """Team -> QBs ordered by dropbacks before (season, week), within 26 compressed schedule
    weeks (season * 18 + week; about a season and a half). A depth-chart proxy for blind and
    pregame modes."""
    acc: dict[str, dict[str, float]] = {}
    for q in qb_eff:
        if (q.season, q.week) < (season, week) and (season - q.season) * 18 + week - q.week <= 26:
            t = TEAM_ALIASES.get(q.team, q.team)
            acc.setdefault(t, {})
            acc[t][q.passer] = acc[t].get(q.passer, 0.0) + q.dropbacks
    return {
        t: tuple(n for n, _ in sorted(v.items(), key=lambda kv: -kv[1])) for t, v in acc.items()
    }


def _record(p: dict[str, Any], season: int, week: int, mode: str, ev: dict[str, Any]) -> Any:
    j = p["components"].get("joint") or {}
    rec: dict[str, Any] = dict(
        game_id=p["game_id"],
        season=season,
        week=int(week),
        mode=mode,
        model_id=p["model_id"],
        qb_identity_version=j.get("qb_identity_version"),
        coefficient_validation=j.get("coefficient_validation"),
        total_recal_status=(j.get("total_recal") or {}).get("status"),
        pred_margin=p["ensemble"]["home_margin"],
        pred_total=p["ensemble"]["total"],
        elo_c=p["components"]["elo"]["home_margin"],
        massey_c=p["components"]["massey"]["home_margin"],
        od_m_c=p["components"]["offdef_ridge"]["home_margin"],
        po_m_c=p["components"]["poisson_glm"]["home_margin"],
        v1_total=p["components"]["poisson"]["total"],
        enet=j.get("elastic_net_margin"),
        v4=j.get("v4_margin"),
        stacked=j.get("stacked_margin"),
        v3_total=j.get("v3_total"),
        qb_home=(j.get("qb_names") or [None, None])[0],
        qb_away=(j.get("qb_names") or [None, None])[1],
        qb_override="; ".join(j.get("qb_overrides") or []),
        elo_v2=ev.get(p["game_id"]),
    )
    for k, v in (j.get("qb_adjust") or {}).items():
        if k not in ("model_id",):
            rec[f"qbadj_{k}"] = v
    for k, v in (j.get("features") or {}).items():
        rec[f"f_{k}"] = v
    return rec


def served_stages(
    pred: dict[str, Any],
    targets: list[GameRow],
    qb_eff: list[Any],
    snaps: Sequence[Any],
    injuries: Sequence[Any],
    units: list[Any],
) -> dict[str, Any]:
    """The board's downstream serving stages on a copy of one prediction (board.py
    ``_stats_ensemble_predictions``): QB/injury residual, red-zone total residual, public
    score projection. Roster strength (when enabled) is replayed for key players only
    (``ROSTER_REPLAY_VARIANT``: no ESPN roster for either team, so only injury-report Out/Doubtful
    contributors count); ESPN reserve/departure status has no point-in-time history. Returns
    the adjustments and the served projection."""
    from gbsv_nfl.models import roster_strength
    from gbsv_nfl.pipeline.board import _apply_qb_injury_residual, _apply_rz_total_residual
    from gbsv_nfl.pipeline.board_projection import publish_public_projection

    served = copy.deepcopy(pred)
    rosters: dict[str, dict[str, str]] | None = {} if roster_strength.enabled() else None
    _apply_qb_injury_residual(served, targets, qb_eff, snaps, injuries, rosters)
    _apply_rz_total_residual(served, targets, units)
    publish_public_projection(served)
    comps = served.get("components") or {}
    ens = served.get("ensemble") or {}
    rs = (comps.get("qb_injury_residual") or {}).get("roster_strength")
    # Only a row whose roster component was actually recorded (a computed zero included)
    # counts as replayed; a residual that returned early or failed leaves it unreplayed, so
    # the gate refuses rather than scoring a silent zero.
    recorded = rosters is not None and isinstance(rs, dict) and "home_margin_adjustment" in rs
    rs = rs if isinstance(rs, dict) else {}
    return {
        "residual_margin_adj": float(
            (comps.get("qb_injury_residual") or {}).get("home_margin_adjustment", 0.0)
        ),
        "rz_total_adj": float((comps.get("rz_total_residual") or {}).get("total_adjustment", 0.0)),
        "served_margin": ens.get("home_margin"),
        "served_total": ens.get("total"),
        "roster_margin_adj": float(rs.get("home_margin_adjustment", 0.0) or 0.0),
        "roster_strength_replayed": ROSTER_REPLAY_VARIANT if recorded else False,
    }


def replay_season(
    season: int,
    *,
    mode: str,
    cache: Path,
    extra: Path | None = None,
    depth_2026: Path | None = None,
    max_week: int | None = None,
    extra_fn: ExtraFn | None = None,
    log: Callable[[str], None] | None = None,
    hide_scores: bool = True,
) -> pd.DataFrame:
    """Replay every completed week of ``season`` (through ``max_week``) on point-in-time data."""
    from gbsv_nfl.models.player_production_research import aggregate_players, player_form_features
    from gbsv_nfl.models.recent_form_research import flatten_recent_form
    from gbsv_nfl.pipeline.recent_form import recent_team_form

    if mode not in MODES:
        raise ValueError(f"unknown replay mode {mode!r}")
    missing = [str(p) for p in required_inputs(season, cache, extra) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"replay {season}: missing inputs {missing}")
    nv = extra or cache
    s, blind = season, mode in ("blind", "pregame")
    games = load_games(cache / "games.csv")
    te: list[Any] = []
    qe: list[Any] = []
    un: list[Any] = []
    for yr in (s - 2, s - 1, s):
        a, b, c = aggregate_pbp_all((cache / f"pbp_{yr}.csv.gz").read_bytes())
        te += a
        qe += b
        un += c
    sn = [
        *parse_snap_counts_csv((cache / f"snap_counts_{s - 1}.csv").read_bytes()),
        *parse_snap_counts_csv((cache / f"snap_counts_{s}.csv").read_bytes()),
    ]
    ij = normalize_injuries_csv((cache / f"injuries_{s}.csv").read_bytes(), season=s)
    qbr = parse_qbr_csv((nv / "qbr_week_level.csv.gz").read_bytes(), min_season=s - 2)
    ngs = parse_ngs_csv((cache / "ngs_passing.csv.gz").read_bytes(), min_season=s - 2)
    depth = (
        parse_depth_csv(depth_2026.read_bytes())
        if s == 2026 and depth_2026 is not None and depth_2026.is_file()
        else ()
    )
    player_games = (
        aggregate_players((cache / f"pbp_{s}.csv.gz").read_bytes())
        if mode == "pregame" else {}
    )
    venues = dict(zip(games.game_id, games.stadium_id, strict=False))
    out: list[dict[str, Any]] = []
    weeks = sorted(games[(games.season == s) & games.result.notna()].week.unique())
    for w in weeks:
        if max_week is not None and w > max_week:
            continue
        hist_df = games[
            (games.season >= s - 2)
            & ((games.season < s) | ((games.season == s) & (games.week < w)))
        ]
        hist = [game_row(g) for g in hist_df.itertuples()]
        tdf = games[(games.season == s) & (games.week == w) & games.result.notna()]
        tg = [game_row(g, blind) for g in tdf.itertuples()]
        if hide_scores:  # a target's own final score never reaches predict()
            tg = [replace(t, home_score=None, away_score=None) for t in tg]
        if mode == "pregame":  # no archived pre-kickoff forecasts are loaded by this replay
            tg = [replace(t, temp=None, wind=None) for t in tg]
        qb_out = nflverse_qb_out(ij, season=s, week=w)
        dq = depth_proxy(qe, s, w)
        av = {
            (t.game_id, tm): team_availability(sn, ij, team=tm, season=s, week=w)
            for t in tg
            for tm in (t.home, t.away)
        }
        joint = JointInputs(units=un, qbr=qbr, ngs=ngs, depth=depth, qb_out=qb_out, depth_qbs=dq)
        if mode == "scores":
            preds = stats_ensemble.predict(tg, hist, sims=1)
        else:
            preds = stats_ensemble.predict(
                tg, hist, sims=1, team_eff=te, qb_eff=qe, availability=av, joint=joint
            )
        ev = extra_fn(hist, tg, venues) if extra_fn is not None else {}
        form = recent_team_form(tg, hist, te) if mode == "pregame" else {}
        target_by_id = {t.game_id: t for t in tg}
        for p in preds:
            rec = _record(p, s, int(w), mode, ev)
            if mode != "scores":
                rec.update(served_stages(p, tg, qe, sn, ij, un))
            if mode == "pregame":
                rec.update(flatten_recent_form(form[p["game_id"]]))
                rec.update(player_form_features(target_by_id[p["game_id"]], hist, player_games))
            out.append(rec)
        if log is not None:
            log(f"{s} {w} {len(preds)}")
    return pd.DataFrame(out)


def write_atomic_csv(frame: pd.DataFrame, final: Path) -> None:
    """Unique temp file + rename, so a partial table is never readable."""
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name(f".{final.name}.{os.getpid()}.tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, final)
