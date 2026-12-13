"""Stats-only 1H/1Q joint score model (``stats_segment_ridge_v1``).

Predicts each team's first-half and first-quarter points from team-level segment
features built from nflverse play-by-play (prior completed games only): 1Q/1H/FG points
for and against, opening-drive points, 1H pace (plays, Q1 plays, opponent plays), 1H
pass rate (script), 1H offensive/defensive EPA and success rate. Features are
exponentially weighted over each team's prior games (half-life 6 games) and fed to a
ridge regression (coefficients in ``segment_score_coefs``). Market lines are never inputs.

Validation (walk-forward, see docs/audits/SEGMENT_STATS_MODEL_2026-10-20.md): small
score-accuracy gains over league-average / recent-form baselines, but no skill against
1H/1Q closing lines. Outputs are therefore display-only: labelled
``SCORE_LABEL`` and never used for edges, fire ratings or picks while
``SEGMENT_EDGE_GATE_PASSED`` is empty.
"""

from __future__ import annotations

import csv
import gzip
import io
from collections.abc import Iterable, Sequence
from typing import Any

from gbsv_nfl.models.segment_score_coefs import COEFS
from gbsv_nfl.providers.aggregate_cache import cached_aggregate
from gbsv_nfl.providers.nflverse_pbp_efficiency import (
    CURRENT_STATS_TTL_SECONDS,
    PBP_RELEASE_URL,
    _team,
)

SEGMENT_SCORE_MODEL_ID = "stats_segment_ridge_v1"
SCORE_LABEL = "stats prediction - not validated vs market"
VALIDATION_STATUS = "NOT_VALIDATED_VS_MARKET"
VARS: tuple[str, ...] = tuple(COEFS["vars"])
HALFLIFE = float(COEFS["halflife_games"])
# Team-game row: (date, game_id, team, *VARS)
TeamGameRow = tuple[Any, ...]


def _f(value: str | None) -> float | None:
    if value is None or value in ("", "NA"):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _od_points(result: str | None) -> float:
    return 7.0 if result == "Touchdown" else 3.0 if result == "Field goal" else 0.0


def aggregate_segment_pbp(payload: bytes) -> list[TeamGameRow]:
    """One streaming pass over a pbp CSV -> two team-game rows per completed REG/POST game."""
    raw: Any = io.BytesIO(payload)
    if payload[:2] == b"\x1f\x8b":
        raw = gzip.GzipFile(fileobj=raw)
    reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline=""))
    games: dict[str, dict[str, Any]] = {}
    for row in reader:
        if row.get("season_type") not in ("REG", "POST"):
            continue
        gid = row.get("game_id") or ""
        g = games.get(gid)
        if g is None:
            g = games[gid] = {
                "date": row.get("game_date") or "",
                "home": _team(row.get("home_team")),
                "away": _team(row.get("away_team")),
                "score": {1: [0.0, 0.0], 2: [0.0, 0.0], 4: [0.0, 0.0]},
                "t": {},
                "first_drive": {},
                "drive_result": {},
            }
        qtr = int(_f(row.get("qtr")) or 0)
        hs, as_ = _f(row.get("total_home_score")), _f(row.get("total_away_score"))
        for q, acc in g["score"].items():
            if qtr <= q or q == 4:
                if hs is not None:
                    acc[0] = max(acc[0], hs)
                if as_ is not None:
                    acc[1] = max(acc[1], as_)
        off, dfn = _team(row.get("posteam")), _team(row.get("defteam"))
        if not off:
            continue
        drive = _f(row.get("fixed_drive"))
        if drive is not None:
            g["drive_result"].setdefault((off, drive), row.get("fixed_drive_result"))
            if qtr == 1:
                prev = g["first_drive"].get(off)
                g["first_drive"][off] = drive if prev is None else min(prev, drive)
        if qtr > 2 or row.get("play_type") not in ("pass", "run"):
            continue
        for team, side in ((off, "o"), (dfn, "d")):
            t = g["t"].setdefault(
                team,
                {
                    "plays": 0,
                    "q1": 0,
                    "pass": 0.0,
                    "epa": [0.0, 0],
                    "depa": [0.0, 0],
                    "succ": [0.0, 0],
                },
            )
            epa = _f(row.get("epa"))
            if side == "o":
                t["plays"] += 1
                t["q1"] += qtr == 1
                t["pass"] += _f(row.get("pass")) or 0.0
                succ = _f(row.get("success"))
                if epa is not None:
                    t["epa"][0] += epa
                    t["epa"][1] += 1
                if succ is not None:
                    t["succ"][0] += succ
                    t["succ"][1] += 1
            elif epa is not None:
                t["depa"][0] += epa
                t["depa"][1] += 1
    out: list[TeamGameRow] = []
    for gid, g in games.items():
        s = g["score"]
        for team, opp, i in ((g["home"], g["away"], 0), (g["away"], g["home"], 1)):
            t = g["t"].get(team) or {}
            o = g["t"].get(opp) or {}
            fd = g["first_drive"].get(team)
            fo = g["first_drive"].get(opp)
            od = _od_points(g["drive_result"].get((team, fd))) if fd is not None else 0.0
            oa = _od_points(g["drive_result"].get((opp, fo))) if fo is not None else 0.0

            def m(acc: Any) -> float | None:
                return acc[0] / acc[1] if acc and acc[1] else None

            plays = t.get("plays", 0)
            vals = {
                "q1_for": s[1][i],
                "q1_ag": s[1][1 - i],
                "h1_for": s[2][i],
                "h1_ag": s[2][1 - i],
                "fg_for": s[4][i],
                "fg_ag": s[4][1 - i],
                "od_for": od,
                "od_ag": oa,
                "plays": float(plays),
                "q1plays": float(t.get("q1", 0)),
                "passr": (t.get("pass", 0.0) / plays) if plays else None,
                "epa": m(t.get("epa")),
                "dEpa": m(t.get("depa")),
                "succ": m(t.get("succ")),
                "opp_plays": float(o.get("plays", 0)),
            }
            out.append((g["date"], gid, team, *[vals[v] for v in VARS]))
    return out


def team_features(rows: Iterable[TeamGameRow], before: str) -> dict[str, dict[str, float]]:
    """EWMA (half-life ``HALFLIFE`` games) of each team's games dated strictly before ``before``."""
    by_team: dict[str, list[TeamGameRow]] = {}
    for r in rows:
        if str(r[0]) < before:
            by_team.setdefault(str(r[2]), []).append(r)
    decay = 0.5 ** (1.0 / HALFLIFE)
    out: dict[str, dict[str, float]] = {}
    for team, games in by_team.items():
        games.sort(key=lambda r: (str(r[0]), str(r[1])))
        feats: dict[str, float] = {}
        for j, v in enumerate(VARS):
            num = den = 0.0
            w = 1.0
            for r in reversed(games):
                x = r[3 + j]
                if x is not None:
                    num += w * float(x)
                    den += w
                w *= decay
            feats[v] = num / den if den else float(COEFS["raw_means"][v])
        out[team] = feats
    return out


def predict_team_points(
    seg: str, offense: dict[str, float] | None, defense: dict[str, float] | None, is_home: bool
) -> float:
    spec = COEFS["segments"][seg]
    means = COEFS["raw_means"]
    total = float(spec["intercept"])
    cols = zip(spec["columns"], spec["mean"], spec["scale"], spec["coef"], strict=True)
    for col, mu, sd, b in cols:
        if col == "is_home":
            x = 1.0 if is_home else 0.0
        else:
            src = offense if col.startswith("o_") else defense
            v = col[4:]  # "o_f_<var>" / "d_f_<var>"
            x = float((src or {}).get(v, means[v]))
        total += b * (x - mu) / sd
    return max(total, 0.0)


def predict_segment_scores(
    rows: Sequence[TeamGameRow], home: str, away: str, game_date: str
) -> dict[str, tuple[float, float]]:
    """{"1h"|"1q": (home_pts, away_pts)} for one game from prior team-game rows."""
    feats = team_features(rows, game_date)
    h, a = feats.get(home), feats.get(away)
    if h is None or a is None:
        return {}
    return {
        key: (predict_team_points(seg, h, a, True), predict_team_points(seg, a, h, False))
        for seg, key in (("h1", "1h"), ("q1", "1q"))
    }


def fetch_segment_rows(client: Any, seasons: Iterable[int]) -> list[TeamGameRow]:
    """Team-game segment rows for ``seasons`` (memory -> blob cache -> nflverse download)."""
    rows: list[TeamGameRow] = []
    for season in seasons:

        def build(season: int = season) -> list[list[Any]]:
            response = client.get(PBP_RELEASE_URL.format(season=season))
            response.raise_for_status()
            data = [list(r) for r in aggregate_segment_pbp(response.content)]
            del response
            return data

        data = cached_aggregate(
            "pbp_segment_scores_v1", season, build, ttl_seconds=CURRENT_STATS_TTL_SECONDS
        )
        rows.extend(tuple(r) for r in data)
    return rows
