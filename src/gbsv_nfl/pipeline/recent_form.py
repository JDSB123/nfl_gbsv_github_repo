"""Current-season completed-game form, with explicit actual PBP coverage.

These summaries are diagnostics and candidate features, not fitted model coefficients.
Week cutoffs match the existing weekly PBP training protocol.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from gbsv_nfl.models.stats_ensemble import GameRow
from gbsv_nfl.models.stats_joint import _t as canonical_team

WINDOWS = (3, 5, 8)
PbpKey = tuple[int, int, str, str]


def recent_team_form(
    targets: Iterable[GameRow], played: Iterable[GameRow], team_eff: Iterable[Any]
) -> dict[str, dict[str, Any]]:
    """Per target, summarize both teams' last N completed prior-week games.

    PBP rows are matched on season, week, offense and opponent, not just league week.
    Missing or ambiguous aggregates remain missing, not zero. No market inputs.
    """
    by_team: dict[tuple[int, str], list[GameRow]] = defaultdict(list)
    seen: set[str] = set()
    for game in played:
        if not game.completed or game.game_id in seen:
            continue
        seen.add(game.game_id)
        for team in (game.home, game.away):
            by_team[(game.season, canonical_team(team))].append(game)
    pbp: dict[PbpKey, list[Any]] = defaultdict(list)
    for row in team_eff:
        if (
            row.plays > 0
            and math.isfinite(row.epa_mean)
            and math.isfinite(row.success_rate)
        ):
            pbp[(
                row.season, row.week, canonical_team(row.offense), canonical_team(row.defense)
            )].append(row)

    def summarize(games: list[GameRow], team: str) -> dict[str, Any]:
        scored: list[float] = []
        allowed: list[float] = []
        offense: list[Any] = []
        defense: list[Any] = []
        for game in games:
            home = canonical_team(game.home) == team
            opponent = canonical_team(game.away if home else game.home)
            if game.home_score is None or game.away_score is None:
                continue
            scored.append(float(game.home_score if home else game.away_score))
            allowed.append(float(game.away_score if home else game.home_score))
            for bucket, key in (
                (offense, (game.season, game.week, team, opponent)),
                (defense, (game.season, game.week, opponent, team)),
            ):
                rows = pbp.get(key, [])
                if len(rows) == 1:
                    bucket.append(rows[0])

        def efficiency(rows: list[Any]) -> dict[str, Any]:
            plays = sum(r.plays for r in rows)
            return {
                "games": len(rows),
                "plays": plays,
                "epa_per_play": round(sum(r.epa_mean * r.plays for r in rows) / plays, 4)
                if plays else None,
                "success_rate": round(sum(r.success_rate * r.plays for r in rows) / plays, 4)
                if plays else None,
            }

        n = len(scored)
        return {
            "games": n,
            "game_ids": [g.game_id for g in games],
            "points_for_per_game": round(sum(scored) / n, 2) if n else None,
            "points_against_per_game": round(sum(allowed) / n, 2) if n else None,
            "margin_per_game": round((sum(scored) - sum(allowed)) / n, 2) if n else None,
            "offense": efficiency(offense),
            "defense_allowed": efficiency(defense),
        }

    result: dict[str, dict[str, Any]] = {}
    for target in targets:
        sides: dict[str, Any] = {}
        for side, raw_team in (("home", target.home), ("away", target.away)):
            team = canonical_team(raw_team)
            games = sorted(
                (g for g in by_team.get((target.season, team), []) if g.week < target.week),
                key=lambda g: (g.week, g.gameday or "", g.game_id),
                reverse=True,
            )
            sides[side] = {
                "team": team,
                "windows": {str(n): summarize(games[:n], team) for n in WINDOWS},
            }
        result[target.game_id] = {
            "schema": "recent_team_form_v1",
            "season": target.season,
            "cutoff_week_exclusive": target.week,
            "usage": "DIAGNOSTIC_CANDIDATE_FEATURES_NOT_FITTED",
            "teams": sides,
        }
    return result
