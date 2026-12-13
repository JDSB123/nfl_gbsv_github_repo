"""Player-identity PBP production features for shadow score-model evaluation.

Not prop projections. Defensive counts are identified tackle involvements on
non-turnover scrimmage plays, not official box-score tackle statistics.
"""

from __future__ import annotations

import csv
import gzip
import io
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from gbsv_nfl.models.recent_form_research import evaluate_feature_residuals
from gbsv_nfl.models.stats_ensemble import GameRow
from gbsv_nfl.models.stats_joint import _t as canonical_team

WINDOW = 5
METRICS = (
    "receiving_yards_per_game", "top_receiver_yards_per_game", "target_hhi",
    "rushing_yards_per_game", "top_rusher_yards_per_game", "rush_hhi",
    "tackle_involvements_per_game", "tackle_hhi",
)
PLAYER_FEATURES = tuple(
    f"player_{side}_{metric}" for side in ("home", "away") for metric in METRICS
)
TACKLE_FIELDS = (
    "solo_tackle_1_player_id", "solo_tackle_2_player_id",
    "assist_tackle_1_player_id", "assist_tackle_2_player_id",
    "assist_tackle_3_player_id", "assist_tackle_4_player_id",
    "tackle_with_assist_1_player_id", "tackle_with_assist_2_player_id",
)
REQUIRED_COLUMNS = frozenset({
    "game_id", "posteam", "defteam", "play_type", "receiver_player_id",
    "rusher_player_id", "receiving_yards", "rushing_yards",
    "pass_attempt", "rush_attempt", "interception", "fumble_lost",
    "solo_tackle_1_player_id", "assist_tackle_1_player_id",
})


@dataclass
class PlayerGame:
    targets: Counter[str] = field(default_factory=Counter)
    receiving: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    rushes: Counter[str] = field(default_factory=Counter)
    rushing: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    tackles: Counter[str] = field(default_factory=Counter)


def _identity(value: str | None) -> str:
    text = (value or "").strip()
    return "" if text.lower() in {"", "na", "nan", "none", "null"} else text


def _number(value: str | None) -> float | None:
    try:
        out = float(value or "")
    except ValueError:
        return None
    return out if math.isfinite(out) else None


def _flag(value: str | None) -> bool:
    return _number(value) == 1.0


def aggregate_players(payload: bytes) -> dict[tuple[str, str], PlayerGame]:
    """Aggregate each game's identified players once, without any market columns."""
    raw: Any = io.BytesIO(payload)
    if payload[:2] == b"\x1f\x8b":
        raw = gzip.GzipFile(fileobj=raw)
    reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"))
    if not REQUIRED_COLUMNS.issubset(reader.fieldnames or []):
        return {}
    games: dict[tuple[str, str], PlayerGame] = {}
    for row in reader:
        gid = _identity(row.get("game_id"))
        off = _identity(row.get("posteam"))
        defense = _identity(row.get("defteam"))
        if not gid or not off or not defense or row.get("play_type") not in {"pass", "run"}:
            continue
        offense_game = games.setdefault((gid, canonical_team(off)), PlayerGame())
        defense_game = games.setdefault((gid, canonical_team(defense)), PlayerGame())
        receiver = _identity(row.get("receiver_player_id"))
        rusher = _identity(row.get("rusher_player_id"))
        if receiver and _flag(row.get("pass_attempt")):
            offense_game.targets[receiver] += 1
            yards = _number(row.get("receiving_yards"))
            if yards is not None:
                offense_game.receiving[receiver] += yards
        if rusher and _flag(row.get("rush_attempt")):
            offense_game.rushes[rusher] += 1
            yards = _number(row.get("rushing_yards"))
            if yards is not None:
                offense_game.rushing[rusher] += yards
        if not (_flag(row.get("interception")) or _flag(row.get("fumble_lost"))):
            ids = {_identity(row.get(name)) for name in TACKLE_FIELDS} - {""}
            defense_game.tackles.update(ids)
    return games


def _hhi(counts: Counter[str]) -> float:
    n = counts.total()
    return sum((value / n) ** 2 for value in counts.values()) if n else 0.0


def _summarize(rows: list[PlayerGame]) -> dict[str, float] | None:
    if len(rows) != WINDOW or any(
        not r.targets or not r.rushes or not r.tackles or not r.receiving or not r.rushing
        for r in rows
    ):
        return None
    totals = PlayerGame()
    for row in rows:
        totals.targets.update(row.targets)
        totals.rushes.update(row.rushes)
        totals.tackles.update(row.tackles)
        for player, yards in row.receiving.items():
            totals.receiving[player] += yards
        for player, yards in row.rushing.items():
            totals.rushing[player] += yards
    return {
        "receiving_yards_per_game": sum(totals.receiving.values()) / WINDOW,
        "top_receiver_yards_per_game": max(totals.receiving.values()) / WINDOW,
        "target_hhi": _hhi(totals.targets),
        "rushing_yards_per_game": sum(totals.rushing.values()) / WINDOW,
        "top_rusher_yards_per_game": max(totals.rushing.values()) / WINDOW,
        "rush_hhi": _hhi(totals.rushes),
        "tackle_involvements_per_game": totals.tackles.total() / WINDOW,
        "tackle_hhi": _hhi(totals.tackles),
    }


def player_form_features(
    target: GameRow, history: list[GameRow], games: dict[tuple[str, str], PlayerGame]
) -> dict[str, float | None]:
    """Use only actual completed same-season prior-week games; no target box-score access."""
    result: dict[str, float | None] = dict.fromkeys(PLAYER_FEATURES)
    for side, team in (("home", target.home), ("away", target.away)):
        key = canonical_team(team)
        past = {
            g.game_id: g for g in history
            if g.completed and g.season == target.season and g.week < target.week
            and g.game_id != target.game_id
            and key in (canonical_team(g.home), canonical_team(g.away))
        }
        ordered = sorted(
            past.values(), key=lambda g: (g.week, g.gameday or "", g.game_id), reverse=True
        )[:WINDOW]
        rows = [games[(g.game_id, key)] for g in ordered if (g.game_id, key) in games]
        summary = _summarize(rows)
        if summary is not None:
            result.update({f"player_{side}_{name}": value for name, value in summary.items()})
    return result


def evaluate_player_production(frame: pd.DataFrame) -> dict[str, Any]:
    return evaluate_feature_residuals(
        frame, PLAYER_FEATURES,
        protocol="player_production_fixed_split_v1",
        coverage_policy="both teams have 5 prior completed games with identified player rows",
    )
