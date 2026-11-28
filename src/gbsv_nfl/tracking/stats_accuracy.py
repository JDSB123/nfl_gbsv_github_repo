"""Live stats-only accuracy tracker for the published pregame predictions.

For every completed game the tracker freezes the *last* board prediction published
strictly before kickoff (``predictions/model=*/run=<ts>/board.json`` ->
``games[].preview``) and scores it against the final score: winner %, margin MAE,
total MAE, Brier and a reliability table. Only stats outputs are scored; market lines
are never read. Frozen pregame rows are cached in a small blob so each run only opens
the boards needed for newly completed games.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from itertools import islice, pairwise
from typing import Any

logger = logging.getLogger(__name__)

BOARD_PREFIX = "predictions/model="
RUN_RE = re.compile(r"run=(\d{8}T\d{6}Z)/board\.json$")
CACHE_BLOB = "tracking/stats_accuracy/season={season}/pregame_predictions.json"
REPORT_BLOB = "tracking/stats_accuracy/season={season}/summary.json"
BINS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.0001)
ARCHIVE_LOOKBACK = timedelta(days=7)
MAX_ARCHIVE_CANDIDATES = 24


def run_time(name: str) -> datetime | None:
    match = RUN_RE.search(name)
    if not match:
        return None
    return datetime.strptime(match.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)


def last_run_before(runs: list[tuple[datetime, str]], kickoff: datetime) -> str | None:
    """Name of the latest board run published strictly before ``kickoff``."""
    best: tuple[datetime, str] | None = None
    for ts, name in runs:
        if ts < kickoff and (best is None or ts > best[0]):
            best = (ts, name)
    return None if best is None else best[1]


def preview_rows(board: dict[str, Any], run_name: str) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for game in board.get("games", []):
        preview = game.get("preview") or {}
        gid = (game.get("game") or {}).get("game_id")
        if not gid or preview.get("predicted_margin") is None:
            continue
        rows[gid] = {
            "game_id": gid,
            "model_id": preview.get("model_id"),
            "predicted_margin": preview.get("predicted_margin"),
            "predicted_total": preview.get("predicted_total"),
            "home_win_prob": preview.get("home_win_prob"),
            "source_run": run_name,
        }
    return rows


def score(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy summary for rows carrying predictions plus ``home_score``/``away_score``."""
    scored = [
        r for r in rows if r.get("home_score") is not None and r.get("away_score") is not None
    ]
    n = len(scored)
    if n == 0:
        return {"games": 0}
    win_hits = mae_m = mae_t = brier = 0.0
    n_t = n_p = 0
    bins: list[dict[str, float]] = [
        {"lo": lo, "hi": min(hi, 1.0), "n": 0, "pred": 0.0, "won": 0.0} for lo, hi in pairwise(BINS)
    ]
    for r in scored:
        margin = float(r["home_score"]) - float(r["away_score"])
        pm = float(r["predicted_margin"])
        win_hits += 1.0 if (pm > 0) == (margin > 0) else 0.0
        mae_m += abs(margin - pm)
        if r.get("predicted_total") is not None:
            mae_t += abs(
                float(r["home_score"]) + float(r["away_score"]) - float(r["predicted_total"])
            )
            n_t += 1
        p = r.get("home_win_prob")
        if p is not None:
            p = float(p)
            outcome = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
            brier += (p - outcome) ** 2
            n_p += 1
            fav = max(p, 1 - p)
            won = outcome if p >= 0.5 else 1 - outcome
            for b in bins:
                if b["lo"] <= fav < (b["hi"] if b["hi"] < 1.0 else 1.0001):
                    b["n"] += 1
                    b["pred"] += fav
                    b["won"] += won
                    break
    table = [
        {
            "bin": f"{b['lo']:.2f}-{b['hi']:.2f}",
            "games": int(b["n"]),
            "mean_pred": round(b["pred"] / b["n"], 4),
            "actual": round(b["won"] / b["n"], 4),
        }
        for b in bins
        if b["n"]
    ]
    return {
        "games": n,
        "winner_pct": round(win_hits / n, 4),
        "margin_mae": round(mae_m / n, 3),
        "total_mae": round(mae_t / n_t, 3) if n_t else None,
        "brier": round(brier / n_p, 4) if n_p else None,
        "calibration": table,
    }


def update_tracker(
    *,
    season: int,
    finals: list[dict[str, Any]],
    list_names: Callable[[str], Iterable[str]],
    download: Callable[[str], bytes | None],
    upload: Callable[[str, bytes], None],
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Freeze pregame predictions for newly final games and publish the season summary.

    ``finals``: dicts with game_id, week, kickoff_utc (aware datetime), home_score, away_score.
    """
    now = now_utc or datetime.now(UTC)
    cache_name = CACHE_BLOB.format(season=season)
    raw = download(cache_name)
    cache: dict[str, dict[str, Any]] = json.loads(raw) if raw else {}
    pending = [f for f in finals if f["game_id"] not in cache]
    loaded: dict[str, dict[str, dict[str, Any]]] = {}
    if pending:
        # The nearest pre-kickoff board might no longer contain the matchup.
        # Search actual archived boards newest first; never invent past forecasts.
        runs = sorted(
            ((ts, n) for n in list_names(BOARD_PREFIX) if (ts := run_time(n)) is not None),
            reverse=True,
        )
        for final in pending:
            kickoff = final["kickoff_utc"]
            earliest = kickoff - ARCHIVE_LOOKBACK
            names = (name for ts, name in runs if earliest <= ts < kickoff)
            for name in islice(names, MAX_ARCHIVE_CANDIDATES):
                if name not in loaded:
                    body = download(name)
                    if not body:
                        loaded[name] = {}
                    else:
                        try:
                            parsed = json.loads(body)
                            loaded[name] = (
                                preview_rows(parsed, name) if isinstance(parsed, dict) else {}
                            )
                        except (TypeError, ValueError, UnicodeError) as error:
                            logger.warning(
                                "Invalid archived board %s: %s", name, type(error).__name__
                            )
                            loaded[name] = {}
                row = loaded[name].get(final["game_id"])
                if row is not None:
                    cache[final["game_id"]] = row
                    break
        upload(cache_name, json.dumps(cache, indent=1, sort_keys=True).encode("utf-8"))
    by_id = {f["game_id"]: f for f in finals}
    rows = [
        {
            **row,
            "week": by_id[g]["week"],
            "home_score": by_id[g]["home_score"],
            "away_score": by_id[g]["away_score"],
        }
        for g, row in cache.items()
        if g in by_id
    ]
    weeks = sorted({r["week"] for r in rows})
    overall = score(rows)
    missing = sorted(set(by_id) - set(cache))
    summary: dict[str, Any] = {
        "schema": "stats_accuracy_live_v1",
        "season": season,
        "generated_at_utc": now.isoformat(),
        "scope": "stats-only pregame predictions (last board run before kickoff); markets not read",
        "overall": overall,
        "coverage": {
            "completed_games": len(by_id),
            "scored_games": int(overall.get("games", 0)),
            "missing_games": len(missing),
            "coverage_fraction": round((len(by_id) - len(missing)) / len(by_id), 4)
            if by_id
            else None,
            "archive_lookback_days": ARCHIVE_LOOKBACK.days,
            "max_archive_candidates_per_game": MAX_ARCHIVE_CANDIDATES,
        },
        "by_week": {str(w): score([r for r in rows if r["week"] == w]) for w in weeks},
        "games_without_pregame_prediction": missing,
    }
    upload(REPORT_BLOB.format(season=season), json.dumps(summary, indent=1).encode("utf-8"))
    return {
        "games": overall.get("games", 0),
        "boards_opened": len(loaded),
        "missing": len(missing),
    }
