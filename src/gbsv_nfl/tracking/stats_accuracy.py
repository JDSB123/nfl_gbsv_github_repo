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
import math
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
EVIDENCE_PREFIX = "accuracy_archive/season={season}/"
CAPTURE_HORIZON = timedelta(hours=24)
MAX_PUBLISH_DELAY = timedelta(hours=2)


def _timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    return stamp.astimezone(UTC) if stamp.tzinfo is not None else None


def _number(value: Any) -> float | None:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    ):
        return float(value)
    return None


def _probability(value: Any) -> float | None:
    p = _number(value)
    return p if p is not None and 0 <= p <= 1 else None


PERIODS = ("1H", "1Q")


def _release_revision(board: dict[str, Any]) -> str | None:
    release = board.get("release") or {}
    revision = release.get("source_revision")
    if (
        release.get("status") == "VERIFIED"
        and isinstance(revision, str)
        and re.fullmatch(r"[0-9a-f]{40}", revision)
    ):
        return revision
    return None


def _wilson95(hits: float, n: int) -> list[float] | None:
    """Nominal Wilson interval for binary results, not an individual prediction interval."""
    if n <= 0:
        return None
    z = 1.959963984540054
    p = hits / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _period_predictions(preview: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract only stats scores and stats-only outcome probabilities."""
    out: dict[str, dict[str, Any]] = {}
    segments = preview.get("segments") or {}
    for period in PERIODS:
        row = segments.get(period) or {}
        margin = _number(row.get("predicted_margin"))
        total = _number(row.get("predicted_total"))
        if margin is None or total is None:
            continue
        out[period] = {
            "model_id": row.get("model_id"),
            "predicted_margin": margin,
            "predicted_total": total,
            "stats_home_win_prob": _probability(row.get("stats_home_win_prob")),
            "probability_method": row.get("stats_win_prob_method") or row.get("probability_method"),
            "score_validation_status": row.get("score_validation_status"),
        }
    return out


def archive_published_board(
    board: dict[str, Any],
    upload: Callable[[str, bytes], None],
    *,
    published_at: datetime,
) -> int:
    """Persist a compact independent copy only after the latest board upload succeeds.

    Both board generation and confirmed publication must precede kickoff. Limit to
    games starting within 24 hours, to keep the long-lived evidence small.
    """
    generated = _timestamp(board.get("generated_at_utc"))
    if (
        generated is None
        or not isinstance(board.get("season"), int)
        or generated > published_at
        or published_at - generated > MAX_PUBLISH_DELAY
    ):
        return 0
    games = []
    for entry in board.get("games", []):
        game = entry.get("game") or {}
        preview = entry.get("preview") or {}
        kickoff = _timestamp(game.get("kickoff_utc"))
        if (
            not game.get("game_id")
            or kickoff is None
            or not published_at < kickoff <= published_at + CAPTURE_HORIZON
            or _number(preview.get("predicted_margin")) is None
        ):
            continue
        games.append({
            "game": {"game_id": game["game_id"], "kickoff_utc": kickoff.isoformat()},
            "preview": {
                "model_id": preview.get("model_id"),
                "predicted_margin": preview.get("predicted_margin"),
                "predicted_total": preview.get("predicted_total"),
                "home_win_prob": preview.get("home_win_prob"),
                "home_win_prob_method": preview.get("home_win_prob_method"),
                "market_inputs_used": preview.get("market_inputs_used"),
                "segments": _period_predictions(preview),
            },
        })
    if not games:
        return 0
    prefix = EVIDENCE_PREFIX.format(season=board["season"])
    run = published_at.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    body = {
        "schema": "published_pregame_evidence_v1",
        "season": board["season"],
        "generated_at_utc": generated.isoformat(),
        "published_at_utc": published_at.isoformat(),
        "coefficient_version": board.get("coefficient_version"),
        "release": board.get("release"),
        "games": games,
    }
    upload(f"{prefix}run={run}/board.json", json.dumps(body, separators=(",", ":")).encode())
    return len(games)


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
        if not gid or _number(preview.get("predicted_margin")) is None:
            continue
        # Compact evidence has an explicit publication timestamp; older board archives
        # only have a run timestamp and are retained as a separately labelled fallback.
        published = _timestamp(board.get("published_at_utc"))
        kickoff = _timestamp((game.get("game") or {}).get("kickoff_utc"))
        if run_name.startswith("accuracy_archive/") and (
            published is None or kickoff is None or published >= kickoff
        ):
            continue
        rows[gid] = {
            "game_id": gid,
            "model_id": preview.get("model_id"),
            "coefficient_version": board.get("coefficient_version"),
            "source_revision": _release_revision(board),
            "market_inputs_used": preview.get("market_inputs_used"),
            "probability_method": preview.get("home_win_prob_method"),
            "predicted_margin": _number(preview.get("predicted_margin")),
            "predicted_total": _number(preview.get("predicted_total")),
            "home_win_prob": _probability(preview.get("home_win_prob")),
            "segments": _period_predictions(preview),
            "source_run": run_name,
            "published_at_utc": None if published is None else published.isoformat(),
            "publication_verified": published is not None and kickoff is not None
            and published < kickoff,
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
    win_hits = mae_m = mae_t = brier = log_loss = 0.0
    n_t = n_p = n_winner = ties = 0
    baseline_brier = 0.0
    bins: list[dict[str, float]] = [
        {
            "lo": lo, "hi": min(hi, 1.0), "n": 0, "pred": 0.0, "won": 0.0,
            "decisive_n": 0, "decisive_won": 0.0,
        }
        for lo, hi in pairwise(BINS)
    ]
    for r in scored:
        margin = float(r["home_score"]) - float(r["away_score"])
        pm = float(r["predicted_margin"])
        if margin == 0:
            ties += 1
        else:
            n_winner += 1
            win_hits += 0.5 if pm == 0 else float((pm > 0) == (margin > 0))
        mae_m += abs(margin - pm)
        if r.get("predicted_total") is not None:
            mae_t += abs(
                float(r["home_score"]) + float(r["away_score"]) - float(r["predicted_total"])
            )
            n_t += 1
        p = _probability(r.get("home_win_prob"))
        if p is not None:
            outcome = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
            brier += (p - outcome) ** 2
            baseline_brier += (0.5 - outcome) ** 2
            clipped = min(max(p, 1e-6), 1 - 1e-6)
            log_loss -= outcome * math.log(clipped) + (1 - outcome) * math.log(1 - clipped)
            n_p += 1
            fav = max(p, 1 - p)
            won = outcome if p >= 0.5 else 1 - outcome
            for b in bins:
                if b["lo"] <= fav < (b["hi"] if b["hi"] < 1.0 else 1.0001):
                    b["n"] += 1
                    b["pred"] += fav
                    b["won"] += won
                    if margin != 0:
                        b["decisive_n"] += 1
                        b["decisive_won"] += won
                    break
    table = [
        {
            "bin": f"{b['lo']:.2f}-{b['hi']:.2f}",
            "games": int(b["n"]),
            "mean_pred": round(b["pred"] / b["n"], 4),
            "actual": round(b["won"] / b["n"], 4),
            "calibration_gap": round((b["pred"] - b["won"]) / b["n"], 4),
            "decisive_games": int(b["decisive_n"]),
            "decisive_hit_rate": (
                round(b["decisive_won"] / b["decisive_n"], 4) if b["decisive_n"] else None
            ),
            "decisive_hit_rate_wilson95": _wilson95(
                b["decisive_won"], int(b["decisive_n"])
            ),
        }
        for b in bins
        if b["n"]
    ]
    return {
        "games": n,
        "winner_pct": round(win_hits / n_winner, 4) if n_winner else None,
        "decisive_games": n_winner,
        "tied_games": ties,
        "probability_games": n_p,
        "log_loss": round(log_loss / n_p, 4) if n_p else None,
        "verified_publication_games": sum(r.get("publication_verified") is True for r in scored),
        "margin_mae": round(mae_m / n, 3),
        "total_mae": round(mae_t / n_t, 3) if n_t else None,
        "brier": round(brier / n_p, 4) if n_p else None,
        "brier_baseline_50pct": round(baseline_brier / n_p, 4) if n_p else None,
        "brier_skill_vs_50pct": (
            round(1 - brier / baseline_brier, 4) if baseline_brier > 0 else None
        ),
        "log_loss_baseline_50pct": round(math.log(2), 4) if n_p else None,
        "expected_calibration_error": (
            round(sum(abs(b["pred"] - b["won"]) for b in bins) / n_p, 4)
            if n_p else None
        ),
        "calibration": table,
    }


def confidence_evidence(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Separate verified live evidence from legacy data, and never pool model revisions.

    This is descriptive out-of-sample evidence, not a new fitted calibration or grade.
    The strict cohorts require both a verified publication and a stats-only input flag.
    """
    verified = [r for r in rows if r.get("publication_verified") is True]
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    excluded = 0
    for row in verified:
        model = row.get("model_id")
        version = row.get("coefficient_version")
        revision = row.get("source_revision")
        method = row.get("probability_method")
        if (
            row.get("market_inputs_used") is not False
            or not model
            or version is None
            or not revision
            or not method
            or _probability(row.get("home_win_prob")) is None
        ):
            excluded += 1
            continue
        key = (str(model), str(version), str(revision), str(method))
        groups.setdefault(key, []).append(row)
    cohorts = [
        {
            "model_id": key[0],
            "coefficient_version": key[1],
            "source_revision": key[2],
            "probability_method": key[3],
            "metrics": score(group),
        }
        for key, group in sorted(groups.items())
    ]
    return {
        "status": "DESCRIPTIVE_EVIDENCE_ONLY",
        "reliability_grade": None,
        "verified_publication": score(verified),
        "excluded_missing_or_uncertified_provenance": excluded,
        "legacy_or_unverified_games": len(rows) - len(verified),
        "cohorts": cohorts,
        "interval_policy": "nominal Wilson 95% on decisive games; assumes independent games",
        "baseline_policy": "constant 0.5, not a market or strength-of-schedule benchmark",
    }


def _period_summary(
    rows: list[dict[str, Any]], finals: dict[str, dict[str, Any]], period: str
) -> dict[str, Any]:
    """Score frozen period predictions against independently joined period outcomes."""
    available = 0
    missing_actual = 0
    scored: list[dict[str, Any]] = []
    for row in rows:
        pred = (row.get("segments") or {}).get(period)
        if not pred:
            continue
        available += 1
        actual = (finals[row["game_id"]].get("period_scores") or {}).get(period) or {}
        if actual.get("home_score") is None or actual.get("away_score") is None:
            missing_actual += 1
            continue
        scored.append({
            **pred,
            "home_win_prob": pred.get("stats_home_win_prob"),
            "home_score": actual["home_score"],
            "away_score": actual["away_score"],
            "publication_verified": row.get("publication_verified"),
            "source_revision": row.get("source_revision"),
            "coefficient_version": row.get("coefficient_version"),
            "market_inputs_used": row.get("market_inputs_used"),
        })
    return {
        "completed_games": len(finals),
        "games_with_frozen_period_prediction": available,
        "missing_period_prediction": len(finals) - available,
        "missing_period_outcome": missing_actual,
        "overall": score(scored),
        "confidence_evidence": confidence_evidence(scored),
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
        # Prefer publication-verified evidence; retain legacy archives as fallback
        # for games predating the new archive. No historical forecast reconstruction.
        evidence_prefix = EVIDENCE_PREFIX.format(season=season)
        evidence_runs = sorted(
            ((ts, n) for n in list_names(evidence_prefix) if (ts := run_time(n)) is not None),
            reverse=True,
        )
        legacy_runs = sorted(
            ((ts, n) for n in list_names(BOARD_PREFIX) if (ts := run_time(n)) is not None),
            reverse=True,
        )
        for final in pending:
            kickoff = final["kickoff_utc"]
            earliest = kickoff - ARCHIVE_LOOKBACK
            names = (
                name
                for group in (evidence_runs, legacy_runs)
                for name in islice(
                    (name for ts, name in group if earliest <= ts < kickoff),
                    MAX_ARCHIVE_CANDIDATES,
                )
            )
            for name in names:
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
                    published = _timestamp(row.get("published_at_utc"))
                    if published is not None and published >= kickoff:
                        continue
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
        "scope": "stats-only pregame predictions; verified publication preferred; markets not read",
        "tie_policy": "exclude ties from winner accuracy; half outcome in probability scores",
        "overall": overall,
        "confidence_evidence": confidence_evidence(rows),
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
        "by_model": {
            model: score([r for r in rows if str(r.get("model_id") or "unknown") == model])
            for model in sorted({str(r.get("model_id") or "unknown") for r in rows})
        },
        "games_without_pregame_prediction": missing,
        "period_accuracy": {
            period: _period_summary(rows, by_id, period) for period in PERIODS
        },
    }
    upload(REPORT_BLOB.format(season=season), json.dumps(summary, indent=1).encode("utf-8"))
    return {
        "games": overall.get("games", 0),
        "boards_opened": len(loaded),
        "missing": len(missing),
    }
