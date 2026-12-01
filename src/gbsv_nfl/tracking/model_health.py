"""Live model health: do the served fires beat the close, is the model calibrated, is data fresh.

Computed daily (``function_app.model_health_timer``) from the board-published ledger, the
archived boards and realized outcomes; written to ``models/health/latest.json`` (+ a dated
copy under ``models/health/history/``) and ``models/health/fire_status.json`` (read by the next
board build). One compact ``MODEL_HEALTH:`` line is logged per run, at WARNING when any breach is
present so log sampling never drops it (alerted in ``infra/log_alerts.bicep``).

Per segment x market (all 15 cells, empty ones included):

* **Fires vs the close**: the ledger's frozen first entry per game x cell
  (``dedupe_game_market``) is joined to the fire rating the board published with that entry
  (``fire_ratings[market]`` of the archived board run whose ``run_id`` is the entry's
  publication second). Probability CLV is the ledger's ``clv_probability``
  (``same_book_two_sided_v2``) signed to the fire's side (the ledger records the book's primary
  side; the opposite side's two-way no-vig CLV is its negative). Reported for fires
  (rating >= 2) overall and per rating bucket with a (season, week) cluster-bootstrap 95% CI
  (``live_clv.describe`` for the per-record distribution).
* **Hit rate and flat ROI at the close**: fires graded by the ledger's ``selected_side_v2``
  method only (legacy grades are counted in ``legacy_grades_excluded``; pushes excluded). ROI
  only where the close is at the entry line (``roi_excluded_line_moved`` counts the rest), since
  ``won`` is graded at the entry line. ROI is per unit
  at the *no-vig* closing price of the fire's side (``won / p_close - 1``): the ledger keeps the
  closing two-way no-vig probability for both sides but the closing American price only for the
  primary side, so the vig-inclusive ROI is not available for every fire.
* **Calibration**: log loss and Brier of the published value probability of the rated side vs
  the realized outcome, against the entry market two-way no-vig. The published value
  probability is the ledger entry's no-vig probability of that side plus the board's published
  ``edge_prob`` (the board's edge is against its displayed book, the ledger's entry against the
  cell's book; ``approximation`` says so in the report).
* **FG projection MAE vs the close**: published FG margin/total of the attributed board vs the
  final score, next to the closing line's own error on the same games.
* **Freshness**: board age, newest quote age on the latest board (only breached when a game
  kicks off within 7 days), FG and 1H/1Q grading lag, finals without a close.

Nothing is imputed: a record without a comparable close, a grade or an attributable board is
counted with its reason and left out of the statistic.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from gbsv_nfl.domain.markets import MARKETS, SEGMENTS
from gbsv_nfl.evaluation import live_clv
from gbsv_nfl.tracking import fire_status as fs
from gbsv_nfl.tracking.ledger import (
    GRADING_METHOD,
    BetRecord,
    dedupe_game_market,
    is_priced,
)
from gbsv_nfl.tracking.stats_accuracy import BOARD_PREFIX, run_time

logger = logging.getLogger(__name__)

HEALTH_SCHEMA = "gbsv-nfl-model-health-v1"
LATEST_BLOB = "models/health/latest.json"
HISTORY_PREFIX = "models/health/history"
EVIDENCE_BLOB = "models/health/fire_evidence/season={season}.json"
LATEST_BOARD_BLOB = "predictions/latest.json"
LOG_TAG = "MODEL_HEALTH:"
# Daily runs: an entry whose board archive is missing or unreadable is retried for two weeks.
MAX_ATTRIBUTION_ATTEMPTS = 14
Z_CRIT = 1.959963984540054
P_CLIP = 1e-4
# Breach thresholds (pre-registered with the fire rule; ADR_MODEL_LIFECYCLE).
THRESHOLDS: dict[str, float] = {
    "board_age_hours": 8.0,  # the board refreshes at least every 6 h
    "odds_age_hours": 26.0,  # hourly capture; only when a game kicks off within 7 days
    "upcoming_window_hours": 168.0,
    "fg_grading_lag_hours": 48.0,  # daily post-game enrichment
    "period_grading_lag_hours": 72.0,  # 1H/1Q wait for nflverse pbp
    "close_missing_after_hours": 24.0,
    "calibration_min_rows": 100,
    # Monitoring amendment 2026-11-30: a first entry published in the last 7 days, at least
    # 6 h ago (the archive upload and the next board run have happened), whose board archive
    # was not found is a breach (fire evidence would otherwise be lost silently).
    "attribution_grace_hours": 6.0,
    "attribution_window_hours": 168.0,
}
_SIDES = {
    "home_cover": "home",
    "away_cover": "away",
    "home_ml": "home",
    "away_ml": "away",
    "over": "over",
    "under": "under",
}
_OPPOSITE = {"home": "away", "away": "home", "over": "under", "under": "over"}


def _quoted(record: BetRecord) -> bool:
    return is_priced(record)


def _key(record: BetRecord) -> str:
    return f"{record.game_id}|{record.segment}|{record.market}"


# --- attribution -----------------------------------------------------------------------------


def fire_block(board: Mapping[str, Any], game_id: str, segment: str, market: str) -> Any:
    """The fire rating the board published for one cell (None if the board lacks it)."""
    for entry in board.get("games") or []:
        if not isinstance(entry, dict) or (entry.get("game") or {}).get("game_id") != game_id:
            continue
        preview = entry.get("preview") or {}
        row = preview if segment == "FG" else (preview.get("segments") or {}).get(segment) or {}
        block = (row.get("fire_ratings") or {}).get(market)
        if not isinstance(block, dict):
            return None
        served = block.get("rating")
        # A FIRE_SUSPENDED market hides the served rating (``fire_status.apply_to_preview``
        # moves it to ``suspended_rating``). Monitoring keeps scoring the underlying fire so
        # a suspension can lift on new evidence; the board keeps showing it hidden.
        underlying = served if served is not None else block.get("suspended_rating")
        return {
            "rating": underlying,
            "served_rating": served,
            "suspended": served is None and block.get("suspended_rating") is not None,
            "side": _SIDES.get(str(block.get("side"))),
            "edge_prob": block.get("edge_prob"),
            "status": block.get("status"),
            "predicted_margin": preview.get("predicted_margin"),
            "predicted_total": preview.get("predicted_total"),
        }
    return None


def attribute_fires(
    first: Iterable[BetRecord],
    cache: dict[str, Any],
    board_for: Callable[[datetime], Mapping[str, Any] | None],
) -> int:
    """Freeze the publishing board's fire for every first entry; returns boards opened.

    The fire recorded on the ledger entry itself (``entry_fire``) is used when present; only
    older entries fall back to the board archive (deleted after 7 days by the storage
    lifecycle rule). An entry whose board was found is frozen for good; an entry whose archive
    was missing or unreadable is retried on later runs, at most ``MAX_ATTRIBUTION_ATTEMPTS``
    times. An entry republished at a new time (an upgraded unpriced entry) is re-attributed.
    """
    opened: dict[datetime, Mapping[str, Any] | None] = {}
    for record in first:
        key = _key(record)
        stamp = record.published_at_utc.astimezone(UTC).replace(microsecond=0)
        prior = cache.get(key)
        if prior is not None and prior.get("published_at_utc") not in (None, stamp.isoformat()):
            prior = None  # the entry changed (unpriced -> priced): attribute it afresh
        if record.entry_fire is not None and (prior is None or not prior.get("board_found")):
            cache[key] = {
                "published_at_utc": stamp.isoformat(),
                "board_found": True,
                "source": "ledger_entry",
                "fire": record.entry_fire or None,
                "attempts": 1,
            }
            continue
        if prior is not None and (
            prior.get("board_found") or int(prior.get("attempts", 1)) >= MAX_ATTRIBUTION_ATTEMPTS
        ):
            continue
        if stamp not in opened:
            opened[stamp] = board_for(stamp)
        board = opened[stamp]
        block = (
            None
            if board is None
            else fire_block(board, record.game_id, record.segment, record.market)
        )
        cache[key] = {
            "published_at_utc": stamp.isoformat(),
            "board_found": board is not None,
            "source": "board_archive",
            "fire": block,
            "attempts": (int(prior.get("attempts", 1)) + 1) if prior is not None else 1,
        }
    return sum(1 for b in opened.values() if b is not None)


# --- per-record evidence -----------------------------------------------------------------------


def evidence_rows(
    first: Iterable[BetRecord], attributions: Mapping[str, Any], *, as_of: datetime
) -> list[dict[str, Any]]:
    rows = []
    for record in first:
        att = attributions.get(_key(record)) or {}
        fire = att.get("fire") or {}
        side = fire.get("side")
        own = record.selection_side
        sign = (
            1 if side is not None and side == own else -1 if _OPPOSITE.get(own or "") == side else 0
        )
        status, reason = live_clv.clv_status(record, as_of_utc=as_of)
        clv = None
        if sign and status == live_clv.STATUS_COMPARABLE and record.clv_probability is not None:
            clv = sign * float(record.clv_probability)
        won = None
        legacy_grade = record.won is not None and record.grading_method != GRADING_METHOD
        if (
            sign
            and not legacy_grade
            and record.won is not None
            and record.result in ("win", "loss")
        ):
            won = bool(record.won) if sign == 1 else not bool(record.won)
        # ``won`` is graded at the entry line; a no-vig close is only a price for that same
        # bet when the line did not move (moneyline: no line).
        same_line = record.closing_line == record.line

        def side_p(p: float | None, sign: int = sign) -> float | None:
            if p is None or not sign:
                return None
            return float(p) if sign == 1 else 1.0 - float(p)

        p_entry = side_p(record.opening_no_vig_probability)
        p_close = side_p(record.closing_no_vig_probability)
        edge = fire.get("edge_prob")
        p_model = (
            min(max(p_entry + float(edge), P_CLIP), 1 - P_CLIP)
            if p_entry is not None and isinstance(edge, (int, float))
            else None
        )
        rows.append(
            {
                "key": _key(record),
                "segment": record.segment,
                "market": record.market,
                "season": record.season,
                "week": record.week,
                "kickoff_utc": record.kickoff_utc,
                "settled": record.kickoff_utc <= as_of,
                "rating": fire.get("rating"),
                "board_found": bool(att.get("board_found")),
                "sign": sign,
                "clv": clv,
                "clv_reason": reason if clv is None else None,
                "won": won,
                "legacy_grade": bool(sign) and legacy_grade,
                "same_line_close": same_line,
                "p_entry": p_entry,
                "p_close": p_close,
                "p_model": p_model,
                "record": record,
                "fire": fire,
            }
        )
    return rows


def _ll(p: float, y: bool) -> float:
    q = min(max(p, 1e-12), 1 - 1e-12)
    return -math.log(q if y else 1 - q)


def _paired(diff: Sequence[float], clusters: Sequence[Any]) -> dict[str, Any] | None:
    if len(diff) < 2:
        return None
    from gbsv_nfl.models.model_fixes_round2 import mean_se_raw

    return mean_se_raw(list(diff), list(clusters))


def _cluster(row: Mapping[str, Any]) -> tuple[int, int]:
    return int(row["season"]), int(row["week"] or 0)


def _fire_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    clv_rows = [r for r in rows if r["clv"] is not None]
    values = [float(r["clv"]) for r in clv_rows]
    rule = fs.FIRE_STATUS_RULE
    ci = fs.cluster_bootstrap_ci(
        values,
        [_cluster(r) for r in clv_rows],
        samples=int(rule["bootstrap"]["samples"]),
        seed=int(rule["bootstrap"]["seed"]),
        confidence=float(rule["confidence"]),
    )
    graded = [r for r in rows if r["won"] is not None]
    priced = [r for r in graded if r["p_close"] is not None and 0 < float(r["p_close"]) < 1]
    roi = [
        (1.0 / float(r["p_close"]) - 1.0) if r["won"] else -1.0
        for r in priced
        if r["same_line_close"]
    ]
    return {
        "n": len(rows),
        "clv_probability": live_clv.describe(values),
        "clv_cluster_ci95": None if ci is None else {"low": ci[0], "high": ci[1]},
        "n_graded": len(graded),
        "hit_rate": (sum(1 for r in graded if r["won"]) / len(graded)) if graded else None,
        "n_roi": len(roi),
        "flat_roi_at_no_vig_close": (sum(roi) / len(roi)) if roi else None,
        "roi_excluded_line_moved": sum(1 for r in priced if not r["same_line_close"]),
        "legacy_grades_excluded": sum(1 for r in rows if r["legacy_grade"]),
        "missing_clv_reasons": _counts(r["clv_reason"] for r in rows if r["clv"] is None),
    }


def _counts(values: Iterable[Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items()))


def _calibration(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    use = [
        r
        for r in rows
        if r["settled"]
        and r["won"] is not None
        and r["p_model"] is not None
        and r["p_entry"] is not None
    ]
    out: dict[str, Any] = {
        "n": len(use),
        "approximation": "value probability = ledger entry no-vig of the rated side + the "
        "board's published edge_prob (board edge is vs its displayed book)",
    }
    if not use:
        return out
    model = [_ll(float(r["p_model"]), bool(r["won"])) for r in use]
    market = [_ll(float(r["p_entry"]), bool(r["won"])) for r in use]
    out.update(
        log_loss_model=float(np.mean(model)),
        log_loss_market_entry=float(np.mean(market)),
        brier_model=float(np.mean([(float(r["p_model"]) - r["won"]) ** 2 for r in use])),
        brier_market_entry=float(np.mean([(float(r["p_entry"]) - r["won"]) ** 2 for r in use])),
        paired_log_loss_model_minus_market=_paired(
            [m - k for m, k in zip(model, market, strict=True)], [_cluster(r) for r in use]
        ),
    )
    return out


def _projection_mae(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """FG margin/total MAE of the attributed board projection vs the closing line's MAE."""
    out: dict[str, Any] = {}
    for market, kind in (("spread", "margin"), ("total", "total")):
        model, close = [], []
        for r in rows:
            rec: BetRecord = r["record"]
            if r["segment"] != "FG" or r["market"] != market or rec.closing_line is None:
                continue
            hs, as_ = rec.result_home_score, rec.result_away_score
            pred = (r["fire"] or {}).get(f"predicted_{kind}")
            if hs is None or as_ is None or not isinstance(pred, (int, float)):
                continue
            if kind == "margin":
                actual = hs - as_
                if rec.selection_side not in ("home", "away"):
                    continue
                close_pred = -rec.closing_line if rec.selection_side == "home" else rec.closing_line
            else:
                actual = hs + as_
                close_pred = rec.closing_line
            model.append(abs(float(pred) - actual))
            close.append(abs(float(close_pred) - actual))
        out[kind] = {
            "n": len(model),
            "mae_model": float(np.mean(model)) if model else None,
            "mae_close": float(np.mean(close)) if close else None,
        }
    return out


def _parse(ts: Any) -> datetime | None:
    if not isinstance(ts, str):
        return None
    try:
        parsed = datetime.fromisoformat(ts)
    except ValueError:
        return None
    return parsed.astimezone(UTC) if parsed.utcoffset() is not None else None


def freshness(
    latest_board: Mapping[str, Any] | None,
    first: Sequence[BetRecord],
    *,
    now: datetime,
) -> dict[str, Any]:
    out: dict[str, Any] = {"thresholds": THRESHOLDS}
    generated = _parse((latest_board or {}).get("generated_at_utc"))
    out["board_generated_at_utc"] = None if generated is None else generated.isoformat()
    out["board_age_hours"] = None if generated is None else (now - generated).total_seconds() / 3600
    quotes, upcoming = [], 0
    horizon = now + timedelta(hours=THRESHOLDS["upcoming_window_hours"])
    for entry in (latest_board or {}).get("games") or []:
        if not isinstance(entry, dict):
            continue
        kickoff = _parse((entry.get("game") or {}).get("kickoff_utc"))
        if kickoff is not None and now < kickoff <= horizon:
            upcoming += 1
        for cell in entry.get("cells") or []:
            ts = _parse((cell or {}).get("quote_timestamp_utc"))
            if ts is not None and ts <= now:
                quotes.append(ts)
    newest = max(quotes) if quotes else None
    out["newest_quote_utc"] = None if newest is None else newest.isoformat()
    out["odds_age_hours"] = None if newest is None else (now - newest).total_seconds() / 3600
    out["upcoming_games_7d"] = upcoming

    def lag(records: Iterable[BetRecord], hours: float) -> dict[str, Any]:
        late = [
            r for r in records if r.result is None and r.kickoff_utc < now - timedelta(hours=hours)
        ]
        oldest = min((r.kickoff_utc for r in late), default=None)
        return {
            "ungraded_records": len(late),
            "oldest_kickoff_utc": None if oldest is None else oldest.isoformat(),
        }

    out["fg_grading"] = lag(
        (r for r in first if r.segment == "FG"), THRESHOLDS["fg_grading_lag_hours"]
    )
    out["period_grading"] = lag(
        (r for r in first if r.segment in ("1H", "1Q")), THRESHOLDS["period_grading_lag_hours"]
    )
    cutoff = now - timedelta(hours=THRESHOLDS["close_missing_after_hours"])
    out["finals_without_close"] = sum(
        1 for r in first if r.kickoff_utc < cutoff and r.closing_timestamp_utc is None
    )
    return out


def _breaches(report: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    fresh = report["freshness"]
    if fresh["board_age_hours"] is None:
        out.append("NO_BOARD")
    elif fresh["board_age_hours"] > THRESHOLDS["board_age_hours"]:
        out.append("STALE_BOARD")
    if fresh["upcoming_games_7d"] and (
        fresh["odds_age_hours"] is None or fresh["odds_age_hours"] > THRESHOLDS["odds_age_hours"]
    ):
        out.append("STALE_ODDS")
    if fresh["fg_grading"]["ungraded_records"]:
        out.append("FG_GRADING_LAG")
    if fresh["period_grading"]["ungraded_records"]:
        out.append("PERIOD_GRADING_LAG")
    if report.get("ledger_error"):
        out.append("LEDGER_UNAVAILABLE")
    if (report.get("attribution") or {}).get("unattributed_recent"):
        out.append("FIRE_ATTRIBUTION_GAP")
    for cell, block in report["cells"].items():
        if block["fire_status"]["status"] == fs.SUSPENDED:
            out.append(f"FIRE_SUSPENDED:{cell}")
        paired = block["calibration"].get("paired_log_loss_model_minus_market")
        if (
            paired is not None
            and block["calibration"]["n"] >= THRESHOLDS["calibration_min_rows"]
            and float(paired["mean"]) > Z_CRIT * float(paired["se"])
        ):
            out.append(f"CALIBRATION_WORSE_THAN_MARKET:{cell}")
    return out


def compute_health(
    *,
    season: int,
    records: Sequence[BetRecord],
    attributions: Mapping[str, Any],
    latest_board: Mapping[str, Any] | None,
    now: datetime,
    holdout: Mapping[str, str | None] | None = None,
    coefficients: Mapping[str, Any] | None = None,
    ledger_error: str | None = None,
) -> dict[str, Any]:
    """The health report (pure; every input explicit)."""
    now = now.astimezone(UTC)
    window = [r for r in records if r.season in (season - 1, season)]
    first = list(dedupe_game_market(tuple(r for r in window if _quoted(r))))
    rows = evidence_rows(first, attributions, as_of=now)
    cells: dict[str, Any] = {}
    holdout = holdout or {}
    min_rating = int(fs.FIRE_STATUS_RULE["min_fire_rating"])
    for seg in SEGMENTS:
        for market in MARKETS:
            cell = f"{seg.value}/{market.value}"
            mine = [r for r in rows if r["segment"] == seg.value and r["market"] == market.value]
            fires = [r for r in mine if isinstance(r["rating"], int) and r["rating"] >= min_rating]
            settled = [r for r in fires if r["settled"] and r["clv"] is not None]
            decision = fs.decide(
                [float(r["clv"]) for r in settled],
                [_cluster(r) for r in settled],
                holdout=holdout.get(cell),
            )
            cells[cell] = {
                "first_entries": len(mine),
                "attributed": sum(1 for r in mine if r["board_found"]),
                "fires": _fire_stats(fires),
                "by_rating": {
                    str(k): _fire_stats([r for r in fires if r["rating"] == k])
                    for k in (2, 3, 4, 5)
                },
                "calibration": _calibration(mine),
                "fire_status": decision,
            }
    report: dict[str, Any] = {
        "schema": HEALTH_SCHEMA,
        "season": season,
        "seasons_in_window": [season - 1, season],
        "generated_at_utc": now.isoformat(),
        "coefficients": dict(coefficients or {}),
        "fire_rule": fs.FIRE_STATUS_RULE,
        "ledger_error": ledger_error,
        "records_in_window": len(window),
        "first_entries_quoted": len(first),
        "cells": cells,
        "fg_projection_mae_vs_close": _projection_mae([r for r in rows if r["settled"]]),
        "freshness": freshness(latest_board, first, now=now),
    }
    report["attribution"] = attribution_summary(first, rows, now=now, min_rating=min_rating)
    # Cells whose frozen first entry never had a price: no CLV/ROI/fire evidence possible.
    report["attribution"]["unpriced_first_entries"] = sum(
        1 for r in dedupe_game_market(tuple(window)) if not is_priced(r)
    )
    report["attribution"]["from_ledger_entry"] = sum(
        1
        for r in first
        if r.entry_fire is not None and (attributions.get(_key(r)) or {}).get("board_found")
    )
    report["breaches"] = _breaches(report)
    report["status"] = "BREACH" if report["breaches"] else "OK"
    return report


def attribution_summary(
    first: Sequence[BetRecord],
    rows: Sequence[Mapping[str, Any]],
    *,
    now: datetime,
    min_rating: int,
) -> dict[str, Any]:
    """Totals that show the fire evidence is accumulating (logged on every run)."""
    found = {r["key"] for r in rows if r["board_found"]}
    newest = now - timedelta(hours=THRESHOLDS["attribution_grace_hours"])
    oldest = now - timedelta(hours=THRESHOLDS["attribution_window_hours"])
    recent_missing = sorted(
        _key(r)
        for r in first
        if oldest <= r.published_at_utc.astimezone(UTC) <= newest and _key(r) not in found
    )
    fires = [r for r in rows if isinstance(r["rating"], int) and r["rating"] >= min_rating]
    return {
        "first_entries": len(first),
        "attributed": len(found),
        "fires": len(fires),
        "settled_fires_with_clv": sum(1 for r in fires if r["settled"] and r["clv"] is not None),
        "unattributed_recent": len(recent_missing),
        "unattributed_recent_examples": recent_missing[:10],
    }


def status_file(report: Mapping[str, Any]) -> dict[str, Any]:
    """``models/health/fire_status.json`` (what the board reads)."""
    return {
        "rule_id": fs.RULE_ID,
        "generated_at_utc": report["generated_at_utc"],
        "cells": {
            cell: {
                "status": block["fire_status"]["status"],
                "reason": block["fire_status"]["reason"],
                "n_settled_fires": block["fire_status"]["n_settled_fires"],
                "ci_low": block["fire_status"]["ci_low"],
                "ci_high": block["fire_status"]["ci_high"],
            }
            for cell, block in report["cells"].items()
        },
    }


def log_line(report: Mapping[str, Any]) -> str:
    """One compact line: overall status, breaches, fire-status counts, freshness."""
    counts = _counts(b["fire_status"]["status"] for b in report["cells"].values())
    fresh = report["freshness"]

    def h(v: Any) -> str:
        return "na" if v is None else f"{float(v):.1f}"

    coef = report.get("coefficients") or {}
    att = report.get("attribution") or {}
    return (
        f"{LOG_TAG} status={report['status']} breaches={','.join(report['breaches']) or 'none'} "
        f"fire_status={json.dumps(counts, separators=(',', ':'))} "
        f"board_age_h={h(fresh['board_age_hours'])} odds_age_h={h(fresh['odds_age_hours'])} "
        f"first_entries={report['first_entries_quoted']} "
        f"attributed={att.get('attributed', 'na')} fires={att.get('fires', 'na')} "
        f"settled_fires={att.get('settled_fires_with_clv', 'na')} "
        f"unattributed_recent={att.get('unattributed_recent', 'na')} "
        f"unpriced_first={att.get('unpriced_first_entries', 'na')} "
        f"coefficient_version={coef.get('coefficient_version', 'na')}"
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items() if k not in ("record",)}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def holdout_support(store: Any, served_version: str | None) -> dict[str, str | None]:
    """Per-cell rolling-holdout evidence for the *served* set: the newest refit evaluation made
    against ``served_version`` (the board's published ``coefficient_version``, which can differ
    from the registry pointer when the registry is off, invalid or on its last good set);
    ``market_evidence.active``. {} when there is none or the versions differ."""
    from gbsv_nfl.models import coefficient_registry as reg

    if not served_version:
        return {}
    try:
        latest_raw = store.download_blob(reg.LATEST_CANDIDATE_BLOB)
        if latest_raw is None:
            return {}
        latest = json.loads(latest_raw)
        if latest.get("active_version_at_evaluation") != served_version:
            return {}
        raw = store.download_blob(str(latest["evaluation_path"]))
        evaluation = json.loads(raw) if raw else {}
        if evaluation.get("active_version") != served_version:
            return {}
    except Exception as error:  # evidence missing -> nothing can be validated
        logger.warning("MODEL_HEALTH holdout evidence unreadable: %s", type(error).__name__)
        return {}
    block = (evaluation.get("market_evidence") or {}).get("active") or {}
    return {cell: v.get("verdict") for cell, v in block.items() if isinstance(v, dict)}


def run_model_health(
    store: Any,
    *,
    season: int,
    now: datetime | None = None,
    read_records: Callable[[int], Sequence[BetRecord]],
    list_names: Callable[[str], Iterable[str]],
) -> dict[str, Any]:
    """Load, compute, publish (latest + history + fire_status) and log one line."""
    now = (now or datetime.now(UTC)).astimezone(UTC)
    records: list[BetRecord] = []
    ledger_error = None
    for s in (season - 1, season):
        try:
            records.extend(read_records(s))
        except FileNotFoundError:
            ledger_error = "ledger not found"
        except Exception as error:
            ledger_error = f"ledger unreadable: {type(error).__name__}"
    runs: dict[datetime, str] | None = None

    def board_for(stamp: datetime) -> Mapping[str, Any] | None:
        nonlocal runs
        if runs is None:
            runs = {ts: n for n in list_names(BOARD_PREFIX) if (ts := run_time(n)) is not None}
        name = runs.get(stamp)
        if name is None:
            return None
        raw = store.download_blob(name)
        try:
            parsed = json.loads(raw) if raw else None
        except (ValueError, UnicodeError):
            return None
        return parsed if isinstance(parsed, dict) else None

    attributions: dict[str, Any] = {}
    opened = 0
    first = dedupe_game_market(tuple(r for r in records if _quoted(r)))
    for s in (season - 1, season):
        blob = EVIDENCE_BLOB.format(season=s)
        raw = store.download_blob(blob)
        cache: dict[str, Any] = json.loads(raw) if raw else {}
        before = json.dumps(cache, sort_keys=True)
        opened += attribute_fires([r for r in first if r.season == s], cache, board_for)
        if json.dumps(cache, sort_keys=True) != before:  # new or replaced entries
            store.upload_blob(blob, json.dumps(cache, sort_keys=True).encode("utf-8"))
        attributions.update(cache)
    raw_board = store.download_blob(LATEST_BOARD_BLOB)
    try:
        latest_board = json.loads(raw_board) if raw_board else None
    except (ValueError, UnicodeError):
        latest_board = None
    coefficients = (latest_board or {}).get("coefficients")
    served = (latest_board or {}).get("coefficient_version")
    served_version = served if isinstance(served, str) else None
    report = compute_health(
        season=season,
        records=records,
        attributions=attributions,
        latest_board=latest_board,
        now=now,
        holdout=holdout_support(store, served_version),
        coefficients=coefficients if isinstance(coefficients, dict) else None,
        ledger_error=ledger_error,
    )
    report["boards_opened"] = opened
    body = json.dumps(_jsonable(report), indent=1, sort_keys=True).encode("utf-8")
    store.upload_blob(LATEST_BLOB, body)
    store.upload_blob(f"{HISTORY_PREFIX}/{now.strftime('%Y%m%dT%H%M%SZ')}.json", body)
    # An unavailable or incomplete ledger yields no evidence, which would read as
    # FIRE_RESEARCH everywhere: keep the last evaluated statuses (e.g. a FIRE_SUSPENDED).
    report["fire_status_published"] = ledger_error is None
    if ledger_error is None:
        store.upload_blob(fs.STATUS_BLOB, json.dumps(status_file(report), indent=1).encode("utf-8"))
    else:
        logger.warning("MODEL_HEALTH fire_status.json kept (ledger: %s)", ledger_error)
    line = log_line(report)
    if report["breaches"]:
        logger.warning(line)
    else:
        logger.info(line)
    return report
