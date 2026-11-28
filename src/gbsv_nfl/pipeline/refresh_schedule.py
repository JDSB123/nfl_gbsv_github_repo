"""Daytime freshness schedule: 2-hourly predict refresh + event-driven retrain.

The board and pick card must not depend on the nightly train (it can defer, die or be
skipped). Two schedule decisions run inside ``model_pipeline_timer`` (every 15 min, under
the existing model-pipeline blob lease, so a held lease skips the tick):

* **Refresh slots** (:func:`refresh_slot`): the ``:00`` tick of every even Central hour
  08:00-22:00 on game-relevant days (a game kicks off today or kicked off yesterday,
  Central), otherwise once at 08:00 Central. A slot runs the predict pipeline (injuries,
  Visual Crossing weather for games in the 8-day horizon capped per run, features,
  predictions from the cached model, board) in ~4 min. ``:00`` avoids the ``:10``/``:40``
  picks snapshots (a snapshot takes ~3 min, so the ``:40`` one is done by ``:00``) and the
  refresh is done before ``:10``.
* **Post-game retrain** (:func:`completed_slate_needing_train`): once every game of a
  Central game day is final (scores in the schedule) and the last final kickoff is at
  least ``POSTGAME_SETTLE`` old, queue one train request for that slate unless the
  current model was trained after it. The request runs on a quiet timer tick and resumes
  from the train checkpoint when its budget defers, well inside the 2 h function timeout.

The fixed nightly daily window stays as a backup.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

CENTRAL = ZoneInfo("America/Chicago")
REFRESH_HOURS_CT = tuple(range(8, 23, 2))  # 08, 10, ..., 22 Central
QUIET_DAY_HOUR_CT = 8
SLOT_MINUTES = 5  # only the :00 tick of the 15-minute timer (fires at :00:0x)
POSTGAME_SETTLE = timedelta(hours=4)
POSTGAME_LOOKBACK_DAYS = 3


def _ct_day(dt: datetime) -> date:
    return dt.astimezone(CENTRAL).date()


def _kickoff(record: Any) -> datetime | None:
    game = getattr(record, "game", record)
    ts = getattr(game, "scheduled_start_utc", None)
    if not isinstance(ts, datetime):
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


def _is_final(record: Any) -> bool:
    game = getattr(record, "game", record)
    status = str(getattr(game, "status", "") or "").lower()
    has_scores = (
        getattr(record, "home_score", None) is not None
        and getattr(record, "away_score", None) is not None
    )
    return status == "final" or has_scores


def is_game_relevant_day(now_utc: datetime, records: Iterable[Any]) -> bool:
    today = _ct_day(now_utc)
    days = {today, today - timedelta(days=1)}
    return any((k := _kickoff(r)) is not None and _ct_day(k) in days for r in records)


def refresh_slot(now_utc: datetime, records: Iterable[Any], season: int) -> str | None:
    """Window key for this tick's refresh slot, or None when this tick is not a slot."""
    local = now_utc.astimezone(CENTRAL)
    if local.minute >= SLOT_MINUTES:
        return None
    hours = REFRESH_HOURS_CT if is_game_relevant_day(now_utc, records) else (QUIET_DAY_HOUR_CT,)
    if local.hour not in hours:
        return None
    return f"refresh:{season}:{local:%Y-%m-%d-%H}"


def completed_slate_needing_train(
    now_utc: datetime, records: Iterable[Any], last_trained_utc: datetime | None
) -> date | None:
    """Most recent Central game day whose games are all final and newer than the model."""
    by_day: dict[date, list[Any]] = {}
    for r in records:
        k = _kickoff(r)
        if k is None or k > now_utc or now_utc - k > timedelta(days=POSTGAME_LOOKBACK_DAYS):
            continue
        by_day.setdefault(_ct_day(k), []).append(r)
    for day in sorted(by_day, reverse=True):
        games = by_day[day]
        if not all(_is_final(r) for r in games):
            continue
        last_kick = max(k for r in games if (k := _kickoff(r)) is not None)
        if now_utc - last_kick < POSTGAME_SETTLE:
            continue
        if last_trained_utc is not None and last_trained_utc >= last_kick + timedelta(hours=3):
            return None  # current model already includes this slate
        return day
    return None


def postgame_marker(season: int, day: date) -> str:
    return f"pipeline-requests/v1/postgame/{season}/{day.isoformat()}.json"
