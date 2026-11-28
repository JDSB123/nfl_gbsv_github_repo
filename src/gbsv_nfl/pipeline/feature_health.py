"""Production guard: live feature coverage for the stats-only board model.

After the board builds ``stats_ensemble_v5_joint`` predictions, this module measures
whether the live inputs that model depends on actually reached it, writes a
``feature_health`` block into the board payload (``predictions/latest.json``) and logs
loudly when coverage falls below thresholds. It is diagnostic only: it never raises,
never changes a prediction, and never blocks the board.

Checks (rates are over games on the board):

* ``weather``: outdoor games (roof not dome/closed, matching the model's ``indoor`` rule)
  whose kickoff falls inside the Visual Crossing forecast window (strictly after the
  board's generation time and within ``forecast_weather.MAX_LEAD``, currently 7 days)
  and whose ``weather_input.source`` is null. A null source means the model saw
  wind=0/cold=0. Outdoor games outside that window are excluded from the rate and
  reported separately in ``counts.weather_excluded_outside_forecast_window``.
* ``injuries``: games whose joint feature ``inj_d`` is exactly 0. A slate where nearly
  every game has inj_d == 0 means the injury/snap availability feed did not load. Games
  whose week has no injury report yet (``availability_input.injury_report`` is False,
  e.g. weeks 8-9 on a week-7 Sunday) are excluded: a zero there is expected.
* ``qb_resolution``: games where either starting QB name is unresolved (null).
* ``elo`` / ``epa``: games whose Elo (``features.elo`` + ``components.elo``) or EPA
  (``features.epa_m`` + ``components.pbp_efficiency.epa_matchup``) inputs are null.
* ``joint_model``: games without a ``stats_ensemble_v5_joint`` prediction (fallback stack
  or no prediction at all).
* ``model_family``: the pick card's model family (``stats_card_source.STATS_FAMILY``) must
  equal the board family (``primary_output``), and every published prediction must carry
  that family as its ``model_id``.

This file is intentionally outside the model fingerprint paths (``models/``, ``features/``,
``pipeline/model_pipeline.py``, ``pipeline/model_artifacts.py``): adding or tuning the
guard never invalidates cached model artifacts or forces a retrain.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

from gbsv_nfl.pipeline.forecast_weather import MAX_LEAD

logger = logging.getLogger(__name__)

FEATURE_HEALTH_VERSION = "feature_health_v1"
ALERT_LOG_TAG = "FEATURE_HEALTH_ALERT"
OK_LOG_TAG = "FEATURE_HEALTH_OK"
INDOOR_ROOFS = frozenset({"dome", "closed"})

# Alert when the measured rate is strictly above the threshold.
THRESHOLDS: dict[str, float] = {
    "weather_missing_outdoor_rate": 0.50,
    "inj_d_zero_rate": 0.80,
    "qb_unresolved_rate": 0.25,
    "qb_blocked_rate": 0.0,
    "elo_null_rate": 0.10,
    "epa_null_rate": 0.10,
    "joint_missing_rate": 0.10,
}


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _rate(count: int, denom: int) -> float | None:
    return round(count / denom, 4) if denom else None


def _is_outdoor(roof: str | None) -> bool:
    return (roof or "").strip().lower() not in INDOOR_ROOFS


def _parse_utc(value: Any) -> datetime | None:
    """Parse a timezone-aware UTC timestamp; naive or invalid values are rejected."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return None
        return value.astimezone(UTC)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return None
        return parsed.astimezone(UTC)
    return None


def _in_forecast_window(kickoff: datetime, generated_at: datetime) -> bool:
    """Same lead window as ``pick_forecast``: generated_at < kickoff <= generated_at + MAX_LEAD."""
    return generated_at < kickoff <= generated_at + MAX_LEAD


def _card_family() -> str | None:
    try:
        from gbsv_nfl.evaluation.stats_card_source import STATS_FAMILY
    except Exception:  # card module unavailable -> reported as a family mismatch
        return None
    return STATS_FAMILY


def compute_feature_health(
    games: Iterable[Mapping[str, Any]],
    roofs: Mapping[str, str | None],
    *,
    board_family: str,
    card_family: str | None = None,
    thresholds: Mapping[str, float] | None = None,
    generated_at_utc: datetime | str | None = None,
) -> dict[str, Any]:
    """Coverage summary for the board's stats-model inputs. Pure; never raises on bad rows.

    ``games`` are board payload entries (``{"game": {...}, "prediction": {...}}``);
    ``roofs`` maps game_id -> live roof (``board._roof``; a blank retractable roof is closed).
    ``generated_at_utc`` is the board's generation time; outdoor weather coverage is
    measured only for games whose ``game.kickoff_utc`` falls inside the 7-day forecast
    window relative to that time.
    """
    limits = {**THRESHOLDS, **(thresholds or {})}
    card = _card_family() if card_family is None else card_family
    generated_at = _parse_utc(generated_at_utc)
    n = 0
    outdoor = outdoor_in_window = weather_missing = weather_excluded = 0
    inj_seen = inj_zero = inj_no_report = 0
    qb_unresolved = qb_blocked = elo_null = epa_null = joint_missing = 0
    qb_block_reasons: dict[str, list[str]] = {}
    weather_sources: dict[str, int] = {}
    prediction_families: dict[str, int] = {}
    missing_sources: set[str] = set()
    offenders: dict[str, list[str]] = {
        "weather_missing_outdoor": [],
        "qb_unresolved": [],
        "qb_blocked": [],
        "elo_null": [],
        "epa_null": [],
        "joint_missing": [],
    }
    for entry in games:
        game = _dict(entry.get("game"))
        gid = str(game.get("game_id") or "")
        n += 1
        pred = _dict(entry.get("prediction"))
        comps = _dict(pred.get("components"))
        joint = _dict(comps.get("joint"))
        feats = _dict(joint.get("features"))
        family = pred.get("model_id")
        fam_key = family if isinstance(family, str) else "none"
        prediction_families[fam_key] = prediction_families.get(fam_key, 0) + 1
        if family != board_family or not feats:
            joint_missing += 1
            offenders["joint_missing"].append(gid)
        for src in joint.get("missing_sources") or []:
            missing_sources.add(str(src))

        if _is_outdoor(roofs.get(gid)):
            outdoor += 1
            kickoff = _parse_utc(game.get("kickoff_utc"))
            in_window = (
                generated_at is not None
                and kickoff is not None
                and _in_forecast_window(kickoff, generated_at)
            )
            if not in_window:
                weather_excluded += 1
            else:
                outdoor_in_window += 1
                source = _dict(pred.get("weather_input")).get("source")
                weather_sources[str(source) if source else "none"] = (
                    weather_sources.get(str(source) if source else "none", 0) + 1
                )
                if not source:
                    weather_missing += 1
                    offenders["weather_missing_outdoor"].append(gid)

        inj = _num(feats.get("inj_d"))
        if _dict(pred.get("availability_input")).get("injury_report") is False:
            inj_no_report += 1  # no report published for that week yet: zero is expected
        else:
            # A missing inj_d is a zero for the model (availability falls back to (0, 1)).
            inj_seen += 1
            if inj is None or inj == 0.0:
                inj_zero += 1

        if joint.get("qb_blockers"):
            qb_blocked += 1
            offenders["qb_blocked"].append(gid)
            qb_block_reasons[gid] = [
                str(reason)[:200] for reason in joint["qb_blockers"][:5]
            ]

        names = joint.get("qb_names")
        if not (
            isinstance(names, list)
            and len(names) == 2
            and all(isinstance(x, str) and x.strip() for x in names)
        ):
            qb_unresolved += 1
            offenders["qb_unresolved"].append(gid)

        elo_comp = _dict(comps.get("elo"))
        if _num(feats.get("elo")) is None or _num(elo_comp.get("home_margin")) is None:
            elo_null += 1
            offenders["elo_null"].append(gid)

        pbp = _dict(comps.get("pbp_efficiency"))
        if _num(feats.get("epa_m")) is None or _num(pbp.get("epa_matchup")) is None:
            epa_null += 1
            offenders["epa_null"].append(gid)

    rates = {
        "weather_missing_outdoor_rate": _rate(weather_missing, outdoor_in_window),
        "inj_d_zero_rate": _rate(inj_zero, inj_seen),
        "qb_unresolved_rate": _rate(qb_unresolved, n),
        "qb_blocked_rate": _rate(qb_blocked, n),
        "elo_null_rate": _rate(elo_null, n),
        "epa_null_rate": _rate(epa_null, n),
        "joint_missing_rate": _rate(joint_missing, n),
    }
    alerts: list[dict[str, Any]] = []
    for key, value in rates.items():
        limit = limits[key]
        if value is not None and value > limit:
            alerts.append({"check": key, "value": value, "threshold": limit})
    families = {f for f in prediction_families if f != "none"}
    family_ok = card == board_family and families <= {board_family}
    if not family_ok:
        alerts.append(
            {
                "check": "model_family_mismatch",
                "card_family": card,
                "board_family": board_family,
                "prediction_families": sorted(families),
            }
        )
    status = "DEGRADED" if alerts else ("NO_GAMES" if n == 0 else "OK")
    return {
        "version": FEATURE_HEALTH_VERSION,
        "model_id": board_family,
        "status": status,
        "blocking": False,
        "game_count": n,
        "outdoor_game_count": outdoor,
        "outdoor_in_forecast_window_count": outdoor_in_window,
        "rates": rates,
        "counts": {
            "weather_missing_outdoor": weather_missing,
            "weather_excluded_outside_forecast_window": weather_excluded,
            "inj_d_zero": inj_zero,
            "inj_d_nonzero": inj_seen - inj_zero,
            "inj_d_no_report": inj_no_report,
            "qb_unresolved": qb_unresolved,
            "qb_blocked": qb_blocked,
            "elo_null": elo_null,
            "epa_null": epa_null,
            "joint_missing": joint_missing,
        },
        "inj_d_nonzero_rate": _rate(inj_seen - inj_zero, inj_seen),
        "weather_sources": dict(sorted(weather_sources.items())),
        "joint_missing_sources": sorted(missing_sources),
        "qb_name_check": "presence_only_not_confirmed_starter",
        "qb_block_reasons": qb_block_reasons,
        "model_family": {
            "board_family": board_family,
            "card_family": card,
            "prediction_families": dict(sorted(prediction_families.items())),
            "match": family_ok,
        },
        "thresholds": dict(limits),
        "alerts": alerts,
        "offending_game_ids": {k: v[:32] for k, v in offenders.items() if v},
    }


def log_feature_health(health: Mapping[str, Any], *, run_id: str = "") -> None:
    """One ERROR line per breached check (tagged for log alerts), else one INFO line."""
    alerts = health.get("alerts") or []
    if not alerts:
        logger.info(
            "%s: run_id=%s status=%s games=%s rates=%s",
            OK_LOG_TAG,
            run_id,
            health.get("status"),
            health.get("game_count"),
            health.get("rates"),
        )
        return
    offenders = _dict(health.get("offending_game_ids"))
    qb_reasons = _dict(health.get("qb_block_reasons"))
    for alert in alerts:
        check = str(alert.get("check") or "")
        ids = offenders.get(check.removesuffix("_rate"), [])
        logger.error(
            "%s: run_id=%s model=%s check=%s detail=%s games=%s "
            "affected_game_ids=%s qb_reasons=%s",
            ALERT_LOG_TAG,
            run_id,
            health.get("model_id"),
            check,
            {k: v for k, v in alert.items() if k != "check"},
            health.get("game_count"),
            ids,
            {gid: qb_reasons.get(gid) for gid in ids} if check == "qb_blocked_rate" else {},
        )


def safe_feature_health(
    games: Iterable[Mapping[str, Any]],
    roofs: Mapping[str, str | None],
    *,
    board_family: str,
    run_id: str = "",
    generated_at_utc: datetime | str | None = None,
) -> dict[str, Any]:
    """Compute and log feature health; on any internal failure return an ERROR block."""
    try:
        health = compute_feature_health(
            games,
            roofs,
            board_family=board_family,
            generated_at_utc=generated_at_utc,
        )
    except Exception as error:  # the guard must never break the board
        logger.error("%s: run_id=%s check=guard_error error=%s", ALERT_LOG_TAG, run_id, error)
        return {
            "version": FEATURE_HEALTH_VERSION,
            "model_id": board_family,
            "status": "ERROR",
            "blocking": False,
            "error": type(error).__name__,
            "alerts": [{"check": "guard_error", "error": type(error).__name__}],
        }
    try:
        log_feature_health(health, run_id=run_id)
    except Exception:  # logging must never break the board either
        logger.exception("feature health logging failed")
    return health
