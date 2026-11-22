"""Fire-rating eligibility using the pick-card overlay's validation assignment.

Fire 2-5 is allowed only when the pick path would not withhold the market for a
stats-derived-unproven status, a stub quality, a 1H/1Q skill gate, or a QB/weather
integrity block. Edge-size thresholds such as ``MIN_TRACKING_EDGE`` stay on the
lean decision; they do not decide whether ``fire()`` may bucket an edge.
"""

from __future__ import annotations

from typing import Any

# Fields the board prediction may already carry. Missing model_quality is not a gate.
_COPIED_FIELDS = (
    "projection_validation_status",
    "model_quality",
    "qb_integrity_status",
    "weather_integrity_status",
)


def _stub_quality(quality: Any) -> bool:
    """True only when a quality string is present and the pick path would block it."""
    return isinstance(quality, str) and (quality == "" or quality.endswith("_stub"))


def is_fire_eligible(record: dict[str, Any] | None, *, segment: str, target: str) -> bool:
    """Return whether ``fire()`` may rate ``target`` above 1 (see ``fire_gate``)."""
    return fire_gate(record, segment=segment, target=target)[0]


def fire_gate(
    record: dict[str, Any] | None, *, segment: str, target: str
) -> tuple[bool, str | None]:
    """(eligible, reason) for an official fire rating on ``target``.

    ``target`` is required (``home_cover``, ``over``, ``home_win``, team-total targets).
    Status comes from ``record["projection_validation_status"]`` when the pick path or
    a publisher already set it. Otherwise, and only when the overlay would treat the
    row as a stats source, status and quality come from ``stats_projection_gate`` —
    the same function ``overlay_stats_predictions`` uses. ``reason`` is None when
    eligible; otherwise a short machine code (e.g. ``VALIDATED_ACCURACY_UNPROVEN_VS_MARKET``).
    """
    from gbsv_nfl.evaluation.picks import NO_SKILL_SEGMENTS
    from gbsv_nfl.evaluation.stats_card_source import (
        STATS_DERIVED_STATUS,
        has_stats_source,
        stats_projection_gate,
    )

    if not isinstance(record, dict):
        return False, "NO_RECORD"
    if segment in NO_SKILL_SEGMENTS:
        return False, "NO_VALIDATED_SKILL"
    if record.get("qb_integrity_status") == "BLOCKED":
        return False, "QB_DATA_QUALITY_BLOCK"
    if record.get("weather_integrity_status") == "BLOCKED":
        return False, "WEATHER_DATA_QUALITY_BLOCK"
    if _stub_quality(record.get("model_quality")):
        return False, "MODEL_QUALITY_STUB"

    status = record.get("projection_validation_status")
    if isinstance(status, str):
        if status == STATS_DERIVED_STATUS:
            return False, STATS_DERIVED_STATUS
        return True, None

    if has_stats_source(record, segment):
        gate = stats_projection_gate(target, qb_blocked=False, weather_blocked=False)
        if gate["projection_validation_status"] == STATS_DERIVED_STATUS:
            return False, STATS_DERIVED_STATUS
        if _stub_quality(gate["model_quality"]):
            return False, str(gate["projection_validation_status"] or "MODEL_QUALITY_STUB")
    return True, None


def copy_fire_gate_fields(prediction: dict[str, Any], preview: dict[str, Any]) -> None:
    """Copy gate inputs the prediction already has onto the preview.

    Does not invent a status. Board predictions omit these fields today; a later
    market-validated publisher can set ``projection_validation_status`` and fire
    will follow it instead of the stats-unproven default.
    """
    for key in _COPIED_FIELDS:
        value = prediction.get(key)
        if value is not None:
            preview[key] = value
