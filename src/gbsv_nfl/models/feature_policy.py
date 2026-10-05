"""Eligibility policy for fields that may enter pre-event model inputs."""

from __future__ import annotations

from collections.abc import Iterable

# nflverse's schedule snapshot exposes these values but does not supply a field-level
# publication timestamp. They may remain in feature artifacts for source auditing, but
# cannot enter a production pre-event model until a timestamped source is integrated.
UNVERIFIED_SCHEDULE_IDENTITY_FEATURE_COLS: tuple[str, ...] = (
    "home_qb_change_prior",
    "away_qb_change_prior",
    "home_qb_starts_prior",
    "away_qb_starts_prior",
    "home_coach_change_prior",
    "away_coach_change_prior",
    "home_coach_starts_prior",
    "away_coach_starts_prior",
    "ref_games_prior",
    "ref_total_points_mean_prior",
    "ref_home_margin_mean_prior",
)


def unverified_pre_event_feature_columns(columns: object) -> tuple[str, ...]:
    """Return configured model columns whose pre-event availability is unproven.

    Missingness indicators are derived from the same unverified source and are therefore
    ineligible as well. Unknown/non-iterable metadata is left to the artifact schema
    validator; this helper only rejects known unsafe columns.
    """
    if not isinstance(columns, Iterable) or isinstance(columns, str | bytes):
        return ()
    unsafe: set[str] = set()
    known = set(UNVERIFIED_SCHEDULE_IDENTITY_FEATURE_COLS)
    for column in columns:
        if not isinstance(column, str):
            continue
        base = column.removesuffix("_missing")
        if base in known:
            unsafe.add(column)
    return tuple(sorted(unsafe))