"""Eligibility policy for fields that may enter pre-event model inputs."""

from __future__ import annotations

from collections.abc import Iterable

# Increment whenever pre-event input eligibility semantics change. A serving artifact
# without this exact value may have been produced before a safety remediation and must
# not be used for a current decision.
MODEL_INPUT_POLICY_VERSION = "pre_event_inputs_v1"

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


def has_current_model_input_policy(value: object) -> bool:
    """Return whether serialized prediction metadata uses the current PIT policy."""
    return value == MODEL_INPUT_POLICY_VERSION
