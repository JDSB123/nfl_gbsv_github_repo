"""Shared pytest fixtures and global safety guards for the test suite."""

from __future__ import annotations

import pytest

# Environment variables that cause blob_sync to construct a *real* Azure client.
# When these are set, ``publish_artifacts(container=None)`` and ``open_container``/
# ``open_publish_container`` fall back to a live ``AzureBlobContainer`` and can write
# to the production hydration container. Clearing them for every test keeps the suite
# hermetic and makes "no container configured" code paths deterministic regardless of
# the developer/CI environment.
_BLOB_ENV_VARS = (
    "GBSV_NFL_BLOB_ACCOUNT",
    "GBSV_NFL_BLOB_CONTAINER",
    "AzureWebJobsStorage__accountName",
    "AZUREWEBJOBSSTORAGE__ACCOUNTNAME",
    "AzureWebJobsStorage__clientId",
    "AZUREWEBJOBSSTORAGE__CLIENTID",
)


@pytest.fixture(autouse=True)
def _isolate_blob_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent any test from touching real Azure blob storage.

    A test that calls ``publish_artifacts`` / ``persist_data_dir`` / ``hydrate_*``
    without an explicit in-memory container must never reach the live container just
    because the ambient shell happens to have blob persistence configured. Tests that
    deliberately exercise the "configured" branch can re-set these with
    ``monkeypatch.setenv`` inside the test body.
    """
    for name in _BLOB_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _research_mode_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Production serves live fires (owner decision 2026-12-05, ``tracking.live_mode``).
    The existing suite pins the research behaviour, which the kill switch restores, so it
    runs with the switch off; live-mode tests opt in with the ``live_fires`` fixture."""
    monkeypatch.setenv("GBSV_NFL_FIRES_LIVE", "false")


@pytest.fixture
def live_fires(monkeypatch: pytest.MonkeyPatch) -> None:
    """Production default: live fires on (``GBSV_NFL_FIRES_LIVE`` unset)."""
    monkeypatch.delenv("GBSV_NFL_FIRES_LIVE", raising=False)


@pytest.fixture(autouse=True)
def _reset_function_app_caches() -> None:
    import sys

    fa = sys.modules.get("function_app")
    if fa is not None:
        fa._picks_cache.clear()
        setattr(fa, "_last_hydrate_monotonic", None)  # noqa: B010


@pytest.fixture(autouse=True)
def _reset_function_app_snapshot_caches() -> None:
    import sys

    fa = sys.modules.get("function_app")
    if fa is not None:
        setattr(fa, "_board_cache", None)  # noqa: B010
        setattr(  # noqa: B010
            fa,
            "_snapshot_cache",
            {key: (float("inf"), None, False) for key in fa._PICKS_SNAPSHOT_KEYS},
        )


@pytest.fixture
def pre_shrink_calibration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore the calibration slopes served before ADR_CALIBRATION_SHRINK (2026-11-29).

    Production now serves slope 0 (no signal beyond the market) for FG cover/over and FG
    team totals. Tests of the positive-slope pricing mechanics (edge sign, fire buckets,
    eligibility gates) still need a non-zero slope; they opt in with this fixture. These
    are the rollback values, not a claim that they carry information.
    """
    from gbsv_nfl.models import calibration_shrink, stats_joint_coefs
    from gbsv_nfl.pipeline import board_preview_segments as seg

    pre = calibration_shrink.PRE_SHRINK_SLOPES
    monkeypatch.setitem(stats_joint_coefs.CAL_COVER, "a", pre["fg_cover"])
    monkeypatch.setitem(stats_joint_coefs.CAL_OVER, "a", pre["fg_over"])
    monkeypatch.setitem(
        seg.SEGMENT_CALIBRATION, ("fg", "team_total"), (pre["fg_team_total_mc"], -0.0262)
    )
    monkeypatch.setitem(
        seg.SEGMENT_FIRE_THRESHOLDS, ("fg", "team_total"), (0.035, 0.0231, 0.0124, 0.0082)
    )


@pytest.fixture
def shrunk_calibration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Apply what the pre-registered rules serve (slope 0) instead of the owner override.

    Production serves the pre-shrink slopes again (owner override 2026-11-29, see
    ADR_CALIBRATION_SHRINK). Tests of the slope-0 behaviour (value = market, edge 0, fire 1,
    NO_SIGNAL_BEYOND_MARKET) opt in with this fixture, so that path stays covered for re-entry.
    """
    from gbsv_nfl.models import stats_joint_coefs
    from gbsv_nfl.pipeline import board_preview_segments as seg

    monkeypatch.setitem(stats_joint_coefs.CAL_COVER, "a", 0.0)
    monkeypatch.setitem(stats_joint_coefs.CAL_OVER, "a", 0.0)
    monkeypatch.setitem(stats_joint_coefs.CAL_MONEYLINE_MARKET, "a", 0.0)
    monkeypatch.setitem(seg.SEGMENT_CALIBRATION, ("fg", "team_total"), (0.0, -0.0262))
    monkeypatch.setitem(seg.SEGMENT_FIRE_THRESHOLDS, ("fg", "team_total"), None)
    monkeypatch.setattr(seg, "SHRUNK_CALIBRATION", frozenset({("fg", "team_total")}))


@pytest.fixture
def pre_round2_fg_moneyline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore the FG moneyline value served before ADR_MODEL_FIXES_ROUND2 (2026-11-29).

    Production now serves the market-relative slope 0 (value probability = no-vig price).
    Tests of the FG moneyline edge mechanics (side, fire buckets, eligibility gates) opt in to
    the rollback slope 1 (value = raw Normal win probability). Not a claim of information.
    """
    from gbsv_nfl.models import model_fixes_round2, stats_joint_coefs

    rollback = model_fixes_round2.PRE_ROUND2["FG_ML_MARKET_SLOPE"]
    monkeypatch.setitem(stats_joint_coefs.CAL_MONEYLINE_MARKET, "a", rollback)
