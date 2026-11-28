from datetime import UTC, date, datetime

import pytest

from gbsv_nfl.canonical.clock import central_label, central_slate_date, to_central


def test_early_season_kickoff_renders_as_cdt() -> None:
    kickoff = datetime(2026, 10, 4, 17, 0, tzinfo=UTC)
    assert central_label(kickoff) == "2026-10-04 12:00 CDT"


def test_late_season_kickoff_renders_as_cst() -> None:
    kickoff = datetime(2026, 12, 20, 1, 0, tzinfo=UTC)
    assert central_label(kickoff) == "2026-12-19 19:00 CST"


def test_slate_date_rolls_back_for_post_midnight_utc_kickoff() -> None:
    # UTC date is the 20th; the Central slate belongs to the 19th.
    kickoff = datetime(2026, 12, 20, 1, 0, tzinfo=UTC)
    assert central_slate_date(kickoff) == date(2026, 12, 19)
    assert kickoff.date() == date(2026, 12, 20)


def test_naive_instant_is_rejected() -> None:
    with pytest.raises(ValueError):
        to_central(datetime(2026, 10, 4, 17, 0))


def test_ensure_utc_rejects_naive_and_converts_aware() -> None:
    from datetime import timedelta, timezone

    from gbsv_nfl.canonical.clock import ensure_utc

    with pytest.raises(ValueError, match="as_of must be timezone-aware"):
        ensure_utc(datetime(2026, 10, 4, 17, 0), "as_of")
    eastern = datetime(2026, 10, 4, 13, 0, tzinfo=timezone(timedelta(hours=-4)))
    assert ensure_utc(eastern) == datetime(2026, 10, 4, 17, 0, tzinfo=UTC)
    assert ensure_utc(eastern).tzinfo is UTC


def test_parse_utc_reads_offsetless_text_as_utc_not_host_local() -> None:
    from gbsv_nfl.canonical.clock import parse_utc

    expected = datetime(2026, 10, 4, 17, 0, tzinfo=UTC)
    assert parse_utc("2026-10-04T17:00:00") == expected
    assert parse_utc("2026-10-04T17:00:00Z") == expected
    assert parse_utc("2026-10-04T13:00:00-04:00") == expected
