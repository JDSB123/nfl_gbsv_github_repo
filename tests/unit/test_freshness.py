from gbsv_nfl.evaluation.coverage import generate_freshness_report


def test_freshness_with_zero_observations() -> None:
    report = generate_freshness_report((), provider="test", date_str="2026-08-20")
    assert report.observation_count == 0
    assert report.games_covered == 0
    assert report.last_observation_utc is None
