from gbsv_nfl.models.stats_ensemble import GameRow, attach_market_comparison, predict


def _hist() -> list[GameRow]:
    rows = []
    for wk in range(1, 6):
        rows.append(GameRow(f"g{wk}a", 2026, wk, "AAA", "BBB", 31, 10))
        rows.append(GameRow(f"g{wk}b", 2026, wk, "CCC", "AAA", 13, 27))
        rows.append(GameRow(f"g{wk}c", 2026, wk, "BBB", "CCC", 20, 20))
    return rows


def test_prediction_ignores_market_and_compares_after() -> None:
    target = GameRow("t", 2026, 6, "AAA", "CCC")
    p1 = predict([target], _hist(), sims=2000)[0]
    p2 = predict([target], _hist(), sims=2000)[0]
    assert p1["market_inputs_used"] is False
    assert p1["ensemble"]["home_margin"] > 0
    a = attach_market_comparison(p1, -3.0, 45.5)
    b = attach_market_comparison(p2, +20.0, 30.5)
    assert a["ensemble"] == b["ensemble"]  # line changes never move the prediction
    # Raw probabilities removed; calibrated only exists when joint component is present
    # For this test without joint, just verify no raw probabilities leaked
    assert "home_cover_prob" not in a["market_comparison"], (
        "Raw probability should not be published"
    )
    assert "over_prob" not in a["market_comparison"], "Raw probability should not be published"
    assert "_margins" not in a


def test_zero_degree_weather_is_cold_not_missing() -> None:
    cold = GameRow("cold", 2026, 6, "AAA", "CCC", temp=0.0)
    warm = GameRow("warm", 2026, 6, "AAA", "CCC", temp=60.0)
    freezing = predict([cold], _hist(), sims=2000)[0]
    mild = predict([warm], _hist(), sims=2000)[0]
    assert freezing["ensemble"]["total"] < mild["ensemble"]["total"]
