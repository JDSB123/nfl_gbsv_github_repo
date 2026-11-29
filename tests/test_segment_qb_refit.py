"""Tests for the segment / QB-adjust coefficient fitters.

Every frame, pbp file and team-game row below is SYNTHETIC, TEST-ONLY data generated here;
none of it is an NFL observation.
"""

from __future__ import annotations

import gzip
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gbsv_nfl.models import (
    qb_adjust_refit,
    refit_common,
    segment_calibration_refit,
    segment_params_refit,
    segment_score_refit,
    segment_scores,
    stats_qb_adjust,
)
from gbsv_nfl.models.segment_score_coefs import COEFS
from gbsv_nfl.pipeline import board_preview_segments as bps

TEAMS = ("AAA", "BBB", "CCC", "DDD")


# ----------------------------------------------------------------- synthetic fixtures
def _synthetic_rows(
    seasons: range = range(2015, 2027), weeks: int = 6, seed: int = 11
) -> tuple[list[segment_scores.TeamGameRow], pd.DataFrame]:
    """SYNTHETIC TEST-ONLY team-game rows plus the matching synthetic schedule."""
    rng = np.random.default_rng(seed)
    strength = {t: float(rng.normal(0, 2)) for t in TEAMS}
    rows: list[segment_scores.TeamGameRow] = []
    sched: list[dict[str, Any]] = []
    for season in seasons:
        for week in range(1, weeks + 1):
            order = [TEAMS[(week + i) % 4] for i in range(4)]
            for k, (home, away) in enumerate(((order[0], order[1]), (order[2], order[3]))):
                gid = f"{season}_{week:02d}_{away}_{home}"
                date = f"{season}-09-{week * 3 + k:02d}"
                pts = {}
                for team, opp in ((home, away), (away, home)):
                    q1 = max(
                        0.0, round(4 + strength[team] - 0.5 * strength[opp] + rng.normal(0, 3))
                    )
                    h1 = q1 + max(0.0, round(7 + strength[team] + rng.normal(0, 3)))
                    fg = h1 + max(0.0, round(11 + rng.normal(0, 4)))
                    pts[team] = (q1, h1, fg)
                for team, opp in ((home, away), (away, home)):
                    vals = {
                        "q1_for": pts[team][0],
                        "q1_ag": pts[opp][0],
                        "h1_for": pts[team][1],
                        "h1_ag": pts[opp][1],
                        "fg_for": pts[team][2],
                        "fg_ag": pts[opp][2],
                        "od_for": float(rng.choice([0, 3, 7])),
                        "od_ag": float(rng.choice([0, 3, 7])),
                        "plays": float(rng.integers(25, 38)),
                        "q1plays": float(rng.integers(10, 18)),
                        "passr": float(rng.uniform(0.45, 0.7)) if week != 2 else None,
                        "epa": float(rng.normal(0, 0.1)),
                        "dEpa": float(rng.normal(0, 0.1)),
                        "succ": float(rng.uniform(0.38, 0.5)),
                        "opp_plays": float(rng.integers(25, 38)),
                    }
                    rows.append((date, gid, team, *[vals[v] for v in segment_scores.VARS]))
                sched.append(
                    {
                        "game_id": gid,
                        "season": season,
                        "game_type": "REG",
                        "gameday": date,
                        "home_team": home,
                        "away_team": away,
                        "home_score": pts[home][2],
                        "away_score": pts[away][2],
                        "result": pts[home][2] - pts[away][2],
                    }
                )
    return rows, pd.DataFrame(sched)


def _pbp_csv(gid: str, date: str, home: str, away: str) -> str:
    hdr = (
        "game_id,season,week,season_type,home_team,away_team,posteam,defteam,qtr,"
        "total_home_score,total_away_score,fixed_drive,fixed_drive_result,play_type,pass,epa,"
        "success,game_date\n"
    )
    body = [
        f"{gid},2020,1,REG,{home},{away},{home},{away},1,7,0,1,Touchdown,pass,1,0.5,1,{date}",
        f"{gid},2020,1,REG,{home},{away},{away},{home},2,7,3,2,Field goal,run,0,0.1,1,{date}",
        f"{gid},2020,1,REG,{home},{away},{home},{away},4,14,3,3,Touchdown,pass,1,0.9,1,{date}",
    ]
    return hdr + "\n".join(body) + "\n"


# ----------------------------------------------------------------- refit_common
def test_segment_outcomes_one_row_per_game_and_validates() -> None:
    rows, games = _synthetic_rows(range(2020, 2021), weeks=2)
    out = refit_common.segment_outcomes(rows, games, [2020])
    assert len(out) == len(games) == 4
    assert set(refit_common.OUTCOME_COLUMNS) <= set(out.columns)
    first = out.iloc[0]
    assert first["fg_h"] == games.iloc[0]["home_score"]

    with pytest.raises(ValueError, match="no pbp row"):
        refit_common.segment_outcomes(rows[1:], games, [2020])
    bad = games.copy()
    bad.loc[0, "home_score"] = 99
    with pytest.raises(ValueError, match="pbp final"):
        refit_common.segment_outcomes(rows, bad, [2020])
    with pytest.raises(ValueError, match="more than one row"):
        refit_common.segment_outcomes([*rows, rows[0]], games, [2020])
    moved = games.copy()
    moved.loc[0, "gameday"] = "2020-01-01"
    with pytest.raises(ValueError, match="pbp date"):
        refit_common.segment_outcomes(rows, moved, [2020])


def test_segment_outcomes_rejects_extra_pbp_unless_in_progress_season() -> None:
    rows, games = _synthetic_rows(range(2020, 2021), weeks=2)
    partial = games.iloc[1:]
    with pytest.raises(ValueError, match="not completed in schedule"):
        refit_common.segment_outcomes(rows, partial, [2020])
    out = refit_common.segment_outcomes(rows, partial, [2020], allow_extra_pbp=(2020,))
    assert len(out) == 3
    assert out.attrs["dropped_extra_pbp"] == 1


def test_load_segment_rows_reads_pbp_and_checks_season(tmp_path: Path) -> None:
    path = tmp_path / "pbp_2020.csv.gz"
    path.write_bytes(
        gzip.compress(_pbp_csv("2020_01_BBB_AAA", "2020-09-10", "AAA", "BBB").encode())
    )
    rows = refit_common.load_segment_rows({2020: path})
    assert sorted(r[2] for r in rows[2020]) == ["AAA", "BBB"]
    with pytest.raises(ValueError, match="other seasons"):
        refit_common.load_segment_rows({2021: path})


def test_publish_dir_swaps_atomically_and_keeps_old_on_failure(tmp_path: Path) -> None:
    out = tmp_path / "pub"
    out.mkdir()
    (out / "stale.json").write_text("{}")
    refit_common.publish_dir(out, {"results.json": {"a": 1}})
    assert [p.name for p in out.iterdir()] == ["results.json"]
    with pytest.raises(FileNotFoundError):
        refit_common.publish_dir(out, {"results.json": {"a": 2}}, {"m.json": tmp_path / "none"})
    assert json.loads((out / "results.json").read_text()) == {"a": 1}
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []
    with pytest.raises(ValueError):  # NaN is not valid JSON: nothing half-written is published
        refit_common.publish_dir(out, {"results.json": {"a": float("nan")}})
    assert json.loads((out / "results.json").read_text()) == {"a": 1}


def test_load_replay_refuses_missing_or_foreign_tables(tmp_path: Path) -> None:
    good = pd.DataFrame(
        {"game_id": ["g"], "model_id": ["stats_ensemble_v5_joint"], "mode": ["pregame"]}
    )
    good.to_csv(tmp_path / "bt_pregame_2020.csv", index=False)
    table, sha = refit_common.load_replay(tmp_path, "pregame", [2020])
    assert len(table) == 1 and set(sha) == {"bt_pregame_2020.csv"}
    with pytest.raises(ValueError, match="missing replay"):
        refit_common.load_replay(tmp_path, "pregame", [2020, 2021])
    with pytest.raises(ValueError, match="not all mode"):
        good.assign(mode="sched").to_csv(tmp_path / "bt_pregame_2021.csv", index=False)
        refit_common.load_replay(tmp_path, "pregame", [2020, 2021])
    with pytest.raises(ValueError, match="joint path"):
        good.assign(model_id="other").to_csv(tmp_path / "bt_pregame_2022.csv", index=False)
        refit_common.load_replay(tmp_path, "pregame", [2022])


def test_fit_logistic_recovers_and_clamps() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1, 30_000)
    y = (rng.random(x.size) < 1 / (1 + np.exp(-(0.7 * x - 0.3)))).astype(float)
    a, b = refit_common.fit_logistic(x, y)
    assert a == pytest.approx(0.7, abs=0.04) and b == pytest.approx(-0.3, abs=0.04)
    a, b = refit_common.fit_logistic(x, 1 - y)  # negative slope -> clamped at 0
    assert a == 0.0
    assert b == pytest.approx(math.log(np.mean(1 - y) / np.mean(y)), abs=1e-9)
    with pytest.raises(ValueError):
        refit_common.fit_logistic(x[:5], np.ones(5))


def test_discrete_normal_nll_matches_manual() -> None:
    from statistics import NormalDist

    d = NormalDist(3.0, 2.0)
    want = -(math.log(d.cdf(4.5) - d.cdf(3.5)) + math.log(d.cdf(0.5) - d.cdf(-0.5))) / 2
    assert refit_common.discrete_normal_nll([4, 0], [3.0, 3.0], 2.0) == pytest.approx(want)
    assert refit_common.brier([1.0, 0.0], [1, 1]) == 0.5
    assert refit_common.log_loss([0.5], [1]) == pytest.approx(math.log(2))


# ----------------------------------------------------------------- segment scores
def test_columns_match_committed_layout() -> None:
    for seg in segment_score_refit.SEGMENTS:
        assert tuple(COEFS["segments"][seg]["columns"]) == segment_score_refit.COLUMNS


def test_pregame_features_match_production_team_features() -> None:
    rows, games = _synthetic_rows(range(2020, 2022))
    fallback = {v: float(COEFS["raw_means"][v]) for v in segment_scores.VARS}
    feats = segment_score_refit.pregame_features(rows, float(COEFS["halflife_games"]), fallback)
    checked = 0
    for g in games.itertuples():
        prod = segment_scores.team_features(rows, g.gameday)
        for team in (g.home_team, g.away_team):
            if team not in prod:
                assert (g.game_id, team) not in feats
                continue
            want = np.array([prod[team][v] for v in segment_scores.VARS])
            np.testing.assert_allclose(feats[(g.game_id, team)], want, rtol=1e-12)
            checked += 1
    assert checked == 2 * 6 * 2 * 2 - len(TEAMS)  # every team row except first games


def test_pregame_features_ignore_the_game_itself_and_later_games() -> None:
    rows, games = _synthetic_rows(range(2020, 2021))
    fallback = segment_score_refit.raw_means(rows)
    base = segment_score_refit.pregame_features(rows, 6.0, fallback)
    target = str(games.iloc[5]["game_id"])
    date = str(games.iloc[5]["gameday"])
    changed = [
        (r[0], r[1], r[2], *[999.0] * len(segment_scores.VARS)) if str(r[0]) >= date else r
        for r in rows
    ]
    after = segment_score_refit.pregame_features(changed, 6.0, fallback)
    for key, value in base.items():
        if key[0] == target or games.set_index("game_id").loc[key[0], "gameday"] <= date:
            np.testing.assert_array_equal(after[key], value)


def test_committed_fit_reproduces_production_prediction() -> None:
    rng = np.random.default_rng(8)
    off = {v: float(COEFS["raw_means"][v]) * (1 + rng.normal(0, 0.1)) for v in segment_scores.VARS}
    de = {v: float(COEFS["raw_means"][v]) * (1 + rng.normal(0, 0.1)) for v in segment_scores.VARS}
    x = np.append(
        np.column_stack(
            [[off[v] for v in segment_scores.VARS], [de[v] for v in segment_scores.VARS]]
        ).ravel(),
        1.0,
    )
    for seg in segment_score_refit.SEGMENTS:
        got = segment_score_refit.committed_fit(seg).predict(x[None, :])[0]
        assert got == pytest.approx(segment_scores.predict_team_points(seg, off, de, True))


def test_fit_segment_uses_sample_sd_and_handles_constant_columns() -> None:
    rng = np.random.default_rng(9)
    x = np.column_stack([rng.normal(5, 2, 400), np.ones(400)])
    y = 3 + 2 * x[:, 0]
    fit = segment_score_refit.fit_segment(x, y, alpha=1e-9)
    assert fit.scale[0] == pytest.approx(x[:, 0].std(ddof=1))
    assert fit.scale[1] == 1.0 and fit.coef[1] == pytest.approx(0.0)
    np.testing.assert_allclose(fit.predict(x), y, atol=1e-5)
    block = fit.as_block()
    assert len(block["coef"]) == 2 and block["alpha"] == 1e-9


def test_config_rejects_leaky_segment_splits() -> None:
    with pytest.raises(ValueError):
        segment_score_refit.SegmentScoreConfig(test_seasons=(2022, 2023))
    with pytest.raises(ValueError):
        segment_score_refit.SegmentScoreConfig(fold_seasons=(2015, 2016))
    with pytest.raises(ValueError):
        segment_score_refit.SegmentScoreConfig(extra_holdout_seasons=(2025,))
    with pytest.raises(ValueError):
        segment_score_refit.SegmentScoreConfig(selection_metric="r2")


def test_segment_refit_walk_forward_uses_only_earlier_seasons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows, games = _synthetic_rows()
    outcomes = refit_common.segment_outcomes(rows, games, list(range(2015, 2027)))
    config = segment_score_refit.SegmentScoreConfig(
        alphas=(10.0, 1000.0), halflives=(3.0, 6.0), extra_holdout_seasons=(2026,)
    )
    seen: list[int] = []
    real = segment_score_refit.fit_segment

    def spy(x: Any, y: Any, alpha: float) -> Any:
        seen.append(len(y))
        return real(x, y, alpha)

    monkeypatch.setattr(segment_score_refit, "fit_segment", spy)
    result = segment_score_refit.refit(rows, outcomes, config)
    # 4 teams x 6 weeks: the 4 first games of 2015 have no history (2 games dropped).
    assert result.metrics["games_dropped_no_prior_game"] == 2
    assert result.halflife in config.halflives
    assert set(result.alphas) == {"h1", "q1"}
    scored = result.metrics["scored"]
    assert set(scored) == {"test_2023_2024_2025", "extra_holdout_2026"}
    block = scored["test_2023_2024_2025"]["h1"]
    assert block["n_games"] == 36
    assert {"refit_holdout_fit", "committed", "naive_train_mean"} <= set(block)
    assert "refit_holdout_fit" in block["paired_team_mae_diff_vs_committed"]
    # fold fits never see the fold season or later: their row counts grow with the fold
    n_per_season = 24
    fold_sizes = {n_per_season * (s - 2015) - 4 for s in config.fold_seasons}
    assert fold_sizes <= set(seen)
    coefs = segment_score_refit.coefficients(
        result.production_fits, result.halflife, result.raw_means, config.production_train_seasons
    )
    assert coefs["trained_seasons"] == [2015, 2025]
    assert set(coefs["segments"]) == {"h1", "q1"}
    repro = result.metrics["reproduction_committed_hyperparameters"]["q1"]
    assert repro["n_coef"] == len(segment_score_refit.COLUMNS)


def test_select_prefers_lowest_error_then_smaller_value() -> None:
    config = segment_score_refit.SegmentScoreConfig(alphas=(1.0, 10.0), halflives=(3.0, 6.0))
    cv = {
        "rmse": {
            "h1": {
                "halflife=3": {"alpha=1": 2.0, "alpha=10": 1.0},
                "halflife=6": {"alpha=1": 1.5, "alpha=10": 1.5},
            },
            "q1": {
                "halflife=3": {"alpha=1": 1.0, "alpha=10": 1.0},
                "halflife=6": {"alpha=1": 0.4, "alpha=10": 0.9},
            },
        }
    }
    assert segment_score_refit.select(cv, config) == (6.0, {"h1": 1.0, "q1": 1.0})


# ----------------------------------------------------------------- segment params
def _params_frame(n: int = 4000, seed: int = 3) -> pd.DataFrame:
    """SYNTHETIC TEST-ONLY predictions and segment outcomes with known shares / SDs / rho."""
    rng = np.random.default_rng(seed)
    ph, pa = rng.normal(24, 3, n), rng.normal(21, 3, n)
    z1, z2 = rng.normal(size=n), rng.normal(size=n)
    rho = -0.2
    frame = pd.DataFrame(
        {
            "game_id": [f"g{i}" for i in range(n)],
            "season": np.repeat(np.arange(2016, 2026), n // 10),
            "pred_home": ph,
            "pred_away": pa,
            "pred_margin": ph - pa,
            "pred_total": ph + pa,
        }
    )
    frame["h1_h"] = 0.52 * ph + 6.0 * z1
    frame["h1_a"] = 0.49 * pa + 5.0 * (rho * z1 + math.sqrt(1 - rho**2) * z2)
    frame["q1_h"] = 0.2 * ph + 4.0 * z1
    frame["q1_a"] = 0.19 * pa + 4.0 * z2
    frame["fg_h"] = ph + 9.0 * z2
    frame["fg_a"] = pa + 9.0 * z1
    return frame


def test_fit_params_recovers_shares_sds_and_rho() -> None:
    fit = segment_params_refit.fit_params(_params_frame())
    kh, ka, sh, sa, rho = fit["1h"]
    assert kh == pytest.approx(0.52, abs=0.01) and ka == pytest.approx(0.49, abs=0.01)
    assert sh == pytest.approx(6.0, rel=0.05) and sa == pytest.approx(5.0, rel=0.05)
    assert rho == pytest.approx(-0.2, abs=0.04)
    assert fit["fg"][:2] == (1.0, 1.0)


def test_sigmas_match_production() -> None:
    for seg in ("fg", "1h", "1q"):
        assert segment_params_refit.sigmas(bps.SEGMENT_PARAMS[seg]) == pytest.approx(
            bps._sigmas(seg)
        )


def test_params_refit_is_season_ordered() -> None:
    frame = _params_frame()
    base = segment_params_refit.refit(frame)
    shifted = frame.copy()
    test_rows = shifted["season"] >= 2023
    shifted.loc[test_rows, "h1_h"] += 50.0
    after = segment_params_refit.refit(shifted)
    assert after["train_fit"] == base["train_fit"]
    assert after["all_seasons_fit"] != base["all_seasons_fit"]
    metrics = after["metrics"]
    assert metrics["test_refit"]["1h"]["home"]["bias_actual_minus_mean"] > 40
    assert "1q" in metrics["test_paired_nll_refit_minus_committed"]
    diff = segment_params_refit.param_diff(base["train_fit"], range(2016, 2023))
    assert diff["1h"]["rho"]["committed"] == bps.SEGMENT_PARAMS["1h"][4]
    with pytest.raises(ValueError):
        segment_params_refit.ParamsConfig(test_seasons=(2022,))


def test_build_frame_requires_one_outcome_per_replay_game() -> None:
    replay = pd.DataFrame(
        {
            "game_id": ["a", "b"],
            "season": [2020, 2020],
            "pred_margin": [3.0, -1.0],
            "pred_total": [44.0, 40.0],
        }
    )
    outcomes = pd.DataFrame(
        {
            "game_id": ["a", "b"],
            "season": [2020, 2020],
            **{c: [1.0, 2.0] for c in refit_common.OUTCOME_COLUMNS},
        }
    )
    frame = segment_params_refit.build_frame(replay, outcomes)
    assert list(frame["pred_home"]) == [23.5, 19.5]
    with pytest.raises(ValueError, match="no outcome"):
        segment_params_refit.build_frame(replay, outcomes.iloc[:1])
    with pytest.raises(ValueError, match="repeats"):
        segment_params_refit.build_frame(pd.concat([replay, replay]), outcomes)
    with pytest.raises(ValueError, match="missing columns"):
        segment_params_refit.build_frame(replay.drop(columns="pred_total"), outcomes)


# ----------------------------------------------------------------- segment calibration
def test_calibration_cells_cover_the_committed_table_exactly() -> None:
    fittable = set(segment_calibration_refit.FITTABLE)
    missing = set(segment_calibration_refit.MISSING_INPUTS)
    assert not fittable & missing
    assert fittable | missing == set(bps.SEGMENT_CALIBRATION)


def test_half_line() -> None:
    assert segment_calibration_refit.half_line(10.2) == 10.5
    assert segment_calibration_refit.half_line(10.9) == 10.5
    assert segment_calibration_refit.half_line(11.0) == 11.5


def test_raw_probabilities_events_and_lines() -> None:
    frame = pd.DataFrame(
        {
            "game_id": ["g1", "g2"],
            "season": [2023, 2025],
            "pred_home": [27.0, 20.0],
            "pred_away": [20.0, 20.0],
            "spread_line": [3.0, np.nan],
            "total_line": [45.0, 41.0],
            "home_moneyline": [-150.0, np.nan],
            "away_moneyline": [130.0, 110.0],
            "q1_h": [7.0, 3.0],
            "q1_a": [7.0, 0.0],
            "h1_h": [14.0, 3.0],
            "h1_a": [10.0, 7.0],
            "fg_h": [27.0, 10.0],
            "fg_a": [20.0, 13.0],
        }
    )
    raw = segment_calibration_refit.raw_probabilities(frame)
    ml = raw[raw["market"] == "moneyline"]
    # g1 1Q is tied (excluded); g2 FG has no closing moneyline (excluded)
    assert set(zip(ml["game_id"], ml["segment"], strict=True)) == {
        ("g1", "fg"),
        ("g1", "1h"),
        ("g2", "1h"),
        ("g2", "1q"),
    }
    tt = raw[raw["market"] == "team_total"]
    assert set(tt["game_id"]) == {"g1"}  # g2 has no closing spread
    home_fg = tt[(tt["segment"] == "fg") & (tt["side"] == "home")].iloc[0]
    assert home_fg["line"] == 24.5 and home_fg["won"] == 1.0
    kh = bps.SEGMENT_PARAMS["1q"][0]
    home_q1 = tt[(tt["segment"] == "1q") & (tt["side"] == "home")].iloc[0]
    assert home_q1["line"] == math.floor(kh * 24.0) + 0.5
    assert ((raw["p_raw"] > 0) & (raw["p_raw"] < 1)).all()
    fg_ml = ml[ml["segment"] == "fg"].iloc[0]
    assert fg_ml["p_raw"] > 0.5  # home projected +7


def test_calibration_refit_fits_cells_and_lists_missing() -> None:
    rng = np.random.default_rng(12)
    recs = []
    for seg, market in [
        *segment_calibration_refit.FITTABLE,
        ("1h", "moneyline"),
        ("1q", "moneyline"),
    ]:
        for season in (2023, 2024, 2025):
            p = rng.uniform(0.2, 0.8, 400)
            truth = 1 / (1 + np.exp(-0.5 * np.log(p / (1 - p))))
            won = (rng.random(400) < truth).astype(float)
            recs.append(
                pd.DataFrame(
                    {"segment": seg, "market": market, "season": season, "p_raw": p, "won": won}
                )
            )
    out = segment_calibration_refit.refit(pd.concat(recs, ignore_index=True))
    assert set(out["coefficients"]) == {f"{s}|{m}" for s, m in segment_calibration_refit.FITTABLE}
    assert out["coefficients"]["fg|moneyline"][0] == pytest.approx(0.5, abs=0.2)
    assert out["cells"]["1h|moneyline"]["kind"] == "diagnostic_direct_outcome"
    assert "1q|spread" in out["not_fit"]
    hold = out["cells"]["1h|team_total"]["holdout"]
    assert hold["n"] == 400 and "log_loss_committed_cal" in hold
    with pytest.raises(ValueError):
        segment_calibration_refit.CalibrationConfig(fit_seasons=(2025,))


# ----------------------------------------------------------------- QB adjust
def _qb_frame(seed: int = 4) -> pd.DataFrame:
    """SYNTHETIC TEST-ONLY replay rows with a known affine QB stack."""
    rng = np.random.default_rng(seed)
    n = 3000
    frame = pd.DataFrame(
        {
            "game_id": [f"g{i}" for i in range(n)],
            "season": np.repeat(np.arange(2016, 2026), n // 10),
            "stacked": rng.normal(0, 6, n),
            "v3_total": rng.normal(45, 4, n),
            "qbadj_qb_value_diff": rng.normal(0, 0.15, n),
            "qbadj_qb_value_sum": rng.normal(0, 0.15, n),
            "qbadj_backup_sum": rng.integers(0, 2, n).astype(float),
        }
    )
    frame["result"] = 0.5 + 0.9 * frame["stacked"] + 5 * frame["qbadj_qb_value_diff"]
    frame["total"] = 20 + 0.5 * frame["v3_total"] + 8 * frame["qbadj_qb_value_sum"]
    frame["total"] -= 2 * frame["qbadj_backup_sum"]
    frame["spread_line"] = frame["result"].round()
    frame["total_line"] = frame["total"].round()
    m = stats_qb_adjust.MARGIN_STACK
    t = stats_qb_adjust.TOTAL_STACK
    frame["qbadj_margin"] = (
        m["intercept"]
        + m["margin"] * frame["stacked"]
        + m["qb_diff"] * (frame["qbadj_qb_value_diff"])
    )
    frame["qbadj_total"] = (
        t["intercept"]
        + t["total"] * frame["v3_total"]
        + t["qb_sum"] * frame["qbadj_qb_value_sum"]
        + t["backup_sum"] * frame["qbadj_backup_sum"]
    )
    return frame


def test_qb_stack_refit_recovers_affine_and_is_season_ordered() -> None:
    frame = _qb_frame()
    out = qb_adjust_refit.refit(frame)
    margin = out["committed_base"]["margin_stack"]
    assert margin["margin"] == pytest.approx(0.9) and margin["qb_diff"] == pytest.approx(5.0)
    total = out["committed_base"]["total_stack"]
    assert total["backup_sum"] == pytest.approx(-2.0)
    assert out["committed_base"]["train_seasons"] == list(range(2016, 2023))
    assert out["committed_replay_parity"] == {"margin": 0.0, "total": 0.0}
    test = out["test_committed_base"]
    assert test["margin_mae"]["refit_stack"] == pytest.approx(0.0, abs=1e-6)
    assert test["paired_mae_diff_vs_base"]["margin"]["refit_stack"]["diff"] < 0
    shifted = frame.copy()
    shifted.loc[shifted["season"] >= 2023, "result"] += 30
    assert qb_adjust_refit.refit(shifted)["committed_base"]["margin_stack"] == pytest.approx(margin)


def test_committed_stack_application_matches_production_adjust() -> None:
    frame = _qb_frame().iloc[:3]
    got_m = qb_adjust_refit.apply(
        stats_qb_adjust.MARGIN_STACK, frame, qb_adjust_refit.MARGIN_INPUTS
    )
    got_t = qb_adjust_refit.apply(stats_qb_adjust.TOTAL_STACK, frame, qb_adjust_refit.TOTAL_INPUTS)
    for i, row in enumerate(frame.itertuples()):
        want_m, want_t, _ = stats_qb_adjust.adjust(
            row.stacked,
            row.v3_total,
            qb_margin=(row.qbadj_qb_value_diff, 0.0),
            qb_total=(row.qbadj_qb_value_sum, 0.0),
            backup=(row.qbadj_backup_sum, 0.0),
        )
        assert got_m[i] == pytest.approx(want_m) and got_t[i] == pytest.approx(want_t)


def test_qb_oof_fit_and_leak_guards() -> None:
    frame = _qb_frame()
    train = frame[frame["season"] < 2023].copy()
    oof = train.assign(oof_margin=train["stacked"], oof_total=train["v3_total"])
    oof.loc[oof["season"] == 2016, "oof_margin"] = np.nan
    test = frame[frame["season"] >= 2023]
    base = test.assign(refit_margin=test["stacked"], refit_total=test["v3_total"])
    out = qb_adjust_refit.refit(frame, oof=oof, test_refit_base=base)
    assert out["oof_base"]["margin_seasons"] == list(range(2017, 2023))
    assert out["oof_base"]["total_seasons"] == list(range(2016, 2023))
    assert "refit_stack_oof_base" in out["test_refit_base"]["margin_mae"]
    with pytest.raises(ValueError, match="test seasons"):
        qb_adjust_refit.refit(
            frame, oof=frame.assign(oof_margin=0.0, oof_total=0.0), test_refit_base=base
        )
    with pytest.raises(ValueError, match="missing columns"):
        qb_adjust_refit.refit(frame.drop(columns="v3_total"))
    with pytest.raises(ValueError):
        qb_adjust_refit.QbAdjustConfig(train_seasons=(2016, 2023))
    with pytest.raises(ValueError, match="too few rows"):
        qb_adjust_refit.fit_ols(frame.iloc[:2], qb_adjust_refit.MARGIN_INPUTS, "result")


# ----------------------------------------------------------------- review fixes
def test_load_replay_rejects_rows_without_model_id(tmp_path: Path) -> None:
    for i, blank in enumerate((None, "", "  ")):
        season = 2030 + i
        table = pd.DataFrame(
            {
                "game_id": ["g1", "g2"],
                "model_id": ["stats_ensemble_v5_joint", blank],
                "mode": ["pregame", "pregame"],
            }
        )
        table.to_csv(tmp_path / f"bt_pregame_{season}.csv", index=False)
        with pytest.raises(ValueError, match="no model_id"):
            refit_common.load_replay(tmp_path, "pregame", [season])


def test_publish_dir_restores_previous_artifacts_if_the_swap_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "pub"
    out.mkdir()
    (out / "results.json").write_text('{"old": true}')
    real = os.replace

    def flaky(src: Any, dst: Any) -> None:
        if Path(src).name.startswith(".pub.") and ".old." not in Path(src).name:
            raise OSError("simulated rename failure")
        real(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    with pytest.raises(OSError, match="simulated"):
        refit_common.publish_dir(out, {"results.json": {"new": True}})
    assert json.loads((out / "results.json").read_text()) == {"old": True}
    assert [p.name for p in tmp_path.iterdir()] == ["pub"]  # no stage or backup left behind


def test_pregame_fallback_is_point_in_time() -> None:
    rows, games = _synthetic_rows(range(2020, 2021))
    passr = 3 + segment_scores.VARS.index("passr")
    # AAA reports no passr up to and including its 3rd game, so its pregame passr for that
    # game must fall back to the league mean of rows dated strictly before it.
    aaa = sorted(str(r[0]) for r in rows if r[2] == "AAA")
    rows = [
        (*r[:passr], None, *r[passr + 1 :]) if r[2] == "AAA" and str(r[0]) <= aaa[2] else r
        for r in rows
    ]
    target = next(r for r in rows if r[2] == "AAA" and str(r[0]) == aaa[2])
    stats: dict[str, int] = {}
    base = segment_score_refit.pregame_features(rows, 6.0, stats=stats)
    assert stats["fallback_values_used"] >= 2
    prior = [float(r[passr]) for r in rows if str(r[0]) < aaa[2] and r[passr] is not None]
    got = base[(str(target[1]), "AAA")][segment_scores.VARS.index("passr")]
    assert got == pytest.approx(float(np.mean(prior)))
    # Changing every observation dated on/after the target date changes no feature of a game
    # on/before that date, including the fallback.
    later = [
        (r[0], r[1], r[2], *[None if v is None else 999.0 for v in r[3:]])
        if str(r[0]) >= aaa[2]
        else r
        for r in rows
    ]
    after = segment_score_refit.pregame_features(later, 6.0)
    dates = dict(zip(games["game_id"], games["gameday"], strict=True))
    checked = 0
    for key, value in base.items():
        if dates[key[0]] <= aaa[2]:
            np.testing.assert_array_equal(after[key], value)
            checked += 1
    assert checked > 0


def test_games_without_any_pregame_value_are_dropped_and_counted() -> None:
    rows, games = _synthetic_rows(range(2020, 2021))
    passr = 3 + segment_scores.VARS.index("passr")
    first_dates = sorted({str(r[0]) for r in rows})[:2]
    # Nobody reports passr on the first two dates: there is no earlier league value either.
    rows = [(*r[:passr], None, *r[passr + 1 :]) if str(r[0]) in first_dates else r for r in rows]
    feats = segment_score_refit.pregame_features(rows, 6.0)
    outcomes = refit_common.segment_outcomes(rows, games, [2020])
    design = segment_score_refit.build_design(outcomes, feats)
    assert design.dropped_unsupported > 0
    assert not np.isnan(design.x).any()


def test_close_benchmark_uses_available_quotes_only() -> None:
    frame = _qb_frame()
    frame.loc[frame.index[-5:], "spread_line"] = np.nan
    frame["total_line"] = np.nan
    test = frame[frame["season"] >= 2023]
    out = qb_adjust_refit.evaluate(
        test, "stacked", "v3_total", {"committed_stack": qb_adjust_refit.committed()}
    )
    assert out["n_games"] == len(test)
    assert out["close_n_games"] == {"margin": len(test) - 5, "total": 0}
    assert out["total_mae"]["close"] is None
    have = test["spread_line"].notna()
    want = float(np.mean(np.abs(test["spread_line"][have] - test["result"][have])))
    assert out["margin_mae"]["close"] == pytest.approx(want, abs=1e-4)
    assert not math.isnan(out["margin_mae"]["base"])
    json.dumps(out, allow_nan=False)  # publishable
