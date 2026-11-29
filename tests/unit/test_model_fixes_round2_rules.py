"""Round-2 pre-registered rules (ADR_MODEL_FIXES_ROUND2): mechanics on synthetic data.

Every frame below is test-only synthetic data from a seeded RNG; no production data is
fabricated. The real-data results live in docs/evaluation/model_fixes_2026-11-29/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gbsv_nfl.models import model_fixes_round2 as mf
from gbsv_nfl.pipeline import board_preview_segments as seg
from gbsv_nfl.pipeline.board_pricing import cover_probs

RULES = Path(__file__).resolve().parents[2] / "docs/evaluation/model_fixes_2026-11-29/rules.json"


def test_rules_json_is_the_module_spec() -> None:
    on_disk = json.loads(RULES.read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(mf.RULES_SPEC))
    assert on_disk["id"] == mf.RULES_ID
    assert set(on_disk["rules"]) == {
        "qb_stack",
        "segment_shares",
        "segment_ml_outcome_calibration",
        "fg_moneyline_market",
    }
    assert on_disk["z_crit"] == pytest.approx(1.959964, abs=1e-6)


def test_pre_round2_values_are_the_rollback_values() -> None:
    pre = mf.PRE_ROUND2
    assert pre["MARGIN_STACK"] == {"intercept": 0.644964, "margin": 0.954268, "qb_diff": 6.230461}
    assert pre["TOTAL_STACK"]["total"] == 0.406899
    assert pre["SEGMENT_PARAMS"]["1h"][:2] == (0.5244, 0.4866)
    assert pre["SEGMENT_PARAMS"]["1q"][:2] == (0.2052, 0.1861)
    assert pre["SEGMENT_ML_MC_SLOPE"] == {"1h": 0.0601, "1q": 0.1569}
    assert pre["FG_ML_MARKET_SLOPE"] == 1.0
    # At the rule commit the frozen copy was exactly what production served; production now
    # follows the results (tests/unit/test_model_fixes_round2_production.py). The 1H/1Q
    # moneyline market-combination slope is not changed by round 2.
    for s in ("1h", "1q"):
        assert pre["SEGMENT_ML_MC_SLOPE"][s] == seg.SEGMENT_CALIBRATION[(s, "moneyline")][0]
    # SDs/rho are not touched by round 2: the frozen copy equals production.
    for s in ("1h", "1q", "fg"):
        assert pre["SEGMENT_PARAMS"][s][2:] == seg.SEGMENT_PARAMS[s][2:]
    for s in ("1h", "1q"):
        assert pre["SEGMENT_ML_MC_TO_ANALYTIC_BETA"][s] == seg.MC_TO_ANALYTIC_BETA[(s, "moneyline")]


def test_mean_se_iid_and_cluster() -> None:
    rng = np.random.default_rng(1)  # test-only
    d = rng.normal(0.1, 1.0, 2000)
    out = mf.mean_se(d, list(range(2000)))
    assert out["se_iid"] == pytest.approx(np.std(d, ddof=1) / math.sqrt(2000), abs=1e-5)
    assert out["se_cluster"] == pytest.approx(out["se_iid"], rel=0.05)
    shared = np.repeat(rng.normal(0, 1, 40), 50) + rng.normal(0, 0.1, 2000)
    clustered = mf.mean_se(shared, [i // 50 for i in range(2000)])
    assert clustered["se"] == clustered["se_cluster"] > 3 * clustered["se_iid"]
    with pytest.raises(ValueError):
        mf.mean_se([1.0], [0])


# --- rule 1 -------------------------------------------------------------------------------


def _oof(qb_effect: float, seed: int, n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(seed)  # test-only synthetic out-of-fold table
    rows: list[dict[str, Any]] = []
    for season in range(2018, 2023):
        for i in range(n):
            base = float(rng.normal(0, 6))
            qd = float(rng.normal(0, 0.15))
            tot = float(rng.normal(45, 4))
            rows.append(
                {
                    "season": season,
                    "week": 1 + i % 17,
                    "cal_stacked": base if season >= 2019 else np.nan,
                    "oof_total": tot,
                    "qbadj_qb_value_diff": qd,
                    "qbadj_qb_value_sum": float(rng.normal(0, 0.1)),
                    "qbadj_backup_sum": float(rng.integers(0, 2)),
                    "result": base + qb_effect * qd + float(rng.normal(0, 10)),
                    "total": tot + float(rng.normal(0, 10)),
                }
            )
    return pd.DataFrame(rows)


def test_qb_rule_drops_a_term_without_evidence() -> None:
    out = mf.qb_stack_rule(_oof(0.0, 3), "margin")
    assert out["training_rows"]["seasons"] == [2019, 2020, 2021, 2022]
    assert out["training_rows"]["evaluation_seasons"] == [2020, 2021, 2022]
    assert out["chosen"] == "drop"
    assert out["served_stack"] == mf.DROP_MARGIN_STACK
    total = mf.qb_stack_rule(_oof(0.0, 3), "total")
    assert total["training_rows"]["evaluation_seasons"] == [2019, 2020, 2021, 2022]
    # The committed total stack shrinks an unbiased base and loses; nothing beats drop.
    assert total["chosen"] == "drop"


def test_qb_rule_keeps_a_term_that_beats_drop_beyond_noise() -> None:
    out = mf.qb_stack_rule(_oof(40.0, 4), "margin")
    assert out["qualifies"]["refit_oof"]
    assert out["chosen"] in {"refit_oof", "committed"}
    if out["chosen"] == "refit_oof":
        assert out["served_stack"] == out["refit_oof_stack_all_rows"]
        assert out["served_stack"]["qb_diff"] == pytest.approx(40.0, abs=8.0)


def test_qb_rule_refuses_test_seasons() -> None:
    frame = _oof(0.0, 5)
    frame.loc[0, "season"] = 2023
    with pytest.raises(ValueError):
        mf.qb_stack_rule(frame, "margin")


def test_score_qb_stacks_reports_paired_diffs() -> None:
    test = _oof(0.0, 6).assign(
        stacked=lambda f: f["cal_stacked"].fillna(0.0),
        v3_total=lambda f: f["oof_total"],
        spread_line=lambda f: f["result"].round(),
        total_line=np.nan,
    )
    out = mf.score_qb_stacks(test, "margin", mf.fixed_stacks("margin"), "stacked")
    assert set(out["mae"]) == {"committed", "drop"}
    assert set(out["paired_mae_diff_vs_drop"]) == {"committed"}
    assert out["close_n_games"] == len(test)
    tot = mf.score_qb_stacks(test, "total", mf.fixed_stacks("total"), "v3_total")
    assert tot["close_n_games"] == 0 and tot["close_mae"] is None


def test_served_projection_identity_stacks_return_the_base() -> None:
    frame = _oof(0.0, 7).assign(stacked=1.5, v3_total=44.0)
    m, t = mf.served_projection(frame, mf.DROP_MARGIN_STACK, mf.DROP_TOTAL_STACK)
    assert np.allclose(m, 1.5) and np.allclose(t, 44.0)


# --- rule 2 -------------------------------------------------------------------------------


def _share_frame(seed: int, seasons: range, k_home: float = 0.515) -> pd.DataFrame:
    rng = np.random.default_rng(seed)  # test-only synthetic projection + segment scores
    n = 200 * len(seasons)
    ph = rng.normal(24, 4, n)
    pa = rng.normal(21, 4, n)
    frame = pd.DataFrame(
        {
            "game_id": [f"g{i}" for i in range(n)],
            "season": np.repeat(list(seasons), 200),
            "week": np.tile(1 + np.arange(200) % 17, len(seasons)),
            "pred_home": ph,
            "pred_away": pa,
        }
    )
    for col, (kh, ka, sd) in {
        "h1": (k_home, 0.493, 6.8),
        "q1": (0.203, 0.187, 4.4),
        "fg": (1.0, 1.0, 9.4),
    }.items():
        frame[f"{col}_h"] = np.maximum(0, np.round(kh * ph + rng.normal(0, sd, n)))
        frame[f"{col}_a"] = np.maximum(0, np.round(ka * pa + rng.normal(0, sd, n)))
    return frame


def test_share_rule_fits_on_train_and_adopts_a_non_inferior_candidate() -> None:
    train = _share_frame(8, range(2016, 2023))
    cand = mf.candidate_shares(train)
    ratio = train["h1_h"].sum() / train["pred_home"].sum()
    assert cand["1h"][0] == pytest.approx(ratio) and 0.5 < ratio < 0.56
    params = mf.with_shares(cand)
    assert params["1h"][2:] == mf.PRE_ROUND2["SEGMENT_PARAMS"]["1h"][2:]
    test = _share_frame(9, range(2023, 2026))
    out = mf.score_shares(test, params, mf.PRE_ROUND2["SEGMENT_PARAMS"])
    assert out["1h"]["adopt"]
    assert (
        out["1h"]["margin_bias_check"]["abs_bias_candidate"]
        < out["1h"]["margin_bias_check"]["abs_bias_committed"]
    )
    with pytest.raises(ValueError):
        mf.candidate_shares(test)
    with pytest.raises(ValueError):
        mf.score_shares(train, params, mf.PRE_ROUND2["SEGMENT_PARAMS"])


def test_share_rule_rejects_a_candidate_that_is_worse() -> None:
    test = _share_frame(10, range(2023, 2026), k_home=0.5244)
    bad = mf.with_shares({"1h": (0.45, 0.55), "1q": (0.2052, 0.1861)})
    out = mf.score_shares(test, bad, mf.PRE_ROUND2["SEGMENT_PARAMS"])
    assert not out["1h"]["adopt"]
    assert out["1h"]["nll_worse_beyond_noise"]


# --- rule 3 -------------------------------------------------------------------------------


def test_ml_p_raw_and_committed_prob_match_production() -> None:
    for s in ("1h", "1q"):
        sig = seg._sigmas(s)["margin"]
        assert mf.segment_margin_sigma(s) == pytest.approx(sig)
        for margin in (-6.3, -0.4, 0.0, 1.7, 9.0):
            p = mf.ml_p_raw([margin], s)[0]
            assert p == pytest.approx(cover_probs(margin, sig, 0.0)[0])
            assert mf.committed_ml_prob([p], s)[0] == pytest.approx(
                seg.calibrated_signal(s, "moneyline", p)
            )


def _ml_rows(slope_true: float, seasons: range, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)  # test-only
    n = 250 * len(seasons)
    margin = rng.normal(0.8, 3.0, n)
    p = mf.ml_p_raw(margin, "1h")
    z = slope_true * np.log(p / (1 - p))
    home_leads = rng.random(n) < 1 / (1 + np.exp(-z))
    yh = np.where(home_leads, 10.0, 3.0)
    ya = np.where(home_leads, 3.0, 10.0)
    yh[:5] = ya[:5] = 7.0  # ties are dropped
    return mf.ml_sample(
        [f"g{i}" for i in range(n)],
        np.repeat(list(seasons), 250),
        np.tile(1 + np.arange(250) % 17, len(seasons)),
        margin,
        np.zeros(n),
        yh,
        ya,
        "1h",
    )


def test_ml_rule_estimates_on_training_and_adopts_a_better_slope() -> None:
    train = _ml_rows(1.3, range(2017, 2023), 11)
    assert len(train) == 250 * 6 - 5
    est = mf.ml_outcome_estimate(train, "1h").as_dict()
    assert est["a_hat"] == pytest.approx(1.3, abs=0.25)
    assert 0 < est["a_shrunk"] < est["a_hat"]
    test = _ml_rows(1.3, range(2023, 2026), 12)
    out = mf.score_ml_calibration(test, "1h", est["a_shrunk"])
    assert out["adopt"]
    assert out["log_loss"]["candidate"] < out["log_loss"]["committed_spread_reuse"]
    with pytest.raises(ValueError):
        mf.ml_outcome_estimate(test, "1h")


def test_ml_rule_does_not_adopt_without_an_improvement() -> None:
    test = _ml_rows(0.06, range(2023, 2026), 13)
    out = mf.score_ml_calibration(test, "1h", 0.0601 * 0.9909)
    assert not out["adopt"]  # identical to committed: diff 0


# --- rule 4 -------------------------------------------------------------------------------


def _fg_rows(a_true: float, seasons: range, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)  # test-only synthetic closes and outcomes
    n = 270 * len(seasons)
    close_logit = rng.normal(0.3, 1.0, n)
    margin = rng.normal(2.0, 6.0, n)
    p_close = 1 / (1 + np.exp(-close_logit))
    p_model = np.array([0.5 * (1 + math.erf(m / (11.75 * math.sqrt(2)))) for m in margin])
    x = np.log(p_model / (1 - p_model)) - close_logit
    won = rng.random(n) < 1 / (1 + np.exp(-(close_logit + a_true * x)))

    def american(p: float) -> float:
        return -100 * p / (1 - p) if p >= 0.5 else 100 * (1 - p) / p

    return pd.DataFrame(
        {
            "game_id": [f"g{i}" for i in range(n)],
            "season": np.repeat(list(seasons), 270),
            "week": np.tile(1 + np.arange(270) % 17, len(seasons)),
            "result": np.where(won, 3.0, -3.0),
            "margin": margin,
            "home_moneyline": [american(p) for p in p_close],
            "away_moneyline": [american(1 - p) for p in p_close],
        }
    )


def test_offset_slope_fit_and_standard_errors() -> None:
    rows = _fg_rows(0.6, range(2016, 2023), 14)
    sample, counts = mf.fg_ml_sample(rows, rows["margin"])
    assert counts["n_sample"] == len(rows) and counts["n_ties_excluded"] == 0
    assert np.allclose(sample["p_close"], 1 / (1 + np.exp(-sample["offset"])), atol=1e-3)
    est = mf.fg_ml_estimate(sample).as_dict()
    assert est["a_hat"] == pytest.approx(0.6, abs=0.25)
    assert est["se"] == max(est["se_fisher"], est["se_cluster"])
    with pytest.raises(ValueError):
        mf.fit_offset_slope([0.0, 0.0], [0.0, 0.0], [1.0, 0.0])
    with pytest.raises(ValueError):
        mf.offset_slope_ses([1.0, 2.0], [0.0, 0.0], [1.0, 0.0], 0.1, [0, 0])


def test_fg_ml_rule_serves_zero_when_the_model_adds_nothing() -> None:
    rows = _fg_rows(0.0, range(2019, 2023), 15)
    sample, _ = mf.fg_ml_sample(rows, rows["margin"])
    est = mf.fg_ml_estimate(sample).as_dict()
    assert est["a_shrunk"] == 0.0
    test_rows = _fg_rows(0.0, range(2023, 2026), 16)
    test, _ = mf.fg_ml_sample(test_rows, test_rows["margin"])
    out = mf.score_fg_ml(test, {"raw": 1.0, "zero": 0.0})
    assert out["zero"]["log_loss"] == out["market_no_vig"]["log_loss"]
    assert out["zero"]["fire_ge_2"]["n_games"] == 0 and out["zero"]["lean"]["n_games"] == 0
    assert out["raw"]["fire_ge_2"]["n_games"] > 0
    with pytest.raises(ValueError):
        mf.fg_ml_estimate(test)


def test_fg_ml_sample_drops_ties_and_unpriced_games() -> None:
    rows = _fg_rows(0.0, range(2019, 2020), 17).iloc[:6].copy()
    rows.loc[rows.index[0], "result"] = 0.0
    rows.loc[rows.index[1], "home_moneyline"] = np.nan
    sample, counts = mf.fg_ml_sample(rows, rows["margin"])
    assert counts == {
        "n_rows": 6,
        "n_ties_excluded": 1,
        "n_without_two_moneylines": 1,
        "n_sample": 4,
    }
    assert len(sample) == 4


# --- decisions use full precision; the fit converges --------------------------------------

# mean 0.000484 / se 0.000246: 0.000484 > 1.96 * 0.000246 = 0.000482 (worse beyond noise),
# but rounded to 5 dp it is 0.00048 vs 1.96 * 0.00025 = 0.00049 (not worse).
_EDGE = {"mean": 0.000484, "se_iid": 0.000246, "se_cluster": 0.0002, "se": 0.000246, "n": 100}


def test_noise_helpers_use_full_precision() -> None:
    assert mf.worse_beyond_noise(_EDGE)
    assert not mf.worse_beyond_noise(mf.rounded_stats(_EDGE))
    neg = _EDGE | {"mean": -0.000484}
    assert mf.better_beyond_noise(neg)
    assert not mf.better_beyond_noise(mf.rounded_stats(neg))
    # The review's example flips the other way: mean 0.000494 <= 1.96 * 0.000254 = 0.000498
    # (not worse), but rounded 0.00049 > 1.96 * 0.00025 = 0.00048999 (worse).
    review = _EDGE | {"mean": 0.000494, "se": 0.000254}
    assert not mf.worse_beyond_noise(review)
    assert mf.worse_beyond_noise(mf.rounded_stats(review))
    raw = mf.mean_se_raw([0.1234567, 0.2, 0.3], [0, 1, 2])
    assert raw["mean"] == pytest.approx((0.1234567 + 0.5) / 3, abs=1e-12)
    assert mf.mean_se([0.1234567, 0.2, 0.3], [0, 1, 2]) == mf.rounded_stats(raw)


def test_share_decision_is_not_reversed_by_rounding(monkeypatch: pytest.MonkeyPatch) -> None:
    test = _share_frame(19, range(2023, 2026))
    params = mf.with_shares(mf.candidate_shares(_share_frame(20, range(2016, 2023))))
    calls = {"n": 0}

    def fake(diff: Any, clusters: Any) -> dict[str, float | int]:
        calls["n"] += 1
        return dict(_EDGE)

    monkeypatch.setattr(mf, "mean_se_raw", fake)
    out = mf.score_shares(test, params, mf.PRE_ROUND2["SEGMENT_PARAMS"])
    assert calls["n"] > 0
    assert out["1h"]["nll_worse_beyond_noise"] == ["home", "away", "margin", "total"]
    assert not out["1h"]["adopt"]
    # The published copy is rounded; the decision was not made on it.
    assert out["1h"]["nll_paired_candidate_minus_committed"]["home"]["mean"] == 0.00048


def test_ml_and_qb_decisions_are_not_reversed_by_rounding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    neg = _EDGE | {"mean": -0.000484}
    monkeypatch.setattr(mf, "mean_se_raw", lambda diff, clusters: dict(neg))
    out = mf.score_ml_calibration(_ml_rows(1.0, range(2023, 2026), 21), "1h", 0.9)
    assert out["adopt"]
    assert out["paired_log_loss_candidate_minus_committed"]["mean"] == -0.00048
    rule = mf.qb_stack_rule(_oof(0.0, 22), "margin")
    assert rule["qualifies"] == {"committed": True, "refit_oof": True}
    assert rule["chosen"] in {"committed", "refit_oof"}


def test_offset_slope_damped_newton_converges_where_plain_newton_oscillates() -> None:
    x, off, won = [-2.5, 2.5], [2.5, -2.5], [0.0, 0.0]
    assert mf.fit_offset_slope(x, off, won) == pytest.approx(1.0, abs=1e-8)
    # Plain Newton from 0 overshoots: the first step lands far past the optimum.
    p = 1 / (1 + np.exp(-np.array(off)))
    xs = np.array(x)
    step = float(np.sum((np.array(won) - p) * xs) / np.sum(p * (1 - p) * xs * xs))
    assert step > 2.0
    # No finite maximum (separable): refuse instead of returning a runaway slope.
    with pytest.raises(ValueError, match=r"converge|diverged"):
        mf.fit_offset_slope([1.0, 2.0], [0.0, 0.0], [1.0, 1.0])


def test_qb_change_flags_and_subgroup_sensitivity_report_only() -> None:
    replay = pd.DataFrame(
        {
            "game_id": ["2020_01_OAK_KC", "2020_02_KC_LV", "2020_03_LV_DEN", "2020_04_KC_DEN"],
            "season": [2020] * 4,
            "week": [1, 2, 3, 4],
            "qb_home": ["P Mahomes", "D Carr", "D Lock", "D Lock"],
            "qb_away": ["D Carr", "P Mahomes", "M Mariota", "C Henne"],
            "f_qb_h": [0.0, 0.0, 0.0, 0.0],
            "f_qb_a": [0.0, 0.0, 0.0, 0.0],
            "qbadj_backup_sum": [0.0, 0.0, 0.0, 1.0],
            "qb_override": [None, None, None, None],
        }
    )
    flags = mf.qb_change_flags(replay).set_index("game_id")
    # OAK -> LV alias: Carr continues; Mariota replaces Carr (name change); Henne is a backup.
    assert list(flags["name_change"]) == [False, False, True, True]
    assert list(flags["backup"]) == [False, False, False, True]
    assert list(flags["qb_change"]) == [False, False, True, True]
    rows = replay.assign(
        stacked=[3.0, -2.0, 1.0, 4.0],
        qbadj_qb_value_diff=[0.1, -0.1, 0.2, 0.0],
        result=[7, -3, 3, 10],
        spread_line=[3.0, -1.0, 2.5, 3.5],
    )
    out = mf.qb_change_sensitivity(rows, "margin", "stacked", flags["qb_change"])
    assert out["qb_change"]["n_games"] == 2 and out["no_qb_change"]["n_games"] == 2
    assert out["qb_change"]["mean_abs_served_minus_close"]["drop"] == pytest.approx(1.0)


def test_shrink_recheck_uses_the_given_stacks() -> None:
    oof = _oof(0.0, 18).assign(
        game_id=lambda f: [f"g{i}" for i in range(len(f))],
        spread_line=lambda f: (f["cal_stacked"].fillna(0.0) * 2).round() / 2 + 0.5,
        total_line=lambda f: (f["oof_total"] * 2).round() / 2 + 0.5,
    )
    out = mf.shrink_recheck(oof, mf.DROP_MARGIN_STACK, mf.DROP_TOTAL_STACK)
    assert set(out) == {"fg_cover", "fg_over"}
    assert out["fg_cover"]["n"] == int(oof["cal_stacked"].notna().sum())
    assert out["fg_over"]["n"] == len(oof)
