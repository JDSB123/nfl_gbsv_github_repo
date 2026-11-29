"""Joint stats-only margin model (elastic net over all stats sources, stacked with v4) and
v3 totals ridge. Coefficients are serialized from the research fit (no sklearn at runtime).

Research: /workspace/prediction_board/prod_joint_fit.py. Pre-registered grid (joint_space.json),
tuned on 2016-2022 expanding walk-forward (folds 2018-22), final fit on 2016-2022, tested once on
2023-2025 vs close: margin MAE 10.105 (v4 10.128, close 9.786); totals MAE 10.309 (close 10.12).
Market lines are never inputs. These are historical fit results under the former
QB identity joins, not validation of the corrected GSIS/full-name input policy.
The serving metadata explicitly requires revalidation before new performance claims.

In-repo refit (2026-11-28): src/gbsv_nfl/models/joint_refit.py, run end to end with
scripts/fit/run_joint_refit.sh. Penalties are on standardized inputs; coefficients are on the
raw scale. Under the current GSIS QB joins it reproduces these blocks closely. These values
replay to the documented 2023-25 holdout (stacked margin MAE 10.103) only with hindsight
inputs (actual starters, observed weather). On point-in-time inputs the stacked MAE is 10.152
and the closing line is 9.786. The refit is not materially better, so these values stay. See
docs/evaluation/joint_refit_2026-11-28/REPORT.md.
"""

from __future__ import annotations

JOINT_MODEL_ID = "stats_joint_v1"
UNIT_LAMBDA, UNIT_TAU_WEEKS, UNIT_LOOKBACK_WEEKS = 15.0, 6.0, 60
JOINT_TOTAL_SD = 13.5

# Elastic net (alpha=1, l1_ratio=0.5): 27 of 86 features nonzero, raw-scale coefficients.
ENET_INTERCEPT = 2.404275
ENET_COEFS = {
    "elo": 0.152428,
    "massey": 0.121086,
    "od_m": 0.115243,
    "po_m": 0.112208,
    "epa_m": 3.087727,
    "sr_m": 13.688953,
    "od_t": -0.023896,
    "po_t": -0.009523,
    "qb_epa_d": 4.132536,
    "inj_d": -0.379222,
    "cont_d": 1.257743,
    "ttt_d": 0.18671,
    "qbr_d": 0.040842,
    "depth_chg_s": 0.139411,
    "qb_h": -1.34203,
    "qb_a": 0.001138,
    "epa_hm": 1.513817,
    "epa_d": 8.574449,
    "sr_d": 32.874502,
    "pass_epa_d": 1.345872,
    "rush_epa_d": 3.15831,
    "expl_am": -30.337333,
    "expl_d": 4.013494,
    "sack_am": 45.844616,
    "sack_d": -59.888644,
    "st_epa_hm": 0.111394,
    "st_epa_d": 0.448335,
}

# Ridge stack (alpha=1) on walk-forward OOF [elastic net, v4 linear].
STACK = {
    "intercept": -0.50917,
    "enet": 0.212012,
    "v4": 0.807271,
}

# v3 totals ridge (alpha=100, fit 2016-2022), raw-scale coefficients.
TOTAL_V3 = {
    "intercept": 25.809645,
    "od_t": 0.111812,
    "po_t": 0.319617,
    "epa_t": 5.862339,
    "sr_t": 3.449558,
    "wind": -0.315832,
    "cold": -1.525743,
    "dome": 2.215372,
    "qb_h": -4.234931,
    "qb_a": -0.353241,
    "div": -1.034914,
    "qb_epa_s": 10.010556,
    "cont_s": 1.694669,
}

# Platt calibration of cover/over probabilities: p = 1/(1+exp(-(a*edge/sd + b))), edge in points
# (model minus line). Fit on 2018-2022 walk-forward OOF; chosen over isotonic/none by
# leave-one-season-out log loss (cover 0.6921 vs raw 0.7040; over 0.6935 vs 0.7054).
# 2023-25 test log loss: cover
# 0.7137 -> 0.6954, over 0.7049 -> 0.6949. Lines are used only here (never as score-model inputs).
#
# Intercept fixed at b=0 (2026-10-14). The free intercept (cover b=-0.080, over b=-0.103) encoded
# the 2018-22 base rates (home covered 47.7%, overs 47.5%, pushes excluded) and pinned every
# calibrated home-cover/over probability below 0.5 at zero edge. It did not hold out of sample:
# 2023-25 home cover 50.8%, over 50.7%. Slope-only refit on the same 2018-22 OOF data improves
# 2023-25 test log loss: cover 0.6954 -> 0.6944, over 0.6949 -> 0.6931 (mean p 0.50 vs actual
# 0.51). Probabilities are P(home covers | no push) and P(over | no push).
#
# Slopes shrunk to 0 (2026-11-29, docs/decisions/ADR_CALIBRATION_SHRINK.md). Pre-registered
# positive-part shrink on the in-repo walk-forward OOF estimate (point-in-time replay): cover
# a_hat 0.198 (se 0.224, 95% CI -0.24 to 0.64), over a_hat 0.188 (se 0.238, CI -0.28 to 0.65);
# both intervals include 0, so a* = 0. On 2023-25 the committed cover slope put 245 of 836
# games at fire >= 2; they covered 47.8% (-8.7% flat at the closing price). With a = 0 the
# board's value probability is the market's two-way no-vig: no edge, fire 1, no lean.
# Rollback values (served until 2026-11-29): CAL_COVER a = 0.31386, CAL_OVER a = 0.03268.
# The residual SDs (``sd``) are unchanged; they still price push mass and the Normal diagnostic.
# OWNER OVERRIDE (2026-11-29, docs/decisions/ADR_CALIBRATION_SHRINK.md "Owner override"): the
# owner restored the pre-shrink slopes so the board shows fire ratings again. The shrink rule's
# result (a* = 0 for both) is unchanged and recorded in results.json; these served values are
# the rollback values, not the rule's output. Fire ratings stay research-only (fire gate).
CAL_COVER = {"a": 0.31386, "b": 0.0, "sd": 11.75}
CAL_OVER = {"a": 0.03268, "b": 0.0, "sd": 13.5}
# What the pre-registered shrink rule would serve (kept for tests / re-entry).
CAL_COVER_SHRUNK = {"a": 0.0, "b": 0.0, "sd": 11.75}
CAL_OVER_SHRUNK = {"a": 0.0, "b": 0.0, "sd": 13.5}
CAL_SHRINK_RULE = "positive_part_shrink_z1.96_oof_v1"
# Label of the live calibration, published as `calibration_method` (rollback label:
# "platt_walk_forward_2018_2022"; Platt diagnostics: "platt_2018_2022_walk_forward_b0").
CAL_METHOD = "platt_walk_forward_2018_2022"
# Status published for a market whose live slope is 0 (value probability = market no-vig).
NO_SIGNAL_STATUS = "NO_SIGNAL_BEYOND_MARKET"

# FG moneyline value probability relative to the market (2026-11-29,
# docs/decisions/ADR_MODEL_FIXES_ROUND2.md, rule fg_moneyline_market):
#     value = sigmoid(logit(market no-vig) + a * (logit(p_model) - logit(market no-vig)))
# with p_model = Normal(public margin, sd) home win probability. Until 2026-11-29 the board's
# FG moneyline edge was raw p_model minus the no-vig price, i.e. a = 1. Walk-forward OOF
# 2019-22 against nflverse closing moneylines (1,100 games): a_hat 0.009 (se 0.145, 95% CI
# -0.28 to 0.29), so the ADR_CALIBRATION_SHRINK positive-part rule gives a* = 0. On 2023-25
# the a = 1 edge put 687 of 854 games at >= 0.02; they won 44.8% (-6.8% flat at the close),
# and its log loss was 0.631 against 0.608 for the close.
# Evidence: docs/evaluation/model_fixes_2026-11-29/fg_moneyline_market/results.json.
# Rollback: CAL_MONEYLINE_MARKET a = 1.0. ``home_win_prob`` stays the stats-only Normal.
# OWNER OVERRIDE (2026-11-29): a = 1 restored (raw Normal edge) so FG moneyline fires show.
# The rule's a* = 0 stays recorded in results.json.
CAL_MONEYLINE_MARKET = {"a": 1.0, "sd": 11.75}
CAL_MONEYLINE_MARKET_SHRUNK = {"a": 0.0, "sd": 11.75}
# Label of the live FG moneyline value. Owner override (2026-11-29): slope 1, the raw Normal
# edge; the rule's slope-0 label is CAL_MONEYLINE_METHOD_SHRUNK.
CAL_MONEYLINE_METHOD = "fg_ml_raw_normal_owner_override_2026_11_29"
CAL_MONEYLINE_METHOD_SHRUNK = "fg_ml_market_relative_oof_shrunk_v1_2026_11_29"
